"""Quantization-aware training (QAT) of GCN/GAT with fixed-function fake quantizers.

Two ways of choosing quantization ranges:
  * Dynamic: ranges tracked with an exponential moving average (EMA) during training.
  * Static:  ranges calibrated once (max / mse / kld / percentile) on the first forward pass.

    python qat.py --model gcn
    python qat.py --model gat --datasets Cora --bits 8 4
"""
import argparse
import time

import torch
import torch.nn as nn

from calibration import CALIBRATION_METHODS
from dataset import DATASETS
from gat import GraphAttentionLayer, get_edges, compute_attention, aggregate
from gcn import GraphConvolution
from quantization import fake_quantize, static_range, clone_param, convert_layers
from train import (device, evaluate, fit_and_test, get_params, load_dataset, print_summary,
                   result_row, start_log, train_float_model)


# ---------------------------------------------------------------------------
# Fake quantizers
# ---------------------------------------------------------------------------
class EMAFakeQuantizer(nn.Module):
    """Fake-quantizes its input; in training mode it first updates an EMA of the input's min/max."""

    def __init__(self, num_bits, signed, momentum=0.95, eps=1e-8):
        super().__init__()
        self.num_bits = num_bits
        self.signed = signed
        self.momentum = momentum
        self.eps = eps
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))

    @torch.no_grad()
    def update(self, x):
        if x.is_sparse:
            x = x.to_dense()
        cur_min = x.min() if self.signed else torch.tensor(0.0, device=x.device, dtype=x.dtype)
        cur_max = x.max()

        if torch.isinf(self.min_val) or torch.isinf(self.max_val):
            self.min_val.copy_(cur_min)
            self.max_val.copy_(cur_max)
        else:
            self.min_val.mul_(self.momentum).add_(cur_min * (1 - self.momentum))
            self.max_val.mul_(self.momentum).add_(cur_max * (1 - self.momentum))

    def get_range(self):
        if self.signed:
            clip = torch.clamp(torch.max(self.min_val.abs(), self.max_val.abs()), min=self.eps)
            return -clip, clip
        return 0.0, torch.clamp(self.max_val, min=self.eps)

    def forward(self, x):
        if self.training:
            self.update(x)
        return fake_quantize(x, *self.get_range(), self.num_bits, self.signed)


class StaticFakeQuantizer(nn.Module):
    """Fake-quantizes its input with a fixed range set by calibrate()."""

    def __init__(self, num_bits, calibration_method, signed):
        super().__init__()
        self.num_bits = num_bits
        self.calibration_method = calibration_method
        self.signed = signed
        self.register_buffer("alpha", torch.tensor(0.0))
        self.register_buffer("beta", torch.tensor(0.0))

    def calibrate(self, x):
        alpha, beta = static_range(x, self.num_bits, self.calibration_method, self.signed)
        self.alpha.fill_(alpha)
        self.beta.fill_(beta)

    def forward(self, x):
        return fake_quantize(x, self.alpha, self.beta, self.num_bits, self.signed)


# ---------------------------------------------------------------------------
# Dynamic (EMA) QAT layers
# ---------------------------------------------------------------------------
class DynamicGraphConvolution(nn.Module):
    def __init__(self, layer, num_bits, momentum=0.95, quantize_adj=False):
        super().__init__()
        self.quantize_adj = quantize_adj
        self.weight = clone_param(layer.weight)
        self.bias = clone_param(layer.bias)

        self.w_quant = EMAFakeQuantizer(num_bits, signed=True, momentum=momentum)
        self.x_quant = EMAFakeQuantizer(num_bits, signed=False, momentum=momentum)
        self.out_quant = EMAFakeQuantizer(num_bits, signed=True, momentum=momentum)
        self.adj_quant = EMAFakeQuantizer(num_bits, signed=False, momentum=momentum) if quantize_adj else None

    def forward(self, x, adj):
        x_q = self.x_quant(x)
        w_q = self.w_quant(self.weight)
        adj_q = self.adj_quant(adj) if self.quantize_adj else adj.to_dense()

        output = torch.mm(adj_q, torch.mm(x_q, w_q))
        if self.bias is not None:
            if self.training:
                self.out_quant.update(self.bias)
            output = output + self.bias
        return self.out_quant(output)


class DynamicGraphAttention(nn.Module):
    """quantize_adj quantizes the attention coefficients, which play the role of the adjacency values."""

    def __init__(self, layer, num_bits, momentum=0.95, quantize_adj=False):
        super().__init__()
        self.out_features = layer.out_features
        self.heads = layer.heads
        self.concat = layer.concat
        self.negative_slope = layer.negative_slope
        self.quantize_adj = quantize_adj

        self.weight = clone_param(layer.weight)
        self.att_src = clone_param(layer.att_src)
        self.att_dst = clone_param(layer.att_dst)
        self.att_dropout = nn.Dropout(p=layer.att_dropout.p)
        self.bias = clone_param(layer.bias)

        self.w_quant = EMAFakeQuantizer(num_bits, signed=True, momentum=momentum)
        self.att_vec_quant = EMAFakeQuantizer(num_bits, signed=True, momentum=momentum)
        self.x_quant = EMAFakeQuantizer(num_bits, signed=False, momentum=momentum)
        self.out_quant = EMAFakeQuantizer(num_bits, signed=True, momentum=momentum)
        self.adj_quant = EMAFakeQuantizer(num_bits, signed=False, momentum=momentum) if quantize_adj else None

    def forward(self, x, adj):
        row, col = get_edges(adj)
        x_q = self.x_quant(x)
        w_q = self.w_quant(self.weight)
        att_q = self.att_vec_quant(torch.cat([self.att_src, self.att_dst], dim=0))

        h, alpha = compute_attention(torch.mm(x_q, w_q), row, col, att_q[:self.heads], att_q[self.heads:],
                                     self.heads, self.out_features, self.negative_slope)
        if self.quantize_adj:
            alpha = self.adj_quant(alpha)
        alpha = self.att_dropout(alpha)

        output = aggregate(h, alpha, row, col, self.concat)
        if self.bias is not None:
            if self.training:
                self.out_quant.update(self.bias)
            output = output + self.bias
        return self.out_quant(output)


# ---------------------------------------------------------------------------
# Static QAT layers
# ---------------------------------------------------------------------------
class StaticGraphConvolution(nn.Module):
    def __init__(self, layer, num_bits, calibration_method="max", quantize_adj=False):
        super().__init__()
        self.quantize_adj = quantize_adj
        self.weight = clone_param(layer.weight)
        self.bias = clone_param(layer.bias)

        def quantizer(signed):
            return StaticFakeQuantizer(num_bits, calibration_method, signed)

        # parameter ranges are fixed now; activation ranges on the first forward pass
        self.w_quant = quantizer(signed=True)
        self.w_quant.calibrate(self.weight)
        if self.bias is not None:
            self.b_quant = quantizer(signed=True)
            self.b_quant.calibrate(self.bias)
        self.x_quant = quantizer(signed=False)
        self.out_quant = quantizer(signed=True)
        self.adj_quant = quantizer(signed=False) if quantize_adj else None
        self.ranges_initialized = False

    def _propagate(self, x, adj):
        x_q = self.x_quant(x)
        w_q = self.w_quant(self.weight)
        adj_q = self.adj_quant(adj) if self.quantize_adj else adj.to_dense()

        output = torch.mm(adj_q, torch.mm(x_q, w_q))
        if self.bias is not None:
            output = output + self.b_quant(self.bias)
        return output

    def forward(self, x, adj):
        if not self.ranges_initialized:
            self.x_quant.calibrate(x)
            if self.quantize_adj:
                self.adj_quant.calibrate(adj)
            self.out_quant.calibrate(self._propagate(x, adj))
            self.ranges_initialized = True
        return self.out_quant(self._propagate(x, adj))


class StaticGraphAttention(nn.Module):
    """quantize_adj quantizes the attention coefficients, which play the role of the adjacency values."""

    def __init__(self, layer, num_bits, calibration_method="max", quantize_adj=False):
        super().__init__()
        self.out_features = layer.out_features
        self.heads = layer.heads
        self.concat = layer.concat
        self.negative_slope = layer.negative_slope
        self.quantize_adj = quantize_adj

        self.weight = clone_param(layer.weight)
        self.att_src = clone_param(layer.att_src)
        self.att_dst = clone_param(layer.att_dst)
        self.att_dropout = nn.Dropout(p=layer.att_dropout.p)
        self.bias = clone_param(layer.bias)

        def quantizer(signed):
            return StaticFakeQuantizer(num_bits, calibration_method, signed)

        # parameter ranges are fixed now; activation ranges on the first forward pass
        self.w_quant = quantizer(signed=True)
        self.w_quant.calibrate(self.weight)
        self.att_vec_quant = quantizer(signed=True)
        self.att_vec_quant.calibrate(torch.cat([self.att_src, self.att_dst], dim=0))
        if self.bias is not None:
            self.b_quant = quantizer(signed=True)
            self.b_quant.calibrate(self.bias)
        self.x_quant = quantizer(signed=False)
        self.out_quant = quantizer(signed=True)
        self.adj_quant = quantizer(signed=False) if quantize_adj else None
        self.ranges_initialized = False

    def _propagate(self, x, adj, calibrating=False):
        """While calibrating, the attention range is set from this pass and attention dropout is skipped."""
        row, col = get_edges(adj)
        x_q = self.x_quant(x)
        w_q = self.w_quant(self.weight)
        att_q = self.att_vec_quant(torch.cat([self.att_src, self.att_dst], dim=0))

        h, alpha = compute_attention(torch.mm(x_q, w_q), row, col, att_q[:self.heads], att_q[self.heads:],
                                     self.heads, self.out_features, self.negative_slope)
        if self.quantize_adj:
            if calibrating:
                self.adj_quant.calibrate(alpha)
            alpha = self.adj_quant(alpha)
        if not calibrating:
            alpha = self.att_dropout(alpha)

        output = aggregate(h, alpha, row, col, self.concat)
        if self.bias is not None:
            output = output + self.b_quant(self.bias)
        return output

    def forward(self, x, adj):
        if not self.ranges_initialized:
            self.x_quant.calibrate(x)
            self.out_quant.calibrate(self._propagate(x, adj, calibrating=True))
            self.ranges_initialized = True
        return self.out_quant(self._propagate(x, adj))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class DynamicQATGNN(nn.Module):
    def __init__(self, model, num_bits, momentum=0.95, quantize_adj=False):
        super().__init__()
        self.dropout = nn.Dropout(p=model.dropout.p)
        self.layers = convert_layers(
            model,
            {GraphConvolution: DynamicGraphConvolution, GraphAttentionLayer: DynamicGraphAttention},
            num_bits=num_bits, momentum=momentum, quantize_adj=quantize_adj,
        )

    def forward(self, x, adj):
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            if i != len(self.layers) - 1:
                x = self.dropout(torch.relu(x))
        return torch.log_softmax(x, dim=1)


class StaticQATGNN(nn.Module):
    def __init__(self, model, num_bits, calibration_method="max", quantize_adj=False):
        super().__init__()
        self.num_bits = num_bits
        self.calibration_method = calibration_method
        self.dropout = nn.Dropout(p=model.dropout.p)
        self.layers = convert_layers(
            model,
            {GraphConvolution: StaticGraphConvolution, GraphAttentionLayer: StaticGraphAttention},
            num_bits=num_bits, calibration_method=calibration_method, quantize_adj=quantize_adj,
        )

    def forward(self, x, adj):
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            if i != len(self.layers) - 1:
                x = self.dropout(torch.relu(x))
                # hidden activations are re-calibrated on every pass
                alpha, beta = static_range(x, self.num_bits, self.calibration_method, signed=False)
                x = fake_quantize(x, alpha, beta, self.num_bits, signed=False)
        return torch.log_softmax(x, dim=1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantization-aware training of GCN/GAT")
    parser.add_argument('--model', choices=['gcn', 'gat'], default='gcn')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--bits', nargs='+', type=int, default=[8, 4, 2, 1])
    parser.add_argument('--log_every', type=int, default=10, help="print training progress every N epochs (0 = off)")
    parser.add_argument('--split', choices=['semi', 'full'], default='semi')    
    args = parser.parse_args()
    start_log(f"qat_{args.model}", args)
    started, rows = time.time(), []

    for name in args.datasets:
        print("\n" + "=" * 40)
        print(f"Dataset: {name}")
        print("=" * 40)

        data = load_dataset(name, args.split)
        adj, features, labels, _, _, test_mask = data
        params = get_params(args.model, name, qat=True)
        print(f"Params: {params}")

        print("\n[Float Training]")
        float_model, history = train_float_model(args.model, data, params, monitor="val_acc",
                                                 log_every=args.log_every)
        float_acc = evaluate(float_model, adj, features, labels, test_mask)[1]
        print(f"Float model accuracy: {float_acc:.4f}")
        rows.append(result_row(name, "float", 32, float_acc, history))

        for num_bits in args.bits:
            print(f"\nQuantization with {num_bits}-bit")
            print("-" * 30)

            print("\n[Dynamic QAT - EMA]")
            qat_model = DynamicQATGNN(float_model, num_bits, momentum=0.95, quantize_adj=True).to(device)
            acc, history = fit_and_test(qat_model, data, params, log_every=args.log_every, tag=f"EMA {num_bits}b")
            print(f"EMA QAT Accuracy: {acc:.4f}")
            rows.append(result_row(name, "EMA", num_bits, acc, history))

            print("\n[Static QAT]")
            for method in CALIBRATION_METHODS:
                qat_model = StaticQATGNN(float_model, num_bits, method, quantize_adj=True).to(device)
                acc, history = fit_and_test(qat_model, data, params, log_every=args.log_every,
                                            tag=f"{method.upper()} {num_bits}b")
                print(f"{method.upper()} QAT Accuracy: {acc:.4f}")
                rows.append(result_row(name, f"static {method}", num_bits, acc, history))

    print_summary(rows, started)

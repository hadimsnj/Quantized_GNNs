"""QAT of GCN/GAT with learnable quantizers: LSQ for weights, PACT for activations.

    python pact_lsq.py --model gcn
    python pact_lsq.py --model gat --bits 8 4
"""
import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from dataset import DATASETS
from gat import GraphAttentionLayer, get_edges, compute_attention, aggregate
from gcn import GraphConvolution
from quantization import clone_param, convert_layers
from train import (device, evaluate, fit_and_test, get_params, load_dataset, print_summary,
                   result_row, start_log, train_float_model)


# ---------------------------------------------------------------------------
# Learnable quantizers
# ---------------------------------------------------------------------------
class GradScale(torch.autograd.Function):
    """Identity in the forward pass; scales the gradient by `scale` in the backward pass."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * ctx.scale, None


class RoundSTE(torch.autograd.Function):
    """Rounding with a straight-through gradient."""

    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class PACT(nn.Module):
    """Unsigned activation quantizer with a learnable clipping value alpha."""

    def __init__(self, bits, init_alpha=6.0):
        super().__init__()
        self.bits = bits
        self.alpha = nn.Parameter(torch.tensor(init_alpha))

    def forward(self, x):
        alpha = torch.clamp(self.alpha, min=1e-6)
        x = torch.minimum(torch.clamp(x, min=0.0), alpha)

        qmax = 2 ** self.bits - 1
        scale = alpha / qmax
        x_q = torch.clamp(torch.round(x / scale), 0, qmax) * scale
        return x + (x_q - x).detach()


class LSQWeight(nn.Module):
    """Signed weight quantizer with a learnable step size (LSQ), initialised from the first weights seen."""

    def __init__(self, bits):
        super().__init__()
        if bits == 1:
            self.qn, self.qp = -1, 1
        else:
            self.qn, self.qp = -2 ** (bits - 1), 2 ** (bits - 1) - 1
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.initialized = False

    def forward(self, w):
        if not self.initialized:
            with torch.no_grad():
                self.scale.copy_((2 * w.abs().mean() / math.sqrt(self.qp)).clamp(min=1e-6))
            self.initialized = True

        s = torch.clamp(self.scale, min=1e-6)
        s = GradScale.apply(s, 1.0 / math.sqrt(w.numel() * self.qp))
        w_q = RoundSTE.apply(torch.clamp(w / s, self.qn, self.qp)) * s
        return w + (w_q - w).detach()


# ---------------------------------------------------------------------------
# Layers and model
# ---------------------------------------------------------------------------
class PACTLSQGraphConvolution(nn.Module):
    def __init__(self, layer, bits):
        super().__init__()
        self.weight = clone_param(layer.weight)
        self.bias = clone_param(layer.bias)
        self.w_quant = LSQWeight(bits)
        self.act_quant = PACT(bits)   # applied by the model to this layer's hidden output

    def forward(self, x, adj):
        x = torch.mm(adj.to_dense(), torch.mm(x, self.w_quant(self.weight)))
        if self.bias is not None:
            x = x + self.bias
        return x


class PACTLSQGraphAttention(nn.Module):
    def __init__(self, layer, bits):
        super().__init__()
        self.out_features = layer.out_features
        self.heads = layer.heads
        self.concat = layer.concat
        self.negative_slope = layer.negative_slope

        self.weight = clone_param(layer.weight)
        self.att_src = clone_param(layer.att_src)
        self.att_dst = clone_param(layer.att_dst)
        self.att_dropout = nn.Dropout(p=layer.att_dropout.p)
        self.bias = clone_param(layer.bias)

        self.w_quant = LSQWeight(bits)
        self.act_quant = PACT(bits)   # applied by the model to this layer's hidden output

    def forward(self, x, adj):
        row, col = get_edges(adj)
        support = torch.mm(x, self.w_quant(self.weight))
        h, alpha = compute_attention(support, row, col, self.att_src, self.att_dst,
                                     self.heads, self.out_features, self.negative_slope)
        x = aggregate(h, self.att_dropout(alpha), row, col, self.concat)
        if self.bias is not None:
            x = x + self.bias
        return x


class PACTLSQGNN(nn.Module):
    def __init__(self, model, bits):
        super().__init__()
        self.layers = convert_layers(
            model,
            {GraphConvolution: PACTLSQGraphConvolution, GraphAttentionLayer: PACTLSQGraphAttention},
            bits=bits,
        )
        self.dropout = nn.Dropout(p=model.dropout.p)

    def forward(self, x, adj):
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            if i != len(self.layers) - 1:
                x = layer.act_quant(self.dropout(F.relu(x)))
        return torch.log_softmax(x, dim=1)


def make_pact_lsq_optimizer(model, lr, weight_decay):
    """Quantizer parameters (LSQ scale, PACT alpha) get 10x lower LR and no weight decay."""
    quant_params, main_params = [], []
    for name, p in model.named_parameters():
        (quant_params if "scale" in name or "alpha" in name else main_params).append(p)
    return optim.Adam([
        {"params": main_params, "lr": lr, "weight_decay": weight_decay},
        {"params": quant_params, "lr": lr * 0.1, "weight_decay": 0.0},
    ])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PACT + LSQ quantization-aware training of GCN/GAT")
    parser.add_argument('--model', choices=['gcn', 'gat'], default='gcn')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--bits', nargs='+', type=int, default=[8, 4, 2])
    parser.add_argument('--log_every', type=int, default=10, help="print training progress every N epochs (0 = off)")
    parser.add_argument('--split', choices=['semi', 'full'], default='semi')      # ← add
    args = parser.parse_args()
    start_log(f"pact_lsq_{args.model}", args)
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

        for bits in args.bits:
            print(f"\n--- {bits}-bit PACT+LSQ ---")
            qat_model = PACTLSQGNN(float_model, bits).to(device)
            optimizer = make_pact_lsq_optimizer(qat_model, params['lr'], params['weight_decay'])
            acc, history = fit_and_test(qat_model, data, params, optimizer,
                                        log_every=args.log_every, tag=f"PACT+LSQ {bits}b")
            print(f"{bits}-bit Acc: {acc:.4f}")
            rows.append(result_row(name, "PACT+LSQ", bits, acc, history))

    print_summary(rows, started)

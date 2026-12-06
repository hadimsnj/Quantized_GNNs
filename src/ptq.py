"""Post-training quantization (PTQ) of trained GCN/GAT models.

Needs models saved by `python train.py --model <gcn|gat> --save`.

    python ptq.py --model gcn
    python ptq.py --model gat --datasets Cora
"""
import argparse
import time

import torch
import torch.nn as nn

from calibration import CALIBRATION_METHODS, get_clip_value
from dataset import DATASETS
from gat import GraphAttentionLayer, get_edges, compute_attention, aggregate
from gcn import GraphConvolution
from quantization import ptq, clone_param, convert_layers
from train import device, evaluate, load_dataset, print_summary, result_row, start_log


# ---------------------------------------------------------------------------
# Quantized layers: weights quantized once, activations quantized on the fly
# ---------------------------------------------------------------------------
class _PTQLayer(nn.Module):
    def __init__(self, num_bits, calibration_method, quantize_adj):
        super().__init__()
        self.num_bits = num_bits
        self.calibration_method = calibration_method
        self.quantize_adj = quantize_adj

    def _ptq(self, x, signed):
        return None if x is None else ptq(x.detach(), self.num_bits, self.calibration_method, signed)

    def _frozen_quantized(self, param):
        return clone_param(self._ptq(param, signed=True), requires_grad=False)


class QuantizedGraphConvolution(_PTQLayer):
    def __init__(self, layer, num_bits, calibration_method="max", quantize_adj=False):
        super().__init__(num_bits, calibration_method, quantize_adj)
        self.weight = self._frozen_quantized(layer.weight)
        self.bias = self._frozen_quantized(layer.bias)

    def forward(self, x, adj):
        x_q = self._ptq(x, signed=False)
        adj_q = self._ptq(adj, signed=False) if self.quantize_adj else adj.to_dense()

        output = torch.mm(adj_q, torch.mm(x_q, self.weight))
        if self.bias is not None:
            output = output + self.bias
        return self._ptq(output, signed=True)


class QuantizedGraphAttention(_PTQLayer):
    """quantize_adj quantizes the attention coefficients, which play the role of the adjacency values."""

    def __init__(self, layer, num_bits, calibration_method="max", quantize_adj=False):
        super().__init__(num_bits, calibration_method, quantize_adj)
        self.out_features = layer.out_features
        self.heads = layer.heads
        self.concat = layer.concat
        self.negative_slope = layer.negative_slope

        self.weight = self._frozen_quantized(layer.weight)
        self.att_src = self._frozen_quantized(layer.att_src)
        self.att_dst = self._frozen_quantized(layer.att_dst)
        self.bias = self._frozen_quantized(layer.bias)

    def forward(self, x, adj):
        row, col = get_edges(adj)
        x_q = self._ptq(x, signed=False)
        support = torch.mm(x_q, self.weight)

        h, alpha = compute_attention(support, row, col, self.att_src, self.att_dst,
                                     self.heads, self.out_features, self.negative_slope)
        if self.quantize_adj:
            alpha = self._ptq(alpha, signed=False)

        output = aggregate(h, alpha, row, col, self.concat)
        if self.bias is not None:
            output = output + self.bias
        return self._ptq(output, signed=True)


class QuantizedGNN(nn.Module):
    """PTQ version of a trained GCN or GAT."""

    def __init__(self, model, num_bits, calibration_method="max", quantize_adj=False):
        super().__init__()
        self.layers = convert_layers(
            model,
            {GraphConvolution: QuantizedGraphConvolution, GraphAttentionLayer: QuantizedGraphAttention},
            num_bits=num_bits, calibration_method=calibration_method, quantize_adj=quantize_adj,
        )

    def forward(self, x, adj):
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            if i != len(self.layers) - 1:
                x = layer._ptq(torch.relu(x), signed=False)   # ReLU output is non-negative
        return torch.log_softmax(x, dim=1)


# ---------------------------------------------------------------------------
# Threshold report
# ---------------------------------------------------------------------------
def print_thresholds(title, tensor, num_bits, signed):
    data = tensor.detach().cpu().numpy().flatten()
    print(title)
    for method, label in zip(CALIBRATION_METHODS, ["Max", "MSE", "KLD", "Percentile"]):
        print(f"  {label + ' Threshold':<20}: {get_clip_value(data, num_bits, method, signed=signed):.6f}")


@torch.no_grad()
def display_thresholds(model, features, adj, num_bits):
    """Thresholds each calibration method would pick for weights, inputs and adjacency/attention."""
    model.eval()
    for i, layer in enumerate(model.layers):
        print_thresholds(f"Layer {i} Weights:", layer.weight, num_bits, signed=True)
        if isinstance(layer, GraphAttentionLayer):
            att_vec = torch.cat([layer.att_src.flatten(), layer.att_dst.flatten()])
            print_thresholds(f"Layer {i} Attention Vectors:", att_vec, num_bits, signed=True)

    print_thresholds("\nInput Features:", features, num_bits, signed=True)

    if isinstance(model.layers[0], GraphConvolution):
        print_thresholds("\nAdjacency Matrix:", adj.to_dense(), num_bits, signed=False)
        return

    # GAT: attention coefficients of the float model replace the adjacency values
    row, col = get_edges(adj)
    x = features
    for i, layer in enumerate(model.layers):
        support = torch.mm(x, layer.weight)
        _, alpha = compute_attention(support, row, col, layer.att_src, layer.att_dst,
                                     layer.heads, layer.out_features, layer.negative_slope)
        print_thresholds(f"\nLayer {i} Attention Coefficients:", alpha, num_bits, signed=False)
        x = layer(x, adj)
        if i != len(model.layers) - 1:
            x = torch.relu(x)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Post-training quantization of GCN/GAT")
    parser.add_argument('--model', choices=['gcn', 'gat'], default='gcn')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--bits', nargs='+', type=int, default=[8, 4, 2, 1])
    parser.add_argument('--split', choices=['semi', 'full'], default='semi')    
    args = parser.parse_args()
    start_log(f"ptq_{args.model}", args)
    started, rows = time.time(), []

    for name in args.datasets:
        print("\n" + "=" * 40)
        print(f"Dataset: {name}")
        print("=" * 40)

        adj, features, labels, _, _, test_mask = load_dataset(name, args.split)
        float_model = torch.load(f"./models/{name}_{args.model}.pth", weights_only=False, map_location=device)
        float_model.eval()

        _, float_acc = evaluate(float_model, adj, features, labels, test_mask)
        print(f"Float model accuracy: {100 * float_acc:.2f}%")
        rows.append(result_row(name, "float", 32, float_acc))

        for num_bits in args.bits:
            print(f"\nQuantization with {num_bits}-bit")
            print("-" * 30)
            display_thresholds(float_model, features, adj, num_bits)

            for method in CALIBRATION_METHODS:
                t_start = time.time()
                qmodel = QuantizedGNN(float_model, num_bits, method, quantize_adj=False).to(device)
                _, acc = evaluate(qmodel, adj, features, labels, test_mask)
                elapsed = time.time() - t_start
                print(f"{method.upper():>10} PTQ Accuracy: {100 * acc:.2f}%  ({elapsed:.2f}s)")
                rows.append(result_row(name, f"PTQ {method}", num_bits, acc, time_s=f"{elapsed:.2f}"))

    print_summary(rows, started)

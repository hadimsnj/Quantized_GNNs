"""Brevitas-quantized GCN/GAT trained on raw edge_index graphs.

Two experiments:
  learned  - weights/activations with learned scale AND learned bit-width, plus a bit-width penalty
  fixed    - GCN or GAT with a fixed bit-width (8/4/2/1) for weights and input; writes a results table

    python brevitas_gnn.py learned --model gcn --datasets Cora Pubmed --split full --log_every 0
    python brevitas_gnn.py fixed --model gat --split full --log_every 0
    python brevitas_gnn.py fixed --model gcn --bit_width 4 --datasets Cora

--split and the seeding before each dataset match qat.py, so both scripts train and test on the
same nodes.
"""
import argparse
import math
import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.utils import scatter

from brevitas.core.bit_width import BitWidthParameter
from brevitas.inject.enum import ScalingImplType, BitWidthImplType, RestrictValueType
from brevitas.nn import QuantReLU, QuantIdentity
from brevitas.nn.quant_layer import QuantWeightBiasInputOutputLayer as QuantWBIOL
from brevitas.quant import Int8WeightPerTensorFloat, Int8ActPerTensorFloat
from brevitas.quant.binary import SignedBinaryWeightPerTensorConst, SignedBinaryActPerTensorConst
from brevitas.quant_tensor import QuantTensor

from dataset import DATASETS, PLANETOID, load_graph
from gat import compute_attention, aggregate
from train import device, fit, print_summary, result_row, set_seed, start_log


# ---------------------------------------------------------------------------
# Quantizers
# ---------------------------------------------------------------------------
class LearnedIntWeightPerTensorFloat(Int8WeightPerTensorFloat):
    """Per-tensor weight quantizer with learned scale and learned bit-width."""
    scaling_impl_type = ScalingImplType.PARAMETER_FROM_STATS
    bit_width_impl_type = BitWidthImplType.PARAMETER


class LearnedIntActPerTensorFloat(Int8ActPerTensorFloat):
    """Per-tensor activation quantizer with learned scale (log-space) and learned bit-width."""
    bit_width_impl_type = BitWidthImplType.PARAMETER
    restrict_scaling_type = RestrictValueType.LOG_FP


class BinaryWeightPerTensorFloat(SignedBinaryWeightPerTensorConst):
    """Binary weights {-1, +1} * scale, scale learned as a parameter."""
    scaling_impl_type = ScalingImplType.PARAMETER


class BinaryActPerTensorFloat(SignedBinaryActPerTensorConst):
    """Binary activations {-1, +1} * scale, scale learned as a parameter."""
    scaling_impl_type = ScalingImplType.PARAMETER


# ---------------------------------------------------------------------------
# Parameter storage (plays the role nn.Linear plays for QuantLinear)
# ---------------------------------------------------------------------------
class GCNConvBase(nn.Module):
    """weight [out, in] and optional bias [out]."""

    def __init__(self, in_features, out_features, bias=False, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        factory = {'device': device, 'dtype': dtype}
        self.weight = nn.Parameter(torch.empty(out_features, in_features, **factory))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features) if self.in_features > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)


class GATConvBase(nn.Module):
    """weight [heads*out, in], attention vectors att_src / att_dst [heads, out] and optional bias."""

    def __init__(self, in_features, out_features, heads=1, concat=True, bias=False, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.heads = heads
        self.concat = concat
        factory = {'device': device, 'dtype': dtype}
        self.weight = nn.Parameter(torch.empty(heads * out_features, in_features, **factory))
        self.att_src = nn.Parameter(torch.empty(heads, out_features, **factory))
        self.att_dst = nn.Parameter(torch.empty(heads, out_features, **factory))
        if bias:
            self.bias = nn.Parameter(torch.empty(heads * out_features if concat else out_features, **factory))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features) if self.in_features > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)


# ---------------------------------------------------------------------------
# Brevitas graph convolutions
# ---------------------------------------------------------------------------
def _value(t):
    """Raw tensor of a QuantTensor (scatter ops don't accept QuantTensor)."""
    return t.value if isinstance(t, QuantTensor) else t


class QuantGraphConv(QuantWBIOL):
    """Shared Brevitas plumbing for QuantGCNConv / QuantGATConv.

    Weight quantization (and optional input/output quantization) is handled by Brevitas;
    subclasses implement message passing in `propagate`. Layers always return a plain
    Tensor because scatter breaks the QuantTensor chain.
    """

    def _init_quant(self, weight_quant, bias_quant, input_quant, output_quant, add_self_loops, **kwargs):
        QuantWBIOL.__init__(self, weight_quant=weight_quant, bias_quant=bias_quant,
                            input_quant=input_quant, output_quant=output_quant,
                            return_quant_tensor=False, **kwargs)
        self.add_self_loops = add_self_loops
        self._edge_index: Optional[Tensor] = None
        self._num_nodes: Optional[int] = None

    @property
    def output_channel_dim(self):
        return 0  # weight shape is [out, in]

    @property
    def channelwise_separable(self):
        return False

    @property
    def per_elem_ops(self):
        return 2 * self.in_features

    def max_acc_bit_width(self, input_bit_width, weight_bit_width):
        return int(input_bit_width + weight_bit_width + math.ceil(math.log2(self.in_features + 1)))

    def inner_forward_impl(self, x, quant_weight, quant_bias):
        x = _value(x)
        num_nodes = self._num_nodes if self._num_nodes is not None else x.shape[0]
        src, dst = self._edge_index
        if self.add_self_loops:
            self_loop = torch.arange(num_nodes, device=src.device)
            src, dst = torch.cat([src, self_loop]), torch.cat([dst, self_loop])

        bias = _value(quant_bias) if quant_bias is not None else None
        return self.propagate(x, _value(quant_weight), bias, src, dst, num_nodes)

    def forward(self, x, edge_index=None, num_nodes=None):
        if edge_index is not None:
            self._edge_index, self._num_nodes = edge_index, num_nodes
        assert self._edge_index is not None, "Provide edge_index to forward()."
        return self.forward_impl(x)


class QuantGCNConv(QuantGraphConv, GCNConvBase):
    """out = W @ mean_{j in N(i)} x_j + b"""

    def __init__(self, in_features, out_features, bias=False,
                 weight_quant=Int8WeightPerTensorFloat, bias_quant=None,
                 input_quant=None, output_quant=None, add_self_loops=False,
                 device=None, dtype=None, **kwargs):
        GCNConvBase.__init__(self, in_features, out_features, bias, device=device, dtype=dtype)
        self._init_quant(weight_quant, bias_quant, input_quant, output_quant, add_self_loops, **kwargs)

    @property
    def out_channels(self):
        return self.out_features

    def propagate(self, x, weight, bias, src, dst, num_nodes):
        agg = scatter(x[src], dst, dim=0, dim_size=num_nodes, reduce='mean')
        return F.linear(agg, weight, bias)


class QuantGATConv(QuantGraphConv, GATConvBase):
    """h = W x;  alpha_ij = softmax_j(LeakyReLU(a_src.h_j + a_dst.h_i));  out_i = sum_j alpha_ij h_j"""

    def __init__(self, in_features, out_features, heads=1, concat=True, att_dropout=0.0,
                 negative_slope=0.2, bias=False,
                 weight_quant=Int8WeightPerTensorFloat, bias_quant=None,
                 input_quant=None, output_quant=None, add_self_loops=True,
                 device=None, dtype=None, **kwargs):
        GATConvBase.__init__(self, in_features, out_features, heads, concat, bias, device=device, dtype=dtype)
        self._init_quant(weight_quant, bias_quant, input_quant, output_quant, add_self_loops, **kwargs)
        self.att_dropout = att_dropout
        self.negative_slope = negative_slope

    @property
    def out_channels(self):
        return self.heads * self.out_features

    def propagate(self, x, weight, bias, src, dst, num_nodes):
        # messages flow src -> dst, i.e. row = dst (target), col = src (source)
        h, alpha = compute_attention(F.linear(x, weight), dst, src, self.att_src, self.att_dst,
                                     self.heads, self.out_features, self.negative_slope)
        alpha = F.dropout(alpha, p=self.att_dropout, training=self.training)
        out = aggregate(h, alpha, dst, src, self.concat)
        return out + bias if bias is not None else out


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _two_layer_forward(model, x, edge_index):
    x = model.input_quant(x)
    x = model.conv1(x, edge_index)
    x = model.dropout(model.relu(x))
    return _value(model.conv2(x, edge_index))


class LearnedQuantGNN(nn.Module):
    """Two-layer GCN or GAT with learned weight bit-widths (input quantized to 8 bits)."""

    def __init__(self, model_name, in_features, hidden, num_classes,
                 heads=8, init_bit_width=8, dropout=0.5):
        super().__init__()
        is_gcn = model_name == 'gcn'
        w = {'weight_quant': LearnedIntWeightPerTensorFloat, 'weight_bit_width': init_bit_width}

        # module creation order is kept as-is so parameter initialisation stays reproducible
        self.dropout = nn.Dropout(p=dropout)
        self.input_quant = QuantIdentity(act_quant=Int8ActPerTensorFloat, bit_width=8, return_quant_tensor=True)
        self.conv1 = (QuantGCNConv(in_features, hidden, **w) if is_gcn else
                      QuantGATConv(in_features, hidden, heads=heads, concat=True, att_dropout=dropout, **w))
        # Not used in forward(), but its learned bit-width is part of the bit-width
        # regularisation and the printed report, so it is kept.
        self.Qrelu = QuantReLU(act_quant=LearnedIntActPerTensorFloat, bit_width=init_bit_width,
                               return_quant_tensor=True)
        self.relu = nn.ReLU()
        self.conv2 = (QuantGCNConv(hidden, num_classes, **w) if is_gcn else
                      QuantGATConv(hidden * heads, num_classes, heads=1, concat=False, att_dropout=dropout, **w))

    def forward(self, x, edge_index):
        return _two_layer_forward(self, x, edge_index)


class FixedQuantGNN(nn.Module):
    """Two-layer GCN or GAT with weights and input quantized to a fixed bit-width (1 = binary)."""

    def __init__(self, model_name, in_features, hidden, num_classes, heads=8, bit_width=8, dropout=0.5):
        super().__init__()
        assert bit_width in (1, 2, 4, 8), f"Unsupported bit_width={bit_width}; choose from 1,2,4,8"
        self.bit_width = bit_width
        self.dropout = nn.Dropout(p=dropout)

        if bit_width == 1:
            act_kwargs = {'act_quant': BinaryActPerTensorFloat}
            weight_kwargs = {'weight_quant': BinaryWeightPerTensorFloat}
        else:
            act_kwargs = {'act_quant': Int8ActPerTensorFloat, 'bit_width': bit_width}
            weight_kwargs = {'weight_quant': Int8WeightPerTensorFloat, 'weight_bit_width': bit_width}

        is_gcn = model_name == 'gcn'
        self.input_quant = QuantIdentity(return_quant_tensor=True, **act_kwargs)
        self.conv1 = (QuantGCNConv(in_features, hidden, **weight_kwargs) if is_gcn else
                      QuantGATConv(in_features, hidden, heads=heads, concat=True,
                                   att_dropout=dropout, **weight_kwargs))
        self.relu = nn.ReLU()
        self.conv2 = (QuantGCNConv(hidden, num_classes, **weight_kwargs) if is_gcn else
                      QuantGATConv(hidden * heads, num_classes, heads=1, concat=False,
                                   att_dropout=dropout, **weight_kwargs))

    def forward(self, x, edge_index):
        return _two_layer_forward(self, x, edge_index)


# ---------------------------------------------------------------------------
# Bit-width regularisation
# ---------------------------------------------------------------------------
def collect_bit_widths(model):
    """(name, bit_width tensor) for every learned BitWidthParameter in the model."""
    return [(name, module()) for name, module in model.named_modules() if isinstance(module, BitWidthParameter)]


def bit_width_regularization(model):
    """Mean learned bit-width; adding lambda * this to the loss pushes bit-widths down."""
    bws = [bw for _, bw in collect_bit_widths(model)]
    return torch.stack(bws).mean() if bws else torch.tensor(0.0)


def print_bit_widths(model, header):
    print(f"\n{header}")
    for name, bw in collect_bit_widths(model):
        print(f"  {name:60s}  {bw.item():.3f} bits")


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def load_split(name, split, seed):
    """Return (dataset, x, labels, edge_index, train_mask, val_mask, test_mask) on `device`.

    Seeds right before loading, like train.load_dataset(), so the split matches the other scripts.
    """
    set_seed(seed)
    dataset, graph = load_graph(name, split=split)
    tensors = (graph.x, graph.y, graph.edge_index, graph.train_mask, graph.val_mask, graph.test_mask)
    return (dataset, *(t.to(device) for t in tensors))


def regularisation_params(name):
    """(dropout, weight_decay) used for this dataset."""
    return (0.5, 5e-4) if name in PLANETOID else (0.8, 1e-3)


def masked_accuracy(logits, labels, mask):
    return (logits[mask].argmax(1) == labels[mask]).float().mean().item()


def run_learned(args):
    started, rows = time.time(), []
    for name in args.datasets:
        rows.append(run_learned_one(args, name))
    print_summary(rows, started)


def run_learned_one(args, name):
    """Train one learned-bit-width model on dataset `name`; return its summary row."""
    print(f"\n{'=' * 40}\nDataset: {name}\n{'=' * 40}")
    dataset, x, labels, edge_index, train_mask, val_mask, test_mask = load_split(name, args.split, args.seed)
    dropout, weight_decay = regularisation_params(name)
    hidden = args.hidden or (16 if args.model == 'gcn' else 8)

    model = LearnedQuantGNN(args.model, dataset.num_features, hidden, dataset.num_classes,
                            heads=args.heads, init_bit_width=args.init_bit_width, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    print(f"\nDataset : {name}  ({dataset.num_features} features, {dataset.num_classes} classes)")
    print(f"Train   : {train_mask.sum().item()} nodes  |  "
          f"Val: {val_mask.sum().item()}  |  Test: {test_mask.sum().item()}")
    print_bit_widths(model, "=== Learned bit-widths BEFORE training ===")

    started = time.time()
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edge_index)
        task_loss = criterion(logits[train_mask], labels[train_mask])
        bw_loss = bit_width_regularization(model)
        loss = task_loss + args.lambda_bw * bw_loss
        loss.backward()
        optimizer.step()

        if args.log_every and (epoch + 1) % args.log_every == 0:
            model.eval()
            with torch.no_grad():
                logits = model(x, edge_index)
            print(f"Epoch {epoch + 1:4d} | loss={loss.item():.4f}  task={task_loss.item():.4f}  "
                  f"bw_reg={bw_loss.item():.4f}  "
                  f"train_acc={masked_accuracy(logits, labels, train_mask):.3f}  "
                  f"val_acc={masked_accuracy(logits, labels, val_mask):.3f}  "
                  f"{time.time() - started:.2f}s")
    train_time = time.time() - started

    print_bit_widths(model, "=== Learned bit-widths AFTER training ===")
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index)
    test_acc = masked_accuracy(logits, labels, test_mask)
    print(f"\nTest accuracy: {test_acc:.4f}")

    bit_widths = {}
    for conv_name in ('conv1', 'conv2'):
        qt = getattr(model, conv_name).quant_weight()
        bit_widths[conv_name] = qt.bit_width.item()
        print(f"\n=== Learned weight quantization ({conv_name}) ===")
        print(f"  scale      : {qt.scale.item():.6f}")
        print(f"  bit_width  : {qt.bit_width.item():.3f}")
        print(f"  signed     : {qt.signed}")

    return result_row(name, f"learned {args.model}", f"{bit_widths['conv1']:.2f}/{bit_widths['conv2']:.2f}",
                      test_acc, epochs=args.epochs, time_s=f"{train_time:.2f}")


def run_fixed(args):
    hidden = args.hidden or (16 if args.model == 'gcn' else 8)
    output = args.output or f"fix_result_{args.model}.txt"
    bit_widths = [args.bit_width] if args.bit_width is not None else [8, 4, 2, 1]
    results = {}   # results[dataset][bit_width] = test accuracy
    started, rows = time.time(), []

    for name in args.datasets:
        print(f"\n{'═' * 60}\n  Dataset: {name}\n{'═' * 60}")
        dataset, x, labels, edge_index, train_mask, val_mask, test_mask = load_split(name, args.split, args.seed)
        dropout, weight_decay = regularisation_params(name)
        print(f"  features={dataset.num_features}  classes={dataset.num_classes}  device={device}")
        print(f"  train={train_mask.sum().item()}  val={val_mask.sum().item()}  test={test_mask.sum().item()}")

        results[name] = {}
        for bw in bit_widths:
            print(f"\n{'─' * 55}\n  Running {bw}-bit quantization  [{name}]\n{'─' * 55}")
            torch.manual_seed(args.seed)   # same initialisation for every bit-width

            model = FixedQuantGNN(args.model, dataset.num_features, hidden, dataset.num_classes,
                                  heads=args.heads, bit_width=bw, dropout=dropout).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=weight_decay)
            model, history = fit(model, optimizer, edge_index, x, labels, train_mask, val_mask,
                                 epochs=args.epochs, patience=20, monitor="val_acc",
                                 log_every=args.log_every, tag=f"{bw}-bit")

            model.eval()
            with torch.no_grad():
                results[name][bw] = masked_accuracy(model(x, edge_index), labels, test_mask)
            print(f"  Test accuracy  ({bw}-bit): {results[name][bw]:.4f}")
            rows.append(result_row(name, f"fixed {args.model}", bw, results[name][bw], history))

    header = f"{'Dataset':<12}" + "".join(f"  {bw}-bit  " for bw in bit_widths)
    lines = [f"{name:<12}" + "".join(f"  {results[name][bw]:.4f}  " for bw in bit_widths) for name in args.datasets]
    table = "\n".join([header, '─' * 60, *lines])

    print(f"\n\n{'═' * 60}\n  Fixed-precision {args.model.upper()}  –  Test accuracy summary\n{'═' * 60}\n{table}\n{'═' * 60}\n")
    with open(output, 'w') as f:
        f.write(f"Fixed-precision Brevitas {args.model.upper()}  –  Test accuracy\n")
        f.write(f"Split={args.split}  Seed={args.seed}  Hidden={hidden}  Heads={args.heads}  Epochs={args.epochs}  LR={args.lr}\n")
        f.write(f"{'─' * 60}\n{table}\n{'─' * 60}\n")
    print(f"Results saved to {output}")
    print_summary(rows, started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Brevitas-quantized GCN/GAT')
    sub = parser.add_subparsers(dest='mode', required=True)

    learned = sub.add_parser('learned', help='learned scale and bit-width on one dataset')
    learned.add_argument('--model', choices=['gcn', 'gat'], default='gcn')
    learned.add_argument('--datasets', '--dataset', nargs='+', choices=DATASETS, default=['Cora'])
    learned.add_argument('--epochs', type=int, default=300)
    learned.add_argument('--hidden', type=int, default=None, help='default: 16 for gcn, 8 for gat')
    learned.add_argument('--heads', type=int, default=8)
    learned.add_argument('--init_bit_width', type=int, default=8)
    learned.add_argument('--lambda_bw', type=float, default=0.003)
    learned.add_argument('--lr', type=float, default=1e-2)
    learned.add_argument('--seed', type=int, default=42)
    learned.add_argument('--log_every', type=int, default=10, help='print progress every N epochs (0 = off)')
    learned.add_argument('--split', choices=['semi', 'full'], default='semi')

    fixed = sub.add_parser('fixed', help='fixed bit-width GCN/GAT on all datasets')
    fixed.add_argument('--model', choices=['gcn', 'gat'], default='gat')
    fixed.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    fixed.add_argument('--hidden', type=int, default=None, help='default: 16 for gcn, 8 for gat')
    fixed.add_argument('--heads', type=int, default=8)
    fixed.add_argument('--epochs', type=int, default=200)
    fixed.add_argument('--lr', type=float, default=1e-2)
    fixed.add_argument('--seed', type=int, default=42)
    fixed.add_argument('--bit_width', type=int, default=None, choices=[1, 2, 4, 8],
                       help='single bit-width to run; omit to run 8, 4, 2 and 1')
    fixed.add_argument('--output', type=str, default=None, help='default: fix_result_<model>.txt')
    fixed.add_argument('--log_every', type=int, default=10, help='print progress every N epochs (0 = off)')
    fixed.add_argument('--split', choices=['semi', 'full'], default='semi')

    args = parser.parse_args()
    start_log(f"brevitas_{args.mode}_{args.model}", args)
    if args.mode == 'learned':
        run_learned(args)
    else:
        run_fixed(args)
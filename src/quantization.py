"""Uniform fake quantization shared by PTQ and QAT."""
import torch
from torch import nn

from calibration import get_clip_value


def quant_range(num_bits, signed):
    """Integer grid [q_min, q_max]. Signed grids are symmetric (narrow range); 1-bit signed is {-1, 0, 1}."""
    if not signed:
        return 0, 2 ** num_bits - 1
    if num_bits == 1:
        return -1, 1
    return -2 ** (num_bits - 1) + 1, 2 ** (num_bits - 1) - 1


def fake_quantize(x, alpha, beta, num_bits, signed=True, ste=True):
    """Quantize-dequantize x onto `num_bits` levels spanning the real range [alpha, beta].

    With ste=True the rounding is bypassed in the backward pass (straight-through estimator).
    """
    if x.is_sparse:
        x = x.to_dense()
    alpha, beta = float(alpha), float(beta)
    q_min, q_max = quant_range(num_bits, signed)

    s = (beta - alpha) / (q_max - q_min)
    z = (beta * q_min - alpha * q_max) / (beta - alpha)
    x_q = (torch.clamp(torch.round(x / s + z), q_min, q_max) - z) * s

    if ste:
        return x + (x_q - x).detach()
    return x_q


def static_range(x, num_bits, calibration_method="max", signed=True):
    """Calibrated real range (alpha, beta) of tensor x."""
    if x.is_sparse:
        x = x.to_dense()
    clip_value = get_clip_value(x.detach().cpu().numpy().reshape(-1), num_bits, calibration_method, signed)
    return (-clip_value, clip_value) if signed else (0.0, clip_value)


def ptq(x, num_bits, calibration_method="max", signed=True):
    """Post-training quantization of x with a range calibrated on x itself."""
    alpha, beta = static_range(x, num_bits, calibration_method, signed)
    return fake_quantize(x, alpha, beta, num_bits, signed, ste=False)


def clone_param(param, requires_grad=True):
    """Detached copy of a float-model parameter (None stays None)."""
    if param is None:
        return None
    return nn.Parameter(param.detach().clone(), requires_grad=requires_grad)


def convert_layers(model, layer_classes, **kwargs):
    """Build the quantized counterpart of every layer in `model.layers`.

    layer_classes maps a float layer class to its quantized class, e.g.
    {GraphConvolution: QuantizedGraphConvolution, GraphAttentionLayer: QuantizedGraphAttention}.
    """
    layers = nn.ModuleList()
    for layer in model.layers:
        quant_cls = layer_classes.get(type(layer))
        if quant_cls is None:
            raise TypeError(f"Unsupported layer type: {type(layer).__name__}")
        layers.append(quant_cls(layer, **kwargs))
    return layers

"""Clipping-threshold calibration: max, MSE, KL-divergence and percentile."""
import numpy as np
import torch
from scipy import stats

CALIBRATION_METHODS = ["max", "mse", "kld", "percentile"]
MIN_CLIP = 1e-6


def get_clip_value(values, num_bits, calibration_method="max", signed=True):
    """Clipping threshold for `values` (a flat array) using the given calibration method."""
    values = np.array(values, dtype=np.float32)
    if values.size == 0:
        return MIN_CLIP

    if calibration_method == "max":
        clip_value = np.max(np.abs(values)) if signed else np.max(values)
    elif calibration_method == "mse":
        clip_value = mmse(values, num_bits)
    elif calibration_method == "kld":
        clip_value = kld_threshold(values, num_bits)
    elif calibration_method == "percentile":
        clip_value = percentile_threshold(values, percentile=99.9, symmetric=signed)
    else:
        raise ValueError(f"Unsupported calibration method: {calibration_method}")

    if clip_value == 0 or not np.isfinite(clip_value):
        clip_value = MIN_CLIP
    return float(clip_value)


# ---------------------------------------------------------------------------
# MSE: pick the clip value that minimises the histogram-weighted quantization error
# ---------------------------------------------------------------------------
def _symmetric_quantize(x, num_bits, alpha):
    """Quantize-dequantize numpy array x with a signed symmetric grid clipped at alpha."""
    n = 2 ** (num_bits - 1)
    scale = (n - 1) / alpha
    q = torch.clamp(torch.round(scale * torch.from_numpy(x)), -n, n - 1)
    return (q / scale).numpy()


def _mse_histogram_clip(bin_x, bin_y, num_bits, alpha):
    clipped = np.abs(bin_x) > alpha
    mse = np.sum((np.abs(bin_x[clipped]) - alpha) ** 2 * bin_y[clipped])

    kept = ~clipped
    bin_xq = _symmetric_quantize(bin_x[kept], num_bits, alpha)
    mse += np.sum((bin_x[kept] - bin_xq) ** 2 * bin_y[kept])
    return mse


def mmse(values, num_bits):
    values = np.array(values)
    if not np.isfinite(values).all():
        raise ValueError("Input to mmse contains NaN or infinite values.")

    max_abs = np.max(np.abs(values))
    if max_abs == 0 or not np.isfinite(max_abs):
        max_abs = MIN_CLIP

    bin_y, bin_edges = np.histogram(values, bins=201, density=True)
    bin_x = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_y /= np.sum(bin_y)

    alphas = np.arange(0.01, 1, 0.01) * max_abs
    mses = [_mse_histogram_clip(bin_x, bin_y, num_bits, alpha) for alpha in alphas]
    return alphas[np.argmin(mses)]


# ---------------------------------------------------------------------------
# KLD: TensorRT/MXNet-style entropy calibration
# ---------------------------------------------------------------------------
def kld_threshold(values, num_bits):
    values = np.array(values, dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return MIN_CLIP

    max_abs = np.max(np.abs(values))
    if max_abs == 0 or not np.isfinite(max_abs):
        return MIN_CLIP

    opt_th = _optimal_kl_threshold(values, num_quantized_bins=2 ** num_bits - 1)
    if not np.isfinite(opt_th) or opt_th == 0:
        return MIN_CLIP
    return float(opt_th)


def _optimal_kl_threshold(arr, num_bins=1001, num_quantized_bins=255):
    min_val, max_val = np.min(arr), np.max(arr)
    th = max(abs(min_val), abs(max_val))

    hist, hist_edges = np.histogram(arr, bins=num_bins, range=(-th, th))
    zero_bin_idx = num_bins // 2
    num_half_quantized_bins = num_quantized_bins // 2
    if not np.allclose(hist_edges[zero_bin_idx] + hist_edges[zero_bin_idx + 1], 0, rtol=1e-5, atol=1e-7):
        return max(abs(min_val), abs(max_val), MIN_CLIP)

    thresholds = np.zeros(num_bins // 2 + 1 - num_half_quantized_bins)
    divergence = np.zeros_like(thresholds)
    quantized_bins = np.zeros(num_quantized_bins, dtype=np.int32)

    # i = number of bins on half axis excluding the zero bin
    for i in range(num_half_quantized_bins, num_bins // 2 + 1):
        start_idx = zero_bin_idx - i
        stop_idx = zero_bin_idx + i + 1
        thresholds[i - num_half_quantized_bins] = hist_edges[stop_idx]
        sliced_hist = hist[start_idx:stop_idx]

        # reference distribution p, with outliers folded into the edge bins
        p = sliced_hist.copy()
        p[0] += np.sum(hist[:start_idx])
        p[-1] += np.sum(hist[stop_idx:])
        is_nonzeros = (sliced_hist != 0).astype(np.int32)

        # merge into num_quantized_bins bins, then expand back to p.size -> q
        num_merged_bins = p.size // num_quantized_bins
        for j in range(num_quantized_bins):
            start = j * num_merged_bins
            quantized_bins[j] = sliced_hist[start:start + num_merged_bins].sum()
        quantized_bins[-1] += sliced_hist[num_quantized_bins * num_merged_bins:].sum()

        q = np.zeros(p.size, dtype=np.float32)
        for j in range(num_quantized_bins):
            start = j * num_merged_bins
            stop = -1 if j == num_quantized_bins - 1 else start + num_merged_bins
            norm = is_nonzeros[start:stop].sum()
            if norm != 0:
                q[start:stop] = float(quantized_bins[j]) / float(norm)
        q[sliced_hist == 0] = 0

        p = _smooth_distribution(p)
        try:
            q = _smooth_distribution(q)
        except ValueError:  # q may not be a valid distribution
            divergence[i - num_half_quantized_bins] = float("inf")
        else:
            divergence[i - num_half_quantized_bins] = stats.entropy(p, q)
        quantized_bins[:] = 0

    return thresholds[np.argmin(divergence)]


def _smooth_distribution(p, eps=0.0001):
    is_zeros = (p == 0).astype(np.float32)
    is_nonzeros = (p != 0).astype(np.float32)
    n_zeros = is_zeros.sum()
    n_nonzeros = p.size - n_zeros
    if not n_nonzeros:
        raise ValueError('The discrete probability distribution is malformed. All entries are 0.')

    eps1 = eps * float(n_zeros) / float(n_nonzeros)
    assert eps1 < 1.0, f'n_zeros={n_zeros}, n_nonzeros={n_nonzeros}, eps1={eps1}'

    hist = p.astype(np.float32)
    hist += eps * is_zeros + (-eps1) * is_nonzeros
    assert (hist <= 0).sum() == 0
    return hist


# ---------------------------------------------------------------------------
# Percentile
# ---------------------------------------------------------------------------
def percentile_threshold(values, percentile=99.9, symmetric=True):
    values = np.array(values, dtype=np.float32)
    if symmetric:
        alpha_best = np.percentile(np.abs(values), percentile)
    else:
        lower = np.percentile(values, 100 - percentile)
        upper = np.percentile(values, percentile)
        alpha_best = max(abs(lower), abs(upper))

    if alpha_best == 0 or not np.isfinite(alpha_best):
        alpha_best = MIN_CLIP
    return alpha_best

"""Offline KDE calibration (Appendix D.1)."""
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

from thinkv.algorithm.policy import ThoughtPolicy


class InsufficientModalLayers(ValueError):
    """Fewer than the requested number of layers have consistent modes."""


def _trace_array(trace: np.ndarray) -> np.ndarray:
    data = np.asarray(trace, dtype=np.float64)
    if (data.ndim != 2 or not data.size or len(data) < 3 or not np.isfinite(data).all()
            or np.any((data < 0) | (data > 1))):
        raise ValueError("each trace must be [step, layer] with at least 3 valid sparsity rows")
    return data


def _three_mode_valleys(values: np.ndarray, grid: np.ndarray, bandwidth: str | float | None,
                        prominence: float) -> tuple[float, float, float] | None:
    if np.ptp(values) == 0:
        return None
    try:
        density = gaussian_kde(values, bw_method=bandwidth)(grid)
    except np.linalg.LinAlgError:
        return None
    # Pad below the support so a mode at exactly 0 or 1 is detectable.
    peaks = find_peaks(np.r_[0, density, 0], prominence=prominence * density.max())[0] - 1
    if len(peaks) != 3:
        return None
    left, middle, right = peaks
    adjacent = ((left, middle), (middle, right))
    valleys = [a + np.argmin(density[a:b + 1]) for a, b in adjacent]
    depth = min(1 - density[v] / min(density[a], density[b]) for v, (a, b) in zip(valleys, adjacent))
    return float(grid[valleys[0]]), float(grid[valleys[1]]), float(depth)


def calibrate(
    traces: Iterable[np.ndarray],
    *,
    layer_count: int = 4,
    bandwidth: str | float | None = None,
    grid_size: int = 513,
    prominence: float = 0.0,
) -> ThoughtPolicy:
    """Fit per-prompt/layer KDEs from [step, layer] sparsity fractions.

    Keep layers with exactly three modes on every prompt. When more layers
    qualify than requested, prefer deeper intervening valleys, then layer index.
    """
    if type(layer_count) is not int or layer_count < 1 or grid_size < 5 or not 0 <= prominence < 1:
        raise ValueError("invalid calibration settings")
    grid = np.linspace(0, 1, grid_size)
    candidates = None
    width = None
    for trace in traces:
        data = _trace_array(trace)
        if candidates is None:
            width = data.shape[1]
            candidates = {layer: [] for layer in range(width)}
        if data.shape[1] != width:
            raise ValueError("all calibration traces must use the same layer order")
        for layer in tuple(candidates):
            fit = _three_mode_valleys(data[:, layer], grid, bandwidth, prominence)
            if fit is None:
                del candidates[layer]
            else:
                candidates[layer].append(fit)
    if not candidates or len(candidates) < layer_count:
        available = len(candidates or ())
        raise InsufficientModalLayers(f"Calibration found {available} consistently trimodal layers, need {layer_count}")
    layers = sorted(candidates, key=lambda i: (-np.mean([r[2] for r in candidates[i]]), i))[:layer_count]
    low, high = np.mean([r[:2] for layer in layers for r in candidates[layer]], axis=0)
    return ThoughtPolicy(tuple(sorted(layers)), float(low), float(high))


@dataclass(frozen=True)
class QuantileFit:
    policy: ThoughtPolicy
    trimodal_prompt_counts: tuple[int, ...]


def _fit_refresh_quantiles(traces: Iterable[np.ndarray], *, layer_count: int, refresh_period: int,
                           quantiles: tuple[float, float], bandwidth: float | None,
                           prominence: float) -> QuantileFit:
    """Experimental fit for development traces with insufficient KDE agreement."""
    low_q, high_q = quantiles
    if not 0 < low_q < high_q < 1 or not 0 <= prominence < 1:
        raise ValueError("invalid quantile or peak prominence")
    data = [_trace_array(trace) for trace in traces]
    if not data or not 1 <= layer_count <= data[0].shape[1]:
        raise ValueError("need development traces with at least layer_count layers")
    width = data[0].shape[1]
    if any(trace.shape[1] != width for trace in data):
        raise ValueError("all calibration traces must use the same layer order")
    grid = np.linspace(0, 1, 513)
    refreshes = np.concatenate([trace[::refresh_period] for trace in data])
    ranks = []
    counts = []
    for layer in range(width):
        fits = [_three_mode_valleys(trace[:, layer], grid, bandwidth, prominence) for trace in data]
        depths = [fit[2] for fit in fits if fit is not None]
        counts.append(len(depths))
        ranks.append((-len(depths), -(np.mean(depths) if depths else 0.), -refreshes[:, layer].std(), layer))
    layers = tuple(sorted(rank[-1] for rank in sorted(ranks)[:layer_count]))
    low, high = np.quantile(refreshes[:, layers].mean(axis=1), [low_q, high_q])
    return QuantileFit(ThoughtPolicy(layers, float(low), float(high)), tuple(counts))

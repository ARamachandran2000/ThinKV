"""Summarize every prompt/layer and plot selected ThinKV decode traces."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

EDGES = np.linspace(0, 1, 513)
GRID = (EDGES[1:] + EDGES[:-1]) / 2
BANDWIDTHS = (0.8, 1.0, 1.25)
WINDOWS = (1, 32, 128)
MIN_TOKENS = 128


def block_means(values, width):
    """Complete, non-overlapping decode windows, with no padding at the end."""
    count = len(values) // width
    return values[:count * width].reshape(count, width).mean(axis=1)


def density_modes(values, multiplier):
    """Binned Gaussian KDE with Scott bandwidth and a minimum peak prominence."""
    if len(values) < 8:
        return None, [], [], []
    histogram, _ = np.histogram(values, bins=EDGES)
    bandwidth = max(0.002, multiplier * values.std(ddof=1) * len(values) ** -0.2)
    density = gaussian_filter1d(histogram.astype(float), bandwidth / (EDGES[1] - EDGES[0]),
                                mode="constant") * (len(GRID) / len(values))
    # Zero outside [0, 1] so endpoint peaks are eligible as well.
    peaks, _ = find_peaks(np.r_[0, density, 0], prominence=density.max() * 0.04)
    peaks -= 1
    valleys = [left + density[left:right + 1].argmin() for left, right in zip(peaks[:-1], peaks[1:])]
    shares = np.diff(np.searchsorted(np.sort(values), np.r_[0, GRID[valleys], 1.001])) / len(values)
    return density, GRID[peaks], GRID[valleys], shares


def is_three(modes, shares, density, valleys):
    if len(modes) != 3 or min(shares) < 0.05:
        return False
    peak_height = np.interp(modes, GRID, density)
    valley_height = np.interp(valleys, GRID, density)
    return bool(np.all(valley_height <= 0.9 * np.minimum(peak_height[:-1], peak_height[1:])))


def load_trace(path):
    with np.load(path, allow_pickle=False) as trace:
        metadata = json.loads(trace["metadata"].item())
        values = trace["sparsity"]
        token_count = len(trace["token_ids"]) if "token_ids" in trace else metadata["token_count"]
    if values.ndim != 3 or values.shape[0] != token_count or values.shape[-1] != len(metadata["metrics"]):
        raise ValueError(f"Inconsistent trace shape in {path}")
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(f"Invalid sparsity in {path}")
    return metadata, values


def mode_summary(series):
    fits = [density_modes(series, bandwidth) for bandwidth in BANDWIDTHS]
    _, peaks, valleys, shares = fits[1]
    return dict(
        observations=len(series), mean_pct=round(100 * float(series.mean()), 2),
        peak_count_narrow=len(fits[0][1]), peak_count_default=len(peaks),
        peak_count_wide=len(fits[2][1]),
        robust_three=all(is_three(p, s, d, v) for d, p, v, s in fits),
        peaks_pct=" ".join(f"{100 * value:.1f}" for value in peaks),
        valleys_pct=" ".join(f"{100 * value:.1f}" for value in valleys),
        basin_shares=" ".join(f"{value:.3f}" for value in shares),
    )


def trace_fields(path, metadata, count):
    return dict(
        trace=str(path), model=Path(metadata["model"]).name, dataset=metadata["dataset"],
        prompt=metadata["sample_id"], seed=metadata["seed"], stop=metadata["stop"], tokens=count,
    )


def summarize(path, metadata, values):
    if len(values) < MIN_TOKENS:
        return
    fields = trace_fields(path, metadata, len(values))
    for layer in range(values.shape[1]):
        for metric_index, metric in enumerate(metadata["metrics"]):
            windows = WINDOWS if metric.startswith("rowwise_") or metric == "headmean_1pct" else (1,)
            for window in windows:
                series = block_means(values[:, layer, metric_index], window)
                if len(series) >= 8:
                    yield dict(fields, layer=layer, metric=metric, window=window, **mode_summary(series))


def load_heads(path):
    with np.load(path, allow_pickle=False) as trace:
        return trace["rowwise_1pct_per_head"] if "rowwise_1pct_per_head" in trace else None


def summarize_heads(path, metadata, heads):
    if heads is None or len(heads) < MIN_TOKENS:
        return
    if heads.ndim != 3 or not np.isfinite(heads).all() or (heads < 0).any() or (heads > 1).any():
        raise ValueError(f"Invalid per-head replay in {path}")
    fields = trace_fields(path, metadata, len(heads))
    for layer in range(heads.shape[1]):
        for head in range(heads.shape[2]):
            yield dict(fields, layer=layer, head=head, metric="rowwise_1pct", window=1,
                       **mode_summary(heads[:, layer, head]))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_trace(path, layer, metric, dest, window, head=None, zoom=False):
    metadata, values = load_trace(path)
    if head is None:
        raw = values[:, layer, metadata["metrics"].index(metric)]
    else:
        raw = load_heads(path)[:, layer, head]
    observations = block_means(raw, window)
    limits = (max(0, 100 * raw.min() - 2), min(100, 100 * raw.max() + 2)) if zoom else (0, 100)
    density, peaks, valleys, _ = density_modes(observations, 1)
    fig, (trace, kde) = plt.subplots(1, 2, figsize=(11, 3.7), width_ratios=(4, 1), layout="constrained")
    trace.plot(100 * raw, lw=0.5, color="#52739c", alpha=0.55, label="Per token")
    if window > 1:
        centers = np.arange(len(observations)) * window + (window - 1) / 2
        trace.plot(centers, 100 * observations, lw=1.2, color="#123d69", label=f"{window}-token means")
    for threshold in valleys:
        trace.axhline(100 * threshold, color="0.5", ls=":", lw=0.8)
    trace.set(xlabel="Decode step (zero-based)", ylabel="Attention sparsity (%)", ylim=limits)
    trace.legend(loc="lower right", frameon=False)
    if density is not None:
        kde.plot(density, 100 * GRID, color="#123d69")
        kde.scatter(np.interp(peaks, GRID, density), 100 * peaks, color="#cb572a", s=18, zorder=3)
        for peak in peaks:
            kde.annotate(f"{100 * peak:.1f}%", (np.interp(peak, GRID, density), 100 * peak),
                         xytext=(3, 2), textcoords="offset points", fontsize=8)
    kde.set(xlabel="KDE density", ylim=limits)
    kde.set_yticklabels([])
    location = f"Layer {layer}" if head is None else f"Layer {layer}, head {head}"
    title = f"{Path(metadata['model']).name} · {metadata['sample_id']} · {location} · {metric}"
    fig.suptitle(title, fontsize=11)
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", nargs="+", type=Path, required=True, help="Trace files or directories")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", nargs=4, action="append", metavar=("TRACE", "LAYER", "METRIC", "WINDOW"),
                        default=[], help="Select a trace, zero-based layer and metric to plot")
    parser.add_argument("--zoom", action="store_true", help="Limit plot y-axes to the observed sparsity range")
    parser.add_argument("--heads", action="store_true", help="Summarize query heads recorded by replay")
    parser.add_argument("--plot-head", nargs=3, action="append", metavar=("TRACE", "LAYER", "HEAD"),
                        default=[], help="Plot an individual replayed query head")
    args = parser.parse_args()
    paths = sorted({
        file
        for path in args.traces
        for file in (path.glob("*.npz") if path.is_dir() else [path])
        if not file.name.startswith(".")
    })
    if not paths:
        parser.error("No trace files found")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    head_rows = []
    for path in paths:
        metadata, values = load_trace(path)
        rows.extend(summarize(path, metadata, values))
        if args.heads:
            head_rows.extend(summarize_heads(path, metadata, load_heads(path)))
    if not rows:
        parser.error("No trace has enough tokens for KDE")
    write_csv(args.output / "layers.csv", rows)
    if args.heads:
        if not head_rows:
            parser.error("No replay has per-head data with enough tokens for KDE")
        write_csv(args.output / "heads.csv", head_rows)
    suffix = "-zoom.png" if args.zoom else ".png"
    for label, layer, metric, window in args.plot:
        path = Path(label)
        name = f"{path.parent.name}-{path.stem}-l{layer}-{metric}-w{window}{suffix}"
        plot_trace(path, int(layer), metric, args.output / name, int(window), zoom=args.zoom)
    for label, layer, head in args.plot_head:
        path = Path(label)
        name = f"{path.parent.name}-{path.stem}-l{layer}-head{head}{suffix}"
        plot_trace(path, int(layer), "rowwise_1pct", args.output / name, 1, head=int(head), zoom=args.zoom)
    print(f"{len(paths)} traces, {len(rows)} layer summaries, {len(head_rows)} head summaries")


if __name__ == "__main__":
    main()

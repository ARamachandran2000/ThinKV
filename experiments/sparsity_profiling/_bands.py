"""Find sustained sparsity bands in decode order and plot the closest observed traces."""
import argparse
import csv
from itertools import combinations, groupby
from pathlib import Path

import numpy as np

from analyze import block_means, load_trace, plt

FIGURE_CUTS = (0.59, 0.805)
BLOCK = 32
MIN_BLOCKS = 3
MIN_SHARE = 0.05
MIN_GAP = 0.08
COLORS = ("#ffddb8", "#bed9ef", "#f5beb9")
NAMES = ("Low", "Middle", "High")


def bands(series, cuts):
    """Keep only visits of at least 96 tokens and summarize their duration and levels."""
    labels = np.searchsorted(cuts, series, side="right")
    boundaries = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(labels)]
    runs = [(int(lo), int(hi), int(labels[lo])) for lo, hi in zip(boundaries[:-1], boundaries[1:])
            if hi - lo >= MIN_BLOCKS]
    visits = [band for band, _ in groupby(band for _, _, band in runs)]
    retained = np.concatenate([np.arange(lo, hi) for lo, hi, _ in runs]) if runs else np.array([], dtype=int)
    groups = [series[retained[labels[retained] == band]] for band in range(3)]
    shares = np.array([len(group) / len(series) for group in groups])
    centers = np.array([np.median(group) if len(group) else np.nan for group in groups])
    visits_per_band = np.bincount(visits, minlength=3)
    separated = bool(min(shares) >= MIN_SHARE and np.all(np.diff(centers) >= MIN_GAP))
    # Two revisits guard against a single rising or falling ramp masquerading as regimes.
    recurrent = separated and len(visits) >= 5
    return runs, visits_per_band, shares, centers, separated, recurrent


def search(series, strategy, cuts=None):
    if strategy == "paper":
        return FIGURE_CUTS, bands(series, FIGURE_CUTS)
    if strategy == "locked":
        return cuts, bands(series, cuts)
    if len(series) < MIN_BLOCKS * 3 or np.ptp(series) < MIN_GAP * 2:
        return None
    # Keep thresholds with enough observations on both sides. Grid is fixed across traces.
    ordered = np.sort(series)
    grid = np.arange(0.025, 1, 0.025)
    ranks = ordered.searchsorted(grid)
    grid = grid[(ranks >= MIN_SHARE * len(series)) & (ranks <= (1 - MIN_SHARE) * len(series))]
    best = None
    for lo, hi in combinations(grid, 2):
        cuts = (lo, hi)
        result = bands(series, cuts)
        _, visits, shares, centers, separated, recurrent = result
        if separated:
            rank = (recurrent, np.min(np.diff(centers)), float(min(shares)), int(visits.sum()))
            if best is None or rank > best[0]:
                best = rank, cuts, result
    return None if best is None else best[1:]


def centered_mean(values, window):
    radius = window // 2
    positions = np.arange(len(values))
    left = np.maximum(0, positions - radius)
    right = np.minimum(len(values), positions + radius + 1)
    totals = np.r_[0, np.cumsum(values, dtype=np.float64)]
    return (totals[right] - totals[left]) / (right - left)


def centered_median(values, window):
    from scipy.ndimage import median_filter

    return median_filter(values, size=window, mode="nearest")


def plot_band_series(panel, values, series, runs, cuts, smooth_window=None, smooth_method="mean"):
    for lo, hi, band in runs:
        panel.axvspan(lo * BLOCK, hi * BLOCK, color=COLORS[band], alpha=0.65, lw=0)
    if smooth_window is None:
        panel.plot(np.arange(len(values)), 100 * values, color="#3d6e9e", lw=0.45, alpha=0.38)
        panel.plot(np.arange(len(series)) * BLOCK + BLOCK / 2, 100 * series, color="#133e64", lw=1.1)
    else:
        smooth = centered_median if smooth_method == "median" else centered_mean
        panel.plot(np.arange(len(values)), 100 * smooth(values, smooth_window), color="#1f77b4", lw=0.8)
    for cut in cuts:
        panel.axhline(100 * cut, color="0.45", lw=0.8, ls=":")
    panel.set(xlim=(0, len(values)), ylim=(0, 100), ylabel="Attention\nsparsity (%)")


def plot_data(path, layer, metric, cuts):
    metadata, tensor = load_trace(path)
    values = tensor[:, layer, metadata["metrics"].index(metric)]
    series = block_means(values, BLOCK)
    runs, _, _, centers, _, _ = bands(series, cuts)
    tiers = [f"{name} {100 * value:.1f}%" if np.isfinite(value) else f"{name} absent"
             for name, value in zip(NAMES, centers)]
    title = f"{Path(metadata['model']).name} · {metadata['sample_id']} · Layer {layer}"
    return values, series, runs, " / ".join(tiers), title


def draw(path, layer, metric, cuts, strategy, output):
    values, series, runs, tiers, title = plot_data(path, layer, metric, cuts)
    fig, (trace, zoom) = plt.subplots(2, figsize=(11.5, 6), sharex=True, layout="constrained")
    for panel in (trace, zoom):
        plot_band_series(panel, values, series, runs, cuts)
    trace.set_title("Full sparsity scale")
    zoom.set(ylim=(max(0, 100 * values.min() - 2), min(100, 100 * values.max() + 2)),
             xlabel="Decode step", title=f"Observed range · dark line is {BLOCK}-token means")
    cut_label = {
        "paper": "Figure 3 reference bands",
        "adaptive": "Data-selected bands",
        "locked": "Fixed bands from AIME",
    }[strategy]
    fig.suptitle(f"{title}\n{metric} · {cut_label} · {tiers}", fontsize=11)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def draw_overview(plots, output, smooth_window=None, smooth_method="mean"):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, panels = plt.subplots(len(plots), figsize=(11, 2.45 * len(plots) + 0.6),
                               squeeze=False, layout="constrained")
    for panel, (path, layer, metric, cuts) in zip(panels[:, 0], plots):
        values, series, runs, tiers, title = plot_data(path, layer, metric, cuts)
        plot_band_series(panel, values, series, runs, cuts, smooth_window, smooth_method)
        if smooth_window is not None:
            panel.grid(ls="--", lw=0.65, alpha=0.35)
        panel.set_title(f"{title}\n{metric} · {tiers}", fontsize=10, loc="left")
    panels[-1, 0].set_xlabel("Decode step")
    line_label = f"{BLOCK}-token mean" if smooth_window is None else f"{smooth_window}-token rolling {smooth_method}"
    line_color = "#133e64" if smooth_window is None else "#1f77b4"
    handles = [Line2D([], [], color=line_color, label=line_label)]
    handles.extend(Patch(facecolor=color, label=f"{name} band") for color, name in zip(COLORS, NAMES))
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False)
    if smooth_window is not None:
        fig.supxlabel(f"Shaded spans are detected from {BLOCK}-token block means", fontsize=9)
    fig.savefig(output, dpi=180)
    plt.close(fig)

def trace_paths(inputs):
    return sorted({file for path in inputs for file in (path.glob("*.npz") if path.is_dir() else [path])
                   if not file.name.startswith(".")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", action="append", nargs=4, metavar=("TRACE", "LAYER", "METRIC", "STRATEGY"),
                        default=[], help="Strategy is paper, adaptive or locked")
    parser.add_argument("--locked", action="append", nargs=3, metavar=("LAYER", "LOWER_PCT", "UPPER_PCT"),
                        default=[], help="Fixed band cuts for the 128-key statistic")
    parser.add_argument("--overview", type=Path, help="Write selected plots to a single full-scale figure")
    parser.add_argument("--overview-smoothing", type=int, metavar="TOKENS",
                        help="Use a centered rolling window for the displayed overview line")
    parser.add_argument("--overview-smoothing-method", choices=("mean", "median"), default="mean")
    args = parser.parse_args()
    if args.overview is not None and not args.plot:
        parser.error("--overview needs at least one --plot")
    if args.overview_smoothing is not None:
        if args.overview is None:
            parser.error("--overview-smoothing needs --overview")
        if args.overview_smoothing < 1 or args.overview_smoothing % 2 == 0:
            parser.error("--overview-smoothing must be a positive odd number")
    elif args.overview_smoothing_method == "median":
        parser.error("Median smoothing needs --overview-smoothing")
    locked = {int(layer): (float(lo)/100, float(hi)/100) for layer, lo, hi in args.locked}
    if any(not 0 < lo < hi < 1 for lo, hi in locked.values()):
        parser.error("Fixed band cuts must be ordered and within the 0–100 percent range")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in trace_paths(args.traces):
        metadata, tensor = load_trace(path)
        for layer in range(tensor.shape[1]):
            for index, metric in enumerate(metadata["metrics"]):
                values = block_means(tensor[:, layer, index], BLOCK)
                if len(values) < MIN_BLOCKS * 3:
                    continue
                strategies = ["paper", "adaptive"]
                if metric == "rowwise_1pct_recent_128" and layer in locked:
                    strategies.append("locked")
                for strategy in strategies:
                    result = search(values, strategy, locked.get(layer))
                    if result is None:
                        continue
                    cuts, (_, visits, shares, centers, separated, recurrent) = result
                    _, late_visits, late_shares, _, _, _ = bands(values[len(values) // 4:], cuts)
                    rows.append(dict(
                        trace=str(path), model=Path(metadata["model"]).name, prompt=metadata["sample_id"],
                        layer=layer, metric=metric, strategy=strategy, tokens=len(tensor),
                        cuts_pct=" ".join(f"{100 * v:.1f}" for v in cuts),
                        centers_pct=" ".join(f"{100 * v:.1f}" if np.isfinite(v) else "-" for v in centers),
                        shares=" ".join(f"{v:.3f}" for v in shares),
                        visits=" ".join(str(v) for v in visits),
                        late_visits=" ".join(str(v) for v in late_visits),
                        late_shares=" ".join(f"{v:.3f}" for v in late_shares),
                        three_sustained_bands=separated, recurring=recurrent,
                    ))
    if not rows:
        parser.error("No traces with at least 288 generated tokens were found")
    with (args.output / "bands.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    overview_plots = []
    for label, layer, metric, strategy in args.plot:
        path = Path(label)
        if strategy not in ("paper", "adaptive", "locked"):
            parser.error("Plot strategy must be paper, adaptive or locked")
        if strategy == "locked" and (int(layer) not in locked or metric != "rowwise_1pct_recent_128"):
            parser.error("Locked plots need matching --locked layer cuts and the 128-key statistic")
        metadata, values = load_trace(path)
        series = block_means(values[:, int(layer), metadata["metrics"].index(metric)], BLOCK)
        result = search(series, strategy, locked.get(int(layer)))
        if result is None:
            parser.error(f"No three sustained adaptive bands for {path} layer {layer} {metric}")
        name = f"{path.parent.name}-{path.stem}-l{layer}-{metric}-{strategy}-bands.png"
        draw(path, int(layer), metric, result[0], strategy, args.output / name)
        overview_plots.append((path, int(layer), metric, result[0]))
    if args.overview is not None:
        args.overview.parent.mkdir(parents=True, exist_ok=True)
        draw_overview(overview_plots, args.overview, args.overview_smoothing, args.overview_smoothing_method)
    print(f"{len(rows)} temporal summaries, {sum(row['recurring'] for row in rows)} recurring three-band cases")


if __name__ == "__main__":
    main()

"""Fit a recent-key decoding policy using the same recurrence test as Figure 3."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from analyze import block_means, load_trace, plt
from _bands import BLOCK, COLORS, MIN_SHARE, NAMES, bands, plot_band_series, search


METRIC = "rowwise_1pct_recent_128"
REFRESH = 128


def fit(discovery, layer_count):
    width = discovery[0].shape[1]
    eligible = []
    for layer in range(width):
        results = [search(block_means(trace[:, layer], BLOCK), "adaptive") for trace in discovery]
        if all(result is not None and result[1][-1] for result in results):
            eligible.append(layer)
    grid = np.arange(1, 40) * .025
    best = None
    for layers in combinations(eligible, layer_count):
        spans = [block_means(trace[:, layers].mean(axis=1), BLOCK) for trace in discovery]
        choices = np.ones(len(grid), dtype=bool)
        for series in spans:
            ranks = np.searchsorted(np.sort(series), grid)
            choices &= (ranks >= MIN_SHARE * len(series)) & (ranks <= (1 - MIN_SHARE) * len(series))
        for cuts in combinations(grid[choices], 2):
            results = [bands(series, cuts) for series in spans]
            if all(result[-1] for result in results):
                gap = min(float(np.diff(result[3]).min()) for result in results)
                share = min(float(result[2].min()) for result in results)
                rank = (gap, share)
                if best is None or rank > best[0]:
                    best = rank, layers, tuple(float(cut) for cut in cuts)
    if best is None:
        raise ValueError(f"no shared {layer_count}-layer bands met the recurrence and separation criteria")
    return best[1], best[2], eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery", type=Path, nargs="+", required=True)
    parser.add_argument("--validate", type=Path, nargs="*", default=[])
    parser.add_argument("--layer-count", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path, help="plot the frozen cuts on the discovery traces")
    args = parser.parse_args()
    if args.layer_count < 1:
        parser.error("layer_count must be positive")
    inputs = {path.resolve() for path in (*args.discovery, *args.validate)}
    outputs = [path.resolve() for path in (args.output, args.plot) if path is not None]
    if len(set(outputs)) != len(outputs) or inputs.intersection(outputs):
        parser.error("choose distinct paths for the traces, policy, and plot")
    traces = {}
    identifiers = set()
    for path in (*args.discovery, *args.validate):
        metadata, tensor = load_trace(path)
        identifier = metadata["sample_id"]
        if identifier in identifiers:
            parser.error(f"repeated prompt ID {identifier}")
        identifiers.add(identifier)
        traces[path] = metadata, tensor[:, :, metadata["metrics"].index(METRIC)]
    models = {metadata["model"] for metadata, _ in traces.values()}
    widths = {trace.shape[1] for _, trace in traces.values()}
    if len(models) != 1 or len(widths) != 1:
        parser.error("use traces from one model")
    try:
        layers, cuts, eligible = fit([traces[path][1] for path in args.discovery], args.layer_count)
    except ValueError as exc:
        parser.error(str(exc))

    def evidence(path):
        metadata, trace = traces[path]
        rows = trace[:, layers].mean(axis=1)
        _, visits, shares, medians, _, recurs = bands(block_means(rows, BLOCK), cuts)
        labels = np.searchsorted(cuts, rows[::REFRESH], side="right")
        return {"trace": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "prompt_id": metadata["sample_id"], "recurrent": recurs,
                "visits_low_middle_high": visits.tolist(), "shares_low_middle_high": shares.tolist(),
                "median_low_middle_high": [float(median) if np.isfinite(median) else None for median in medians],
                "raw_refresh_low_middle_high": np.bincount(labels, minlength=3).tolist()}

    output = {
        "policy": {"layers": layers, "low": cuts[0], "high": cuts[1]},
        "settings": {"method": "recurring_bands", "metric": METRIC, "sparsity_window": 128,
                     "model": models.pop(), "fit_block_tokens": BLOCK, "refresh_period": REFRESH,
                     "eligible_layers": eligible, "discovery": [evidence(path) for path in args.discovery],
                     "validation": [evidence(path) for path in args.validate]},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.plot is not None:
        from matplotlib.patches import Patch

        fig, panels = plt.subplots(len(args.discovery), figsize=(11, 2.4 * len(args.discovery) + .45),
                                   layout="constrained", squeeze=False)
        for panel, path in zip(panels[:, 0], args.discovery):
            metadata, trace = traces[path]
            values = trace[:, layers].mean(axis=1)
            series = block_means(values, BLOCK)
            runs = bands(series, cuts)[0]
            plot_band_series(panel, values, series, runs, cuts, smooth_window=17, smooth_method="median")
            panel.set_title(metadata["sample_id"].replace("aime_", "AIME ").replace("_", " "), loc="left")
        fig.suptitle(f"Recent-key sparsity across layers {', '.join(map(str, layers))}")
        fig.legend(handles=[Patch(facecolor=color, label=f"{name} band") for color, name in zip(COLORS, NAMES)],
                   loc="outside upper center", ncols=3, frameon=False)
        panels[-1, 0].set_xlabel("Decode step")
        lo, hi = (100 * cut for cut in cuts)
        fig.supxlabel(f"Cuts at {lo:g}% and {hi:g}%. 17-token rolling median. Shading uses sustained 32-token means.",
                      fontsize=9)
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()

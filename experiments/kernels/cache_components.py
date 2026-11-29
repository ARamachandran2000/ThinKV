"""Measure cache planning, staging, attention, and publication separately."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from thinkv import PackedArena, ThinKVCache, ThinKVConfig, ThoughtPolicy


def positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


@torch.inference_mode()
def measure(device: torch.device, requests: int, budget: int, steps: int, max_bytes: int | None,
            device_placement: bool = False) -> dict:
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        from thinkv.kernels.attention import attend, _directory
    else:
        def attend(page, query):
            return page.attend(query)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    generator = torch.Generator(device=device).manual_seed(42)

    def random(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator)

    config = ThinKVConfig(ThoughtPolicy((0,), .5, .8), budget=budget)
    allocator = PackedArena(device, max_bytes=max_bytes)
    caches = [ThinKVCache(config, 1, page_size=8, packed_arena=allocator, device_placement=device_placement)
              for _ in range(requests)]
    for cache in caches:
        cache.prefill([(random(8, budget, 128), random(8, budget, 128))])
    samples = []
    for index in range(steps + 2):
        for cache in caches:
            key, value, query = random(8, 1, 128), random(8, 1, 128), random(32, 128)
            scores = {0: (.65, .9, .25)[index // config.refresh_period % 3]} if cache.needs_refresh else None
            old_groups = cache._pages[0].groups
            sync()
            started = perf_counter_ns()
            with cache.begin_step(scores) as tx:
                planned = perf_counter_ns()
                tx._stage(0, key, value)
                sync()
                staged = perf_counter_ns()
                page = tx._pages[0]
                if device.type == "cuda" and "table" not in page.kernel_cache:
                    _directory(page, device)
                    sync()
                built = perf_counter_ns()
                result = attend(page, query)
                sync()
                attended = perf_counter_ns()
                tx.commit()
            committed = perf_counter_ns()
            changed = page.groups.keys() != old_groups.keys()
            if not torch.isfinite(result).all():
                raise RuntimeError("component run produced nonfinite attention")
            if index >= 2:
                samples.append({"packed_layout_changed": changed, "plan_us": (planned - started) / 1e3,
                                "stage_us": (staged - planned) / 1e3,
                                "directory_us": (built - staged) / 1e3,
                                "attention_us": (attended - built) / 1e3,
                                "directory_and_attention_us": (attended - staged) / 1e3,
                                "commit_us": (committed - attended) / 1e3})
            del old_groups, page
    live = asdict(allocator.usage())
    placement_bytes = sum(cache.usage().page_placement_bytes for cache in caches)
    for cache in caches:
        cache.close()
    trimmed = allocator.trim()
    keys = ("plan_us", "stage_us", "directory_us", "attention_us", "directory_and_attention_us", "commit_us")
    medians = {}
    for name, subset in (("all", samples), ("packed_change", [r for r in samples if r["packed_layout_changed"]]),
                         ("tail_only", [r for r in samples if not r["packed_layout_changed"]])):
        medians[name] = {"count": len(subset)}
        if subset:
            medians[name].update({key: median(item[key] for item in subset) for key in keys})
    return {"device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": str(torch.__version__), "requests": requests, "budget": budget, "layer_shape": [32, 8, 128],
            "device_placement": device_placement, "placement_bytes": placement_bytes,
            "live_arena": live, "trimmed_bytes": trimmed, "closed_arena": asdict(allocator.usage()),
            "medians": medians, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--requests", type=positive, default=4)
    parser.add_argument("--budget", type=positive, default=1024)
    parser.add_argument("--steps", type=positive, default=48)
    parser.add_argument("--max-reserved-bytes", type=positive)
    parser.add_argument("--device-placement", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = measure(torch.device(args.device), args.requests, args.budget, args.steps,
                     args.max_reserved_bytes, args.device_placement)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["medians"], indent=2))


if __name__ == "__main__":
    main()

"""Measure and verify TBE clustering with ordered empty-cluster recovery."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from thinkv import eviction
from thinkv.evaluation import _positive, _write_json


def measure(keys, keep, repair):
    with patch.object(eviction, "_repair_empty", side_effect=repair) as used:
        torch.cuda.synchronize(keys.device)
        start = perf_counter()
        result = eviction.cluster_keys(keys, keep)
        torch.cuda.synchronize(keys.device)
        elapsed = (perf_counter() - start) * 1000
    return result, elapsed, bool(used.called)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fixtures", type=_positive, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or torch.version.hip is not None or torch.cuda.get_device_capability(device)[0] < 8:
        parser.error("use an NVIDIA Ampere or newer CUDA device")
    torch.manual_seed(53)
    torch.use_deterministic_algorithms(True)
    reference = eviction._torch_repair_empty
    accelerated = eviction._repair_empty
    report = {"gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
              "dtype": "bfloat16", "heads": 8, "source_tokens": 128, "head_width": 128,
              "fixtures_per_case": args.fixtures, "deterministic_reductions": True, "cases": []}
    keys = torch.randn((8, 128, 128), dtype=torch.bfloat16, device=device)
    keys[0] = keys[0, :1].clone()
    for keep in (16, 32, 64):
        measure(keys, keep, reference)
        measure(keys, keep, accelerated)
        for duplicates in (0, 1, 8):
            times = {"torch": [], "cuda": []}
            repaired = 0
            for trial in range(args.fixtures):
                keys = torch.randn((8, 128, 128), dtype=torch.bfloat16, device=device)
                if duplicates:
                    keys[:duplicates] = keys[:duplicates, :1].clone()
                operations = [("torch", reference), ("cuda", accelerated)]
                outcomes = {}
                for path, repair in reversed(operations) if trial % 2 else operations:
                    outcomes[path], elapsed, used = measure(keys, keep, repair)
                    times[path].append(elapsed)
                    if path == "cuda":
                        repaired += int(used)
                before, after = outcomes["torch"], outcomes["cuda"]
                if (not torch.equal(before.keys, after.keys)
                        or not torch.equal(before.representatives, after.representatives)):
                    raise RuntimeError(f"TBE clustering diverged at target {keep}, duplicate heads {duplicates}")
            report["cases"].append({"retained_tokens": keep, "duplicate_heads": duplicates,
                                    "exact_matches": args.fixtures, "used_repair": repaired,
                                    "median_ms": {path: median(samples) for path, samples in times.items()}})
    _write_json(args.output, report)
    print(f"Matched {len(report['cases']) * args.fixtures} full clustering fixtures")


if __name__ == "__main__":
    main()

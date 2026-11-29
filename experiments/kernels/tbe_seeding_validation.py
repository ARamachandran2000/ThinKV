"""Compare guarded TBE seeds and synchronized wall time to Torch on CUDA."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from thinkv.evaluation import _write_json
from thinkv.algorithm.eviction import _seed_indices, _torch_seed_indices
from thinkv.kernels.eviction import seed_indices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or args.cases < 1:
        parser.error("provide a CUDA device and at least one case")

    results = []
    generator = torch.Generator().manual_seed(args.seed)
    for tokens, keep in ((32, 8), (49, 16), (64, 16), (128, 8), (128, 16),
                         (96, 24), (128, 32), (128, 47), (128, 64)):
        latency = [[], []]
        accepted = 0
        unrefined = 0
        for number in range(args.cases + 2):
            keys = torch.randn((8, tokens, 128), generator=generator, dtype=torch.float32)
            points = keys.to(torch.bfloat16).to(device, dtype=torch.float32)
            points = points / points.abs().amax(dim=(1, 2), keepdim=True)
            plain = seed_indices(points, keep)
            direct = seed_indices(points, keep, refinements=4) if keep > 16 else plain
            if number >= 2:
                accepted += int(direct is not None)
                unrefined += int(plain is not None)
            outputs = [None, None]
            for index in (number % 2, 1 - number % 2):
                implementation = (_torch_seed_indices, _seed_indices)[index]
                torch.cuda.synchronize(device)
                start = perf_counter()
                outputs[index] = implementation(points, keep)
                torch.cuda.synchronize(device)
                if number >= 2:
                    latency[index].append((perf_counter() - start) * 1_000)
            torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
        case = {"tokens": tokens, "keep": keep, "random_cases": args.cases, "gpu_accepted": accepted,
                "without_refinement": unrefined,
                "torch_median_ms": median(latency[0]), "guarded_median_ms": median(latency[1])}
        results.append(case)
        print(case, flush=True)
    _write_json(args.output, {"gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
                              "kv_heads": 8, "head_width": 128, "source_dtype": "bfloat16",
                              "seed": args.seed, "warmups_per_shape": 2, "max_seed_id_disagreement": 0,
                              "results": results})


if __name__ == "__main__":
    main()

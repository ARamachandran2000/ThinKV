"""Validate cache-group bytes and time fused low-bit encoding on CUDA."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from thinkv import Format, quantize
from thinkv.evaluation import _write_json
from thinkv.algorithm.quantization import _quantize_block_pair


def reference(keys, values, format, group):
    return (quantize(keys, format, group_size=group, axis=1),
            quantize(values, format, group_size=group, axis=2))


def check(keys, values, format, group) -> None:
    before = reference(keys, values, format, group)
    after = _quantize_block_pair(keys, values, format, group)
    for a, b in zip(before, after, strict=True):
        torch.testing.assert_close(a.data, b.data, rtol=0, atol=0)
        torch.testing.assert_close(a.scale.view(torch.uint8), b.scale.view(torch.uint8), rtol=0, atol=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if (device.type != "cuda" or torch.version.hip is not None or torch.cuda.get_device_capability(device) < (8, 9)
            or args.rounds < 1):
        parser.error("use NVIDIA Ada or newer and at least one timing round")
    import triton

    torch.manual_seed(2026)
    formats = (Format.NVFP4, Format.TERNARY)
    dtypes = (torch.float32, torch.bfloat16, torch.float16)
    f8 = torch.arange(127, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn).float()
    compared = 0
    timings = []
    for format in formats:
        for dtype in dtypes:
            for group in (4, 8, 16, 32, 64):
                for length in (group - 1, group):
                    keys = torch.randn((8, length + 1, 131), dtype=dtype, device=device)[:, 1:, 1:130:2]
                    values = torch.randn((8, length, 197), dtype=dtypes[(dtypes.index(dtype) + 1) % 3],
                                         device=device)[:, :, 2:196:2]
                    keys[0, :, 0] = 0
                    values[0, 0] = 0
                    check(keys, values, format, group)
                    compared += 2
        centers = (f8[:-1] + f8[1:]) * (3 if format is Format.NVFP4 else .5)
        keys = torch.zeros((3, 4, 126), device=device)
        keys[:, 0] = torch.stack((centers, torch.nextafter(centers, torch.zeros_like(centers)),
                                 torch.nextafter(centers, torch.full_like(centers, float("inf")))))
        check(keys, keys, format, 16)
        compared += 2
        for length in (7, 16):
            keys, values = (torch.randn((8, length, 128), dtype=torch.bfloat16, device=device) for _ in range(2))
            check(keys, values, format, 16)
            samples = [[], []]
            for index in range(args.rounds + 3):
                for kind in (index % 2, 1 - index % 2):
                    pack = (reference, _quantize_block_pair)[kind]
                    torch.cuda.synchronize(device)
                    start = perf_counter()
                    pack(keys, values, format, 16)
                    torch.cuda.synchronize(device)
                    if index >= 3:
                        samples[kind].append((perf_counter() - start) * 1_000)
            timings.append({"format": format.value, "tokens": length, "group_size": 16,
                            "torch_median_ms": median(samples[0]), "fused_median_ms": median(samples[1])})

    result = {"gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
              "triton": triton.__version__, "head_width": 128, "kv_heads": 8,
              "timing_dtype": "bfloat16", "rounds": args.rounds, "warmup_rounds": 3,
              "seed": 2026, "packed_tensor_comparisons": compared, "mismatches": 0, "results": timings}
    _write_json(args.output, result)
    print(result, flush=True)


if __name__ == "__main__":
    main()

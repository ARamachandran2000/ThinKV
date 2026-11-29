"""Measure packaging an aged group separately or inside ThinKV decode attention."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from decode_attention import GROUP, HEADS, RING, SCALE, WIDTH, capture, fixture, time_graph
from thinkv import Format
from thinkv.algorithm.quantization import quantize
from thinkv.kernels.kv_fusion import FusedKVDecode


@torch.inference_mode()
def measure(batch, slots, format, iterations, repeats):
    q, k, v, raw_k, raw_v, active, state, pointers, max_slots, owners = fixture(batch, slots, True, False, 0)
    state[:, 0] = 5 * RING - 9
    state[:, 1] = RING - 1
    error = torch.zeros((), device="cuda", dtype=torch.int32)
    operator = FusedKVDecode(q, max_slots, chunk=64 if batch == 1 else 128, age_format=format)

    def run(fuse_age):
        if not fuse_age:
            operator.pack_aged_group(raw_k, raw_v, active, state, error)
        return operator(q, k, v, raw_k, raw_v, active, state, pointers, error,
                        group_size=GROUP, scale=SCALE, fuse_age=fuse_age)

    standalone = run(False).clone()
    standalone_bytes = tuple(tensor.view(torch.uint8).clone() for tensor in operator.aged)
    fused = run(True).clone()
    torch.testing.assert_close(standalone, fused, atol=1e-6, rtol=0.008)
    for separate, combined in zip(standalone_bytes, operator.aged, strict=True):
        torch.testing.assert_close(separate, combined.view(torch.uint8), atol=0, rtol=0)
    max_abs_error = (standalone.float() - fused.float()).abs().max().item()
    assert int(error) == 0
    for row, slot in enumerate(active.tolist()):
        position, older = state[slot].tolist()
        ring = torch.arange(position - older, position + 1, device="cuda") % RING
        keys, values = raw_k[slot, :, ring, :], raw_v[slot, :, ring, :]
        aged_k = quantize(keys[:, :GROUP], format, group_size=GROUP, axis=1)
        aged_v = quantize(values[:, :GROUP], format, group_size=GROUP, axis=2)
        sl = slice(row * HEADS, (row + 1) * HEADS)
        for stored, expected in zip(operator.aged, (aged_k.data, aged_k.scale, aged_v.data, aged_v.scale),
                                    strict=True):
            torch.testing.assert_close(stored[sl].view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0)
        kc, vc = aged_k.dequantize(), aged_v.dequantize()
        decoded = {}
        for head in range(HEADS):
            tiles = list(owners[slot]._head_tiles(head, decoded))
            key = torch.cat([t[0] for t in tiles] + [kc[head], keys[head, GROUP:]]).float()
            val = torch.cat([t[1] for t in tiles] + [vc[head], values[head, GROUP:]]).float()
            score = q[row, head * 4:(head + 1) * 4].float() @ key.T * SCALE
            oracle = (score.softmax(-1) @ val).to(q.dtype)
            torch.testing.assert_close(fused[row, head * 4:(head + 1) * 4], oracle, atol=0.004, rtol=0.008)

    graphs = {mode: capture(lambda mode=mode: run(mode), iterations) for mode in (False, True)}
    samples = {mode: [] for mode in graphs}
    for repeat in range(repeats):
        for mode in reversed(graphs) if repeat % 2 else graphs:
            samples[mode].append(time_graph(graphs[mode], iterations))
    previous = raw_v[0, 0, ring[0], 0].clone()
    raw_v[0, 0, ring[0], 0] = float("nan")
    graphs[True].replay()
    assert int(error) == 1
    raw_v[0, 0, ring[0], 0] = previous
    state[:, 1] = 15
    error.zero_()
    graphs[True].replay()
    assert int(error) == 8
    separate_us, fused_us = median(samples[False]), median(samples[True])
    return {"batch": batch, "slots": max_slots, "format": format.value, "exact_packed_bytes": True,
            "max_abs_attention_error": max_abs_error, "fp32_attention_parity": True,
            "separate_us": separate_us, "fused_us": fused_us, "speedup": separate_us / fused_us,
            "samples": {"separate": samples[False], "fused": samples[True]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 10])
    parser.add_argument("--slots", nargs="+", type=int, default=[256, 1024])
    parser.add_argument("--formats", nargs="+", type=Format,
                        default=[Format.TERNARY, Format.NVFP4, Format.QUINARY])
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--gpu-load", default="unspecified")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for format in args.formats:
        for batch in args.batch:
            for slots in args.slots:
                row = measure(batch, slots, format, args.iterations, args.repeats)
                rows.append(row)
                print(f"{format.value} B{batch} S{slots} {row['separate_us']:.2f} "
                      f"→ {row['fused_us']:.2f} µs ({row['speedup']:.3f}x)", flush=True)
    args.output.write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "gpu_load": args.gpu_load,
                                      "graph_iterations": args.iterations, "repeats": args.repeats, "rows": rows},
                                     indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

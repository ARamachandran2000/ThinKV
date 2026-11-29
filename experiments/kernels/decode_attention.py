"""Compare current and experimental KV decode operators under CUDA graph replay."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton

from thinkv import Format, Thought
from thinkv.algorithm.cache import LayerKV, _Block
from thinkv.runtime.gpu_controller import _stage_kv
from thinkv.storage.paging import _Group, _Lane, _Page, _PagedLayer
from thinkv.kernels.attention import _DTYPE, _directory, _paged_attention
from thinkv.kernels.kv_fusion import FusedKVDecode


HEADS, Q_HEADS, WIDTH, GROUP, RING = 8, 32, 128, 16, 144
SCALE = WIDTH ** -0.5
DTYPE = torch.bfloat16


def fixture(batch, slots, sparse, all_formats, empty_chunk):
    rng = torch.Generator(device="cuda").manual_seed(136)

    def random(*shape):
        return torch.randn(shape, generator=rng, dtype=DTYPE, device="cuda")

    rows, owners, lengths = [], [], []
    for row in range(batch):
        layout = [[] for _ in range(HEADS)]
        groups = {}
        formats = ((Format.NVFP4, Format.TERNARY, Format.QUINARY, Format.FP8, Format.FULL)
                   if all_formats else (Format.NVFP4, Format.NVFP4, Format.TERNARY))
        span = max(0, slots - GROUP * (row % 3)) if sparse else slots
        for group in range(triton.cdiv(span, GROUP)):
            start = group * GROUP
            count = min(GROUP, span - start)
            thought = Thought.TRANSITION if formats[group % len(formats)] is Format.TERNARY else Thought.REASONING
            positions = torch.arange(start, start + count, device="cuda").expand(HEADS, -1)
            kv = LayerKV(random(HEADS, count, WIDTH), random(HEADS, count, WIDTH), positions)
            groups[group] = _Group(thought, group, _Block.encode(kv, formats[group % len(formats)], GROUP))
            for head in range(HEADS):
                lanes = tuple(
                    _Lane(group, start + lane, group, lane)
                    if lane < count and (not sparse or (head + lane + group + row) % 5 != 0)
                    and not (empty_chunk and empty_chunk <= start < 2 * empty_chunk) else None
                    for lane in range(GROUP)
                )
                layout[head].append(_Page(thought, lanes))
        page = _PagedLayer(GROUP, tuple(tuple(per_head) for per_head in layout), groups)
        table = _directory(page, torch.device("cuda"))
        span_ptr = page.kernel_cache["span"].data_ptr()
        rows.append((table.data_ptr(), span_ptr, table.shape[-1], RING * WIDTH, WIDTH, 1))
        owners.append(page)
        lengths.append(table.shape[-1])
    active = torch.arange(batch - 1, -1, -1, device="cuda")
    state = torch.tensor([(slots + RING * 3 + 4 + row, 0 if empty_chunk and row == 0 else 127 + row % 16)
                          for row in range(batch)], device="cuda")
    ring = (batch, HEADS, RING, WIDTH)
    return (random(batch, Q_HEADS, WIDTH), random(batch, HEADS, WIDTH), random(batch, HEADS, WIDTH),
            random(*ring), random(*ring), active, state, torch.tensor(rows, device="cuda"),
            max(lengths), owners)


def capture(call, iterations):
    for _ in range(2):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iterations):
            call()
    return graph


def time_graph(graph, iterations):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iterations


@torch.inference_mode()
def measure(batch, slots, sparse, all_formats, iterations, repeats, chunk, *,
            validate_only=False, ablate_append=False, empty_chunk=0):
    query, keys, values, raw_k, raw_v, active, state, descriptors, max_slots, owners = fixture(
        batch, slots, sparse, all_formats, empty_chunk,
    )
    trial_k, trial_v = raw_k.clone(), raw_v.clone()
    base = torch.empty_like(query)
    base_error = torch.zeros((), dtype=torch.int32, device="cuda")
    trial_error = torch.zeros_like(base_error)
    fused = FusedKVDecode(query, max_slots, chunk=chunk)
    limit = torch.finfo(DTYPE).max

    def stage(ring_k, ring_v, error):
        _stage_kv[(batch, triton.cdiv(WIDTH * Q_HEADS, 256))](
            query, keys, values, ring_k, ring_v, active, state, error,
            HEADS, Q_HEADS * WIDTH, HEADS * WIDTH, WIDTH, RING, 256,
        )

    def baseline():
        stage(raw_k, raw_v, base_error)
        _paged_attention[(Q_HEADS, batch)](
            query, None, None, raw_k, raw_v, base, descriptors,
            Q_HEADS // HEADS, 0, HEADS, WIDTH, WIDTH, GROUP, SCALE,
            0, 0, 0, 0, 0, 0, 0, 16, WIDTH, WIDTH, _DTYPE[DTYPE], _DTYPE[DTYPE], limit, limit,
            False, all_formats, active, state, RING, num_warps=4,
        )

    def experiment():
        fused(query, keys, values, trial_k, trial_v, active, state, descriptors, trial_error,
              group_size=GROUP, scale=SCALE, has_full=all_formats)

    def split_with_separate_append():
        stage(trial_k, trial_v, trial_error)
        fused(query, keys, values, trial_k, trial_v, active, state, descriptors, trial_error,
              group_size=GROUP, scale=SCALE, has_full=all_formats, fuse_append=False)

    baseline()
    experiment()

    def check():
        torch.testing.assert_close(base, fused.output, atol=0.004, rtol=0.008)
        torch.testing.assert_close(raw_k, trial_k, atol=0, rtol=0)
        torch.testing.assert_close(raw_v, trial_v, atol=0, rtol=0)
        if int(base_error) or int(trial_error):
            raise AssertionError("unexpected nonfinite flag with valid inputs")
        delta = base.float() - fused.output.float()
        return {"max_abs_error": delta.abs().max().item(),
                "rmse": delta.square().mean().sqrt().item(),
                "bf16_exact_fraction": (base == fused.output).float().mean().item()}

    row = {"batch": batch, "max_slots": max_slots, "sparse": sparse, "all_formats": all_formats,
           "chunk": chunk, **check()}
    if validate_only:
        for request, slot in enumerate(active.tolist()):
            position, older = state[slot].tolist()
            ring = torch.arange(position - older, position + 1, device="cuda") % RING
            raw_context = raw_k[slot, :, ring, :]
            raw_values = raw_v[slot, :, ring, :]
            torch.testing.assert_close(raw_context[:, -1], keys[request], atol=0, rtol=0)
            torch.testing.assert_close(raw_values[:, -1], values[request], atol=0, rtol=0)
            q = query[request].float().reshape(HEADS, 4, WIDTH)
            decoded, outputs = {}, []
            for head in range(HEADS):
                tiles = list(owners[slot]._head_tiles(head, decoded))
                context_k = torch.cat([tile[0] for tile in tiles] + [raw_context[head]]).float()
                context_v = torch.cat([tile[1] for tile in tiles] + [raw_values[head]]).float()
                logits = (q[head] @ context_k.T) * SCALE
                outputs.append(logits.softmax(-1) @ context_v)
            oracle = torch.cat(outputs).to(DTYPE)
            torch.testing.assert_close(fused.output[request], oracle, atol=0.004, rtol=0.008)
            row["materialized_fp32_oracle"] = True
    base_graph, trial_graph = capture(baseline, iterations), capture(experiment, iterations)
    # Change request-to-slot mapping, per-request tail length, and append location
    # without recapture. Original age and append position move together.
    active.copy_(active.roll(1))
    state.add_(1)
    base_graph.replay()
    trial_graph.replay()
    row["changed_state"] = check()
    if not validate_only:
        graphs = {"baseline": base_graph, "fused": trial_graph}
        if ablate_append:
            graphs["split_separate_append"] = capture(split_with_separate_append, iterations)
            check()
        samples = {name: [] for name in graphs}
        for repeat in range(repeats):
            for name in reversed(graphs) if repeat % 2 else graphs:
                samples[name].append(time_graph(graphs[name], iterations))
        for name, timings in samples.items():
            row[f"{name}_us"] = median(timings)
            row[f"{name}_samples_us"] = timings
        row["speedup"] = row["baseline_us"] / row["fused_us"]
    for tensor, index in ((query, (0, -1, 0)), (keys, (0, 0, 0)), (values, (0, 0, 0))):
        previous = float(tensor[index])
        tensor[index] = float("nan")
        base_graph.replay()
        trial_graph.replay()
        if int(base_error) != 1 or int(trial_error) != 1:
            raise AssertionError("nonfinite candidate/query must set both flags")
        tensor[index] = previous
        base_error.zero_()
        trial_error.zero_()
    if validate_only:
        span = owners[0].kernel_cache["span"]
        span[0] = max_slots + 1
        trial_graph.replay()
        if int(trial_error) != 4:
            raise AssertionError("span beyond the capture-time bound must set the size flag")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 4, 10, 32])
    parser.add_argument("--slots", type=int, nargs="+", default=[1024])
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--chunk", type=int, nargs="+", default=[128])
    parser.add_argument("--sparse-only", action="store_true")
    parser.add_argument("--ablate-append", action="store_true")
    parser.add_argument("--gpu-load", default="unspecified")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"gpu": torch.cuda.get_device_name(), "gpu_load": args.gpu_load,
              "torch": torch.__version__, "triton": triton.__version__,
              "geometry": {"query_heads": Q_HEADS, "kv_heads": HEADS, "width": WIDTH, "group": GROUP,
                           "ring_capacity": RING},
              "graph_iterations": args.iterations, "repeats": args.repeats, "timings": [], "controls": []}
    for slots in args.slots:
        for chunk in args.chunk:
            for batch in args.batch:
                for sparse in ((True,) if args.sparse_only else (False, True)):
                    row = measure(batch, slots, sparse, False, args.iterations, args.repeats, chunk,
                                  ablate_append=args.ablate_append)
                    report["timings"].append(row)
                    stage = (f", separate append {row['split_separate_append_us']:.2f} us"
                             if args.ablate_append else "")
                    print(f"B{batch} S{slots} {'sparse' if sparse else 'dense'} C{chunk} "
                          f"{row['baseline_us']:.2f} -> {row['fused_us']:.2f} us ({row['speedup']:.2f}x{stage})",
                          flush=True)
    chunk = args.chunk[0]
    report["controls"].append(measure(2, 2 * chunk + 19, True, True, 2, 0, chunk,
                                      validate_only=True, empty_chunk=chunk))
    report["controls"].append(measure(2, 0, True, False, 2, 0, chunk, validate_only=True))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

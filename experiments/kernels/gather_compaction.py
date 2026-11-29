"""Measure R-KV-style gather and next-layer attention on one CUDA device."""

import argparse
import json
from os.path import relpath
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


@triton.jit
def _gather_kv(K, V, Indices, OutK, OutV, source_tokens: tl.constexpr,
               budget: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    head = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * block + tl.arange(0, block)
    valid = column < budget * width
    token = tl.load(Indices + head * budget + column // width, valid, 0)
    source = (head * source_tokens + token) * width + column % width
    target = head * budget * width + column
    tl.store(OutK + target, tl.load(K + source, valid, 0), valid)
    tl.store(OutV + target, tl.load(V + source, valid, 0), valid)


def make_indices(batch, heads, source_tokens, budget, recent, generator):
    device = generator.device
    scores = torch.rand((batch, heads, source_tokens - recent), generator=generator, device=device)
    preceding = scores.topk(budget - recent, dim=-1).indices
    suffix = torch.arange(source_tokens - recent, source_tokens, device=device).expand(batch, heads, -1)
    return torch.cat((preceding, suffix), dim=-1).to(torch.int32)


def compact_kv(keys, values, indices, out_keys, out_values):
    batch, heads, source_tokens, width = keys.shape
    budget = out_keys.shape[2]
    block = 1024
    _gather_kv[(batch * heads, triton.cdiv(budget * width, block))](
        keys, values, indices, out_keys, out_values, source_tokens, budget, width, block,
    )


def capture(stage, compact, attention, compute, gather):
    graph = torch.cuda.CUDAGraph()
    marks = {}

    def record(name, stream):
        event = torch.cuda.Event(enable_timing=True, external=True)
        event.record(stream)
        marks[name] = event

    with torch.cuda.graph(graph, stream=compute):
        record('start', compute)
        if stage == 'overlap':
            ready = torch.cuda.Event()
            ready.record(compute)
            gather.wait_event(ready)
            with torch.cuda.stream(gather):
                record('gather_start', gather)
                compact()
                record('gather_end', gather)
                finished = torch.cuda.Event()
                finished.record(gather)
        elif stage in ('gather', 'sequential'):
            record('gather_start', compute)
            compact()
            record('gather_end', compute)
        if stage != 'gather':
            record('attention_start', compute)
            attention()
            record('attention_end', compute)
        if stage == 'overlap':
            compute.wait_event(finished)
        record('end', compute)
    return graph, marks


def profile_graphs(graphs, output, batch):
    from torch.profiler import ProfilerActivity, profile

    for stage in ('attention', 'sequential', 'overlap'):
        graph, _ = graphs[stage]
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            for _ in range(5):
                graph.replay()
                torch.cuda.synchronize()
        trace.export_chrome_trace(str(output / f'{batch}-{stage}.json'))


def measure(batch, repeat, args):
    generator = torch.Generator(device='cuda').manual_seed(args.seed + batch * args.repeats + repeat)
    heads, query_heads, width = args.kv_heads, args.query_heads, args.head_dim

    def random_kv(tokens):
        return torch.randn(batch, heads, tokens, width, device='cuda', dtype=torch.bfloat16, generator=generator)

    keys, values = random_kv(args.source_tokens), random_kv(args.source_tokens)
    indices = make_indices(batch, heads, args.source_tokens, args.budget, args.recent, generator)
    next_keys, next_values = random_kv(args.budget), random_kv(args.budget)
    query = torch.randn(batch, query_heads, 1, width, device='cuda', dtype=torch.bfloat16, generator=generator)
    shape = (batch, heads, args.budget, width)
    out_k, out_v = (torch.empty(shape, device='cuda', dtype=torch.bfloat16) for _ in range(2))

    def compact():
        compact_kv(keys, values, indices, out_k, out_v)

    def attention():
        # Preceding-layer compaction and next-layer attention read distinct buffers.
        return scaled_dot_product_attention(query, next_keys, next_values, enable_gqa=query_heads != heads)

    compact()
    oracle_indices = indices.long().unsqueeze(-1).expand(shape)
    for source, result in ((keys, out_k), (values, out_v)):
        if not torch.equal(result, source.gather(2, oracle_indices)):
            raise RuntimeError('CUDA compaction differs from torch.gather')
    del oracle_indices
    torch.cuda.synchronize()

    compute, gather = torch.cuda.Stream(), torch.cuda.Stream()
    stages = ('attention', 'gather', 'sequential', 'overlap')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        with torch.cuda.stream(compute):
            attention()
            compact()
        compute.synchronize()
        with torch.cuda.stream(gather):
            compact()
        gather.synchronize()
        graphs = {stage: capture(stage, compact, attention, compute, gather) for stage in stages}
    for graph, _ in graphs.values():
        for _ in range(args.warmup):
            graph.replay()
    torch.cuda.synchronize()

    samples = {stage: [] for stage in stages}
    for index in range(args.samples):
        # Alternate order to reduce bias from drift in clocks or external load.
        for stage in stages[index % len(stages):] + stages[:index % len(stages)]:
            graph, events = graphs[stage]
            graph.replay()
            events['end'].synchronize()
            row = {'stage_ms': events['start'].elapsed_time(events['end'])}
            for part in ('gather', 'attention'):
                if f'{part}_start' in events:
                    row[f'{part}_ms'] = events[f'{part}_start'].elapsed_time(events[f'{part}_end'])
            if stage == 'overlap':
                starts = [events['start'].elapsed_time(events[f'{part}_start']) for part in ('gather', 'attention')]
                finishes = [events['start'].elapsed_time(events[f'{part}_end']) for part in ('gather', 'attention')]
                row['event_overlap_ms'] = max(0.0, min(finishes) - max(starts))
            samples[stage].append(row)
    if args.profile_dir is not None and repeat == args.repeats - 1:
        profile_graphs(graphs, args.profile_dir, batch)
    return samples


def summarize(repetitions):
    samples = {stage: [row for repeat in repetitions for row in repeat[stage]] for stage in repetitions[0]}
    summary = {stage: {key: median(row[key] for row in rows) for key in rows[0]}
               for stage, rows in samples.items()}
    summary['overlap_attention_interval_change_pct'] = 100 * (summary['overlap']['attention_ms']
                                                               / summary['attention']['attention_ms'] - 1)
    summary['sequential_stage_ratio'] = summary['sequential']['stage_ms'] / summary['attention']['stage_ms']
    summary['overlap_stage_ratio'] = summary['overlap']['stage_ms'] / summary['attention']['stage_ms']
    return summary


def positive(text):
    size = int(text)
    if size < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return size


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batches', type=positive, nargs='+', default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    parser.add_argument('--budget', type=positive, default=1024)
    parser.add_argument('--source-tokens', type=positive)
    parser.add_argument('--recent', type=positive, default=64)
    parser.add_argument('--kv-heads', type=positive, default=8)
    parser.add_argument('--query-heads', type=positive, default=32)
    parser.add_argument('--head-dim', type=positive, default=128)
    parser.add_argument('--warmup', type=positive, default=8)
    parser.add_argument('--samples', type=positive, default=30)
    parser.add_argument('--repeats', type=positive, default=3)
    parser.add_argument('--gpu-load', choices=('shared', 'isolated', 'unspecified'), default='unspecified',
                        help='record whether the runner shares the device with other workloads')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--profile-dir', type=Path,
                        help='write CUDA kernel timelines after the timed samples for each batch')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.source_tokens is None:
        args.source_tokens = args.budget + 1
    if not 0 < args.recent < args.budget < args.source_tokens:
        parser.error('require recent < budget < source-tokens')
    if args.query_heads % args.kv_heads or len(set(args.batches)) != len(args.batches):
        parser.error('require divisible query/KV heads and distinct batch sizes')
    if not torch.cuda.is_available():
        parser.error('CUDA is required')
    if args.output.exists():
        parser.error('use a new output filename')
    if args.profile_dir is not None:
        if args.profile_dir.exists() or args.profile_dir.resolve() == args.output.resolve():
            parser.error('use a new profile directory distinct from the timing report')
        args.profile_dir.mkdir(parents=True)
    configuration = {key: value for key, value in vars(args).items() if key not in ('output', 'profile_dir')}
    result = {'configuration': configuration, 'complete': False, 'gpu': torch.cuda.get_device_name(),
              'torch': str(torch.__version__), 'triton': triton.__version__, 'dtype': 'bfloat16',
              'attention': 'PyTorch Flash SDPA, 1 query token',
              'scope': 'preallocated synthetic layer pair, CUDA graphs and events, scores and model weights excluded',
              'rows': []}
    if args.profile_dir is not None:
        result['profile_dir'] = relpath(args.profile_dir.resolve(), args.output.resolve().parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for batch in args.batches:
        repetitions = [measure(batch, repeat, args) for repeat in range(args.repeats)]
        row = {'batch': batch, 'gather_kv_read_write_bytes': 8 * batch * args.kv_heads * args.budget * args.head_dim,
               'torch_gather_exact': True, 'summary': summarize(repetitions), 'samples_by_repeat': repetitions}
        result['rows'].append(row)
        result['complete'] = len(result['rows']) == len(args.batches)
        temp = args.output.with_suffix(args.output.suffix + '.tmp')
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        temp.replace(args.output)
        print(batch, json.dumps(row['summary']), flush=True)


if __name__ == '__main__':
    main()

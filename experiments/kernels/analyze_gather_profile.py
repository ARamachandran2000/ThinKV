"""Separate CUDA kernel execution from event-bracketed gather and attention intervals."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median


def measure_trace(path, mode):
    raw = path.read_bytes()
    groups = defaultdict(list)
    for event in json.loads(raw)['traceEvents']:
        if event.get('cat') == 'kernel' and event.get('ph') == 'X':
            info = event['args']
            groups[info['device'], info['context'], info['correlation']].append(event)
    if len(groups) != 5:
        raise ValueError(f'{path} does not contain five profiled graph replays')
    samples = []
    for kernels in groups.values():
        attention = [event for event in kernels if 'flash_fwd' in event['name']]
        gather = [event for event in kernels if event['name'] == '_gather_kv']
        attention_streams = {event['args']['stream'] for event in attention}
        if len(attention_streams) != 1 or len(gather) != int(mode != 'attention'):
            raise ValueError(f'{path} does not contain the expected Flash and gather kernels')
        row = {'flash_kernel_us': sum(event['dur'] for event in attention)}
        if gather:
            copy, = gather
            if (copy['args']['stream'] in attention_streams) != (mode == 'sequential'):
                raise ValueError(f'{path} recorded kernels on unexpected streams')
            copy_start = copy['ts']
            copy_end = copy_start + copy['dur']
            overlap = sum(max(0, min(event['ts'] + event['dur'], copy_end) - max(event['ts'], copy_start))
                          for event in attention)
            row.update(gather_kernel_us=copy['dur'], flash_gather_overlap_us=overlap)
        samples.append(row)
    return {'sha256': hashlib.sha256(raw).hexdigest(), 'samples': samples,
            'median': {key: median(row[key] for row in samples) for key in samples[0]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('timing_report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    timing = json.loads(args.timing_report.read_text(encoding='utf-8'))
    if not timing['complete'] or 'profile_dir' not in timing:
        parser.error('use a completed gather report produced with --profile-dir')
    if args.output.exists():
        parser.error('use a new output path')
    profile_dir = args.timing_report.resolve().parent / timing['profile_dir']
    output = {key: timing[key] for key in ('configuration', 'gpu', 'torch', 'triton', 'dtype')}
    output['profile_scope'] = 'five CUDA graph replays per mode and batch, profiled separately from event timing'
    output['rows'] = []
    for batch in timing['configuration']['batches']:
        traces = {mode: measure_trace(profile_dir / f'{batch}-{mode}.json', mode)
                  for mode in ('attention', 'sequential', 'overlap')}
        solo = traces['attention']['median']['flash_kernel_us']
        both = traces['overlap']['median']['flash_kernel_us']
        output['rows'].append({'batch': batch, 'traces': traces, 'flash_kernel_change_pct': 100 * (both / solo - 1)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

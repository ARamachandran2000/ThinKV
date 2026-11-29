"""Plot a completed gather-compaction benchmark in the layout of Figure 7."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def decode_timings(path, layer_pair, batches):
    report = json.loads(path.read_text(encoding='utf-8'))
    if not report['complete']:
        raise ValueError('use a completed full-model decode sweep')
    settings = report['settings']
    match = ('budget', 'source_tokens', 'recent', 'query_heads', 'kv_heads', 'head_dim')
    if any(settings[key] != layer_pair['configuration'][key] for key in match):
        raise ValueError('the layer-pair and full-model sweeps must use the same attention dimensions and budget')
    if settings['gpu'] != layer_pair['gpu'] or settings['dtype'] != layer_pair['dtype']:
        raise ValueError('the layer-pair and full-model sweeps must use the same GPU model and dtype')
    rows = {row['batch']: row for row in report['rows']}
    if sorted(rows) != batches or sorted(settings['batches']) != batches or len(rows) != len(report['rows']):
        raise ValueError('both reports must cover the same distinct batch sizes')
    if not all(row['logits_exact'] and row['torch_gather_exact'] for row in rows.values()):
        raise ValueError('the full-model sweep must pass both exactness checks')
    return settings, {mode: [rows[batch]['median'][mode]['wall_ms'] for batch in batches]
                      for mode in ('attention-only', 'sequential', 'overlap')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--decode-report', type=Path,
                        help='plot measured full-model decode step times alongside the layer-pair measurements')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.report.read_text(encoding='utf-8'))
    if not result['complete']:
        parser.error('use a completed gather sweep')
    inputs = (args.report, args.decode_report)
    if any(args.output.resolve() == path.resolve() for path in inputs if path is not None):
        parser.error('use distinct report and image paths')
    rows = sorted(result['rows'], key=lambda row: row['batch'])
    batches = [row['batch'] for row in rows]
    configuration = result['configuration']
    if batches != sorted(configuration['batches']) or len(set(batches)) != len(batches):
        parser.error('the layer-pair report must cover its declared batch sizes')
    if not all(row['torch_gather_exact'] for row in rows):
        parser.error('the layer-pair report must pass its gather exactness check')
    if not batches or batches[0] != 1:
        parser.error('include batch size one for gather normalization')
    summaries = [row['summary'] for row in rows]
    first_gather = summaries[0]['sequential']['gather_ms']
    normalized = [row['sequential']['gather_ms'] / first_gather for row in summaries]
    slowdown = [row['overlap_attention_interval_change_pct'] for row in summaries]
    if args.decode_report is None:
        title = f"Gather compaction on {result['gpu']}"
        scale = {mode: [row[mode]['stage_ms'] * 1000 for row in summaries]
                 for mode in ('attention', 'sequential', 'overlap')}
        baseline = scale['attention']
        baseline_label, line_label, axis = 'Attention alone', 'Gather and attention', 'Stage latency (µs)'
        caption = (f"Synthetic BF16 layer pair · KV budget {configuration['budget']:,} · "
                   f"GPU load {configuration['gpu_load']}")
    else:
        try:
            settings, scale = decode_timings(args.decode_report, result, batches)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        title = f"Gather compaction · {Path(settings['model']).name}"
        baseline = scale['attention-only']
        baseline_label, line_label, axis = 'Decode without gather', 'Decode with gather', 'Decode step (ms)'
        caption = (f"{result['gpu']} · BF16 · KV budget {configuration['budget']:,}\n"
                   f"Lines show eager full-model wall time with fixed history ({settings['gpu_execution'].replace('-', ' ')}).\n"
                   f"Bars show separate layer-pair CUDA graph intervals (GPU load {configuration['gpu_load']}).")

    fig, panels = plt.subplots(2, 1, figsize=(8, 6), layout='constrained', sharex=True)
    fig.suptitle(title)
    steps = range(len(rows))
    panels[0].set_xticks(list(steps), labels=batches)
    for panel, stage, title, bars, label in (
            (panels[0], 'sequential', 'Sequential gather', normalized, 'Gather time / batch 1'),
            (panels[1], 'overlap', 'Overlapped gather', slowdown, 'Attention interval change (%)')):
        other = panel.twinx()
        other.bar(steps, bars, width=.58, color='#b6bdc7', label=label)
        panel.plot(steps, scale[stage], marker='o', color='#aa332b', label=line_label)
        panel.plot(steps, baseline, linestyle='--', color='#294c6f', label=baseline_label)
        panel.set_zorder(other.get_zorder() + 1)
        panel.patch.set_visible(False)
        panel.set_ylabel(axis)
        panel.set_title(title, loc='left', fontsize=11)
        panel.set_ylim(bottom=0)
        if args.decode_report is not None:
            panel.set_ylim(top=1.08 * max(max(times) for times in scale.values()))
        other.set_ylabel(label)
        panel.grid(axis='y', alpha=.22)
        if stage == 'overlap':
            other.axhline(0, color='#777', linewidth=.6)
        panel.legend(loc='upper left', fontsize=8)
    panels[-1].set_xlabel('Batch size')
    fig.supxlabel(caption, fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()

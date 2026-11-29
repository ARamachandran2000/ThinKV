"""Time full-model decode with controlled gather traffic and fixed synthetic histories."""

import argparse
from contextlib import closing
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from gather_compaction import compact_kv, make_indices, positive
from thinkv import ThinKVConfig, ThoughtPolicy
from thinkv.evaluation import _write_json
from thinkv.transformers import TransformersThinKV, _load_inference_model


MODES = ('attention-only', 'sequential', 'overlap')


def measure(adapter, batch, args):
    model = adapter.model
    backbone = model.model
    config = model.config
    heads = config.num_key_value_heads
    head_dim = backbone.layers[0].self_attn.head_dim
    device = adapter.device
    generator = torch.Generator(device=device).manual_seed(args.seed + batch)
    torch.cuda.reset_peak_memory_stats(device)

    def random_kv(tokens):
        return torch.randn((batch, heads, tokens, head_dim), device=device, dtype=torch.bfloat16, generator=generator)

    # These inputs are identical across modes. The gather's materialized outputs
    # model traffic for the following token, outside this fixed-history step.
    history_k, history_v = random_kv(args.budget), random_kv(args.budget)
    pending_k, pending_v = random_kv(args.budget + 1), random_kv(args.budget + 1)
    packed_k, packed_v = torch.empty_like(history_k), torch.empty_like(history_v)
    keep = make_indices(batch, heads, args.budget + 1, args.budget, args.recent, generator)
    tokens = torch.randint(config.vocab_size, (batch, 1), device=device, generator=generator)
    position = torch.full_like(tokens, args.budget - 1)
    compute = torch.cuda.current_stream(device)
    gather = torch.cuda.Stream(device=device)
    ready = [torch.cuda.Event() for _ in backbone.layers]
    for tensor in (pending_k, pending_v, keep, packed_k, packed_v):
        tensor.record_stream(gather)

    def compact():
        compact_kv(pending_k, pending_v, keep, packed_k, packed_v)

    def decode(mode):
        hidden = backbone.embed_tokens(tokens)
        rotary = backbone.rotary_emb(hidden, position)
        for index, layer in enumerate(backbone.layers):
            query, key, value = adapter._paged_qkv(layer, hidden, rotary)
            history_k[:, :, -1:].copy_(key)
            history_v[:, :, -1:].copy_(value)
            attended = scaled_dot_product_attention(query, history_k, history_v, scale=layer.self_attn.scaling,
                                                    enable_gqa=config.num_attention_heads != heads)
            if mode == 'sequential':
                compact()
            elif mode == 'overlap':
                ready[index].record(compute)
                gather.wait_event(ready[index])
                with torch.cuda.stream(gather):
                    compact()
            hidden = adapter._paged_output(layer, hidden, attended)
        logits = model.lm_head(backbone.norm(hidden))
        if mode == 'overlap':
            compute.wait_stream(gather)
        return logits

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        reference = decode('attention-only')
        if not torch.isfinite(reference).all():
            raise RuntimeError('decode produced nonfinite logits')
        for mode in MODES[1:]:
            if not torch.equal(reference, decode(mode)):
                raise RuntimeError(f'{mode} changed logits on the fixed history')
        expanded = keep.long().unsqueeze(-1).expand_as(packed_k)
        for source, output in ((pending_k, packed_k), (pending_v, packed_v)):
            if not torch.equal(output, source.gather(2, expanded)):
                raise RuntimeError('CUDA compaction differs from torch.gather')
        del reference, expanded
        for mode in MODES:
            for _ in range(args.warmup):
                decode(mode)
            compute.synchronize()
        samples = {mode: [] for mode in MODES}
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for index in range(args.samples):
            offset = index % len(MODES)
            for mode in MODES[offset:] + MODES[:offset]:
                began = perf_counter()
                start.record(compute)
                decode(mode)
                end.record(compute)
                end.synchronize()
                wall_ms = (perf_counter() - began) * 1000
                samples[mode].append({'cuda_interval_ms': start.elapsed_time(end), 'wall_ms': wall_ms})
    summary = {mode: {key: median(row[key] for row in measurements) for key in measurements[0]}
               for mode, measurements in samples.items()}
    return {'batch': batch, 'logits_exact': True, 'torch_gather_exact': True,
            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(device), 'median': summary, 'samples': samples}


@torch.inference_mode()
def main():
    from transformers import __version__ as transformers_version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--batches', type=positive, nargs='+', default=[1, 2, 4, 8, 16, 32])
    parser.add_argument('--budget', type=positive, default=1024)
    parser.add_argument('--recent', type=positive, default=64)
    parser.add_argument('--warmup', type=positive, default=4)
    parser.add_argument('--samples', type=positive, default=15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu-execution', choices=('exclusive', 'other-processes-suspended', 'shared'),
                        default='shared')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.recent >= args.budget or len(set(args.batches)) != len(args.batches):
        parser.error('require recent < budget and distinct batch sizes')
    if not torch.cuda.is_available():
        parser.error('CUDA is required')
    if args.output.exists() or not args.model.is_dir():
        parser.error('use a new output and a local checkpoint directory')
    model, _ = _load_inference_model(str(args.model), torch.device('cuda:0'), torch.bfloat16)
    settings = {key: value for key, value in vars(args).items() if key not in ('model', 'output')}
    settings.update(model=str(args.model.resolve()), layers=model.config.num_hidden_layers,
                    query_heads=model.config.num_attention_heads, kv_heads=model.config.num_key_value_heads,
                    head_dim=model.model.layers[0].self_attn.head_dim, dtype='bfloat16',
                    gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), transformers=transformers_version,
                    triton=triton.__version__, attention='PyTorch Flash SDPA', execution='eager',
                    source_tokens=args.budget + 1, position=args.budget - 1,
                    gathers_per_step={mode: model.config.num_hidden_layers if mode != 'attention-only' else 0
                                      for mode in MODES})
    report = {'settings': settings, 'scope': 'full model weights, one physical history and set of gather buffers '
              'reused across layers, destinations outside the current forward, excludes prefill, sampling and scoring',
              'complete': False, 'rows': []}
    with closing(TransformersThinKV(model, ThinKVConfig(ThoughtPolicy((0,), .3, .7)))) as adapter:
        for batch in args.batches:
            row = measure(adapter, batch, args)
            report['rows'].append(row)
            report['complete'] = len(report['rows']) == len(args.batches)
            _write_json(args.output, report)
            print(batch, row['median'], flush=True)


if __name__ == '__main__':
    main()

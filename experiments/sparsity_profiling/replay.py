"""Replay fixed generated tokens to test prompt sinks and the archived absolute cutoff."""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from collect_traces import (
    ALL_MASK_ATTENTION_FUNCTIONS, AttentionInterface, AttentionMaskInterface,
    AutoModelForCausalLM, AutoTokenizer, sdpa_attention_forward,
)

BACKEND = "thinkv_replay"
METRICS = (
    "rowwise_1pct",
    "rowwise_1pct_without_bos",
    "rowwise_1pct_without_prompt",
    "rowwise_absolute_1e6",
    "rowwise_absolute_1e5",
    "rowwise_1pct_recent_128",
    "rowwise_1pct_recent_512",
)


def recent_sparsity(logits, query_positions, window):
    offsets = torch.arange(window - 1, -1, -1, device=logits.device)
    positions = query_positions[:, None] - offsets
    visible = positions >= 0
    batch, heads, chunk, _ = logits.shape
    indices = positions.clamp_min(0).expand(batch, heads, chunk, window)
    recent = logits.gather(-1, indices).masked_fill_(~visible, -torch.inf)
    sparse = (recent < recent.amax(dim=-1, keepdim=True) + math.log(0.01)) & visible
    return sparse.sum(dim=-1).float().mean(dim=1) / visible.sum(dim=-1)


def score_block(query, key, scale, prompt_length):
    batch, heads, chunk, width = query.shape
    kv_heads, context = key.shape[1:3]
    grouped = query.reshape(batch * kv_heads, heads // kv_heads * chunk, width)
    logits = torch.bmm(grouped, key.reshape(batch * kv_heads, context, width).transpose(1, 2))
    logits = logits.reshape(batch, heads, chunk, context).float() * scale

    positions = torch.arange(context, device=query.device)
    query_positions = positions[-chunk:]
    visible = positions <= query_positions[:, None]
    logits.masked_fill_(~visible, -torch.inf)
    maximum = logits.amax(dim=-1, keepdim=True)
    cutoff = math.log(0.01)
    counts = visible.sum(dim=-1)
    sparse = (logits < maximum + cutoff) & visible
    per_head = sparse.sum(dim=-1).float() / counts
    full = per_head.mean(dim=1)

    without_bos = logits[..., 1:]
    maximum = without_bos.amax(dim=-1, keepdim=True)
    sparse = (without_bos < maximum + cutoff) & visible[..., 1:]
    no_bos = sparse.sum(dim=-1).float().mean(dim=1) / (counts - 1)

    without_prompt = logits[..., prompt_length:]
    maximum = without_prompt.amax(dim=-1, keepdim=True)
    sparse = (without_prompt < maximum + cutoff) & visible[..., prompt_length:]
    no_prompt = sparse.sum(dim=-1).float().mean(dim=1) / (counts - prompt_length)

    log_probability = logits - logits.logsumexp(dim=-1, keepdim=True)
    near_zero = ((log_probability < math.log(1e-6)) & visible).sum(dim=-1).float().mean(dim=1) / counts
    near_zero_5 = ((log_probability < math.log(1e-5)) & visible).sum(dim=-1).float().mean(dim=1) / counts
    recent_128 = recent_sparsity(logits, query_positions, 128)
    recent_512 = recent_sparsity(logits, query_positions, 512)
    layer_scores = torch.stack(
        (full, no_bos, no_prompt, near_zero, near_zero_5, recent_128, recent_512), dim=-1,
    )[0]
    return layer_scores, per_head[0].transpose(0, 1)


def observe_block(module, query, key, value, attention_mask, *, diagnostics=None,
                  prompt_length=None, **kwargs):
    if diagnostics is not None:
        diagnostics[module.layer_idx] = score_block(query, key, kwargs["scaling"], prompt_length)
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


@torch.inference_mode()
def replay(model, tokenizer, metadata, token_ids, chunk_size):
    ids = tokenizer(metadata["prompt"], add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
    if ids.shape[-1] != metadata["prompt_tokens"]:
        raise ValueError("Saved prompt token count differs from the checkpoint's tokenizer")
    cache = model(ids, use_cache=True, logits_to_keep=1).past_key_values
    tokens = torch.as_tensor(token_ids, dtype=torch.int64, device="cuda")[None]
    blocks = []
    head_blocks = []
    for chunk in tokens.split(chunk_size, dim=-1):
        captured = {}
        cache = model(chunk, past_key_values=cache, logits_to_keep=1, use_cache=True,
                      diagnostics=captured, prompt_length=ids.shape[-1]).past_key_values
        layers = [captured[i] for i in range(model.config.num_hidden_layers)]
        blocks.append(torch.stack([score for score, _ in layers], dim=1).cpu())
        head_blocks.append(torch.stack([heads for _, heads in layers], dim=1).cpu())
    return torch.cat(blocks).numpy(), torch.cat(head_blocks).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", nargs="+", type=Path, required=True)
    parser.add_argument("--model", help="local copy of the checkpoint used during collection")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=64)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("Chunk size must be positive")
    AttentionInterface.register(BACKEND, observe_block)
    AttentionMaskInterface.register(BACKEND, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    args.output.mkdir(parents=True, exist_ok=True)
    source_model = None
    for path in args.traces:
        with np.load(path, allow_pickle=False) as trace:
            metadata = json.loads(trace["metadata"].item())
            if "token_ids" not in trace or "prompt" not in metadata:
                raise ValueError(f"{path} contains sparsity scores only. Replay requires an original collection trace.")
            tokens, original = trace["token_ids"], trace["sparsity"]
        if source_model is None:
            source_model = metadata["model"]
            model_path = args.model or source_model
            tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, local_files_only=True, dtype=torch.bfloat16,
                device_map={"": "cuda:0"}, attn_implementation=BACKEND,
            ).eval()
        elif source_model != metadata["model"]:
            raise ValueError("Replay traces must use one checkpoint per process")
        if len(tokens) == 0:
            raise ValueError(f"No decode tokens to replay in {path}")

        print(f"Replaying {path.name} on {torch.cuda.get_device_name()}", flush=True)
        scores, heads = replay(model, tokenizer, metadata, tokens, args.chunk_size)
        original_full = original[:, :, metadata["metrics"].index("rowwise_1pct")]
        mae = 100 * np.abs(scores[:, :, 0] - original_full).mean()
        if mae > 0.5:
            raise ValueError(f"Full-context replay differs by {mae:.3f} percentage points")
        metadata.update(model=str(Path(model_path).resolve()), metrics=METRICS,
                        source_trace=str(path), replay_chunk_size=args.chunk_size,
                        replay_rowwise_mae_pp=float(mae), gpu=torch.cuda.get_device_name())
        dest = args.output / path.name
        temp = dest.with_name(f".{dest.stem}.{os.getpid()}.npz")
        try:
            np.savez_compressed(temp, token_ids=tokens, sparsity=scores,
                                rowwise_1pct_per_head=heads, metadata=json.dumps(metadata))
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
        print(f"{dest}: {len(tokens)} tokens, full-context replay MAE {mae:.3f} pp", flush=True)


if __name__ == "__main__":
    main()

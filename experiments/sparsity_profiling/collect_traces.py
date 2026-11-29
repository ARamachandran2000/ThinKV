"""Collect per-token ThinKV attention sparsity from an uncompressed Llama or Qwen3."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import transformers
from transformers import AttentionInterface, AttentionMaskInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

METRICS = ("rowwise_1pct", "headmean_1pct", "headmean_0p1pct", "headmean_absolute_0p27")
BACKEND = "thinkv_sparsity"


def sparsity_scores(query, key, scale):
    """Return four fractions for a single unpadded query over its full visible cache."""
    batch, heads, _, width = query.shape
    kv_heads, context = key.shape[1:3]
    grouped = query.reshape(batch * kv_heads, heads // kv_heads, width)
    logits = torch.bmm(grouped, key.reshape(batch * kv_heads, context, width).transpose(1, 2))
    logits = logits.reshape(batch, heads, context).float() * scale
    # The softmax denominator cancels in a within-head ratio.
    per_head = (logits < logits.amax(dim=-1, keepdim=True) + math.log(0.01))
    average = logits.softmax(dim=-1).mean(dim=1)
    maximum = average.amax(dim=-1, keepdim=True)
    return torch.stack(
        (
            per_head.float().mean(dim=(-1, -2)),
            (average < 0.01 * maximum).float().mean(dim=-1),
            (average <= 0.001 * maximum).float().mean(dim=-1),
            (average < 0.27).float().mean(dim=-1),
        ),
        dim=-1,
    )


def observe_attention(module, query, key, value, attention_mask, *, sparsity=None, **kwargs):
    if sparsity is not None:
        if query.shape[:1] != (1,) or query.shape[-2] != 1 or attention_mask is not None:
            raise ValueError("Expected a single unpadded decode query with a full dynamic cache")
        sparsity[module.layer_idx] = sparsity_scores(query, key, kwargs["scaling"])[0]
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


def manifest_samples(path):
    """Read portable JSONL with a stable ID and the complete prompt."""
    with path.open(encoding="utf-8") as source:
        for index, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not all(
                isinstance(row.get(key), str) and row[key].strip() for key in ("id", "prompt")
            ):
                raise ValueError(f"{path}:{index} requires nonempty id and prompt strings")
            yield row["id"], row["prompt"]


def samples(dataset, path):
    if dataset.startswith("aime"):
        year = dataset.removeprefix("aime")
        for section in ("I", "II"):
            name = f"aime_{year}_{section}"
            for i in range(1, 16):
                statement = (path / name / "problems" / f"{i}.tex").read_text(encoding="utf-8").strip()
                yield f"{name}.{i}", statement + "\n" + r"Please reason step by step, and put your final answer within \boxed{}."
    elif dataset == "gsm8k":
        import pyarrow.parquet as pq

        questions = pq.read_table(path, columns=["question"])["question"].to_pylist()
        for i, question in enumerate(questions):
            yield f"gsm8k.test.{i}", question + "\nPlease reason step by step and give the final numeric answer."
    elif dataset == "livecodebench":
        with path.open(encoding="utf-8") as source:
            for line in source:
                item = json.loads(line)
                task = item["question_content"].strip()
                starter = item.get("starter_code")
                if starter:
                    task += f"\nUse this starter code:\n```python\n{starter}\n```"
                else:
                    task += "\nRead input from standard input and write output to standard output."
                yield f"lcb.v1.{item['question_id']}", task + "\nReason step by step, then write the Python solution in a code block."


def encode(tokenizer, model_type, prompt):
    messages = [{"role": "user", "content": prompt}]
    options = {"enable_thinking": True} if model_type == "qwen3" else {}
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **options)
    if model_type == "llama" and not text.rstrip().endswith("<think>"):
        text += "<think>\n"
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
    return text, ids


@torch.inference_mode()
def decode(model, prompt_ids, limit, seed, temperature, top_p, top_k):
    torch.manual_seed(seed)
    eos_ids = model.generation_config.eos_token_id
    eos = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
    filters = []
    if top_k:
        filters.append(TopKLogitsWarper(top_k))
    if top_p < 1:
        filters.append(TopPLogitsWarper(top_p))

    output = model(prompt_ids, use_cache=True, logits_to_keep=1)
    ids = []
    scores = []
    stop = "length"
    for _ in range(limit):
        logits = output.logits[:, -1].float()
        if temperature == 0:
            token = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            for warp in filters:
                logits = warp(None, logits)
            token = torch.multinomial(logits.softmax(dim=-1), 1)
        token_id = token.item()
        if token_id in eos:
            stop = "eos"
            break
        ids.append(token_id)

        layer_scores = {}
        output = model(token, use_cache=True, past_key_values=output.past_key_values,
                       logits_to_keep=1, sparsity=layer_scores)
        scores.append(torch.stack([layer_scores[i] for i in range(model.config.num_hidden_layers)]))
        if len(ids) % 512 == 0:
            print(f"  {len(ids)} tokens", flush=True)
    if not scores:
        return ids, np.empty((0, model.config.num_hidden_layers, len(METRICS)), dtype=np.float32), stop
    return ids, torch.stack(scores).cpu().numpy(), stop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local original-weight checkpoint")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompts", type=Path, help="JSONL manifest with id and prompt fields")
    inputs.add_argument("--dataset", choices=("aime2024", "aime2025", "gsm8k", "livecodebench"))
    parser.add_argument("--dataset-path", type=Path, help="dataset directory or file for --dataset")
    parser.add_argument("--indices", nargs="+", type=int, help="Zero-based prompt indices (all manifest rows by default)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()
    if args.limit <= 0 or not 0 < args.top_p <= 1 or (args.temperature is not None and args.temperature < 0) or (args.top_k is not None and args.top_k < 0):
        parser.error("Require limit > 0, 0 < top-p <= 1, nonnegative temperature and top-k")
    if args.dataset and (args.dataset_path is None or args.indices is None):
        parser.error("--dataset requires --dataset-path and --indices")
    if args.prompts and args.dataset_path is not None:
        parser.error("--dataset-path requires --dataset")
    prompts = list(manifest_samples(args.prompts) if args.prompts else samples(args.dataset, args.dataset_path))
    if not prompts or len({sample_id for sample_id, _ in prompts}) != len(prompts):
        parser.error("the prompt source requires at least one row and distinct IDs")
    indices = args.indices if args.indices is not None else range(len(prompts))
    if len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= len(prompts):
        parser.error(f"Pass distinct dataset indices in [0, {len(prompts) - 1}]")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    AttentionInterface.register(BACKEND, observe_attention)
    AttentionMaskInterface.register(BACKEND, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation=BACKEND,
    ).eval()
    if model.config.model_type not in ("llama", "qwen3"):
        parser.error("Only full-attention Llama and Qwen3 checkpoints are supported")
    temperature = args.temperature if args.temperature is not None else 0.6
    top_k = args.top_k if args.top_k is not None else (20 if model.config.model_type == "qwen3" else 0)
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = args.dataset or "manifest"
    for index in indices:
        sample_id, prompt = prompts[index]
        text, prompt_ids = encode(tokenizer, model.config.model_type, prompt)
        destination = args.output / f"{dataset}-{index:03d}-seed{args.seed}.npz"
        metadata = dict(
            model=str(Path(args.model).resolve()), architecture=model.config.model_type,
            dataset=dataset, sample_index=index, sample_id=sample_id, seed=args.seed,
            temperature=temperature, top_p=args.top_p, top_k=top_k, max_new_tokens=args.limit,
            prompt=text, prompt_tokens=prompt_ids.shape[-1], metrics=METRICS,
            gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
        )
        if destination.exists():
            with np.load(destination, allow_pickle=False) as previous:
                prior = json.loads(previous["metadata"].item())
            if any(prior.get(key) != value for key, value in json.loads(json.dumps(metadata)).items()):
                raise ValueError(f"Settings differ from existing trace {destination}. Choose another output directory.")
            print(f"Already complete: {destination}", flush=True)
            continue
        print(f"{sample_id} on {metadata['gpu']} ({metadata['prompt_tokens']} prompt tokens)", flush=True)
        start = time.monotonic()
        ids, scores, stop = decode(model, prompt_ids, args.limit, args.seed, temperature, args.top_p, top_k)
        metadata.update(text=tokenizer.decode(ids, skip_special_tokens=False), stop=stop,
                        seconds=round(time.monotonic() - start, 2))
        temporary = destination.with_name(f".{destination.stem}.{os.getpid()}.npz")
        try:
            np.savez_compressed(temporary, token_ids=np.array(ids, dtype=np.int32),
                                sparsity=scores, metadata=json.dumps(metadata))
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"{destination}: {len(ids)} tokens, {stop}, {metadata['seconds']}s", flush=True)


if __name__ == "__main__":
    main()

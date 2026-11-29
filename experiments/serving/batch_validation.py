"""Compare batched and solo ThinKV on identical fixed-token model inputs."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from thinkv import PackedArena, ThinKVConfig, ThoughtPolicy
from thinkv.evaluation import _encode, read_jsonl
from thinkv.algorithm.eviction import REPRESENTATIVE_TIE_RULE
from thinkv.transformers import TransformersThinKV, decode_batch


def run(model, prompts, tokens, policy, sparsity_window, batch_mode: bool, budget: int) -> dict:
    device = tokens.device
    arena = PackedArena(device)
    sessions = [TransformersThinKV(model, ThinKVConfig(policy, budget=budget, refresh_period=4 + i),
                                  page_size=8, paged_attention="triton", packed_arena=arena,
                                  sparsity_window=sparsity_window)
                for i in range(len(prompts))]
    for session, prompt in zip(sessions, prompts):
        session.prefill(prompt)
    times, outputs, states = [], [], []
    for step, ids in enumerate(tokens):
        torch.cuda.synchronize(device)
        start = perf_counter()
        if batch_mode:
            logits = decode_batch(sessions, ids)
        else:
            logits = torch.cat([session.decode(row[None]) for session, row in zip(sessions, ids)])
        torch.cuda.synchronize(device)
        if step >= 2:
            times.append((perf_counter() - start) * 1000)
        outputs.append(logits[:, 0].float().cpu())
        states.append([(s.cache.next_position, len(s.cache), tuple(s.cache.thought_tokens.values()))
                       for s in sessions])
    positions = [s.cache.next_position for s in sessions]
    reserve = asdict(arena.usage())
    for session in sessions:
        session.close()
    if arena.usage().leased_cells:
        raise RuntimeError("closing all model requests must release their cells")
    return {"logits": torch.stack(outputs), "positions": positions, "states": states,
            "arena": reserve, "median_cohort_ms": median(times), "cohort_ms": times}


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompts", type=Path, default=Path("experiments/prompts/smoke.jsonl"))
    parser.add_argument("--policy", type=Path, default=Path("configs/policies/deepseek-r1-distill-llama-8b.json"))
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    records = read_jsonl(args.prompts)
    if device.type != "cuda" or not 1 <= args.requests <= len(records) or args.steps < 3 or args.budget < 1:
        parser.error("use CUDA with available requests, at least three steps, and a positive budget")
    records = records[:args.requests]
    policy_report = json.loads(args.policy.read_text())
    policy = ThoughtPolicy(**policy_report["policy"])
    sparsity_window = policy_report.get("settings", {}).get("sparsity_window")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [_encode(tokenizer, row.text, device, False) for row in records]
    phrase = tokenizer.encode("We will check each step of the calculation using the given information.",
                              add_special_tokens=False)
    tokens = torch.tensor([[phrase[(t + r) % len(phrase)] for r in range(len(prompts))]
                          for t in range(args.steps)], device=device).unsqueeze(-1)
    solo = run(model, prompts, tokens, policy, sparsity_window, False, args.budget)
    batch = run(model, prompts, tokens, policy, sparsity_window, True, args.budget)
    a, b = solo.pop("logits"), batch.pop("logits")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all() or solo["positions"] != batch["positions"]:
        raise RuntimeError("fixed-token validation produced invalid logits or changed absolute positions")
    output = {"model": args.model, "gpu": torch.cuda.get_device_name(device),
              "torch": str(torch.__version__), "transformers": transformers_version, "dtype": "bfloat16",
              "prompt_ids": [record.id for record in records], "prompt_tokens": [t.shape[1] for t in prompts],
              "fixed_token_ids": tokens.squeeze(-1).tolist(), "budget": args.budget,
              "batch_size": args.requests, "decode_steps": args.steps, "backend": "triton",
              "policy": asdict(policy), "sparsity_window": sparsity_window,
              "tbe_representative_ties": REPRESENTATIVE_TIE_RULE,
              "argmax_matches": int((a.argmax(-1) == b.argmax(-1)).sum()), "predictions": a.shape[0] * a.shape[1],
              "max_logit_abs_error": float((a - b).abs().max()), "mean_logit_abs_error": float((a - b).abs().mean()),
              "solo": solo, "batch": batch}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({k: output[k] for k in ("argmax_matches", "predictions", "max_logit_abs_error", "mean_logit_abs_error")})


if __name__ == "__main__":
    main()

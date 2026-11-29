"""Compare recent-key refresh decisions on identical native continuation tokens."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from thinkv import ThinKVConfig, ThoughtPolicy
from thinkv.evaluation import _encode, _prompt_digest, _write_json, read_jsonl
from thinkv.transformers import TransformersThinKV


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--continuation", type=Path, required=True, help="paired benchmark JSON with the native run")
    parser.add_argument("--id", required=True, help="prompt ID in both files")
    parser.add_argument("--repeat", type=int, default=1, help="repeat number of the native run")
    parser.add_argument("--policy", type=Path, default=Path("configs/policies/deepseek-r1-distill-llama-8b.json"))
    parser.add_argument("--steps", type=int, default=1536)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda" or args.steps < 1 or args.repeat < 1:
        parser.error("provide a CUDA device and positive step and repeat counts")
    prompts = {row.id: row for row in read_jsonl(args.prompts)}
    prompt = prompts.get(args.id)
    source = json.loads(args.continuation.read_text())
    source_settings = source["settings"]
    source_model = source_settings["model"]
    same_model = source_model == args.model or Path(source_model).resolve() == Path(args.model).resolve()
    if not same_model or source_settings["dtype"] != "bfloat16":
        parser.error("use the checkpoint and BF16 dtype from the saved native generation")
    source_prompt_ids = source_settings["prompt_ids"]
    if (any(identifier not in prompts for identifier in source_prompt_ids)
            or _prompt_digest([prompts[identifier] for identifier in source_prompt_ids])
            != source_settings["prompt_set_sha256"]):
        parser.error("the prompt manifest differs from the saved benchmark")
    native = next((row for row in source["runs"]
                   if (row["id"], row["backend"], row["repeat"]) == (args.id, "native", args.repeat)), None)
    if prompt is None or native is None or len(native["generated_ids"]) < 2:
        parser.error("the prompt and its native continuation must both exist")
    policy_data = args.policy.read_bytes()
    policy_report = json.loads(policy_data)
    policy = ThoughtPolicy(**policy_report["policy"])
    calibration = policy_report["settings"]
    config = ThinKVConfig(policy, refresh_period=calibration["refresh_period"])
    window, replay_chunk_size = calibration["sparsity_window"], 64
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt_ids = _encode(tokenizer, prompt.text, device, source_settings["raw_prompt"])
    if prompt_ids.numel() != native["prompt_tokens"]:
        raise ValueError("the current rendered prompt length differs from the saved benchmark")
    tokens = native["generated_ids"][:-1][:args.steps]
    ids = torch.tensor([tokens], device=device, dtype=torch.long)
    session = TransformersThinKV(model, config, page_size=8, paged_attention="triton", sparsity_window=window,
                                 arena_chunk_groups=8, device_placement=True)
    scores = session.calibration_trace(prompt_ids, ids, chunk_size=replay_chunk_size, sparsity_window=window)
    refreshes = []
    try:
        session.prefill(prompt_ids)
        for index, token in enumerate(ids.split(1, dim=1)):
            refresh = session.cache.needs_refresh
            retained_before = len(session.cache)
            session.decode(token)
            if refresh:
                native_scores = {layer: float(scores[index, layer]) for layer in policy.layers}
                compressed_scores = session.last_refresh_sparsities
                refreshes.append({"step": index, "retained_before": retained_before,
                                  "retained_after": len(session.cache), "native_scores": native_scores,
                                  "compressed_scores": compressed_scores,
                                  "native_thought": policy.classify(native_scores).name,
                                  "compressed_thought": policy.classify(compressed_scores).name})
    finally:
        session.close()
    report = {"model": args.model, "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
              "transformers": transformers_version, "dtype": "bfloat16", "prompt_id": args.id,
              "prompt_tokens": prompt_ids.numel(), "decode_tokens": ids.numel(), "config": asdict(config),
              "sparsity_window": window, "replay_chunk_size": replay_chunk_size,
              "policy_source": str(args.policy), "policy_sha256": hashlib.sha256(policy_data).hexdigest(),
              "prompt_set_sha256": source_settings["prompt_set_sha256"], "continuation_repeat": native["repeat"],
              "continuation_source": str(args.continuation),
              "continuation_tokens_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
              "refreshes": refreshes,
              "agreement": sum(row["native_thought"] == row["compressed_thought"] for row in refreshes),
              "mean_absolute_sparsity_error": float(np.mean([
                  abs(row["native_scores"][layer] - row["compressed_scores"][layer])
                  for row in refreshes for layer in policy.layers]))}
    _write_json(args.output, report)
    print(f"Agreed at {report['agreement']}/{len(refreshes)} refreshes")


if __name__ == "__main__":
    main()

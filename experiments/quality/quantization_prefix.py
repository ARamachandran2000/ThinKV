"""Compare TBQ precision on the same saved prefix before the first eviction."""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch

from thinkv import Components, Format, ThinKVConfig, Thought
from thinkv.evaluation import _Native, _encode, _prompt_digest, _write_json, read_jsonl
from thinkv.algorithm.eviction import REPRESENTATIVE_TIE_RULE
from thinkv.sampling import Sampling, _choose
from thinkv.transformers import TransformersThinKV, _load_inference_model


PRECISION_SCENARIOS = ("R4E4T2", "R8E4T2", "R4E4T4", "R8E4T4")
DIAGNOSTIC_SCENARIOS = ("FullKV-paged", "R4E4Q", "R4E4T2-startR")


def native_input_digest(row):
    fields = ("id", "repeat", "prompt_tokens", "generated_ids", "sample_seed")
    return hashlib.sha256(json.dumps({name: row[name] for name in fields}, sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def predict(session, prompt_ids, targets, sampling):
    generator = torch.Generator(device=prompt_ids.device).manual_seed(sampling.seed)
    ids = torch.tensor([targets], dtype=torch.long, device=prompt_ids.device)
    logits = session.prefill(prompt_ids)
    rows = []
    for index, token in enumerate(ids.split(1, dim=1)):
        scores = logits[:, -1].float()
        log_probability = scores.log_softmax(-1).gather(-1, token)
        sampled = _choose(logits, sampling, generator)
        target, chosen, argmax = torch.cat((token, sampled, scores.argmax(-1, keepdim=True)), dim=1)[0].tolist()
        rows.append({"generated_token": index + 1, "target": target, "sampled": chosen,
                     "argmax": argmax, "target_untempered_log_probability": log_probability.item()})
        if index + 1 < len(targets):
            logits = session.decode(token)
    return rows


def compare(records, native, group_size, *, full_precision=False):
    def summarize(selected):
        return {"count": len(selected),
                "target_untempered_log_probability_mae_vs_native": mean(
                    abs(row["target_untempered_log_probability"] - base["target_untempered_log_probability"])
                    for row, base in selected),
                "matching_native_argmax": sum(row["argmax"] == base["argmax"] for row, base in selected),
                "matching_native_sample": sum(row["sampled"] == base["sampled"] for row, base in selected)}

    paired = list(zip(records, native, strict=True))
    prompt_phase = ("full_precision_prompt_unpacked_decode" if full_precision
                    else "compressed_prompt_unpacked_decode")
    return {"prefill_prediction": summarize(paired[:1]),
            prompt_phase: summarize(paired[1:group_size]),
            "after_first_decode_group_packs": summarize(paired[group_size:]),
            "first_sample_difference": next((row["generated_token"] for row, base in paired
                                             if row["sampled"] != base["sampled"]), None)}


def main():
    from transformers import AutoTokenizer, __version__ as transformers_version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="paired benchmark JSON with the archived prefix")
    parser.add_argument("--id", required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--scenarios", nargs="+", choices=(*PRECISION_SCENARIOS, *DIAGNOSTIC_SCENARIOS),
                        default=PRECISION_SCENARIOS, help="select precision settings and the full-precision page control")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-resident-layers", type=int,
                        help="offload remaining decoder weights to CPU while running all inference on this GPU")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        parser.error("the diagnostic output must differ from its source")

    source_bytes = args.source.read_bytes()
    source = json.loads(source_bytes)
    settings = source["settings"]
    if settings["dtype"] != "bfloat16" or settings["decoding"] != "sampled" or "sparsity_window" not in settings:
        parser.error("use a sampled BF16 benchmark with the recent-key policy")
    config_args = settings["compression"].copy()
    if config_args.pop("components", "both") != "both":
        parser.error("the archived source must use both TBQ and TBE")
    source_transition = config_args.pop("transition_format", "ternary")
    config_args.setdefault("initial_reasoning", False)
    config_args.setdefault("recent_window", 0)
    config_args.setdefault("prefill_last_resort", False)
    config = ThinKVConfig.from_dict(config_args, archived=True)
    if config.recent_window or config.reasoning_format is not Format.NVFP4 or not 2 <= config.group_size < args.tokens <= config.refresh_period:
        parser.error("use a 4-bit reasoning source and replay across the first group packing before the next refresh")

    prompt_ids = settings["prompt_ids"]
    prompt_path = Path(settings["dataset"])
    if args.output.resolve() == prompt_path.resolve():
        parser.error("the diagnostic output must differ from its prompt manifest")
    prompts = {row.id: row for row in read_jsonl(prompt_path)}
    if _prompt_digest([prompts[identifier] for identifier in prompt_ids]) != settings["prompt_set_sha256"]:
        parser.error("the current prompt manifest differs from the archive")
    archived = [row for row in source["runs"] if (row["id"], row["backend"], row["repeat"])
                == (args.id, "native", args.repeat)]
    if len(archived) != 1 or len(archived[0]["generated_ids"]) < args.tokens:
        parser.error("the archive must contain one matching native row with enough tokens")
    native_row = archived[0]
    if native_row["prompt_tokens"] + args.tokens - 1 > config.budget:
        parser.error("prompt and prefix must fit before budget-triggered eviction")

    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("the archived Triton comparison requires CUDA")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    model, placement = _load_inference_model(settings["model"], device, torch.bfloat16,
                                            gpu_resident_layers=args.gpu_resident_layers)
    tokenizer = AutoTokenizer.from_pretrained(settings["model"])
    prompt = _encode(tokenizer, prompts[args.id].text, device, settings["raw_prompt"])
    if prompt.numel() != native_row["prompt_tokens"]:
        raise ValueError("the rendered prompt length differs from the archived run")
    targets = native_row["generated_ids"][:args.tokens]
    sampling = Sampling(settings["temperature"], settings["top_p"], native_row["sample_seed"])
    native = predict(_Native(model), prompt, targets, sampling)
    report = {"scope": "teacher-forced native tokens before the first eviction",
              "source": str(args.source), "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
              "native_input_sha256": native_input_digest(native_row), "source_transition_format": source_transition,
              "prompt_set_sha256": settings["prompt_set_sha256"], "prompt_id": args.id, "repeat": args.repeat,
              "model": settings["model"], "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
              "transformers": transformers_version, "dtype": "bfloat16", "config": asdict(config),
              "tbe_representative_tie_rule": REPRESENTATIVE_TIE_RULE, "sampling": asdict(sampling),
              "sparsity_window": settings["sparsity_window"], "page_size": settings["page_size"],
              "arena_chunk_groups": settings["arena_chunk_groups"],
              "native_archived_token_matches": sum(row["sampled"] == row["target"] for row in native),
              "native": native, "scenarios": {}}
    if placement is not None:
        report["weight_placement"] = placement
    alternate = replace(config, transition_format=Format.NVFP4)
    scenarios = {"R4E4T2": config, "R8E4T2": replace(config, reasoning_format=Format.FP8), "R4E4T4": alternate,
                 "R8E4T4": replace(alternate, reasoning_format=Format.FP8),
                 "R4E4Q": replace(config, transition_format=Format.QUINARY),
                 "R4E4T2-startR": replace(config, initial_reasoning=True),
                 "FullKV-paged": replace(config, components=Components.TBE)}
    for name in dict.fromkeys(args.scenarios):
        policy = scenarios[name]
        with closing(TransformersThinKV(model, policy, page_size=settings["page_size"], paged_attention="triton",
                                        sparsity_window=settings["sparsity_window"],
                                        arena_chunk_groups=settings["arena_chunk_groups"])) as session:
            rows = predict(session, prompt, targets, sampling)
            segments = session.cache.segments
            expected_tokens = prompt.numel() + len(targets) - 1
            if len(session.cache) != expected_tokens or any(segment.eviction_count for segment in segments):
                raise RuntimeError("the diagnostic unexpectedly evicted K/V")
            refresh = session.last_refresh_sparsities
            active = segments[-1]
            result = {"config": asdict(policy), "thought": active.thought.name.lower(), "active_format": active.format.value,
                      "transition_precision_exercised": active.thought is Thought.TRANSITION and active.format is not Format.FULL,
                      "prompt_format": segments[0].format.value, "refresh_scores": refresh,
                      "summary": compare(rows, native, config.group_size, full_precision=active.format is Format.FULL),
                      "rows": rows}
        report["scenarios"][name] = result
        print(f"{args.id} {name} replayed {len(rows)} tokens, thought {result['thought']}", flush=True)
    _write_json(args.output, report)


if __name__ == "__main__":
    main()

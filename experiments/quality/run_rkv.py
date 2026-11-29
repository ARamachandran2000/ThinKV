"""Run the upstream Hugging Face R-KV patch on a ThinKV evaluation prompt."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, StoppingCriteria, __version__

from thinkv.evaluation import (_answer_matcher, _encode, _final_answer, _positive, _prompt_digest, _render,
                              _write_json, read_jsonl)
from thinkv.sampling import Sampling, _choose, _eos


class MatchedSampler(LogitsProcessor):
    def __init__(self, sampling, device):
        self.sampling = sampling
        self.generator = torch.Generator(device=device).manual_seed(sampling.seed)

    def __call__(self, input_ids, scores):
        selected = _choose(scores.unsqueeze(1), self.sampling, self.generator)
        return torch.full_like(scores, -torch.inf).scatter_(1, selected, 0.)


class Progress(StoppingCriteria):
    def __init__(self, label, prompt_length):
        self.label = label
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        count = input_ids.shape[1] - self.prompt_length
        if count % 2048 == 0:
            print(f"{self.label} generated {count} tokens", flush=True)
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source", type=Path, help="ThinKV benchmark report with native rows")
    inputs.add_argument("--prompts", type=Path, help="run a frozen prompt manifest with greedy decoding")
    parser.add_argument("--id", nargs="+")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--model", help="local model checkpoint for --prompts")
    parser.add_argument("--budget", type=_positive, default=1024)
    parser.add_argument("--max-new-tokens", type=_positive, default=32768)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.output.resolve() == (args.source or args.prompts).resolve():
        parser.error("the output must differ from the input")
    if args.output.exists() != args.resume:
        parser.error("--resume requires an existing report, and a new run requires a new output path")
    try:
        import rkv
        from rkv.monkeypatch import replace_llama
    except ImportError:
        parser.error("install the separate upstream Hugging Face R-KV adapter to run this control")
    native = {}
    if args.source:
        source = json.loads(args.source.read_text())
        settings = source["settings"]
        native = {row["id"]: row for row in source["runs"]
                  if row["backend"] == "native" and row["repeat"] == args.repeat}
        identifiers = args.id or list(native)
        if not set(identifiers) <= native.keys():
            parser.error("each selected id must have a native row in the archived benchmark")
    else:
        if not args.model or args.budget <= 8 or args.repeat != 1:
            parser.error("--prompts requires --model, a budget greater than 8, and one greedy repeat")
        settings = {"dataset": str(args.prompts), "model": args.model, "raw_prompt": False,
                    "temperature": 0., "top_p": 1., "max_new_tokens": args.max_new_tokens,
                    "compression": {"budget": args.budget, "refresh_period": 128}, "answer_matching": "math-verify"}
        identifiers = args.id
    prompts = {row.id: row for row in read_jsonl(Path(settings["dataset"]))}
    identifiers = identifiers if identifiers is not None else list(prompts)
    if not identifiers or len(identifiers) != len(set(identifiers)) or not set(identifiers) <= prompts.keys():
        parser.error("select distinct prompt ids present in the manifest")

    options = {"budget": settings["compression"]["budget"], "window_size": 8, "mix_lambda": .1,
               "retain_ratio": .2, "retain_direction": "last", "first_tokens": 4}
    division = {"divide_method": "step_length", "divide_length": settings["compression"]["refresh_period"],
                "compression_content": "all"}
    replace_llama({"method": "rkv", "method_config": options, "compression": None, "update_kv": True})
    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(settings["model"], torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", device_map={"": str(device)}).eval()
    model.config.update(division)
    tokenizer = AutoTokenizer.from_pretrained(settings["model"])
    eos = _eos(model)
    answer_mode = "math" if settings.get("answer_matching", "").startswith("math-verify") else "exact"
    match, matcher = _answer_matcher(answer_mode)
    revision = check_output(["git", "-C", str(Path(rkv.__file__).parent), "rev-parse", "HEAD"], text=True).strip()
    report = {"source": str(args.source or args.prompts), "model": settings["model"], "gpu": torch.cuda.get_device_name(device),
              "torch": str(torch.__version__), "transformers": __version__, "dtype": "bfloat16", "attention": "sdpa",
              "compression": options | division, "answer_matching": matcher, "max_new_tokens": settings["max_new_tokens"],
              "rkv_revision": revision, "eos": sorted(eos), "prompt_ids": identifiers, "repeat": args.repeat,
              "temperature": settings["temperature"], "top_p": settings["top_p"],
              "sample_seeds": {key: native[key]["sample_seed"] for key in identifiers} if settings["temperature"] else {},
              "prompt_set_sha256": _prompt_digest([prompts[key] for key in identifiers])}
    rows = []
    if args.resume:
        saved = json.loads(args.output.read_text())
        if any(saved.get(key) != value for key, value in report.items()):
            parser.error("the saved report uses a different benchmark protocol")
        rows = saved["runs"]
    completed = {row["id"] for row in rows}
    if len(rows) != len(completed) or not completed <= set(identifiers):
        parser.error("the saved report includes duplicate or unexpected prompt ids")
    report.update(runs=rows, complete=len(rows) == len(identifiers))
    for identifier in identifiers:
        if identifier in completed:
            continue
        prompt = prompts[identifier]
        ids = _encode(tokenizer, prompt.text, device, settings["raw_prompt"])
        length = ids.shape[-1]
        if identifier in native and length != native[identifier]["prompt_tokens"]:
            raise RuntimeError(f"{identifier} prompt length differs from the ThinKV run")
        sampling = (Sampling(settings["temperature"], settings["top_p"], native[identifier]["sample_seed"])
                    if settings["temperature"] else None)
        processors = [] if sampling is None else [MatchedSampler(sampling, device)]
        # The upstream forward keeps its compression counter and flag on the model.
        model.length = 0
        model.config.compression = None
        torch.cuda.synchronize(device)
        started = perf_counter()
        with torch.inference_mode():
            output = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=settings["max_new_tokens"],
                                    do_sample=False, temperature=None, top_p=None, num_beams=1,
                                    pad_token_id=min(eos), logits_processor=processors,
                                    stopping_criteria=[Progress(identifier, length)])
        generated = output[0, length:].tolist()
        text = tokenizer.decode(generated, skip_special_tokens=False)
        rendered, _ = _render(tokenizer, prompt.text, settings["raw_prompt"])
        answer, closed = _final_answer(rendered, text)
        row = {"id": identifier, "repeat": args.repeat, "prompt_tokens": length,
               "prompt_ids_sha256": hashlib.sha256(json.dumps(ids[0].tolist()).encode()).hexdigest(),
               "sampling": asdict(sampling) if sampling else None, "elapsed_seconds": perf_counter() - started,
               "generated_ids": generated, "generated_tokens": len(generated), "stopped_on_eos": generated[-1] in eos,
               "reasoning_closed": closed, "answer": answer, "expected": prompt.answer,
               "correct": bool(answer is not None and prompt.answer is not None and match(prompt.answer, answer))}
        report["runs"].append(row)
        report["complete"] = len(report["runs"]) == len(identifiers)
        _write_json(args.output, report)
        print(f"{identifier} R-KV tokens={len(generated)} eos={row['stopped_on_eos']} correct={row['correct']}", flush=True)


if __name__ == "__main__":
    main()

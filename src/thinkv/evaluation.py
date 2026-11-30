"""Offline calibration and paired model benchmarks for ThinKV."""

import argparse
from contextlib import closing
import csv
from dataclasses import asdict, dataclass
from decimal import Decimal
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import tempfile
from time import perf_counter

import numpy as np
import torch

from thinkv.storage.arena import PackedArena
from thinkv.algorithm.calibration import InsufficientModalLayers, _fit_refresh_quantiles, calibrate
from thinkv.algorithm.eviction import REPRESENTATIVE_TIE_RULE
from thinkv.algorithm.policy import Components, EvictionPolicy, Format, ThinKVConfig, ThoughtPolicy
from .quality import summarize_quality
from .sampling import Sampling, _choose, _eos
from .serving import ThinKVWorker
from .transformers import TransformersThinKV, _load_inference_model


@dataclass(frozen=True)
class Prompt:
    id: str
    text: str
    answer: str | None = None


def read_jsonl(path: Path) -> list[Prompt]:
    prompts = []
    ids = set()
    with path.open(encoding="utf-8") as source:
        for row, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                identifier, body = item["id"], item["prompt"]
                answer = item.get("answer")
                if not isinstance(identifier, str) or not identifier.strip() or identifier in ids:
                    raise ValueError("id must be a unique nonempty string")
                if not isinstance(body, str) or not body.strip():
                    raise ValueError("prompt must be a nonempty string")
                if answer is not None and not isinstance(answer, str):
                    raise ValueError("answer must be a string")
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path}:{row}: {exc}") from exc
            prompts.append(Prompt(identifier, body, answer))
            ids.add(identifier)
    return prompts


def read_aime(subset: Path) -> list[Prompt]:
    with (subset / "answers.csv").open(encoding="utf-8", newline="") as source:
        answers = {int(row["id"]): row["answer"] for row in csv.DictReader(source)}
    problems = sorted((subset / "problems").glob("*.tex"), key=lambda file: int(file.stem))
    prompts = []
    for file in problems:
        question = file.read_text(encoding="utf-8").strip()
        # The single-text adapter cannot evaluate image prompts.
        if re.search(r"\\includegraphics|\\begin\{asy\}|\[asy\]", question):
            continue
        answer = answers[int(file.stem)]
        body = question + "\nReason step by step and put your final answer in " + r"\boxed{}."
        prompts.append(Prompt(f"{subset.name}.{file.stem}", body, answer))
    return prompts


def _boxed_answer(text: str) -> str | None:
    answer = None
    for match in re.finditer(r"\\boxed\s*\{", text):
        depth = 1
        for end in range(match.end(), len(text)):
            depth += int(text[end] == "{") - int(text[end] == "}")
            if depth == 0:
                body = text[match.end():end].strip()
                if body:
                    answer = body
                break
    return answer


def _normalized(answer: str) -> str:
    answer = "".join(answer.split())
    numeric = answer.replace(r"\$", "$").removeprefix("$")
    if re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", numeric):
        number = Decimal(numeric.replace(",", ""))
        if not number:
            return "0"
        canonical = format(number, "f")
        return canonical.rstrip("0").rstrip(".") if "." in canonical else canonical
    return answer


def _answer_matcher(mode: str):
    if mode == "exact":
        return lambda expected, answer: _normalized(expected) == _normalized(answer), "exact"
    from math_verify import LatexExtractionConfig, parse, verify

    base_notation = re.compile(r"(?:([0-9]+)|\{([0-9]+)\})_(?:([0-9])|\{([0-9]+)\})")

    def equivalent(expected: str, answer: str) -> bool:
        if _normalized(expected) == _normalized(answer):
            return True
        # Math-Verify can drop the subscript of a base-labelled numeral.
        labels = [base_notation.fullmatch(_normalized(value)) for value in (expected, answer)]
        if any(labels):
            return all(labels) and tuple(filter(None, labels[0].groups())) == tuple(filter(None, labels[1].groups()))
        config = [LatexExtractionConfig()]
        gold = parse(f"${expected}$", extraction_config=config, fallback_mode="no_fallback")
        prediction = parse(f"${answer}$", extraction_config=config, fallback_mode="no_fallback")
        return verify(gold, prediction)

    return equivalent, f"math-verify {version('math-verify')}"


def _final_answer(prompt: str, response: str) -> tuple[str | None, bool]:
    """Score a complete box only after any explicit reasoning section ends."""
    full = prompt + response
    open_reasoning = full.rfind("<think>") > full.rfind("</think>")
    if open_reasoning:
        return None, False
    return _boxed_answer(response.rsplit("</think>", 1)[-1]), True


class _Native:
    """Growing native K/V for the uncompressed matched-model baseline."""

    def __init__(self, model):
        self.model = model
        self.cache = None

    def _call(self, tokens):
        output = self.model(input_ids=tokens, past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        self.cache = output.past_key_values
        return output.logits

    prefill = decode = _call

    def memory(self) -> dict:
        live = self.cache.get_seq_length()
        payload = sum(t.numel() * t.element_size() for layer in self.cache.layers
                      for t in (layer.keys, layer.values))
        return {"retained_tokens": live, "kv_payload_bytes": payload, "position_bytes": 0,
                "page_directory_bytes": 0, "head_local_slot_reuses": None,
                "kv_arena_reserved_bytes": 0, "kv_arena_reuses": None, "page_placement_bytes": 0}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def _generate(session, input_ids, max_tokens: int, eos_ids: set[int],
              forced: torch.Tensor | None = None, sampling: Sampling | None = None,
              trace_refresh: bool = False, progress_label: str | None = None) -> tuple[list[int], dict]:
    """Measure TTFT through first token selection and TPOT over subsequent tokens."""
    device = input_ids.device
    generator = torch.Generator(device=device).manual_seed(sampling.seed) if sampling is not None else None
    _sync(device)
    if device.type == "cuda":
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    begin = perf_counter()
    logits = session.prefill(input_ids)
    token = _choose(logits, sampling, generator)
    generated = [token.item()]
    _sync(device)
    first = perf_counter()
    refresh = []
    record = trace_refresh and isinstance(session, TransformersThinKV)
    while len(generated) < max_tokens and (forced is not None or generated[-1] not in eos_ids):
        if forced is not None:
            index = len(generated) - 1
            token = forced[:, index:index + 1]
        is_refresh = record and session.cache.needs_refresh
        logits = session.decode(token)
        if is_refresh:
            segments = session.cache.segments
            refresh.append({
                "decode_step": len(generated) - 1,
                "sparsities": {str(layer): score for layer, score in session.last_refresh_sparsities.items()},
                "thought": segments[-1].thought.name.lower(),
                "prefill_retained": sum(segment.length for segment in segments if segment.start < input_ids.shape[1]),
                "retained_tokens": len(session.cache),
            })
            if session.cache.config.adaptive_max_budget is not None:
                refresh[-1]["history_budget"] = session.cache.history_budget
        token = _choose(logits, sampling, generator)
        generated.append(token.item())
        if progress_label is not None and len(generated) % 2048 == 0:
            print(f"{progress_label} progress={len(generated)}/{max_tokens} tokens", flush=True)
    _sync(device)
    end = perf_counter()
    extra_peak = torch.cuda.max_memory_allocated(device) - baseline if device.type == "cuda" else None
    memory = session.memory() if isinstance(session, _Native) else asdict(session.cache.usage())
    thoughts = (None if isinstance(session, _Native)
                else {thought.name.lower(): count for thought, count in session.cache.thought_tokens.items()})
    metrics = {
        "prompt_tokens": input_ids.shape[1], "generated_tokens": len(generated),
        "stopped_on_eos": generated[-1] in eos_ids if forced is None else None,
        "ttft_ms": (first - begin) * 1_000,
        "tpot_ms": (end - first) * 1_000 / (len(generated) - 1) if len(generated) > 1 else None,
        "peak_incremental_cuda_bytes": extra_peak, "thought_decode_tokens": thoughts, **memory,
    }
    if record:
        metrics["refresh"] = refresh
    if isinstance(session, TransformersThinKV) and session.cache.config.adaptive_max_budget is not None:
        metrics["history_budget"] = session.cache.history_budget
    if isinstance(session, TransformersThinKV) and session.sparsity_window is not None:
        metrics["sparsity_history_bytes"] = session.sparsity_history_bytes
    return generated, metrics


def _render(tokenizer, text: str, raw: bool) -> tuple[str, bool]:
    use_chat = not raw and tokenizer.chat_template is not None
    if use_chat:
        text = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                             tokenize=False, add_generation_prompt=True)
    return text, use_chat


def _encode(tokenizer, text: str, device: torch.device, raw: bool) -> torch.Tensor:
    text, use_chat = _render(tokenizer, text, raw)
    return tokenizer(text, add_special_tokens=not use_chat, return_tensors="pt").input_ids.to(device)


def _summary(results: list[dict]) -> dict:
    output = {}
    for backend in dict.fromkeys(item["backend"] for item in results):
        samples = [row for row in results if row["backend"] == backend]
        output[backend] = {"runs": len(samples)}
        for metric in ("ttft_ms", "tpot_ms", "retained_tokens", "kv_payload_bytes",
                       "position_bytes", "page_directory_bytes", "page_placement_bytes",
                       "kv_arena_reserved_bytes", "peak_incremental_cuda_bytes"):
            values = [item[metric] for item in samples if item.get(metric) is not None]
            output[backend][f"median_{metric}"] = median(values) if values else None
        judged = [row["correct"] for row in samples if row["correct"] is not None]
        output[backend]["scored_runs"] = len(judged)
        output[backend]["completed_boxes"] = sum(row["answer"] is not None for row in samples)
        output[backend]["stopped_on_eos"] = sum(row["stopped_on_eos"] is True for row in samples)
        output[backend]["hit_token_cap"] = sum(row["stopped_on_eos"] is False for row in samples)
        output[backend]["open_reasoning"] = sum(row["reasoning_closed"] is False for row in samples)
        output[backend]["boxed_exact_match"] = sum(judged) / len(judged) if judged else None
    return output


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _prompt_digest(prompts: list[Prompt]) -> str:
    manifest = json.dumps([asdict(prompt) for prompt in prompts], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(manifest.encode()).hexdigest()


def _fit_archived_calibration(args) -> dict:
    traces = []
    identifiers = []
    shards = []
    protocol = None
    for path in args.traces:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            ids = metadata.pop("prompt_ids")
            metadata.pop("device", None)
            digest = metadata.pop("prompt_set_sha256", None)
            if protocol is None:
                protocol = metadata
            elif protocol != metadata:
                raise ValueError(f"{path} was collected under a different calibration protocol")
            expected = {f"trace_{i}" for i in range(len(ids))}
            if not expected or set(archive.files) != expected | {"metadata"}:
                raise ValueError(f"{path} trace entries do not cover the prompt manifest")
            identifiers.extend(ids)
            traces.extend(archive[f"trace_{i}"] for i in range(len(ids)))
        shards.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "prompt_set_sha256": digest})
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("calibration shards must have disjoint prompt IDs")
    settings = {**protocol, "prompt_ids": identifiers, "trace_sources": shards,
                "layer_count": args.layer_count, "bandwidth": args.bandwidth, "prominence": args.prominence,
                "refresh_period": args.refresh_period}
    try:
        policy = calibrate(traces, layer_count=args.layer_count,
                           bandwidth=args.bandwidth, prominence=args.prominence)
        settings["method"] = "strict_kde"
    except InsufficientModalLayers as exc:
        if args.fallback_quantiles is None:
            raise
        fit = _fit_refresh_quantiles(traces, layer_count=args.layer_count, refresh_period=args.refresh_period,
                                     quantiles=tuple(args.fallback_quantiles), bandwidth=args.bandwidth,
                                     prominence=args.prominence)
        policy = fit.policy
        settings.update(method="refresh_quantile_heuristic", strict_kde_outcome=str(exc),
                        quantiles=args.fallback_quantiles,
                        trimodal_prompt_counts=fit.trimodal_prompt_counts)
    return {"policy": asdict(policy), "settings": settings}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", required=True, help="local checkpoint or Transformers model ID")
    sources = common.add_mutually_exclusive_group(required=True)
    sources.add_argument("--prompts", type=Path, help='JSONL rows with "id", "prompt" and optional "answer"')
    sources.add_argument("--aime-subset", type=Path, help="folder containing problems/*.tex and answers.csv")
    common.add_argument("--limit", type=_positive, help="use the first N resulting prompts")
    common.add_argument("--offset", type=int, default=0, help="skip the first N resulting prompts")
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    common.add_argument("--raw-prompt", action="store_true", help="encode text with no model chat template")
    common.add_argument("--max-new-tokens", type=_positive, default=256)
    common.add_argument("--output", type=Path, required=True)
    calibration = commands.add_parser("calibrate", parents=[common], help="fit a policy from native attention sparsity using KDE")
    calibration.add_argument("--layer-count", type=_positive, default=4)
    calibration.add_argument("--bandwidth", type=float, help="positive KDE bandwidth factor")
    calibration.add_argument("--prominence", type=float, default=0.0, help="relative KDE peak prominence")
    calibration.add_argument("--trace-output", type=Path, help="optional NPZ of raw calibration traces")
    calibration.add_argument("--sparsity-window", type=_positive,
                             help="measure per-query-head sparsity over this many recent keys")
    calibration.add_argument("--replay-chunk-size", type=_positive, default=32,
                             help="number of causal decode rows processed together during calibration replay")
    fit = commands.add_parser("fit-calibration", help="fit calibration from saved, disjoint NPZ trace shards")
    fit.add_argument("--traces", type=Path, nargs="+", required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--layer-count", type=_positive, default=4)
    fit.add_argument("--bandwidth", type=float)
    fit.add_argument("--prominence", type=float, default=0.)
    fit.add_argument("--fallback-quantiles", type=float, nargs=2, metavar=("LOW", "HIGH"),
                     help="opt in to a heuristic if strict KDE finds too few consistently trimodal layers")
    fit.add_argument("--refresh-period", type=_positive, default=128)
    benchmark = commands.add_parser("benchmark", parents=[common], help="compare native and ThinKV decoding")
    policy = benchmark.add_mutually_exclusive_group(required=True)
    policy.add_argument("--policy", type=Path, help="calibration JSON generated by the calibrate command")
    policy.add_argument("--thresholds", type=float, nargs=2, metavar=("LOW", "HIGH"))
    benchmark.add_argument("--layers", type=int, nargs="+", help="zero-based layers with manual thresholds")
    benchmark.add_argument("--backend", nargs="+", choices=("reference", "paged", "triton"), default=["reference"])
    benchmark.add_argument("--budget", type=_positive, default=ThinKVConfig.budget)
    benchmark.add_argument("--adaptive-budget", action=argparse.BooleanOptionalAction, default=False,
                           help="allow history to grow up to four times the base budget")
    benchmark.add_argument("--refresh-period", type=_positive, help="override the calibration policy's refresh period")
    benchmark.add_argument("--group-size", type=_positive, default=ThinKVConfig.group_size)
    benchmark.add_argument("--page-size", type=_positive, default=8)
    benchmark.add_argument("--device-placement", action="store_true",
                           help="update Continuous Thinking slot ownership with device tensors")
    benchmark.add_argument("--packed-refresh", action="store_true",
                           help="probe recent-key sparsity through a read-only Triton refresh pass")
    benchmark.add_argument("--arena-chunk-groups", type=_positive,
                           help="reuse packed device storage in chunks of this many groups on paged backends")
    benchmark.add_argument("--retention", type=_positive, nargs="+", default=ThinKVConfig.retention)
    benchmark.add_argument("--reasoning-format", choices=("nvfp4", "fp8"), default=ThinKVConfig.reasoning_format.value)
    benchmark.add_argument("--transition-format", choices=("ternary", "quinary", "nvfp4"),
                           default=ThinKVConfig.transition_format.value)
    benchmark.add_argument("--initial-reasoning", action=argparse.BooleanOptionalAction, default=True,
                           help=argparse.SUPPRESS)
    benchmark.add_argument("--recent-window", type=int, default=ThinKVConfig.recent_window,
                           help="protected source-precision KV tokens outside the history budget (default: %(default)s)")
    benchmark.add_argument("--prefill-last-resort", action=argparse.BooleanOptionalAction, default=True,
                           help=argparse.SUPPRESS)
    benchmark.add_argument("--prompt-precision", choices=("quantized", "source"), default="quantized")
    benchmark.add_argument("--eviction-policy", choices=[mode.value for mode in EvictionPolicy],
                           default=ThinKVConfig.eviction_policy.value)
    benchmark.add_argument("--gpu-resident-layers", type=int,
                           help="keep this many decoder layers on CUDA and stream the remaining weights from CPU")
    benchmark.add_argument("--components", choices=[part.value for part in Components], default=Components.BOTH.value,
                           help="select both components, TBQ without eviction, or TBE at source precision")
    benchmark.add_argument("--repeats", type=_positive, default=1)
    benchmark.add_argument("--batch-size", type=_positive, default=1,
                           help="continuously batch paged or Triton generation; native stays serial")
    benchmark.add_argument("--warmup-tokens", type=int, default=8)
    benchmark.add_argument("--teacher-forced", action="store_true",
                           help="run every backend on the same native continuation and skip answer scoring")
    benchmark.add_argument("--temperature", type=float, default=0.)
    benchmark.add_argument("--top-p", type=float, default=1.)
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--answer-matching", choices=("exact", "math"), default="exact",
                           help="numeric exact comparison or optional symbolic Math-Verify comparison")
    benchmark.add_argument("--trace-refresh", action="store_true",
                           help="record ThinKV refresh scores, thoughts and prefill retention")
    benchmark.add_argument("--resume", action="store_true", help="resume a matching report or add repeats")
    quality = commands.add_parser("quality-report", help="aggregate disjoint paired benchmark reports")
    quality.add_argument("--reports", type=Path, nargs="+", required=True)
    quality.add_argument("--backend", choices=("reference", "paged", "triton"), default="triton")
    quality.add_argument("--allow-partial", action="store_true",
                         help="show completion and full-cohort accuracy bounds from checkpoints")
    quality.add_argument("--output", type=Path, required=True)
    return parser


def _sample_settings(args, prompt: Prompt, repeat: int) -> Sampling | None:
    if not args.temperature:
        return None
    seed_material = f"{args.seed}:{prompt.id}:{repeat}".encode()
    seed = int.from_bytes(hashlib.blake2b(seed_material, digest_size=8).digest(), "little")
    return Sampling(args.temperature, args.top_p, seed)


@dataclass
class _BatchSample:
    prompt: Prompt
    rendered: str
    prompt_length: int
    repeat: int
    sampling: Sampling | None
    ids: list[int]


def _batched_generations(args, model, tokenizer, prompts, backend: str, completed, config, sparsity_window):
    cases = [(repeat, prompt) for repeat in range(args.repeats) for prompt in prompts
             if (prompt.id, repeat + 1, backend) not in completed]
    if not cases:
        return
    arena = PackedArena(model.device, chunk_groups=args.arena_chunk_groups or 8)
    worker = ThinKVWorker(model, config, max_batch_size=args.batch_size, page_size=args.page_size,
                          paged_attention="triton" if backend == "triton" else "torch",
                          sparsity_window=sparsity_window, arena=arena, device_placement=args.device_placement,
                          capture_metrics=True, packed_refresh=args.packed_refresh and backend == "triton")
    pending: dict[int, _BatchSample] = {}
    rendered = {}
    try:
        if args.warmup_tokens:
            warmup = _encode(tokenizer, cases[0][1].text, torch.device("cpu"), args.raw_prompt)
            for _ in range(min(args.batch_size, len(cases))):
                worker.submit(warmup, max_new_tokens=args.warmup_tokens, eos_token_ids=[])
            while worker.has_work:
                worker.step()
        print(f"{backend} batch size {args.batch_size}, {len(cases)} pending generations", flush=True)
        remaining = iter(cases)
        while True:
            for _ in range(args.batch_size - len(pending)):
                case = next(remaining, None)
                if case is None:
                    break
                repeat, prompt = case
                if prompt.id not in rendered:
                    text, use_chat = _render(tokenizer, prompt.text, args.raw_prompt)
                    tokens = tokenizer(text, add_special_tokens=not use_chat, return_tensors="pt").input_ids
                    rendered[prompt.id] = text, tokens
                text, tokens = rendered[prompt.id]
                sampling = _sample_settings(args, prompt, repeat)
                request_id = worker.submit(tokens.cpu(), max_new_tokens=args.max_new_tokens, sampling=sampling)
                pending[request_id] = _BatchSample(prompt, text, tokens.shape[1], repeat, sampling, [])
            if not worker.has_work:
                break
            failed = []
            step_failure = None
            try:
                events = worker.step()
            except Exception as exc:
                step_failure = exc
                events = worker.drain_events()
            for event in events:
                sample = pending[event.request_id]
                label = f"{sample.prompt.id} {backend} repeat={sample.repeat + 1}"
                if event.token_id is not None:
                    sample.ids.append(event.token_id)
                    if len(sample.ids) % 2048 == 0:
                        print(f"{label} progress={len(sample.ids)}/{args.max_new_tokens} tokens", flush=True)
                if event.finish_reason is None:
                    continue
                del pending[event.request_id]
                if event.finish_reason not in ("eos", "length") or event.metrics is None:
                    failed.append(f"{label} ended with {event.finish_reason}")
                    continue
                stats = event.metrics
                metrics = {
                    "prompt_tokens": sample.prompt_length, "generated_tokens": len(sample.ids),
                    "stopped_on_eos": event.finish_reason == "eos", "ttft_ms": stats.ttft_ms,
                    "tpot_ms": stats.tpot_ms, "peak_incremental_cuda_bytes": None,
                    "thought_decode_tokens": {thought.name.lower(): count for thought, count in stats.thought_tokens.items()},
                    **asdict(stats.cache),
                }
                if sparsity_window is not None:
                    metrics["sparsity_history_bytes"] = stats.sparsity_history_bytes
                yield sample, metrics
            if step_failure is not None:
                raise step_failure
            if failed:
                raise RuntimeError("; ".join(failed))
        if pending:
            raise RuntimeError("the worker retired before reporting every pending generation")
    finally:
        worker.close()
        arena.trim()


def _benchmark(args, model, tokenizer, metadata: dict, prompts: list[Prompt], device: torch.device,
               checkpoint: Path | None = None) -> dict:
    match_answer, matcher_name = _answer_matcher(args.answer_matching)
    calibration_settings = None
    sparsity_window = None
    if args.policy is None:
        policy = ThoughtPolicy(tuple(args.layers), *args.thresholds)
    else:
        saved = json.loads(args.policy.read_text(encoding="utf-8"))
        policy = ThoughtPolicy(**saved["policy"])
        calibration_settings = saved.get("settings")
        if calibration_settings is not None:
            sparsity_window = calibration_settings.get("sparsity_window")
            metric = calibration_settings.get("metric")
            recent_metric = isinstance(metric, str) and metric.startswith("rowwise_1pct_recent_")
            if sparsity_window is not None or recent_metric:
                if (type(sparsity_window) is not int or sparsity_window < 2
                        or metric != f"rowwise_1pct_recent_{sparsity_window}"):
                    raise ValueError("recent-key policies require a row-wise metric with the same window size")
    if args.packed_refresh and (sparsity_window is None or "triton" not in args.backend):
        raise ValueError("--packed-refresh requires a recent-key policy and the Triton backend")
    refresh = args.refresh_period
    if refresh is None:
        refresh = (calibration_settings or {}).get("refresh_period", ThinKVConfig.refresh_period)
    config = ThinKVConfig(policy, budget=args.budget, refresh_period=refresh,
                          group_size=args.group_size, retention=tuple(args.retention),
                          reasoning_format=Format(args.reasoning_format), components=args.components,
                          transition_format=Format(args.transition_format), initial_reasoning=args.initial_reasoning,
                          recent_window=args.recent_window, prefill_last_resort=args.prefill_last_resort,
                          prefill_full_precision=getattr(args, "prompt_precision", "quantized") == "source",
                          eviction_policy=getattr(args, "eviction_policy", ThinKVConfig.eviction_policy),
                          adaptive_max_budget=4 * args.budget if getattr(args, "adaptive_budget", False) else None)
    backends = tuple(dict.fromkeys(("native", *args.backend)))
    batch_backends = tuple(kind for kind in backends if args.batch_size > 1 and kind in ("paged", "triton"))
    solo_backends = tuple(kind for kind in backends if kind not in batch_backends)
    compression = asdict(config)
    if config.adaptive_max_budget is None:
        del compression["adaptive_max_budget"]
    if config.components is Components.BOTH:
        del compression["components"]  # Preserve the settings of existing full-algorithm checkpoints.
    if config.transition_format is Format.TERNARY:
        del compression["transition_format"]
    if not config.initial_reasoning:
        del compression["initial_reasoning"]
    if not config.recent_window:
        del compression["recent_window"]
    if not config.prefill_last_resort:
        del compression["prefill_last_resort"]
    if not config.prefill_full_precision:
        del compression["prefill_full_precision"]
    settings = {**metadata, "compression": compression,
                "policy_source": str(args.policy) if args.policy else "manual",
                "calibration_settings": calibration_settings, "teacher_forced": args.teacher_forced,
                "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
                "page_size": args.page_size, "arena_chunk_groups": args.arena_chunk_groups,
                "repeats": args.repeats, "warmup_tokens": args.warmup_tokens, "backends": backends,
                "prompt_set_sha256": _prompt_digest(prompts)}
    if matcher_name != "exact":
        settings["answer_matching"] = matcher_name
    if args.trace_refresh:
        settings["trace_refresh"] = True
    if args.device_placement:
        settings["device_placement"] = True
    if args.packed_refresh:
        settings["packed_refresh"] = True
    if batch_backends:
        settings["continuous_batching"] = {"version": 1, "max_requests": args.batch_size, "order": "repeat_major",
                                          "arena_chunk_groups": args.arena_chunk_groups or 8}
    settings["tbe_representative_ties"] = REPRESENTATIVE_TIE_RULE
    if sparsity_window is not None:
        settings["sparsity_window"] = sparsity_window
    rows = []
    if checkpoint is not None and args.resume:
        saved_report = json.loads(checkpoint.read_text(encoding="utf-8"))
        saved_settings = saved_report["settings"]
        saved_compression = saved_settings["compression"]
        archived_config = ThinKVConfig.from_dict(saved_compression, archived=True)
        saved_compression.pop("transition_annealing", None)
        saved_compression["eviction_policy"] = archived_config.eviction_policy.value
        saved_repeats = saved_settings["repeats"]
        if saved_repeats > args.repeats or {**saved_settings, "repeats": args.repeats} != json.loads(json.dumps(settings)):
            raise ValueError("benchmark checkpoint settings or prompt manifest differ from this run")
        rows.extend(saved_report["runs"])
    expected = {(prompt.id, repeat + 1, backend) for prompt in prompts
                for repeat in range(args.repeats) for backend in backends}
    completed = {(row["id"], row["repeat"], row["backend"]) for row in rows}
    if not completed <= expected or len(rows) != len(completed):
        raise ValueError("benchmark checkpoint contains duplicate or unexpected rows")

    def report():
        return {"settings": settings, "complete": completed == expected, "summary": _summary(rows), "runs": rows}

    if completed == expected:
        return report()

    def save(prompt, backend, repeat, sampling, rendered, ids, metrics, expected_ids=None):
        response = tokenizer.decode(ids, skip_special_tokens=True) if expected_ids is None else None
        raw_response = tokenizer.decode(ids, skip_special_tokens=False) if expected_ids is None else None
        answer, closed = _final_answer(rendered, raw_response) if raw_response is not None else (None, None)
        correct = None if prompt.answer is None or expected_ids is not None else (
            answer is not None and match_answer(prompt.answer, answer)
        )
        matches = sum(a == b for a, b in zip(ids, expected_ids)) if expected_ids is not None else None
        rows.append(dict(id=prompt.id, backend=backend, repeat=repeat + 1, answer=answer,
                         expected=prompt.answer, correct=correct, text=response,
                         reasoning_closed=closed, generated_ids=ids,
                         sample_seed=sampling.seed if sampling is not None else None,
                         native_token_matches=matches, **metrics))
        completed.add((prompt.id, repeat + 1, backend))
        if checkpoint is not None:
            _write_json(checkpoint, report())
        print(f"{prompt.id} {backend} repeat={repeat + 1} tokens={len(ids)}", flush=True)

    def session(backend):
        if backend == "native":
            return _Native(model)
        return TransformersThinKV(model, config, page_size=None if backend == "reference" else args.page_size,
                                  paged_attention="triton" if backend == "triton" else "torch",
                                  arena_chunk_groups=args.arena_chunk_groups if backend != "reference" else None,
                                  sparsity_window=sparsity_window,
                                  device_placement=args.device_placement and backend != "reference",
                                  packed_refresh=args.packed_refresh and backend == "triton")

    if args.warmup_tokens:
        tokens = _encode(tokenizer, prompts[0].text, device, args.raw_prompt)
        for backend in solo_backends:
            _generate(session(backend), tokens, args.warmup_tokens, set())

    eos = _eos(model)
    for prompt in prompts:
        if all((prompt.id, repeat + 1, backend) in completed
               for repeat in range(args.repeats) for backend in solo_backends):
            continue
        rendered, use_chat = _render(tokenizer, prompt.text, args.raw_prompt)
        tokens = tokenizer(rendered, add_special_tokens=not use_chat, return_tensors="pt").input_ids.to(device)
        forced = None
        expected_ids = None
        if args.teacher_forced:
            expected_ids, _ = _generate(_Native(model), tokens, args.max_new_tokens, eos)
            forced = torch.tensor([expected_ids], device=device)
        for repeat in range(args.repeats):
            sampling = _sample_settings(args, prompt, repeat)
            for backend in solo_backends:
                key = prompt.id, repeat + 1, backend
                if key in completed:
                    continue
                limit = args.max_new_tokens if forced is None else forced.shape[1]
                label = f"{prompt.id} {backend} repeat={repeat + 1}"
                ids, metrics = _generate(session(backend), tokens, limit, eos, forced, sampling,
                                         args.trace_refresh, label)
                save(prompt, backend, repeat, sampling, rendered, ids, metrics, expected_ids)
    for backend in batch_backends:
        with closing(_batched_generations(args, model, tokenizer, prompts, backend, completed, config,
                                          sparsity_window)) as generations:
            for sample, metrics in generations:
                save(sample.prompt, backend, sample.repeat, sample.sampling, sample.rendered, sample.ids, metrics)
    return report()


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command in ("calibrate", "fit-calibration") and args.bandwidth is not None:
        if not math.isfinite(args.bandwidth) or args.bandwidth <= 0:
            parser.error("--bandwidth must be finite and positive")
    if args.command == "calibrate" and args.sparsity_window == 1:
        parser.error("--sparsity-window must be at least two keys")
    if args.command == "fit-calibration":
        if any(args.output.resolve() == path.resolve() for path in args.traces):
            parser.error("use a new output path for the calibration policy")
        try:
            _write_json(args.output, _fit_archived_calibration(args))
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        print(f"Wrote {args.output}", flush=True)
        return
    if args.command == "quality-report":
        if any(args.output.resolve() == path.resolve() for path in args.reports):
            parser.error("use an output path distinct from the generation reports")
        try:
            _write_json(args.output, summarize_quality(args.reports, args.backend, allow_partial=args.allow_partial))
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        print(f"Wrote {args.output}", flush=True)
        return
    device = torch.device(args.device)
    inputs = [path.resolve() for path in (args.prompts, args.aime_subset, getattr(args, "policy", None)) if path]
    if args.aime_subset is not None:
        inputs.extend(path.resolve() for path in args.aime_subset.glob("problems/*.tex"))
        inputs.append((args.aime_subset / "answers.csv").resolve())
    outputs = [path.resolve() for path in (args.output, getattr(args, "trace_output", None)) if path]
    if len(outputs) != len(set(outputs)) or set(inputs).intersection(outputs):
        parser.error("inputs and outputs must use distinct paths")
    if args.offset < 0:
        parser.error("--offset must be nonnegative")
    if args.command == "benchmark":
        if args.output.exists() != args.resume:
            parser.error("use a new output path, or pass --resume with an existing benchmark report")
        if (not math.isfinite(args.temperature) or args.temperature < 0 or not 0 < args.top_p <= 1
                or (args.teacher_forced and args.temperature != 0)):
            parser.error("use nonnegative finite temperature and 0 < top-p <= 1. Teacher forcing uses greedy decoding")
        if args.policy is None and not args.layers:
            parser.error("manual thresholds require --layers")
        if args.policy is not None and args.layers is not None:
            parser.error("omit --layers when using --policy")
        if "triton" in args.backend and device.type != "cuda":
            parser.error("the Triton backend requires a CUDA device")
        if args.device_placement and all(backend == "reference" for backend in args.backend):
            parser.error("--device-placement requires a paged backend")
        if args.packed_refresh and (args.policy is None or "triton" not in args.backend):
            parser.error("--packed-refresh requires a recent-key policy and the Triton backend")
        if args.warmup_tokens < 0:
            parser.error("--warmup-tokens must be nonnegative")
        if args.gpu_resident_layers is not None and (device.type != "cuda" or args.gpu_resident_layers < 0):
            parser.error("--gpu-resident-layers requires CUDA and a nonnegative layer count")
        if args.batch_size > 1 and (args.teacher_forced or args.trace_refresh
                                    or all(backend == "reference" for backend in args.backend)):
            parser.error("--batch-size above one requires sampled or greedy paged generation without refresh tracing")
        if args.answer_matching == "math":
            try:
                _answer_matcher("math")
            except ImportError:
                parser.error("install thinkv[math] to use symbolic answer matching")
    try:
        from transformers import AutoTokenizer, __version__ as transformers_version
    except ImportError as exc:
        parser.error(f"install thinkv[transformers] for this command ({exc})")
    prompts = read_jsonl(args.prompts) if args.prompts else read_aime(args.aime_subset)
    end = None if args.limit is None else args.offset + args.limit
    prompts = prompts[args.offset:end]
    if not prompts:
        parser.error("no eligible prompts")
    gpu_resident_layers = getattr(args, "gpu_resident_layers", None)
    try:
        model, placement = _load_inference_model(args.model, device, getattr(torch, args.dtype),
                                                gpu_resident_layers=gpu_resident_layers)
    except ImportError as exc:
        extra = "offload" if gpu_resident_layers is not None else "transformers"
        parser.error(f"install thinkv[{extra}] for this command ({exc})")
    except ValueError as exc:
        parser.error(str(exc))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    metadata = {"model": args.model, "device": str(device), "dtype": args.dtype,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "torch": torch.__version__, "transformers": transformers_version,
                "raw_prompt": args.raw_prompt, "decoding": "sampled" if getattr(args, "temperature", 0) else "greedy",
                "max_new_tokens": args.max_new_tokens, "dataset": str(args.prompts or args.aime_subset),
                "prompt_ids": [prompt.id for prompt in prompts]}
    if placement is not None:
        metadata["weight_placement"] = placement
    if args.command == "benchmark":
        output = _benchmark(args, model, tokenizer, metadata, prompts, device, args.output)
    else:
        if args.sparsity_window is not None:
            metadata.update(sparsity_window=args.sparsity_window, metric=f"rowwise_1pct_recent_{args.sparsity_window}")
        collector = TransformersThinKV(model, ThinKVConfig(ThoughtPolicy((0,), .3, .7)))
        def traces():
            for prompt in prompts:
                tokens = _encode(tokenizer, prompt.text, device, args.raw_prompt)
                ids, _ = _generate(_Native(model), tokens, args.max_new_tokens, _eos(model))
                # The last emitted token hasn't been processed to predict another token.
                ids = ids[:-1]
                if len(ids) < 3:
                    raise ValueError(f"{prompt.id} produced only {len(ids)} calibration steps, need at least 3")
                print(f"Calibration trace {prompt.id} decode_steps={len(ids)}", flush=True)
                yield collector.calibration_trace(tokens, torch.tensor([ids], device=device),
                                                   chunk_size=args.replay_chunk_size,
                                                   sparsity_window=args.sparsity_window)
        try:
            evidence = traces()
            if args.trace_output is not None:
                evidence = list(evidence)
                args.trace_output.parent.mkdir(parents=True, exist_ok=True)
                with args.trace_output.open("wb") as destination:
                    np.savez_compressed(destination, metadata=json.dumps({**metadata,
                                        "replay_chunk_size": args.replay_chunk_size,
                                        "prompt_set_sha256": _prompt_digest(prompts)}),
                                        **{f"trace_{i}": trace for i, trace in enumerate(evidence)})
            policy = calibrate(evidence, layer_count=args.layer_count, bandwidth=args.bandwidth,
                               prominence=args.prominence)
        except ValueError as exc:
            parser.error(str(exc))
        output = {"policy": asdict(policy), "settings": {**metadata, "layer_count": args.layer_count,
                    "bandwidth": args.bandwidth, "prominence": args.prominence,
                    "replay_chunk_size": args.replay_chunk_size}}
    _write_json(args.output, output)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

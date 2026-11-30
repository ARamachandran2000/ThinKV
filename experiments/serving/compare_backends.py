"""Measure vLLM FullKV and ThinKV accuracy and serving at matched concurrency."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import torch

from thinkv import Components, EvictionPolicy, ThinKVConfig, ThoughtPolicy
from thinkv.evaluation import (_answer_matcher, _encode, _final_answer, _positive, _prompt_digest,
                              _render, _write_json, read_aime, read_jsonl)


BACKENDS = ("fullkv", "thinkv")


def measure(engine, cohort, prompts, settings, tokens, *, progress=None, cache_trace=None):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    fixed = settings.get("fixed_length", True)
    eos = set(settings.get("eos_token_ids", ()))
    rows = {str(index): {**prompt, "generated_tokens": 0} for index, prompt in enumerate(cohort["prompts"])}
    if not fixed:
        for row in rows.values():
            row["generated_ids"] = []
    params = {key: SamplingParams(n=1, temperature=settings["temperature"], top_p=settings["top_p"],
                                  seed=row["seed"], max_tokens=tokens, ignore_eos=fixed, stop_token_ids=sorted(eos),
                                  detokenize=False, output_kind=RequestOutputKind.DELTA)
              for key, row in rows.items()}
    steps, full_steps = 0, 0
    start = perf_counter()
    for key, row in rows.items():
        engine.add_request(key, {"prompt_token_ids": prompts[row["id"]]}, params[key])
    while engine.has_unfinished_requests():
        events = engine.step()
        elapsed = perf_counter() - start
        steps += 1
        emitted = set()
        finished = False
        for output in events:
            row = rows[output.request_id]
            completion, = output.outputs
            count = len(completion.token_ids)
            if count and not row["generated_tokens"]:
                row.update(first_token_ms=elapsed * 1000, first_token_step=steps)
            row["generated_tokens"] += count
            if not fixed:
                row["generated_ids"].extend(completion.token_ids)
            if count == 1:
                emitted.add(output.request_id)
            if output.finished:
                finished = True
                capped = completion.finish_reason == "length" and row["generated_tokens"] == tokens
                stopped = (not fixed and completion.finish_reason == "stop" and bool(row["generated_ids"])
                           and row["generated_ids"][-1] in eos)
                if not (capped or stopped):
                    raise RuntimeError(f"{row['id']} produced {row['generated_tokens']} of {tokens} tokens "
                                       f"and stopped with {completion.finish_reason!r}: {completion.stop_reason}")
                if not fixed:
                    row["stopped_on_eos"] = stopped
                row.update(latency_ms=elapsed * 1000, finish_step=steps)
        full_steps += emitted == rows.keys()
        if cache_trace is not None:
            interval, collect = cache_trace
            if steps >= 2 and (steps - 2) % interval == 0:
                collect(steps, rows)
        if progress is not None and (finished or steps == 1 or steps % 2048 == 0):
            progress(steps, rows.values())
    if any("finish_step" not in row for row in rows.values()):
        raise RuntimeError("vLLM retired a cohort without returning all final responses")
    elapsed = max(row["latency_ms"] for row in rows.values()) / 1000
    return {"seconds": elapsed, "engine_steps": steps, "full_batch_steps": full_steps,
            "strict_iso_batch": steps == full_steps == tokens,
            "requests_per_second": len(rows) / elapsed,
            "output_tokens_per_second": sum(row["generated_tokens"] for row in rows.values()) / elapsed,
            "mean_latency_ms": mean(row["latency_ms"] for row in rows.values()),
            "mean_first_token_ms": mean(row["first_token_ms"] for row in rows.values()),
            "requests": list(rows.values())}


def summarize(report):
    summary = {}
    for size in report["settings"]["batch_sizes"]:
        results = {}
        for backend in BACKENDS:
            rows = [row for row in report["runs"] if (row["backend"], row["batch_size"]) == (backend, size)]
            if rows:
                keys = ("requests_per_second", "output_tokens_per_second", "mean_latency_ms", "mean_first_token_ms")
                results[backend] = {key: mean(row[key] for row in rows) for key in keys}
                results[backend].update(runs=len(rows), strict_iso_batch_runs=sum(row["strict_iso_batch"] for row in rows))
                requests = [request for row in rows for request in row["requests"]]
                intervals = [(r["latency_ms"] - r["first_token_ms"]) / (r["generated_tokens"] - 1)
                             for r in requests if r["generated_tokens"] > 1]
                if intervals:
                    results[backend]["mean_tpot_ms"] = mean(intervals)
                if not report["settings"].get("fixed_length", True):
                    scored = [r for r in requests if r["correct"] is not None]
                    correct = sum(r["correct"] for r in scored)
                    results[backend].update(correct=correct, scored=len(scored),
                                            accuracy=correct / len(scored) if scored else None,
                                            eos_stops=sum(r["stopped_on_eos"] for r in requests),
                                            length_stops=sum(not r["stopped_on_eos"] for r in requests))
        fixed = report["settings"].get("fixed_length", True)
        if all(results.get(backend, {}).get("strict_iso_batch_runs" if fixed else "runs") == report["settings"]["repeats"]
               for backend in BACKENDS):
            results["requests_per_second_ratio"] = results["thinkv"]["requests_per_second"] / results["fullkv"]["requests_per_second"]
            results["latency_ratio"] = results["thinkv"]["mean_latency_ms"] / results["fullkv"]["mean_latency_ms"]
            fullkv_tpot = results["fullkv"].get("mean_tpot_ms", 0)
            if fullkv_tpot > 0 and "mean_tpot_ms" in results["thinkv"]:
                results["tpot_ratio"] = results["thinkv"]["mean_tpot_ms"] / fullkv_tpot
        summary[str(size)] = results
    return summary


def run_backend(backend, prompts, answers, output):
    # Explicit stepping submits the entire cohort before either engine runs.
    # A fresh process for each backend releases model and cache allocations between runs.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, __version__ as vllm_version

    report = json.loads(output.read_text())
    settings = report["settings"]
    completed = {(row["backend"], row["batch_size"], row["repeat"]) for row in report["runs"]}
    pending = [case for case in report["cohorts"] if (backend, case["batch_size"], case["repeat"]) not in completed]
    if not pending:
        return
    environment = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "vllm": vllm_version}
    if report.setdefault("environment", environment) != environment:
        raise ValueError("the report uses a different GPU model or software environment")
    if backend == "fullkv":
        options = {"gpu_memory_utilization": settings["fullkv_gpu_memory_utilization"]}
        if settings["fullkv_cache_mib"] is not None:
            options["kv_cache_memory_bytes"] = settings["fullkv_cache_mib"] * 1024**2
    else:
        thinkv = settings["thinkv"].copy()
        thinkv.setdefault("fused_kv_decode", False)
        compression = thinkv["compression"].copy()
        compression.setdefault("initial_reasoning", False)
        compression.setdefault("recent_window", 0)
        compression.setdefault("prefill_last_resort", False)
        thinkv["compression"] = asdict(ThinKVConfig.from_dict(compression, archived=True))
        options = {"worker_cls": "thinkv.vllm_worker.ThinKVVllmWorker",
                   "scheduler_cls": "thinkv.vllm_worker.ThinKVScheduler",
                   "additional_config": {"thinkv": thinkv},
                   "compilation_config": {"mode": 0, "cudagraph_mode": "NONE"}}
    eager = settings.get("enforce_eager", True)
    fixed = settings.get("fixed_length", True)
    if not fixed:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(settings["model"])
        match, matcher = _answer_matcher(settings["answer_matching"])
        if report.setdefault("answer_matcher", matcher) != matcher:
            raise ValueError("the report uses a different answer scorer")

        def score(request):
            if "correct" in request:
                return
            prompt, expected = answers[request["id"]]
            response = tokenizer.decode(request["generated_ids"], skip_special_tokens=False)
            answer, closed = _final_answer(prompt, response)
            request.update(answer=answer, expected=expected, reasoning_closed=closed,
                           correct=(answer is not None and match(expected, answer)) if expected is not None else None)
    llm = LLM(model=settings["model"], dtype="bfloat16", skip_tokenizer_init=True, enforce_eager=eager,
              generation_config="vllm",
              enable_prefix_caching=False, enable_chunked_prefill=False, async_scheduling=False,
              max_model_len=settings["max_model_len"], max_num_batched_tokens=settings["max_num_batched_tokens"],
              max_num_seqs=max(settings["batch_sizes"]), stream_interval=1, **options)
    engine = llm.llm_engine
    try:
        scheduler = engine.engine_core.engine_core.scheduler
        if scheduler.max_num_scheduled_tokens < settings["max_num_batched_tokens"]:
            raise RuntimeError("vLLM reduced the effective token budget below the requested batch size")
        cache_config = engine.vllm_config.cache_config
        report.setdefault("engines", {})[backend] = {
            "max_num_scheduled_tokens": scheduler.max_num_scheduled_tokens,
            "native_kv_blocks": cache_config.num_gpu_blocks if backend == "fullkv" else None,
            "native_block_size": cache_config.effective_attention_block_size if backend == "fullkv" else None,
        }
        warmed = set()
        warmup_cases = {case["batch_size"]: case for case in report["cohorts"] if case["repeat"] == 1}
        for case in pending:
            size = case["batch_size"]
            if settings["warmup_tokens"] and size not in warmed:
                measure(engine, warmup_cases[size], prompts, settings, settings["warmup_tokens"])
                engine.step()
                warmed.add(size)
            graph_before = llm.collective_rpc("thinkv_graph_usage")[0] if backend == "thinkv" and not eager else None
            controller_before = (llm.collective_rpc("thinkv_controller_usage")[0]
                                 if backend == "thinkv" and settings["thinkv"].get("gpu_controller") else None)
            trace_rows = []

            def collect_cache_trace(steps, requests):
                snapshots = llm.collective_rpc("thinkv_cache_diagnostics")[0]
                by_prompt = {}
                for internal_id, stats in snapshots.items():
                    key = internal_id.split("-", 1)[0]
                    if key in requests:
                        by_prompt[requests[key]["id"]] = stats
                trace_rows.append({"step": steps, "requests": by_prompt})

            def record_progress(steps, requests):
                rows = []
                for request in requests:
                    if "finish_step" in request:
                        if not fixed:
                            score(request)
                        rows.append(request)
                    else:
                        rows.append({key: request[key] for key in ("id", "generated_tokens")})
                live = {"backend": backend, "batch_size": size, "repeat": case["repeat"],
                        "engine_steps": steps, "requests": rows}
                if trace_rows:
                    live["cache_trace"] = trace_rows
                if controller_before is not None:
                    live["controller_decode_steps"] = (llm.collective_rpc("thinkv_controller_usage")[0]["steps"]
                                                       - controller_before["steps"])
                report["in_progress"] = live
                _write_json(output, report)
                print(f"{backend} batch={size} step={steps} finished="
                      f"{sum('finish_step' in row for row in rows)}/{size} "
                      + " ".join(f"{row['id']}={row['generated_tokens']}" for row in rows), flush=True)

            interval = settings.get("cache_trace_interval") if backend == "thinkv" else None
            result = measure(engine, case, prompts, settings, settings["decode_tokens"],
                             progress=record_progress if settings.get("progress") else None,
                             cache_trace=(interval, collect_cache_trace) if interval else None)
            if trace_rows:
                result["cache_trace"] = trace_rows
            engine.step()
            if not fixed:
                for request in result["requests"]:
                    score(request)
            if backend == "thinkv":
                result["retired_arena"] = llm.collective_rpc("thinkv_usage")[0]
                usage = result["retired_arena"]
                if usage["requests"] or usage["arena"]["leased_cells"]:
                    raise RuntimeError("ThinKV leaked cache leases after the timed cohort")
                if graph_before is not None:
                    graph_after = llm.collective_rpc("thinkv_graph_usage")[0]
                    result["cuda_graphs"] = {"before": graph_before, "after": graph_after,
                                             "timed_captures": graph_after["captures"] - graph_before["captures"],
                                             "timed_replays": graph_after["replays"] - graph_before["replays"]}
                if controller_before is not None:
                    controller_after = llm.collective_rpc("thinkv_controller_usage")[0]
                    result["gpu_controller"] = {"decode_steps": controller_after["steps"] - controller_before["steps"],
                                                "decode_tokens": controller_after["tokens"] - controller_before["tokens"],
                                                "fused_steps": controller_after["fused_steps"] - controller_before["fused_steps"],
                                                "reserved_bytes": controller_after["reserved_bytes"]}
            report.pop("in_progress", None)
            report["runs"].append({"backend": backend, "batch_size": size, "repeat": case["repeat"], **result})
            report["summary"] = summarize(report)
            report["complete"] = len(report["runs"]) == len(report["cohorts"]) * len(settings.get("backends", BACKENDS))
            _write_json(output, report)
            print(f"{backend} batch={size} repeat={case['repeat']} "
                  f"requests/s={result['requests_per_second']:.3f} full_steps={result['full_batch_steps']}/"
                  f"{result['engine_steps']}", flush=True)
    finally:
        engine.engine_core.shutdown()


def main():
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig, __version__ as transformers_version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--prompts", type=Path)
    sources.add_argument("--aime-subset", type=Path)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--batch-sizes", nargs="+", type=_positive, default=(1, 4, 8))
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=BACKENDS)
    parser.add_argument("--progress", action="store_true", help="save completed answers and live token counts within each cohort")
    parser.add_argument("--cache-trace-interval", type=_positive, help="sample ThinKV thought counts and retention every N steps")
    parser.add_argument("--repeats", type=_positive, default=3)
    parser.add_argument("--max-new-tokens", dest="decode_tokens", type=_positive,
                        help="generation cap (default: 32768 with EOS)")
    parser.add_argument("--fixed-length", action="store_true", help="explicit fixed-work throughput control")
    parser.add_argument("--eager", action="store_true", help="disable CUDA graph replay for both engines")
    parser.add_argument("--graph-max-batch-size", type=_positive, help="ThinKV's largest captured decode batch (default: 8)")
    parser.add_argument("--decode-backend", choices=("auto", "paged", "graph", "tensor-core"), default="auto",
                        help="override automatic selection of the ThinKV CUDA decode path")
    parser.add_argument("--answer-matching", choices=("exact", "math"), default="exact")
    parser.add_argument("--warmup-tokens", type=int, default=160)
    parser.add_argument("--budget", type=_positive, default=ThinKVConfig.budget)
    parser.add_argument("--adaptive-budget", action=argparse.BooleanOptionalAction, default=False,
                        help="allow history to grow up to four times the base budget")
    parser.add_argument("--recent-window", type=int, default=ThinKVConfig.recent_window)
    parser.add_argument("--transition-format", choices=("ternary", "quinary", "nvfp4"),
                        default=ThinKVConfig.transition_format.value)
    parser.add_argument("--reasoning-format", choices=("nvfp4", "fp8"), default=ThinKVConfig.reasoning_format.value)
    parser.add_argument("--components", choices=[part.value for part in Components], default=ThinKVConfig.components.value)
    parser.add_argument("--initial-reasoning", action=argparse.BooleanOptionalAction, default=True, help=argparse.SUPPRESS)
    parser.add_argument("--prefill-last-resort", action=argparse.BooleanOptionalAction, default=True, help=argparse.SUPPRESS)
    parser.add_argument("--prompt-precision", choices=("quantized", "source"), default="quantized")
    parser.add_argument("--eviction-policy", choices=[mode.value for mode in EvictionPolicy],
                        default=ThinKVConfig.eviction_policy.value,
                        help="use budget-driven eviction or reproduce transition-triggered eviction")
    parser.add_argument("--fullkv-cache-mib", type=_positive, help="set native KV size instead of profiling GPU memory")
    parser.add_argument("--fullkv-gpu-memory-utilization", type=float, default=.5,
                        help="fraction of GPU memory that stock vLLM requires to be free at startup")
    parser.add_argument("--gpu-execution", choices=("exclusive", "other-processes-suspended", "shared"),
                        help="record GPU access conditions for the timed benchmark")
    parser.add_argument("--packed-refresh", action="store_true")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.decode_tokens = args.decode_tokens or (1280 if args.fixed_length else 32768)
    if args.fixed_length and args.fullkv_cache_mib is None:
        args.fullkv_cache_mib = 2048
    if args.warmup_tokens < 0 or not math.isfinite(args.temperature) or args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("use nonnegative warmup and temperature, and top-p in (0, 1]")
    if not 0 < args.fullkv_gpu_memory_utilization <= 1:
        parser.error("FullKV GPU memory utilization must be in (0, 1]")
    source = args.prompts or args.aime_subset
    if args.output.resolve() in (source.resolve(), args.policy.resolve()):
        parser.error("use an output path distinct from the prompt source and policy")
    records = read_jsonl(args.prompts) if args.prompts else read_aime(args.aime_subset)
    sizes = sorted(set(args.batch_sizes))
    if sizes[-1] > len(records):
        parser.error("the largest batch needs at least that many distinct prompts")
    saved = json.loads(args.policy.read_text())
    policy_settings = saved.get("settings") or {}
    window = policy_settings.get("sparsity_window")
    if window is not None and policy_settings.get("metric") != f"rowwise_1pct_recent_{window}":
        parser.error("recent-key policies require a row-wise metric with the same window size")
    if args.packed_refresh and window is None:
        parser.error("packed refresh requires a recent-key policy")
    config = ThinKVConfig(ThoughtPolicy(**saved["policy"]), budget=args.budget,
                          refresh_period=policy_settings.get("refresh_period", ThinKVConfig.refresh_period),
                          initial_reasoning=args.initial_reasoning, recent_window=args.recent_window,
                          prefill_last_resort=args.prefill_last_resort,
                          prefill_full_precision=args.prompt_precision == "source", eviction_policy=args.eviction_policy,
                          transition_format=args.transition_format,
                          reasoning_format=args.reasoning_format, components=args.components,
                          adaptive_max_budget=4 * args.budget if args.adaptive_budget else None)
    compression = asdict(config)
    if config.adaptive_max_budget is None:
        del compression["adaptive_max_budget"]
    if not config.initial_reasoning:
        del compression["initial_reasoning"]
    if not config.recent_window:
        del compression["recent_window"]
    if not config.prefill_last_resort:
        del compression["prefill_last_resort"]
    if not config.prefill_full_precision:
        del compression["prefill_full_precision"]
    thinkv = {"compression": compression, "sparsity_window": window,
              "device_placement": True, "packed_refresh": args.packed_refresh}
    if args.decode_backend != "paged":
        if not config.recent_window:
            parser.error("the GPU controller requires a protected recent window")
        thinkv["gpu_controller"] = True
        thinkv["fused_kv_decode"] = None if args.decode_backend == "auto" else args.decode_backend == "tensor-core"
    if args.graph_max_batch_size is not None:
        thinkv["graph_max_batch_size"] = args.graph_max_batch_size
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    eos = []
    if not args.fixed_length:
        try:
            generation = GenerationConfig.from_pretrained(args.model)
        except OSError:
            generation = GenerationConfig.from_model_config(AutoConfig.from_pretrained(args.model))
        eos = generation.eos_token_id if generation.eos_token_id is not None else tokenizer.eos_token_id
        if eos is None or eos == []:
            parser.error("the model must define at least one EOS token")
        eos = [eos] if isinstance(eos, int) else sorted(set(eos))
        _answer_matcher(args.answer_matching)
    rng = random.Random(args.seed)
    prompts = {}
    answers = {}
    cohorts = []
    for size in sizes:
        for repeat in range(1, args.repeats + 1):
            rows = []
            for prompt in rng.sample(records, size):
                if prompt.id not in prompts:
                    prompts[prompt.id] = _encode(tokenizer, prompt.text, torch.device("cpu"), False).flatten().tolist()
                    answers[prompt.id] = (_render(tokenizer, prompt.text, False)[0], prompt.answer)
                rows.append({"id": prompt.id, "prompt_tokens": len(prompts[prompt.id]), "seed": rng.randrange(2**31)})
            cohorts.append({"batch_size": size, "repeat": repeat, "prompts": rows})
    max_context = max(map(len, prompts.values())) + max(args.decode_tokens, args.warmup_tokens)
    max_batch_tokens = max(sum(row["prompt_tokens"] for row in case["prompts"]) for case in cohorts)
    token_hash = hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest()
    settings = {"model": args.model, "transformers": transformers_version, "dtype": "bfloat16",
                "prompt_source": str(source), "prompt_set_sha256": _prompt_digest(records),
                "rendered_tokens_sha256": token_hash, "policy_source": str(args.policy), "thinkv": thinkv,
                "batch_sizes": sizes, "repeats": args.repeats, "decode_tokens": args.decode_tokens,
                "warmup_tokens": args.warmup_tokens, "temperature": args.temperature, "top_p": args.top_p,
                "seed": args.seed, "fullkv_cache_mib": args.fullkv_cache_mib, "max_model_len": max_context,
                "fullkv_gpu_memory_utilization": args.fullkv_gpu_memory_utilization,
                "max_num_batched_tokens": max(max_context, max_batch_tokens),
                "execution": "in-process eager synchronous vLLM, prefill unchunked, prefix cache off, EOS ignored"}
    if not (args.fixed_length and args.eager):
        settings.update(fixed_length=args.fixed_length, enforce_eager=args.eager,
                        execution="in-process synchronous vLLM, prefill unchunked, prefix cache off")
    if not args.fixed_length:
        settings.update(eos_token_ids=eos, answer_matching=args.answer_matching)
    if args.gpu_execution is not None:
        settings["gpu_execution"] = args.gpu_execution
    backends = tuple(dict.fromkeys(args.backends))
    if backends != BACKENDS:
        settings["backends"] = backends
    if args.progress:
        settings["progress"] = True
    if args.cache_trace_interval:
        settings["cache_trace_interval"] = args.cache_trace_interval
    report = {"settings": settings, "cohorts": cohorts, "runs": [], "summary": {}, "complete": False}
    if args.resume:
        stored = json.loads(args.output.read_text())
        saved_compression = stored["settings"]["thinkv"]["compression"]
        archived_config = ThinKVConfig.from_dict(saved_compression, archived=True)
        saved_compression.pop("transition_annealing", None)
        saved_compression["eviction_policy"] = archived_config.eviction_policy.value
        if stored["settings"]["thinkv"].get("gpu_controller"):
            stored["settings"]["thinkv"].setdefault("fused_kv_decode", False)
        protocol = json.loads(json.dumps({"settings": settings, "cohorts": cohorts}))
        if any(stored[key] != value for key, value in protocol.items()):
            parser.error("the saved report uses a different benchmark protocol")
        present = [(row["backend"], row["batch_size"], row["repeat"]) for row in stored["runs"]]
        expected = {(backend, case["batch_size"], case["repeat"]) for backend in backends for case in cohorts}
        if len(set(present)) != len(present) or not set(present) <= expected:
            parser.error("the saved report has duplicate or unexpected runs")
    elif args.output.exists():
        parser.error("the output exists; use --resume or a new output path")
    else:
        _write_json(args.output, report)
    for backend in backends:
        process = multiprocessing.get_context("spawn").Process(target=run_backend,
                                                                args=(backend, prompts, answers, args.output))
        process.start()
        try:
            process.join()
        except KeyboardInterrupt:
            if process.is_alive():
                process.terminate()
            process.join()
            raise
        if process.exitcode:
            parser.exit(1, f"{backend} benchmark exited with status {process.exitcode}; completed rows are saved\n")


if __name__ == "__main__":
    main()

"""Compare the ThinKV vLLM controller with and without fused KV decode."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer

from thinkv import ThinKVConfig
from thinkv.evaluation import (_answer_matcher, _encode, _final_answer, _positive, _prompt_digest,
                               _render, _write_json, read_jsonl)
from compare_backends import measure


def select_operator(wrapper, fused):
    worker = wrapper.worker
    if worker._requests:
        raise RuntimeError("drain the engine before switching the KV operator")
    worker._controller.fused_kv_decode = fused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path, help="compare_backends.py EOS report")
    parser.add_argument("--ids", required=True, nargs="+", help="prompt IDs to run as one cohort")
    parser.add_argument("--max-new-tokens", dest="tokens", required=True, type=_positive,
                        help="generation cap with EOS enabled")
    parser.add_argument("--warmup", type=_positive, default=256)
    parser.add_argument("--order", choices=("abba", "ab"), default="ab")
    parser.add_argument("--gpu-load", default="unspecified")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new report path")
    settings = json.loads(args.protocol.read_text())["settings"]
    if settings.get("fixed_length", True) or settings.get("enforce_eager", True):
        parser.error("the protocol must use EOS and CUDA graphs")
    records = {row.id: row for row in read_jsonl(Path(settings["prompt_source"]))}
    if set(args.ids) - records.keys() or len(set(args.ids)) != len(args.ids):
        parser.error("supply distinct prompt IDs from the protocol's prompt source")
    tokenizer = AutoTokenizer.from_pretrained(settings["model"])
    answers = {key: (_render(tokenizer, records[key].text, False)[0], records[key].answer) for key in args.ids}
    prompts = {key: _encode(tokenizer, records[key].text, torch.device("cpu"), False).flatten().tolist()
               for key in args.ids}
    thinkv = {**settings["thinkv"], "gpu_controller": True, "fused_kv_decode": True,
              "graph_max_batch_size": len(prompts)}
    compression = thinkv["compression"].copy()
    compression.setdefault("initial_reasoning", False)
    compression.setdefault("recent_window", 0)
    compression.setdefault("prefill_last_resort", False)
    thinkv["compression"] = asdict(ThinKVConfig.from_dict(compression, archived=True))
    cap = max(map(len, prompts.values())) + max(args.tokens, args.warmup)
    settings.update(thinkv=thinkv, decode_tokens=args.tokens, warmup_tokens=args.warmup,
                    max_model_len=cap, max_num_batched_tokens=max(cap, sum(map(len, prompts.values()))),
                    batch_sizes=[len(prompts)], repeats=2 if args.order == "abba" else 1,
                    prompt_set_sha256=_prompt_digest([records[key] for key in args.ids]),
                    rendered_tokens_sha256=hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest())
    case = {"prompts": [{"id": key, "seed": settings["seed"], "prompt_tokens": len(ids)}
                        for key, ids in prompts.items()]}
    match, matcher = _answer_matcher(settings["answer_matching"])
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, __version__ as vllm_version

    llm = LLM(model=settings["model"], dtype="bfloat16", skip_tokenizer_init=True, enforce_eager=False,
              generation_config="vllm", enable_prefix_caching=False, enable_chunked_prefill=False,
              async_scheduling=False, stream_interval=1, max_num_seqs=len(prompts),
              max_model_len=cap, max_num_batched_tokens=settings["max_num_batched_tokens"],
              worker_cls="thinkv.vllm_worker.ThinKVVllmWorker",
              scheduler_cls="thinkv.vllm_worker.ThinKVScheduler",
              additional_config={"thinkv": thinkv}, compilation_config={"mode": 0, "cudagraph_mode": "NONE"})
    engine = llm.llm_engine
    order = ["current", "fused", "fused", "current"] if args.order == "abba" else ["current", "fused"]
    report = {"gpu": torch.cuda.get_device_name(), "gpu_load": args.gpu_load,
              "torch": str(torch.__version__), "vllm": vllm_version,
              "protocol": str(args.protocol), "settings": settings, "cohort": case, "order": order,
              "answer_matcher": matcher, "runs": [], "complete": False}
    try:
        for enabled in (False, True):
            llm.collective_rpc(select_operator, args=(enabled,))
            measure(engine, case, prompts, settings, args.warmup)
            engine.step()
        baseline = {}
        for name in order:
            llm.collective_rpc(select_operator, args=(name == "fused",))
            before = llm.collective_rpc("thinkv_controller_usage")[0]
            graph_before = llm.collective_rpc("thinkv_graph_usage")[0]
            def progress(steps, requests):
                report["in_progress"] = {"operator": name, "engine_steps": steps, "requests": [
                    {key: row[key] for key in ("id", "generated_tokens", "finish_step", "stopped_on_eos") if key in row}
                    for row in requests
                ]}
                _write_json(args.output, report)

            run = measure(engine, case, prompts, settings, args.tokens, progress=progress)
            engine.step()
            after = llm.collective_rpc("thinkv_controller_usage")[0]
            graph_after = llm.collective_rpc("thinkv_graph_usage")[0]
            for row in run["requests"]:
                prompt, expected = answers[row["id"]]
                generated = row["generated_ids"]
                answer, _ = _final_answer(prompt, tokenizer.decode(generated, skip_special_tokens=False))
                correct = (answer is not None and match(expected, answer)) if expected is not None else None
                row.update(answer=answer, expected=expected, correct=correct)
                reference = baseline.setdefault(row["id"], generated)
                row["first_different_token"] = next(
                    (i + 1 for i, (a, b) in enumerate(zip(reference, generated)) if a != b),
                    min(len(reference), len(generated)) + 1 if len(reference) != len(generated) else None,
                )
            run.update(operator=name, controller_steps=after["steps"] - before["steps"],
                       fused_steps=after["fused_steps"] - before["fused_steps"],
                       graph_captures=graph_after["captures"] - graph_before["captures"],
                       graph_replays=graph_after["replays"] - graph_before["replays"])
            report["runs"].append(run)
            report.pop("in_progress", None)
            report["complete"] = len(report["runs"]) == len(order)
            _write_json(args.output, report)
            print(name, f"{run['output_tokens_per_second']:.2f} tok/s", [
                (r["id"], r["generated_tokens"], r["stopped_on_eos"], r["correct"], r["first_different_token"])
                for r in run["requests"]
            ], flush=True)
    finally:
        engine.engine_core.shutdown()


if __name__ == "__main__":
    main()

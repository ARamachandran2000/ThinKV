"""Exercise sampled generation with staggered arrivals on one L40S worker."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch

from thinkv import PackedArena, ThinKVConfig, ThoughtPolicy
from thinkv.evaluation import _encode, _write_json, read_jsonl
from thinkv.sampling import Sampling
from thinkv.serving import ThinKVWorker


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prompts", type=Path, default=Path("experiments/prompts/smoke.jsonl"))
    parser.add_argument("--policy", type=Path, default=Path("configs/policies/deepseek-r1-distill-llama-8b.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    arrivals = (0, 8, 16, 24)
    generation_limits = (136, 137, 138, 139)
    cancel_index, cancel_tick = 3, 32
    records = read_jsonl(args.prompts)[:len(arrivals)]
    if device.type != "cuda" or len(records) != len(arrivals):
        parser.error("the fixture needs four prompts and a CUDA device")
    policy_report = json.loads(args.policy.read_text())
    config = ThinKVConfig(ThoughtPolicy(**policy_report["policy"]), budget=1024)
    window = policy_report["settings"]["sparsity_window"]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [_encode(tokenizer, row.text, torch.device("cpu"), False) for row in records]
    arena = PackedArena(device, max_bytes=128 * 1024**2)
    worker = ThinKVWorker(model, config, max_batch_size=4, arena=arena, paged_attention="triton",
                          sparsity_window=window, device_placement=True)
    active_ids = []
    runs = {}
    timings = []
    max_leased = 0
    torch.cuda.synchronize(device)
    start = perf_counter()
    try:
        for tick in range(max(arrivals) + max(generation_limits) + 1):
            if tick in arrivals:
                index = arrivals.index(tick)
                sampling = Sampling(.6, .95, 42 + index)
                request_id = worker.submit(prompts[index], max_new_tokens=generation_limits[index], sampling=sampling)
                active_ids.append(request_id)
                runs[request_id] = {"prompt_id": records[index].id, "prompt_tokens": prompts[index].numel(),
                                    "arrival_tick": tick, "sampling": asdict(sampling), "token_ids": [],
                                    "max_new_tokens": generation_limits[index]}
            if tick == cancel_tick and not worker.cancel(active_ids[cancel_index]):
                raise RuntimeError("the cancellation fixture must still be active")
            tick_start = perf_counter()
            events = worker.step()
            torch.cuda.synchronize(device)
            timings.append({"tick": tick, "ms": (perf_counter() - tick_start) * 1000, "events": len(events)})
            for event in events:
                run = runs[event.request_id]
                if "finish_reason" in run:
                    raise RuntimeError("worker emitted an event for a completed request")
                if event.token_id is not None:
                    if not run["token_ids"]:
                        run["first_token_tick"] = tick
                    run["token_ids"].append(event.token_id)
                if event.finish_reason is not None:
                    run.update(finish_reason=event.finish_reason, finish_tick=tick)
            max_leased = max(max_leased, arena.usage().leased_bytes)
            if tick >= max(arrivals) and not worker.has_work:
                break
        elapsed = perf_counter() - start
        usage = asdict(arena.usage())
        if worker.has_work or usage["leased_cells"] or len(runs) != len(arrivals):
            raise RuntimeError("the worker must retire every submitted request and release all packed cells")
        for index, run in enumerate(runs.values()):
            reason = run.get("finish_reason")
            limit = run["max_new_tokens"]
            if index == cancel_index:
                valid = reason == "cancelled" and run["finish_tick"] == cancel_tick
            else:
                valid = reason == "eos" or (reason == "length" and len(run["token_ids"]) == limit)
            if not valid:
                raise RuntimeError(f"unexpected result for the serving fixture: {run}")
    finally:
        worker.close()

    report = {"model": args.model, "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
              "transformers": transformers_version, "dtype": "bfloat16", "backend": "triton",
              "device_placement": True, "config": asdict(config), "sparsity_window": window,
              "arena_max_bytes": arena.max_bytes, "peak_leased_bytes_at_tick_boundary": max_leased,
              "arena_at_completion": usage, "elapsed_seconds": elapsed, "ticks": timings,
              "runs": list(runs.values())}
    _write_json(args.output, report)
    print([(r["prompt_id"], len(r["token_ids"]), r["finish_reason"]) for r in runs.values()])


if __name__ == "__main__":
    main()

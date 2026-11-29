"""Exercise the vLLM v1 scheduler with ThinKV pages on a real checkpoint."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import torch

from thinkv import ThinKVConfig, ThoughtPolicy
from thinkv.evaluation import _encode, _write_json, read_jsonl


def validate_capacity(llm, prompts):
    from vllm import SamplingParams

    params = [SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
              SamplingParams(temperature=0, max_tokens=8),
              SamplingParams(temperature=0, max_tokens=8, presence_penalty=.5)]
    outputs = llm.generate([{"prompt_token_ids": ids} for ids in (prompts[0], prompts[-1], prompts[1])],
                           params, use_tqdm=False)
    rows = [output.outputs[0] for output in outputs]
    reasons = [row.finish_reason for row in rows]
    if reasons != ["length", "error", "error"] or len(rows[0].token_ids) != 8:
        raise RuntimeError(f"invalid or over-capacity requests interrupted the valid one: {reasons}")
    again = llm.generate([{"prompt_token_ids": prompts[0]}], params[0], use_tqdm=False)[0].outputs[0]
    if list(again.token_ids) != list(rows[0].token_ids):
        raise RuntimeError("a request failure changed the next healthy request's output")
    llm.llm_engine.step()
    usage = llm.collective_rpc("thinkv_usage")[0]
    if usage["arena"]["leased_cells"] or usage["requests"]:
        raise RuntimeError("request failures left behind leased cells")
    return {"finish_reasons": reasons, "error_details": [row.stop_reason for row in rows[1:]],
            "healthy_token_ids": list(again.token_ids), "after_finish": usage}


def main():
    from transformers import AutoTokenizer, __version__ as transformers_version
    from vllm import LLM, SamplingParams, __version__ as vllm_version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", type=Path, default=Path("experiments/prompts/smoke.jsonl"))
    parser.add_argument("--policy", type=Path, default=Path("configs/policies/deepseek-r1-distill-llama-8b.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--capacity-only", action="store_true", help="test isolation with a 10 MiB packed arena")
    args = parser.parse_args()

    policy_report = json.loads(args.policy.read_text())
    config = ThinKVConfig(ThoughtPolicy(**policy_report["policy"]), budget=1024,
                          refresh_period=policy_report["settings"]["refresh_period"])
    options = {"compression": asdict(config), "sparsity_window": policy_report["settings"]["sparsity_window"],
               "device_placement": True}
    if args.capacity_only:
        options["arena_max_bytes"] = 10 * 1024**2
    records = read_jsonl(args.prompts)[:3]
    if len(records) != 3:
        parser.error("the fixture needs three prompts")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    examples = "\n\n".join(row.text for row in records)
    long_prompt = "Here are some mathematical exercises for reference.\n\n" + (examples + "\n\n") * 5
    long_prompt += "Solve this final exercise.\n\n" + records[-1].text
    records[-1] = replace(records[-1], text=long_prompt)
    prompt_ids = [_encode(tokenizer, row.text, torch.device("cpu"), False).flatten().tolist() for row in records]
    max_context = 2048
    if len(prompt_ids[-1]) <= config.budget or sum(map(len, prompt_ids)) >= max_context:
        raise ValueError("the fixture needs one long prompt and one scheduling batch")

    llm = LLM(model=args.model, worker_cls="thinkv.vllm_worker.ThinKVVllmWorker", dtype="bfloat16",
              scheduler_cls="thinkv.vllm_worker.ThinKVScheduler",
              enforce_eager=True, enable_prefix_caching=False, enable_chunked_prefill=False, async_scheduling=False,
              max_model_len=max_context, max_num_batched_tokens=max_context, max_num_seqs=3,
              additional_config={"thinkv": options})
    engine = llm.llm_engine
    engine_client = type(engine.engine_core).__name__
    if engine_client != "InprocClient":
        raise ValueError("set VLLM_ENABLE_V1_MULTIPROCESSING=0 for step-by-step validation")
    environment = {"model": args.model, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                   "transformers": transformers_version, "vllm": vllm_version, "dtype": "bfloat16",
                   "engine_client": engine_client, "max_model_len": max_context, "settings": options}
    if args.capacity_only:
        report = validate_capacity(llm, prompt_ids)
        _write_json(args.output, {**environment, **report})
        print(report["finish_reasons"])
        return
    request_ids = [f"fixture-{i}" for i in range(3)]
    limits = (136, 137, 138)
    for index, request_id in enumerate(request_ids):
        engine.add_request(request_id, {"prompt_token_ids": prompt_ids[index]},
                           SamplingParams(temperature=.6, top_p=.95, seed=42 + index,
                                          max_tokens=limits[index], ignore_eos=True))
    start = perf_counter()
    by_id = {row.request_id: row for row in engine.step()}
    after_prefill = llm.collective_rpc("thinkv_usage")[0]
    admitted = sorted((row["position"], row["retained"]) for row in after_prefill["requests"].values())
    if ([position for position, _ in admitted] != sorted(map(len, prompt_ids))
            or any(not 0 < retained <= min(position, config.budget) for position, retained in admitted)
            or any(position <= config.budget and position != retained for position, retained in admitted)):
        raise RuntimeError(f"unexpected ThinKV positions or retained lengths after prefill: {admitted}")
    while engine.has_unfinished_requests():
        by_id.update((row.request_id, row) for row in engine.step())
    elapsed = perf_counter() - start
    runs = []
    for index, request_id in enumerate(request_ids):
        row = by_id[request_id].outputs[0]
        if row.finish_reason != "length" or len(row.token_ids) != limits[index]:
            raise RuntimeError("vLLM returned an invalid generation finish")
        runs.append({"prompt_id": records[index].id, "prompt_tokens": len(prompt_ids[index]),
                     "reference_context_added": index == len(records) - 1, "seed": 42 + index,
                     "token_ids": list(row.token_ids), "max_tokens": limits[index], "finish_reason": row.finish_reason})

    engine.step()  # Flush a possible trailing retirement in the in-process engine.
    after_finish = llm.collective_rpc("thinkv_usage")[0]
    if after_finish["requests"] or after_finish["arena"]["leased_cells"]:
        raise RuntimeError("finished requests still own packed cells")

    prompt = {"prompt_token_ids": prompt_ids[0]}
    first_token = runs[0]["token_ids"][0]
    params = SamplingParams(temperature=.6, top_p=.95, seed=42, max_tokens=4,
                            ignore_eos=True, stop_token_ids=[first_token])
    stop = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
    if list(stop.token_ids) != [first_token] or stop.finish_reason != "stop" or stop.stop_reason != first_token:
        raise RuntimeError("vLLM did not retire at the explicit stop token")
    engine.step()
    engine.add_request("cancel-fixture", prompt, SamplingParams(max_tokens=8, temperature=0, ignore_eos=True))
    engine.step()
    before_abort = llm.collective_rpc("thinkv_usage")[0]
    if len(before_abort["requests"]) != 1 or not before_abort["arena"]["leased_cells"]:
        raise RuntimeError("abort fixture has no resident ThinKV request")
    engine.abort_request(["cancel-fixture"])
    engine.step()
    after_abort = llm.collective_rpc("thinkv_usage")[0]
    if after_abort["requests"] or after_abort["arena"]["leased_cells"]:
        raise RuntimeError("the aborted request still owns packed cells")

    report = {**environment, "elapsed_seconds": elapsed,
              "after_prefill": after_prefill, "after_finish": after_finish,
              "stop_token": first_token, "runs": runs, "before_abort": before_abort, "after_abort": after_abort}
    _write_json(args.output, report)
    print([(row["prompt_id"], row["prompt_tokens"], len(row["token_ids"]), row["finish_reason"]) for row in runs])


if __name__ == "__main__":
    main()

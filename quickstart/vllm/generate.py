"""Generate with the single-GPU ThinKV worker under vLLM 0.34."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

from thinkv import ThinKVConfig, ThoughtPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="checkpoint directory or Hugging Face model ID")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--prompt", action="append", help="submit once per prompt")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--adaptive-budget", action=argparse.BooleanOptionalAction, default=False,
                        help="allow the history budget to grow per request")
    args = parser.parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM, SamplingParams

    saved = json.loads(args.policy.read_text(encoding="utf-8"))
    settings = saved.get("settings", {})
    compression = ThinKVConfig(
        ThoughtPolicy(**saved["policy"]),
        refresh_period=settings.get("refresh_period", ThinKVConfig.refresh_period),
        adaptive_max_budget=4 * ThinKVConfig.budget if args.adaptive_budget else None,
    )
    prompts = args.prompt or ["Find the sum of the first ten squares."]
    llm = LLM(
        model=args.model, dtype="bfloat16",
        worker_cls="thinkv.vllm_worker.ThinKVVllmWorker",
        scheduler_cls="thinkv.vllm_worker.ThinKVScheduler",
        enforce_eager=False, compilation_config={"mode": 0, "cudagraph_mode": "NONE"},
        async_scheduling=False, enable_prefix_caching=False, enable_chunked_prefill=False,
        max_model_len=args.max_model_len, max_num_batched_tokens=args.max_model_len,
        max_num_seqs=len(prompts), additional_config={"thinkv": {
            "compression": asdict(compression), "sparsity_window": settings.get("sparsity_window"),
            "device_placement": True, "gpu_controller": True,
        }},
    )
    try:
        params = SamplingParams(temperature=0, max_tokens=args.max_new_tokens)
        chats = [[{"role": "user", "content": prompt}] for prompt in prompts]
        responses = llm.chat(chats, params, use_tqdm=False)
        for response in responses:
            output, = response.outputs
            if output.finish_reason == "error":
                raise RuntimeError(output.stop_reason)
            print(output.text)
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()

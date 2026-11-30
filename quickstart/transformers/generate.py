"""Generate one response with the Transformers adapter and a calibrated policy."""

import argparse
from importlib.util import find_spec
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from thinkv import ThinKVConfig, ThoughtPolicy
from thinkv.transformers import TransformersThinKV


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="checkpoint directory or Hugging Face model ID")
    parser.add_argument("--policy", type=Path, required=True, help="policy calibrated for this checkpoint")
    parser.add_argument("--prompt", default="Find the sum of the first ten squares.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--adaptive-budget", action=argparse.BooleanOptionalAction, default=False,
                        help="allow the history budget to grow per request")
    args = parser.parse_args()
    device = torch.device(args.device)
    use_triton = device.type == "cuda" and find_spec("triton") is not None

    saved = json.loads(args.policy.read_text(encoding="utf-8"))
    settings = saved.get("settings", {})
    config = ThinKVConfig(
        ThoughtPolicy(**saved["policy"]),
        refresh_period=settings.get("refresh_period", ThinKVConfig.refresh_period),
        adaptive_max_budget=4 * ThinKVConfig.budget if args.adaptive_budget else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa",
    ).to(device).eval()
    if tokenizer.chat_template:
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}], add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).input_ids.to(device)
    else:
        tokens = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)

    session = TransformersThinKV(
        model, config, page_size=8 if use_triton else None,
        paged_attention="triton" if use_triton else "torch",
        sparsity_window=settings.get("sparsity_window"),
    )
    try:
        generated = session.generate(tokens, max_new_tokens=args.max_new_tokens)
        print(tokenizer.decode(generated[0, tokens.shape[1]:], skip_special_tokens=True))
    finally:
        session.close()


if __name__ == "__main__":
    main()

"""Compare Torch and fused Q/K/V validation on the same CUDA decode."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from thinkv import ThinKVConfig, ThoughtPolicy
from thinkv.evaluation import _positive, _write_json
from thinkv.transformers import TransformersThinKV, decode_batch
from thinkv.kernels import attention as triton_attention


def separate_checks(query, key, value):
    return all(bool(tensor.isfinite().all()) for tensor in (query, key, value))


def grouped_checks(query, key, value):
    return bool(torch.stack([tensor.isfinite().all() for tensor in (query, key, value)]).all())


def compare_checks(device, rows, rounds):
    tensors = tuple(torch.randn(rows, heads, 128, device=device, dtype=torch.bfloat16) for heads in (32, 8, 8))
    fused = triton_attention.qkv_isfinite
    operations = {"previous": separate_checks if rows == 1 else grouped_checks, "fused": fused}
    samples = {name: [] for name in operations}
    for operation in operations.values():
        if not operation(*tensors):
            raise RuntimeError("valid projections failed validation")
    for trial in range(rounds):
        names = tuple(operations)
        for name in reversed(names) if trial % 2 else names:
            start = perf_counter()
            result = operations[name](*tensors)
            samples[name].append((perf_counter() - start) * 1000)
            if not result:
                raise RuntimeError("valid projections failed validation")
    return {name: median(times) for name, times in samples.items()}


def compare_decode(model, rows, steps):
    device = model.device
    config = ThinKVConfig(ThoughtPolicy((13, 14, 22, 30), .5, .625))
    prompts = torch.randint(1, model.config.vocab_size, (rows, 80), device=device)
    tokens = torch.randint(1, model.config.vocab_size, (steps, rows, 1), device=device)
    operations = {"previous": separate_checks if rows == 1 else grouped_checks,
                  "fused": triton_attention.qkv_isfinite}
    samples = {name: [] for name in operations}
    equal_logits = 0
    with ExitStack() as cleanup:
        cohorts = {}
        for name in operations:
            cohort = []
            for row in range(rows):
                session = TransformersThinKV(model, config, page_size=8, paged_attention="triton",
                                             sparsity_window=128, packed_refresh=True, arena_chunk_groups=8)
                cleanup.callback(session.close)
                session.prefill(prompts[row:row + 1])
                cohort.append(session)
            cohorts[name] = cohort
        for index, batch in enumerate(tokens):
            outputs = {}
            names = tuple(operations)
            for name in reversed(names) if index % 2 else names:
                cohort = cohorts[name]
                with patch.object(triton_attention, "qkv_isfinite", operations[name]):
                    torch.cuda.synchronize(device)
                    start = perf_counter()
                    outputs[name] = cohort[0].decode(batch) if rows == 1 else decode_batch(cohort, batch)
                    torch.cuda.synchronize(device)
                    elapsed = (perf_counter() - start) * 1000
                if index >= 2:
                    samples[name].append(elapsed)
            equal_logits += int(torch.equal(outputs["previous"], outputs["fused"]))
    if equal_logits != steps:
        raise RuntimeError(f"only {equal_logits} of {steps} logit tensors matched bit for bit")
    return {"median_milliseconds": {name: median(times) for name, times in samples.items()},
            "matched_steps": equal_logits, "timed_steps": steps - 2}


def main():
    from transformers import LlamaConfig, LlamaForCausalLM, __version__ as transformers_version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=_positive, default=200)
    parser.add_argument("--decode-steps", type=_positive, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or args.decode_steps < 3:
        parser.error("use a CUDA device and at least three decode steps")
    torch.manual_seed(11)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=768,
                                       num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8,
                                       head_dim=128, attn_implementation="sdpa")).to(device, dtype=torch.bfloat16).eval()
    report = {"gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
              "transformers": transformers_version, "scope": "shared GPU, synthetic BF16 Llama, fixed tokens",
              "layers": 32, "query_heads": 32, "kv_heads": 8, "head_dim": 128, "projection_rounds": args.rounds,
              "rows": {}}
    for rows in (1, 8):
        report["rows"][str(rows)] = {"validation_median_ms": compare_checks(device, rows, args.rounds),
                                      "decode": compare_decode(model, rows, args.decode_steps)}
    _write_json(args.output, report)
    print(report["rows"])


if __name__ == "__main__":
    main()

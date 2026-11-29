"""Measure native and packed refresh on the same frozen Llama cache snapshots."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from thinkv import PackedArena, ThinKVConfig, ThoughtPolicy
from thinkv.evaluation import _write_json
from thinkv.transformers import TransformersThinKV, _packed_recent_scores


def main() -> None:
    from transformers import LlamaConfig, LlamaForCausalLM, __version__ as transformers_version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or args.rounds < 1:
        parser.error("provide a CUDA device and at least one measured round")

    torch.manual_seed(222)
    model_config = LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=768, num_hidden_layers=32,
                               num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                               attn_implementation="sdpa")
    model = LlamaForCausalLM(model_config).eval().to(device=device, dtype=torch.bfloat16)
    policy_report = json.loads(Path("configs/policies/deepseek-r1-distill-llama-8b.json").read_text())
    policy = ThoughtPolicy(**policy_report["policy"])
    config = ThinKVConfig(policy, budget=1024)
    arena = PackedArena(device)
    lengths = (320, 512, 768, 1024)
    scores, measurements = [], []
    with torch.inference_mode():
        for layer in model.model.layers:
            # Give the synthetic checkpoint appreciable score variation.
            layer.self_attn.q_proj.weight.mul_(4)
            layer.self_attn.k_proj.weight.mul_(4)
        sessions = tuple(TransformersThinKV(model, config, page_size=8, paged_attention="triton",
                                            sparsity_window=128, packed_arena=arena, device_placement=True)
                         for _ in lengths)
        try:
            for length, session in zip(lengths, sessions, strict=True):
                session.prefill(torch.randint(0, model_config.vocab_size, (1, length), device=device))
            positions = torch.tensor(lengths, device=device)[:, None]
            for run in range(args.rounds + 2):
                ids = torch.randint(0, model_config.vocab_size, (len(sessions), 1), device=device)
                hidden = model.model.embed_tokens(ids)
                rotary = model.model.rotary_emb(hidden, positions)

                def native():
                    return [session._refresh_scores(hidden[row:row+1], positions[row:row+1],
                            tuple(part[row:row+1] for part in rotary)) for row, session in enumerate(sessions)]

                def packed():
                    return _packed_recent_scores(sessions, hidden, rotary)

                outputs, timings = {}, {}
                implementations = (("native", native), ("packed", packed))
                for label, refresh in implementations if run % 2 else reversed(implementations):
                    torch.cuda.synchronize(device)
                    start = perf_counter()
                    outputs[label] = refresh()
                    torch.cuda.synchronize(device)
                    timings[label] = (perf_counter() - start) * 1000
                if run >= 2:
                    measurements.append(timings)
                    for row, (a, b) in enumerate(zip(outputs["native"], outputs["packed"], strict=True)):
                        scores.append({"candidate": ids[row].item(), "position": lengths[row],
                                       "native": a, "packed": b, "same_thought": policy.classify(a) is policy.classify(b)})
            assert tuple(s.cache.next_position for s in sessions) == lengths
        finally:
            for session in sessions:
                session.close()
    assert arena.usage().leased_cells == 0
    deltas = [abs(a - row["packed"][layer]) for row in scores for layer, a in row["native"].items()]
    report = {"gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
              "transformers": transformers_version, "checkpoint": "synthetic BF16 Llama", "hidden_size": 256,
              "layers": 32, "query_heads": 32, "kv_heads": 8, "head_width": 128, "seed": 222,
              "q_and_k_weight_multiplier": 4, "prompt_lengths": lengths, "sparsity_window": 128,
              "policy": policy_report["policy"], "warmups": 2, "measurements_ms": measurements,
              "native_median_ms": median(row["native"] for row in measurements),
              "packed_median_ms": median(row["packed"] for row in measurements),
              "mean_score_difference": mean(deltas), "max_score_difference": max(deltas),
              "thought_matches": sum(row["same_thought"] for row in scores), "request_probes": len(scores),
              "scores": scores}
    _write_json(args.output, report)
    print({key: report[key] for key in ("native_median_ms", "packed_median_ms", "mean_score_difference",
                                       "max_score_difference", "thought_matches", "request_probes")}, flush=True)


if __name__ == "__main__":
    main()

# ThinKV experiments

The [quickstart](../quickstart/README.md) covers first use. The workflows here measure accuracy, serving, or individual cache operations. Save outputs under `runs/`.

| Workflow | Where to start |
| --- | --- |
| Fit a policy for a checkpoint | [Sparsity profiling](sparsity_profiling/README.md) |
| Evaluate generation quality | `thinkv-eval benchmark` or [vLLM comparison](serving/compare_backends.py) |
| Compare the two CUDA readers under vLLM | [Decode comparison](serving/compare_decode_kernels.py) |
| Reproduce gather-compaction behavior | [Gather benchmark](kernels/gather_compaction.py) |
| Profile cache maintenance or fused kernels | [Kernel experiments](kernels/) |
| Replay a saved session or run R-KV | [Quality controls](quality/) |

## Generate and score

Use a JSONL prompt manifest containing `id`, `prompt`, and optional `answer`. The included [smoke prompts](prompts/smoke.jsonl) are for checking the setup. For held-out accuracy, use a separate manifest from the prompts used to calibrate the policy.

```sh
python -m pip install -e '.[transformers,triton,math]'
MODEL=/path/to/DeepSeek-R1-Distill-Llama-8B
POLICY=configs/policies/deepseek-r1-distill-llama-8b.json
thinkv-eval benchmark --model "$MODEL" --policy "$POLICY" \
  --prompts experiments/prompts/smoke.jsonl --device cuda --backend triton \
  --max-new-tokens 256 --answer-matching math --output runs/quality.json
```

The CLI includes the native cache and scores completed responses at EOS or the configured cap. The math scorer compares boxed answers after explicit reasoning ends. Keep greedy settings for comparisons with the reference below. Use a fitted policy for each model.

### Ten-question MATH-500 cohort

Get `test.jsonl` from [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a) and pass its local path:

```sh
python experiments/quality/prepare_math500.py --dataset data/math500/test.jsonl \
  --output runs/math500-greedy10.jsonl
python experiments/quality/prepare_math500.py --dataset data/math500/test.jsonl \
  --cohort rkv-comparison --output runs/math500-rkv-comparison.jsonl
```

The first manifest reconstructs the ten sampled problems. The second selects the two questions where the original ThinKV run missed and R-KV succeeded. The upstream R-KV control uses a separate legacy environment. See `run_rkv.py --help` and the [upstream R-KV repository](https://github.com/Zefan-Cai/R-KV).

### vLLM

```sh
python -m pip install -e '.[vllm,math]'
python experiments/serving/compare_backends.py --model "$MODEL" --policy "$POLICY" \
  --prompts experiments/prompts/smoke.jsonl --batch-sizes 2 --repeats 1 \
  --max-new-tokens 256 --answer-matching math --output runs/vllm-smoke.json
```

The default uses greedy decoding, EOS, budget-driven eviction, and automatic CUDA reader selection. A benchmark can set `--eviction-policy transition` to reproduce proactive eviction or `--decode-backend graph` to time the original controller. `--prompt-precision source` isolates prompt quantization. Use `--fixed-length` only for fixed-work timing.

To reproduce the alternating decode comparison, first create a short protocol report with the original eviction policy. The comparison reuses its settings, drains each run, and alternates the original and fused ThinKV readers in the same engine.

```sh
python experiments/serving/compare_backends.py --model "$MODEL" --policy "$POLICY" \
  --prompts runs/math500-greedy10.jsonl --backends thinkv --batch-sizes 1 --repeats 1 \
  --max-new-tokens 16 --warmup-tokens 4 --recent-window 128 --eviction-policy transition --answer-matching math \
  --output runs/decode-protocol.json
python experiments/serving/compare_decode_kernels.py --protocol runs/decode-protocol.json \
  --ids math500.test.84 --max-new-tokens 1152 --warmup 384 --order abba \
  --output runs/decode-comparison.json
```

The recorded stack was vLLM 0.34.0, Transformers 5.22.2, PyTorch 2.14.0 with CUDA 13.2, and Triton 3.8.0 on L40S.

## CUDA kernel experiments

```sh
python experiments/kernels/gather_compaction.py --batches 1 8 --samples 5 \
  --output runs/gather.json
python experiments/kernels/decode_attention.py --batch 1 10 --slots 256 1024 \
  --sparse-only --output runs/attention.json
```

The gather benchmark models compaction and next-layer attention for Figure 7. The decode benchmark times the KV append and attention under CUDA graphs. These per-layer timings use synthetic K/V. The serving comparison measures whole-request throughput separately.

## Reference results

| Check | Scope and result |
| --- | --- |
| Fused decode | Same-engine alternating runs on DeepSeek-R1-Distill-Llama-8B, batch 1, 1,152 output tokens per run. Current controller **27.0 tokens/s**, fused **35.5 tokens/s**. |
| Original MATH-500 cohort | Ten greedy prompts, 1,024 history entries, 32,768-token cap. Native **9/10**, R-KV **8/10**, then-current ThinKV **6/10**. |
| Budget-driven eviction | Two selected misses, fused vLLM batch 2, ternary transitions, 1,024 history entries and 128 protected BF16 entries. Both finished correctly at EOS. The matched proactive control scored **1/2**. |
| Group aging fusion | Synthetic L40S KV step with 1,024 physical slots. Packing and attention ran **1.04–1.16×** faster against separate packing and attention, with exact packed bytes. |

The budget-driven setting has a targeted result on two prompts. A full-cohort accuracy score under the new defaults remains open. [Machine-readable reference metrics](results/l40s.json)

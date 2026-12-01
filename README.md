<h1 align="center">ThinKV</h1>
<p align="center"><strong>Thought-adaptive KV cache compression for reasoning models</strong></p>
<p align="center">
  Akshat Ramachandran · Marina Neseem · Charbel Sakr · Rangharajan Venkatesan · Brucek Khailany · Tushar Krishna<br>
  <a href="https://proceedings.iclr.cc/paper_files/paper/2026/hash/b2b502c3629beadda06311386d2c6f73-Abstract-Conference.html">ICLR 2026</a>
</p>
<p align="center">
  <a href="#results">Results</a> ·
  <a href="#new-features">New Features</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#fit-a-policy">Calibration</a> ·
  <a href="#benchmark-a-dataset">Benchmarks</a> ·
  <a href="#build-on-thinkv">Development</a>
</p>

---

A long reasoning trace can outgrow the memory available for its key/value (KV) cache. ThinKV measures attention sparsity in a few calibrated layers to classify spans of tokens as *reasoning*, *execution*, or *transition*. It stores older transition entries in a compact ternary format and gives reasoning entries higher retention priority. When the history budget fills, ThinKV clusters older keys per KV head. **Continuous Thinking** reuses the freed slots in place.

## Results

In the paper’s 32K-token generation experiment with DeepSeek-R1-Distill-Llama-8B on an 80 GB A100, ThinKV increased the maximum batch from **13 to 290 requests** with a 2,048-token budget per request. Aggregate throughput rose from **297.5 to 4,688.4 tokens/s** at those batch sizes. Both configurations reported **50% accuracy**. [Paper, Table 3](https://proceedings.iclr.cc/paper_files/paper/2026/file/b2b502c3629beadda06311386d2c6f73-Paper-Conference.pdf#page=8)

<p align="center">
  <a href="experiments/results/paper-figure-8.png"><img src="experiments/results/paper-figure-8.png" width="920" alt="Figure 8. Pass@1 accuracy versus KV token budget for ThinKV and eviction baselines on AIME, LiveCodeBench, and MATH-500."></a>
</p>

<p align="center"><em>Pass@1 accuracy across KV budgets on AIME, LiveCodeBench, and MATH-500.</em> <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/b2b502c3629beadda06311386d2c6f73-Paper-Conference.pdf#page=7">Figure 8</a></p>

## New Features

- **2026-11-30 · Adaptive retention.** A request can grow its history budget when it continues to attend to older tokens. [Budget settings](#adaptive-retention)
- **2026-11-28 · vLLM decode.** The single-GPU worker supports Continuous Thinking page reuse, CUDA graph replay, and fused KV decode. [Worker example](quickstart/vllm/generate.py)
- **2026-11-28 · Recent KV window.** The newest 32 entries stay at source precision, separate from the default 1,024-entry history budget. Eviction prioritizes retaining the prompt.
- **2026-11-28 · Quinary transitions.** Set `transition_format="quinary"` in `ThinKVConfig` to use the five-level AutoFP2 codebook in ThinKV’s packed 4-bit layout. [AutoEMatic](https://arxiv.org/abs/2611.10165)

## Quickstart

Use **Transformers** for one prompt or **vLLM** for batched generation on one NVIDIA GPU. Both examples use BF16 weights and support stock `LlamaForCausalLM` and `Qwen3ForCausalLM` checkpoints with full attention, `default` or `llama3` RoPE, and attention head dimensions up to 256. The vLLM example uses the checkpoint’s chat template.

### Install

Use Python 3.12 and run the commands from the repository root.

```sh
git clone https://github.com/ARamachandran2000/ThinKV.git
cd ThinKV
python3.12 -m venv .venv
. .venv/bin/activate
```

| Runtime | Install in the active environment |
| --- | --- |
| Transformers 5.22 with Triton | `python -m pip install -e '.[transformers,triton]'` |
| vLLM 0.34.0 with the ThinKV worker | `python -m pip install -e '.[vllm]'` |

Use a CUDA-enabled PyTorch build compatible with your driver. Check the active environment with `python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())"`. This should print your GPU name and `True`.

### Choose a checkpoint and generate

Set `MODEL` to a Hugging Face model ID or a local checkpoint directory, and `POLICY` to the JSON fitted for those weights. The policy selects which layers to probe and where to draw the boundaries between thought types. For a new checkpoint, fit its policy once and reuse that pair across datasets. [Fit a policy](#fit-a-policy)

```sh
MODEL=/path/to/checkpoint
POLICY=/path/to/its/policy.json
```

To try the bundled pair, use these two values with either command below.

```sh
MODEL=deepseek-ai/DeepSeek-R1-Distill-Llama-8B
POLICY=configs/policies/deepseek-r1-distill-llama-8b.json
```

**Transformers** prints the generated continuation for one prompt.

```sh
python quickstart/transformers/generate.py --model "$MODEL" --policy "$POLICY" \
  --device cuda --prompt "Compute 23 times 19." --max-new-tokens 256
```

**vLLM** submits one request per `--prompt`. For longer requests, set `--max-model-len` to cover the formatted prompt and the output token limit.

```sh
python quickstart/vllm/generate.py --model "$MODEL" --policy "$POLICY" \
  --prompt "Compute 23 times 19." --prompt "Compute 3 times 4." \
  --max-new-tokens 256
```

### Adaptive retention

The default history budget is fixed. Pass `--adaptive-budget` to either generator or benchmark to let a request grow up to four times its base budget. ThinKV chooses an initial tier from the prompt length, then checks attention to older generated entries at refresh boundaries before eviction. The recent source-precision window is counted separately. Python callers can set the ceiling with `ThinKVConfig(policy, budget=1024, adaptive_max_budget=4096)`. [GrowPage](https://arxiv.org/abs/2609.03494) · [Conf-KV](https://arxiv.org/abs/2605.24786)

## Fit a policy

Prepare a calibration JSONL with one unique string `id` and one `prompt` per line. Choose prompts that elicit sustained reasoning from the checkpoint and reserve a separate split for evaluation. This command generates uncompressed traces, measures sparsity over the last 128 keys, and fits layers and thresholds using kernel density estimation (KDE).

```sh
POLICY=runs/calibration/policy.json
thinkv-eval calibrate --model "$MODEL" --prompts data/calibration.jsonl \
  --device cuda --sparsity-window 128 --max-new-tokens 2048 \
  --trace-output runs/calibration/traces.npz --output "$POLICY"
```

If too few layers show three consistent sparsity modes, try more representative reasoning traces. To explore a quantile-based policy on the saved traces, run `thinkv-eval fit-calibration --traces runs/calibration/traces.npz --fallback-quantiles 0.33 0.67 --output "$POLICY"`. Evaluate that policy on held-out prompts before using it in a comparison.

<details>
<summary>Reproduce the Figure 3 calibration and fit from recurring sparsity bands</summary>

The bundled policy uses a recurrence test on recent-key sparsity. Refit it and plot the two included score traces with the commands below.

```sh
python -m pip install -e '.[plots]'
PROFILE=experiments/sparsity_profiling
python "$PROFILE/fit_policy.py" --discovery "$PROFILE"/reference/*.npz \
  --output runs/reference/policy.json --plot runs/reference/bands.png
```

For fresh traces, set `MODEL` to a local copy of a supported checkpoint with a chat template. Collect generations, replay their tokens to measure recent-key sparsity, and fit the recurring bands. Use a fresh output directory for each checkpoint.

```sh
python -m pip install -e '.[profiling]'
PROFILE=experiments/sparsity_profiling
POLICY=runs/sparsity/policy.json
python "$PROFILE/collect_traces.py" --model "$MODEL" --prompts data/calibration.jsonl \
  --output runs/sparsity/collected
python "$PROFILE/replay.py" --model "$MODEL" --traces runs/sparsity/collected/*.npz \
  --output runs/sparsity/replayed
python "$PROFILE/fit_policy.py" --discovery runs/sparsity/replayed/*.npz \
  --output "$POLICY" --plot runs/sparsity/bands.png
```

The fitter accepts `--validate` with held-out replay traces. The collector also reads AIME, GSM8K and LiveCodeBench layouts through `--dataset`, `--dataset-path` and zero-based `--indices`. [Trace collection](experiments/sparsity_profiling/collect_traces.py) · [Reference trace metadata](experiments/sparsity_profiling/reference/manifest.json)

</details>

## Benchmark a dataset

Save your dataset as a UTF-8 JSONL file, with one example per line. Use a unique string `id`, the full `prompt`, and an optional string `answer`. For accuracy, ask the model to put its final answer in a LaTeX box. Both built-in scorers extract the last complete box after any explicit reasoning section closes.

```jsonl
{"id":"arithmetic.1","prompt":"A train covers 84 km in 2 hours. Give its speed in km/h as a number in a LaTeX box.","answer":"42"}
{"id":"arithmetic.2","prompt":"What is the area of a square with side length 7? Give the number in a LaTeX box.","answer":"49"}
```

For GSM8K, use `question` as the prompt, append the boxed-answer instruction, and take the number after `####` in the reference solution as `answer`. For tasks with a custom grader, such as code generation, omit `answer` and grade the saved `text`. For vLLM reports, decode the saved `generated_ids` with the checkpoint’s tokenizer before grading. [GSM8K format](https://github.com/openai/grade-school-math#dataset-details)

### Compare generation quality

Use the included smoke manifest for a first run. Point `PROMPTS` at your held-out JSONL for an evaluation and choose a token limit appropriate to the task. The Transformers CLI runs the native cache and ThinKV on every row with greedy decoding by default.

```sh
PROMPTS=experiments/prompts/smoke.jsonl
thinkv-eval benchmark --model "$MODEL" --policy "$POLICY" --prompts "$PROMPTS" \
  --device cuda --backend triton --max-new-tokens 256 --answer-matching exact \
  --output runs/benchmark.json
thinkv-eval quality-report --reports runs/benchmark.json --backend triton \
  --output runs/quality.json
```

The benchmark saves each generation and its timing. For a fully labeled manifest, the quality report pairs outcomes by prompt and counts EOS and token-limit stops separately. For symbolic math equivalence, install the `math` extra with `python -m pip install -e '.[math]'` and use `--answer-matching math`. Choose a fresh benchmark path per experiment or use `--resume` for the same protocol.

### Compare serving throughput

In the vLLM environment, compare FullKV and ThinKV at the same concurrency. Pass multiple values to `--batch-sizes` to sweep concurrency. The manifest needs at least as many prompts as the largest batch. The runner samples the same cohort for both backends, and cohorts can overlap across repeats. Keep EOS stopping for accuracy. For fixed-work timing, `--fixed-length` ignores EOS.

```sh
python experiments/serving/compare_backends.py --model "$MODEL" --policy "$POLICY" \
  --prompts "$PROMPTS" --batch-sizes 2 --repeats 1 --max-new-tokens 256 \
  --output runs/vllm-comparison.json
```

<details>
<summary>Prepare MATH-500 and reproduce CUDA experiments</summary>

To prepare the ten-question MATH-500 cohort, download the pinned `test.jsonl` and run the converter. Pass its output as `PROMPTS` above. The converter also accepts `--cohort rkv-comparison` for the two-question R-KV control, which uses the upstream Transformers adapter in a separate environment. [MATH-500 data](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/blob/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl) · [R-KV runner](experiments/quality/run_rkv.py)

```sh
python experiments/quality/prepare_math500.py --dataset data/math500/test.jsonl \
  --output runs/math500-greedy10.jsonl
```

Use `--prompt-precision source` to retain prompt precision or `--eviction-policy transition` to reproduce proactive eviction. The decode comparison alternates CUDA readers using a saved graph-enabled serving report with EOS stopping. [Decode comparison](experiments/serving/compare_decode_kernels.py)

For per-layer timings on synthetic K/V tensors, run the CUDA experiments in an environment with the Triton extra.

```sh
python experiments/kernels/gather_compaction.py --batches 1 8 --samples 5 --output runs/gather.json
python experiments/kernels/decode_attention.py --batch 1 10 --slots 256 1024 \
  --sparse-only --output runs/attention.json
```

</details>

## Build on ThinKV

Contributors and coding agents can start with `AGENTS.md` for the code map, the decode lifecycle, and the cache invariants that each change must preserve. To have an agent benchmark your checkpoint, give it the model, policy, prompt manifest, and device. The benchmark skill covers the smoke run, matched comparison, and what to record. [AGENTS.md](AGENTS.md) · [Benchmark skill](skills/run-benchmark/SKILL.md)

| To change | Start here |
| --- | --- |
| Thought classification or calibration | [Policy and defaults](src/thinkv/algorithm/policy.py) · [Fitting](src/thinkv/algorithm/calibration.py) |
| KV precision, retention or slot reuse | [Quantization](src/thinkv/algorithm/quantization.py) · [Eviction](src/thinkv/algorithm/eviction.py) · [Paged storage](src/thinkv/storage/) |
| GPU execution | [Triton kernels](src/thinkv/kernels/) · [Decode controller](src/thinkv/runtime/gpu_controller.py) |
| A runtime or scoring adapter | [Transformers](src/thinkv/transformers.py) · [vLLM worker](src/thinkv/vllm_worker.py) · [Evaluation](src/thinkv/evaluation.py) |

To integrate a custom decode loop, call `prefill` with post-RoPE keys and projected values. At `needs_refresh`, score the calibrated layers with post-RoPE queries and keys. The cache’s `probe` measures sparsity across retained keys. For a recent-key policy, follow the Transformers adapter’s windowed probe. Pass the scores and new K/V to `step` and use `next_position` for the next absolute RoPE position after eviction. [Cache API](src/thinkv/algorithm/cache.py)

For a change to a GPU path, compare it with the PyTorch reference on identical inputs, then run the affected generation example. For development dependencies, package checks, and pull request preparation, see the contribution guide. [Contributing](CONTRIBUTING.md) · [CI workflow](.github/workflows/ci.yml)

## Citation

```bibtex
@inproceedings{ramachandran2026thinkv,
  title = {ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models},
  author = {Ramachandran, Akshat and Neseem, Marina and Sakr, Charbel and
            Venkatesan, Rangharajan and Khailany, Brucek and Krishna, Tushar},
  booktitle = {International Conference on Learning Representations},
  year = {2026},
  url = {https://proceedings.iclr.cc/paper_files/paper/2026/hash/b2b502c3629beadda06311386d2c6f73-Abstract-Conference.html}
}
```

## License

The code is available under the [MIT License](LICENSE). See [NOTICE](NOTICE) for attribution.

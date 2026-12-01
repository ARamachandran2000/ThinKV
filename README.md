<h1 align="center">ThinKV</h1>
<p align="center"><strong>Thought-adaptive KV cache compression for reasoning models</strong></p>
<p align="center">
  Akshat Ramachandran · Marina Neseem · Charbel Sakr · Rangharajan Venkatesan · Brucek Khailany · Tushar Krishna<br>
  <a href="https://proceedings.iclr.cc/paper_files/paper/2026/hash/b2b502c3629beadda06311386d2c6f73-Abstract-Conference.html">ICLR 2026</a>
</p>
<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#new-features">New Features</a> ·
  <a href="#results">Results</a> ·
  <a href="#build-on-thinkv">Build on ThinKV</a>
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

- **2026-11-30 · Adaptive retention.** Pass `--adaptive-budget` to let each request grow its history budget up to four times the base size. [Usage](quickstart/README.md#adaptive-retention)
- **2026-11-28 · vLLM decode.** The single-GPU worker supports Continuous Thinking page reuse, CUDA graph replay, and fused KV decode. [Worker example](quickstart/vllm/generate.py)
- **2026-11-28 · Recent KV window.** The default keeps the newest 32 entries at source precision, separate from the 1,024-entry history budget. Eviction gives priority to retaining the prompt.
- **2026-11-28 · Quinary transitions.** Set `transition_format="quinary"` in `ThinKVConfig` to use the five-level AutoFP2 codebook in ThinKV’s packed 4-bit layout. [AutoEMatic](https://arxiv.org/abs/2611.10165)

## Quickstart

Run batched generation with vLLM on one CUDA GPU using Python 3.12. The command pairs DeepSeek-R1-Distill-Llama-8B with its bundled policy and downloads the checkpoint on first use.

```sh
git clone https://github.com/ARamachandran2000/ThinKV.git
cd ThinKV
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[vllm]'
python quickstart/vllm/generate.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --policy configs/policies/deepseek-r1-distill-llama-8b.json \
  --prompt "Compute 23 times 19." --prompt "Compute 3 times 4." --max-new-tokens 256
```

Each `--prompt` starts a separate request. For single-sequence generation, use the Transformers adapter. Fit a policy when switching checkpoints. [Transformers quickstart](quickstart/README.md#transformers) · [Calibration guide](experiments/sparsity_profiling/README.md)

## Build on ThinKV

Start with a generation example to see how to configure a policy and connect it to your runtime. To connect your own decode loop, supply post-RoPE queries and keys along with projected values. Call `prefill` once, `probe` the configured layers when `needs_refresh` is true, and pass the scores and new K/V to `step`. Read `next_position` for the next token’s absolute position after eviction. [vLLM example](quickstart/vllm/generate.py) · [Transformers example](quickstart/transformers/generate.py)

| To change… | Start here |
| --- | --- |
| How attention sparsity maps to a thought type | [Policy and configuration](src/thinkv/algorithm/policy.py) · [Fitting from traces](experiments/sparsity_profiling/README.md) |
| How historical entries are packed or selected | [Quantization](src/thinkv/algorithm/quantization.py) · [Eviction](src/thinkv/algorithm/eviction.py) · [Cache updates](src/thinkv/algorithm/cache.py) |
| Where KV entries live and how the GPU reads them | [Paged storage](src/thinkv/storage/) · [Triton kernels](src/thinkv/kernels/) · [Decode controller](src/thinkv/runtime/gpu_controller.py) |
| How requests reach the cache | [Transformers session](src/thinkv/transformers.py) · [Serving engine](src/thinkv/serving.py) · [vLLM worker](src/thinkv/vllm_worker.py) |

For a GPU change, compare outputs against the PyTorch reference on the same tensors before timing it. [Development setup](CONTRIBUTING.md) · [Implementation guide](AGENTS.md) · [Benchmark workflow](skills/run-benchmark/SKILL.md)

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

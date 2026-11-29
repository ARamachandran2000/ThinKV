<h1 align="center">ThinKV</h1>

<p align="center"><strong>Thought-adaptive KV cache compression for reasoning models</strong></p>

<p align="center">
  <a href="https://proceedings.iclr.cc/paper_files/paper/2026/hash/b2b502c3629beadda06311386d2c6f73-Abstract-Conference.html">ICLR 2026 paper</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#results">Results</a> ·
  <a href="experiments/README.md">Experiments</a> ·
  <a href="AGENTS.md">Agent guide</a>
</p>

---

ThinKV uses attention sparsity to guide KV cache quantization and eviction. Continuous Thinking reuses freed cache slots in place.

## Quickstart

### Generate with vLLM or Transformers

Set the model checkpoint and its calibration policy. Use [sparsity profiling](experiments/sparsity_profiling/README.md) to fit a policy for another checkpoint.

```sh
MODEL=/path/to/DeepSeek-R1-Distill-Llama-8B
POLICY=configs/policies/deepseek-r1-distill-llama-8b.json
```

**vLLM**

```sh
python -m pip install -e '.[vllm]'
python quickstart/vllm/generate.py --model "$MODEL" --policy "$POLICY"
```

**Transformers**

```sh
python -m pip install -e '.[transformers,triton]'
python quickstart/transformers/generate.py --model "$MODEL" --policy "$POLICY"
```

### Inspect KV cache compression on CPU

This example feeds synthetic keys and values into ThinKV and reports the number of retained entries and the KV payload size. It runs without a model checkpoint.

```sh
python -m pip install -e .
python quickstart/pytorch/cache.py
```

[Quickstart examples](quickstart/README.md)

## Results

<p align="center">
  <img src="experiments/results/paper-figure-8.png" width="850" alt="Pass@1 accuracy across KV token budgets on AIME, LiveCodeBench, and MATH-500">
</p>

<p align="center"><em>Pass@1 across KV token budgets on AIME, LiveCodeBench, and MATH-500.</em> <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/b2b502c3629beadda06311386d2c6f73-Paper-Conference.pdf#page=7">Figure 8</a></p>

## Changes since the paper

- **Retention.** The default is 1,024 historical entries and a separate 32-entry source-precision window. Under budget pressure, eviction starts with generated history.
- **Decode.** ThinKV’s vLLM worker manages Continuous Thinking page placement and attention. The GPU controller uses CUDA graphs, and fused attention shares dequantized K/V across query heads and appends the current K/V pair.
- **Quantization.** NVFP4 and ternary are the default formats. Quinary is available with `transition_format="quinary"`. It uses the five-level AutoFP2 codebook in ThinKV’s packed 4-bit layout. [AutoEMatic](https://arxiv.org/pdf/2611.10165)

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/thinkv/`](src/thinkv/) | Cache, quantization, eviction, CUDA kernels, and runtime adapters |
| [`configs/`](configs/) | Model policies |
| [`quickstart/`](quickstart/) | Runnable PyTorch, Transformers, and vLLM examples |
| [`experiments/`](experiments/) | Sparsity profiling and benchmarks |

Use [AGENTS.md](AGENTS.md) to navigate the implementation and the [benchmark skill](skills/run-benchmark/SKILL.md) to measure a model or dataset. See [CONTRIBUTING.md](CONTRIBUTING.md) for local development.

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

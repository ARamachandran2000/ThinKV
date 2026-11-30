# Quickstart

Run from the repository root after installing the relevant extra.

| Runtime | Entry point |
| --- | --- |
| Python and PyTorch | [CPU cache example](pytorch/cache.py) |
| Transformers | [Single-sequence generation](transformers/generate.py) |
| vLLM | [Single-GPU batched generation](vllm/generate.py) |

```sh
python -m pip install -e .
python quickstart/pytorch/cache.py
```

```sh
python -m pip install -e '.[transformers,triton]'
MODEL=/path/to/DeepSeek-R1-Distill-Llama-8B
POLICY=configs/policies/deepseek-r1-distill-llama-8b.json
python quickstart/transformers/generate.py --model "$MODEL" --policy "$POLICY"
```

```sh
python -m pip install -e '.[vllm]'
python quickstart/vllm/generate.py --model "$MODEL" --policy "$POLICY" \
  --prompt "Factor 221." --prompt "Compute 23 times 19."
```

The examples use the library defaults. GPU paths are selected from the device and model geometry. Use a policy calibrated for your checkpoint. [Sparsity profiling](../experiments/sparsity_profiling/README.md)

## Adaptive retention

Pass `--adaptive-budget` to either generation example or the benchmark runners to allow each request to grow from the base history budget to four times that size. Fixed retention is the default and can be selected explicitly with `--no-adaptive-budget`. Python callers can set an explicit ceiling with `ThinKVConfig(..., budget=1024, adaptive_max_budget=4096)`. The recent source-precision window is counted separately. Prompt precision is controlled by `prefill_full_precision` in Python and `--prompt-precision` in benchmarks.

At admission, ThinKV selects the smallest budget tier that can fit the prompt history and one refresh interval, up to the ceiling. When a request approaches its limit, the next refresh measures attention to older generated KV entries. Consistent attention across the calibrated layers can double the current budget before eviction. A change in thought type lowers the threshold for retaining that history. Each request keeps its chosen capacity until it completes. This combines runtime capacity growth with the existing ThinKV refresh. [GrowPage](https://arxiv.org/abs/2609.03494) · [Conf-KV](https://arxiv.org/abs/2605.24786)

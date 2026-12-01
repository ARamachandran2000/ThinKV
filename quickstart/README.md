# Quickstart

Run the commands for your runtime from the repository root with Python 3.12
and one NVIDIA GPU.

## Transformers

On an NVIDIA GPU, run the bundled DeepSeek-R1-Distill-Llama-8B policy with its
matching checkpoint.

```sh
python -m pip install -e '.[transformers,triton]'
python quickstart/transformers/generate.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --policy configs/policies/deepseek-r1-distill-llama-8b.json \
  --prompt "Compute 23 times 19." --max-new-tokens 256
```

## vLLM

This example uses the ThinKV worker in vLLM 0.34.0 on one NVIDIA GPU.

```sh
python -m pip install -e '.[vllm]'
python quickstart/vllm/generate.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --policy configs/policies/deepseek-r1-distill-llama-8b.json \
  --prompt "Compute 23 times 19." --prompt "Compute 3 times 4." --max-new-tokens 256
```

## Use another checkpoint

Both generators accept a Hugging Face model ID or a local checkpoint directory.
The adapters support stock Llama and Qwen3 checkpoints with full attention
and default or Llama 3 RoPE. Fit a separate policy for each checkpoint and
pass its JSON file as `--policy`. GPU kernels are selected from the device
and model geometry. [Sparsity profiling](../experiments/sparsity_profiling/README.md)

## Adaptive retention

Pass `--adaptive-budget` to either generation example or the benchmark runners to allow each request to grow from the base history budget to four times that size. Fixed retention is the default and can be selected explicitly with `--no-adaptive-budget`. Python callers can set an explicit ceiling with `ThinKVConfig(..., budget=1024, adaptive_max_budget=4096)`. The recent source-precision window is counted separately. Prompt precision is controlled by `prefill_full_precision` in Python and `--prompt-precision` in benchmarks.

At admission, ThinKV selects the smallest budget tier that can fit the prompt history and one refresh interval, up to the ceiling. When a request approaches its limit, the next refresh measures attention to older generated KV entries. Consistent attention across the calibrated layers can double the current budget before eviction. A change in thought type lowers the threshold for retaining that history. Each request keeps its chosen capacity until it completes. This combines runtime capacity growth with the existing ThinKV refresh. [GrowPage](https://arxiv.org/abs/2609.03494) · [Conf-KV](https://arxiv.org/abs/2605.24786)

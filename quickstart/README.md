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

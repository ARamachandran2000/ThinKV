# Working on ThinKV

Start with the [README](README.md) for the method and the [quickstart](quickstart/README.md) for supported runtimes.

## Code map

| Area | Start here |
| --- | --- |
| Thought classification and calibration | `src/thinkv/algorithm/policy.py`, `calibration.py` |
| TBQ, TBE, and transactions | `src/thinkv/algorithm/quantization.py`, `eviction.py`, `cache.py` |
| Arena and physical slot placement | `src/thinkv/storage/` |
| Triton attention, packing, placement, and seeding | `src/thinkv/kernels/` |
| GPU decode controller and graph replay | `src/thinkv/runtime/` |
| Model and scheduler adapters | `src/thinkv/transformers.py`, `serving.py`, `vllm_worker.py` |
| Scoring and reproducibility | `src/thinkv/evaluation.py`, `experiments/`, `experiments/sparsity_profiling/` |
| Integration examples | `quickstart/pytorch/`, `quickstart/transformers/`, `quickstart/vllm/` |

## Decode lifecycle

The adapter probes the calibrated layers at a refresh and reuses that decision until the next refresh. The cache stages projected K/V into the source-precision window and packs aging history. If the history budget is exceeded, TBE shrinks eligible groups and Continuous Thinking reuses their slots. The transaction publishes state after all layers succeed. Stable batches can take the GPU-controller path, which keeps a per-request ring and replays the graph until the next maintenance step.

## Working rules

- Preserve absolute RoPE positions, head-local K/V pairing, and the separation between historical capacity and the source-precision window.
- Treat pending pages and rings as staged until validation and commit. Keep packed storage alive while device pointers can reach it.
- Keep the PyTorch reference readable and use it to verify GPU operations on identical inputs.
- Keep optional dependencies optional. The CPU cache imports without Transformers, Triton, or vLLM.
- Put normal settings in library defaults. Include explicit options when a caller needs to choose a behavior or a benchmark needs a controlled comparison.
- For quality, record the model, prompts, budget, EOS behavior, and scorer. For performance, record GPU, concurrency, token counts, cache state, and timing window.
- Put generated outputs under `runs/`. Keep model weights, external data, credentials, and local research archives outside the source distribution.

## Verify a change

```sh
python -m pip install -e '.[dev]'
python quickstart/pytorch/cache.py
thinkv-eval --help
python -m build
```

Run the relevant quickstart on an available device when changing an adapter. Check CUDA results against the reference path. Follow [run-benchmark](skills/run-benchmark/SKILL.md) to measure a model or dataset. See [CI](.github/workflows/ci.yml) for the CPU and package checks.

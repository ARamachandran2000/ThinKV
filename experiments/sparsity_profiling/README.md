# Attention sparsity profiling

Collect per-token sparsity from an uncompressed checkpoint, replay over recent keys, and fit a thought-classification policy. The workflow corresponds to Figure 3 of the [ThinKV paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/b2b502c3629beadda06311386d2c6f73-Paper-Conference.pdf).

## Reproduce the reference plot on CPU

```sh
python -m pip install -e '.[plots]'
python experiments/sparsity_profiling/fit_policy.py --discovery experiments/sparsity_profiling/reference/*.npz \
  --output runs/sparsity/policy.json --plot runs/sparsity/bands.png
```

The two bundled score traces select zero-based layers **13, 14, 22, and 30** with thresholds **0.500 and 0.625**. Fitting uses 32-token means and recurrence tests. The plot applies a 17-token median for display. The traces contain score arrays and experiment identifiers. [Trace checksums](reference/manifest.json)

## Profile a checkpoint

Collection and replay use Transformers, a local full-attention Llama or Qwen3 checkpoint, and one CUDA GPU. A JSONL manifest supplies `id` and `prompt` for each sample. Use diverse generations long enough to show recurring regimes.

```sh
python -m pip install -e '.[profiling]'
MODEL=/path/to/checkpoint
python experiments/sparsity_profiling/collect_traces.py --model "$MODEL" --prompts data/calibration.jsonl \
  --output runs/sparsity/collected
python experiments/sparsity_profiling/replay.py --model "$MODEL" --traces runs/sparsity/collected/*.npz \
  --output runs/sparsity/replayed
python experiments/sparsity_profiling/fit_policy.py --discovery runs/sparsity/replayed/*.npz \
  --output runs/sparsity/policy.json --plot runs/sparsity/bands.png
```

Use `--indices` to profile specific rows and `--validate` with held-out replay traces in the fitter. Supply `--dataset-path` when selecting a built-in AIME, GSM8K, or LiveCodeBench input layout. The [bundled policy](../../configs/policies/deepseek-r1-distill-llama-8b.json) uses a 128-key probe and is specific to DeepSeek-R1-Distill-Llama-8B.

| File | Purpose |
| --- | --- |
| [`collect_traces.py`](collect_traces.py) | Generate answers and log sparsity per layer and token |
| [`replay.py`](replay.py) | Measure recent-key sparsity over the saved token history |
| [`fit_policy.py`](fit_policy.py) | Fit recurring bands and write a policy and optional plot |
| [`analyze.py`](analyze.py) | Summarize trace distributions and inspect individual layers |
| [`_bands.py`](_bands.py) | Recurrence detection and plotting helpers |

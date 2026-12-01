---
name: run-benchmark
description: Run reproducible ThinKV benchmarks across model checkpoints and prompt datasets.
---

# Run a ThinKV benchmark

1. Ask for a checkpoint, dataset or JSONL manifest, and target device if the request leaves them unspecified. Check that the model family matches the selected runtime.
2. Select a calibration policy fitted for that checkpoint. For a new model, [fit a policy](../../README.md#fit-a-policy) using a separate calibration split and record the policy.
3. Convert the dataset to JSONL with `id`, `prompt`, and optional `answer`. Follow the [dataset benchmark guide](../../README.md#benchmark-a-dataset). Keep outputs under `runs/`.
4. Run a short smoke comparison. Check model and dataset IDs, active backend, EOS and scorer before starting the full run. Use the default decode settings unless the comparison calls for a controlled override.
5. Compare equal prompts, budgets, recent windows, precision and concurrency. Report caps separately from EOS. Report kernel latency separately from whole-request throughput.
6. Return the command, environment, completed report path, and the workload covered by each result.

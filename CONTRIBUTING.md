# Contributing to ThinKV

Start with the [quickstart](README.md#quickstart) and [code map](AGENTS.md). A change should explain the behavior it affects, how to reproduce it, and which checks passed.

## Local development

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python .github/scripts/cache_smoke.py
thinkv-eval --help
```

Install a PyTorch build for your device before adding GPU extras. Compare a CUDA change with the reference on the same input, then run the smallest applicable workload from the [benchmark guide](README.md#benchmark-a-dataset).

## Prepare a change for review

1. Keep each patch focused. Describe the observed behavior and the underlying cause for a fix.
2. Update the appropriate example and docs when changing a flag, default, dependency, or public API.
3. Record reproducible commands, environment details, and the scope of measured results.
4. Run `python -m build` for packaging changes and check the archive contents.
5. Record the origin of reused code or data and preserve its notices.

Coding agents can follow [AGENTS.md](AGENTS.md). Keep generated run outputs under the ignored `runs/` directory.

# deep-learning-mlflow

Local MLflow integration layer for `deep-learning-core`.

`deep-learning-mlflow` adds local MLflow tracking on top of
`deep-learning-core` without Azure dependencies. It is the public MLflow
variant behind `deep-learning-core[mlflow]`.

Current release: `deep-learning-mlflow==0.0.16`.
Requires `deep-learning-core>=0.1.8,<0.2`.

For the unreleased source checkout, use the matching `dl-core` checkout.
The [named callback and recovery integration](readme/technical/1_callback_and_scaffold.md)
uses the structured scaffold, snapshot and recovery APIs in that checkout.

## What's New in 0.0.16?

- local MLflow sweep runs nest under their parent, and invalid scalar metrics
  are omitted from logging
- runtime extension registration and scaffold setup work with dl-core 0.1.8
- the development PyTorch requirement is `torch>2.3` without an upper cap

Previous versions are recorded in the [release history](RELEASES.md).

## Install

Install from PyPI through the core extra:

```bash
pip install "deep-learning-core[mlflow]"
```

Install the package directly:

```bash
pip install deep-learning-mlflow
```

Install in a `uv` project:

```bash
uv add "deep-learning-core[mlflow]"
```

## Quick Start

```bash
uv init
uv add deep-learning-mlflow
uv run dl-init --root-dir . --with-mlflow
uv run dl-run --config configs/base.yaml --validate-only
uv run dl-sweep experiments/lr_sweep.yaml --preview
```

The scaffold points MLflow at a local `./mlruns` directory by default.
Generated repositories ignore `mlruns/` so local tracking data is not
accidentally committed.
Tracker experiment naming defaults to the repository root name unless
`tracking.experiment_name` overrides it.
The main process uploads `config.yaml`, finalized reports and the files
listed in verified, committed recovery manifests.

After implementing the dataset wrapper, run a local sweep and analyze it.

```bash
uv run dl-sweep experiments/lr_sweep.yaml
uv run dl-analyze --sweep experiments/lr_sweep.yaml
```

## What You Get

- the `mlflow` callback for local training runs
- epoch, RL episode, algorithm-update, and evaluation metric logging
- terminal run statuses mapped from the trainer lifecycle: `FINISHED` for
  completed runs, `FAILED` for failures, and `KILLED` for interruptions
- `dl-init --with-mlflow` scaffold support
- local `./mlruns` tracking defaults for generated experiment repositories
- logging of valid metrics once per split and evaluation ID
- runtime registration through dl-core's installed-extension entry points

Azure-backed MLflow wiring remains part of `dl-azure`.

## Companion Packages

- [`dl-core`](https://github.com/Blazkowiz47/dl-core)
- [`dl-azure`](https://github.com/Blazkowiz47/dl-azure)
- [`dl-wandb`](https://github.com/Blazkowiz47/dl-wandb)

## Docs

- [Documentation Index](https://github.com/Blazkowiz47/dl-mlflow/tree/main/readme)
- [GitHub Repository](https://github.com/Blazkowiz47/dl-mlflow)

## License

MIT. See [LICENSE](LICENSE).

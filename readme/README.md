# dl-mlflow Docs

`deep-learning-mlflow==0.0.17` requires `deep-learning-core>=0.1.17,<0.2`.

## What's New in 0.0.17?

- The MLflow callback logs valid values from finalized evaluations once per
  split and evaluation ID, and verifies committed recovery artifacts.
- The [scaffold extension](technical/1_callback_and_scaffold.md)
  adds a named callback and preserves existing project settings.

- [Release History](../RELEASES.md)
- [`dl-core`](https://github.com/Blazkowiz47/dl-core)
- [`dl-azure`](https://github.com/Blazkowiz47/dl-azure)
- [`dl-wandb`](https://github.com/Blazkowiz47/dl-wandb)

- [TLDR: Install And Enable](./tldr/1_install_and_enable.md)
- [Guide: Wiring MLflow](./guide/1_wiring_mlflow_into_an_experiment_repo.md)
- [Technical: Callback And Scaffold](./technical/1_callback_and_scaffold.md)

# Callback And Scaffold

With matching source checkouts, `dl-init --with-mlflow` adds a named
callback to `configs/base.yaml`, sets the sweep backend and ignores `mlruns/`.
It merges missing settings into existing mappings and rejects a conflicting
backend. The generated callback looks like this.

```yaml
callbacks:
  mlflow:
    type: mlflow
    run_name: null
    tracking_uri: ./mlruns
    log_config: true
```

Keep the mapping key stable across resumes. It identifies this callback in
the saved tracking session. The `type` selects its implementation.

The callback writes to a local `tracking_uri` by default and supports
`parent_run_id` for nested sweep runs.

Sweep-injected `tracking.tracking_uri` or `tracking.uri` is canonical for a
child run. A callback-level `tracking_uri` is used only as a fallback, followed
by the local `./mlruns` default.

On the main rank, the callback logs the valid values in each finalized
snapshot at the trainer's step. A second evaluation at the same step can
have a different evaluation ID. Replaying an ID for the same split during
the run has no effect. Legacy trainers can still supply phase-end logs.

For checkpoints, the callback verifies the published recovery manifest and
its files before uploading the shared state, rank files and finally the
manifest under `recovery_<id>/`. It skips incomplete or corrupt generations,
temporary files and checkpoint aliases. Finalized analysis reports, including
`final/metrics/summary.json`, `final/metrics/history.json`, `final/run_info.json`,
and the run's `config.yaml` remain available without a recovery checkpoint.

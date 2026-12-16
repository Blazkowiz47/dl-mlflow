"""Local MLflow callback for dl-core training loops."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlflow
import torch

from dl_core.core.base_callback import Callback
from dl_core.core.config_metadata import config_field
from dl_core.core.registry import register_callback

if TYPE_CHECKING:
    from dl_core.execution.monitoring import MetricResult


def _to_json_safe(value: Any) -> Any:
    """Convert nested config values into an MLflow-safe payload."""

    if isinstance(value, dict):
        return {str(key): _to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _extract_scalars(logs: dict[str, Any] | None) -> dict[str, float]:
    """Extract scalar metrics from a callback log payload."""

    if not logs:
        return {}

    scalars: dict[str, float] = {}
    for key, value in logs.items():
        if isinstance(value, bool):
            continue
        try:
            if isinstance(value, (int, float)):
                scalar = float(value)
            elif isinstance(value, torch.Tensor) and value.numel() == 1:
                scalar = float(value.item())
            elif hasattr(value, "item") and callable(value.item):
                scalar = float(value.item())
            else:
                continue
        except Exception:
            continue
        if math.isfinite(scalar):
            scalars[key] = scalar
    return scalars


def _flatten_dict(
    value: dict[str, Any],
    parent_key: str = "",
    sep: str = ".",
) -> dict[str, Any]:
    """Flatten a nested configuration dictionary for MLflow params."""

    items: list[tuple[str, Any]] = []
    for key, item in value.items():
        flat_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(item, dict):
            items.extend(_flatten_dict(item, flat_key, sep=sep).items())
            continue
        items.append((flat_key, _to_json_safe(item)))
    return dict(items)


@register_callback("mlflow")
class MlflowCallback(Callback):
    """Log local training metadata and metrics to MLflow."""

    scope = "main_rank"
    CONFIG_FIELDS = Callback.CONFIG_FIELDS + [
        config_field(
            "experiment_name",
            "str | None",
            "Optional MLflow experiment override for this training run.",
            default=None,
        ),
        config_field(
            "run_name",
            "str | None",
            "Optional MLflow child run name override.",
            default=None,
        ),
        config_field(
            "tracking_uri",
            "str | None",
            "Optional callback-level MLflow tracking URI fallback.",
            default=None,
        ),
        config_field(
            "parent_run_id",
            "str | None",
            "Parent MLflow run id used for sweep nesting.",
            default=None,
        ),
        config_field(
            "run_id_file",
            "str | None",
            "Optional file path where the active MLflow run id is written.",
            default=None,
        ),
        config_field(
            "log_config",
            "bool",
            "Log the flattened trainer config as MLflow params.",
            default=True,
        ),
    ]

    def __init__(
        self,
        experiment_name: str | None = None,
        run_name: str | None = None,
        tracking_uri: str | None = None,
        parent_run_id: str | None = None,
        run_id_file: str | None = None,
        log_config: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            experiment_name=experiment_name,
            run_name=run_name,
            tracking_uri=tracking_uri,
            parent_run_id=parent_run_id,
            run_id_file=run_id_file,
            log_config=log_config,
            **kwargs,
        )
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.tracking_uri = tracking_uri
        self.parent_run_id = parent_run_id
        self.run_id_file = run_id_file
        self.log_config = log_config
        self.run: Any | None = None
        self._evaluations: dict[str, set[str | int]] = {}
        self._uploaded_manifest: Path | None = None

    def _resolve_experiment_name(self) -> str:
        """Return the MLflow experiment name for the current training run."""

        trainer_config = getattr(self.trainer, "config", {})
        tracking = trainer_config.get("tracking", {})
        experiment = trainer_config.get("experiment", {})
        return (
            tracking.get("experiment_name")
            or experiment.get("name")
            or self.experiment_name
            or "default"
        )

    def _resolve_tracking_uri(self) -> str:
        """Return the MLflow tracking URI for the current training run."""
        trainer_config = getattr(self.trainer, "config", {})
        tracking = trainer_config.get("tracking", {})
        return (
            tracking.get("tracking_uri")
            or tracking.get("uri")
            or self.tracking_uri
            or "./mlruns"
        )

    def _resolve_parent_run_id(self) -> str | None:
        """Return the parent MLflow run id when sweep nesting is enabled."""
        trainer_config = getattr(self.trainer, "config", {})
        tracking = trainer_config.get("tracking", {})
        return (
            self.parent_run_id
            or tracking.get("parent_run_id")
            or tracking.get("context")
        )

    def _resolve_run_name(self) -> str | None:
        """Return the MLflow run name for the current training run."""

        trainer_config = getattr(self.trainer, "config", {})
        runtime = trainer_config.get("runtime", {})
        tracking = trainer_config.get("tracking", {})
        return tracking.get("run_name") or runtime.get("name") or self.run_name

    def _log_params(self) -> None:
        """Log flattened trainer config into MLflow parameters."""

        trainer_config = getattr(self.trainer, "config", {})
        try:
            mlflow.log_params(_flatten_dict(trainer_config))
        except Exception as exc:
            self.logger.warning(f"Failed to log MLflow parameters: {exc}")

    def _log_artifact_if_exists(self, path: Path, artifact_path: str | None) -> None:
        """Upload one artifact if it exists on disk."""

        if not path.is_file() or path.is_symlink():
            return

        try:
            mlflow.log_artifact(str(path), artifact_path=artifact_path)
        except Exception as exc:
            self.logger.warning(f"Failed to upload artifact {path.name}: {exc}")

    def _log_reports(self, directory: Path) -> None:
        """Publish reports separately from recovery state and checkpoint aliases."""
        for name in ("run_info.json", "report.json", "report.html"):
            self._log_artifact_if_exists(directory / name, directory.name)
        for name in ("metrics", "plots", "eval", "logs", "tracking", "raw"):
            root = directory / name
            if root.is_symlink():
                continue
            for path in root.rglob("*"):
                if path.name.startswith(".") or path.suffix in {".pth", ".pt", ".tmp"}:
                    continue
                destination = path.parent.relative_to(directory.parent)
                self._log_artifact_if_exists(path, destination.as_posix())

    def _write_run_id_file(self) -> None:
        """Persist the active run id for sweep bookkeeping when requested."""

        if not self.run_id_file or self.run is None:
            return

        try:
            Path(self.run_id_file).write_text(
                self.run.info.run_id,
                encoding="utf-8",
            )
        except Exception as exc:
            self.logger.warning(f"Failed to write MLflow run id file: {exc}")

    def _write_tracking_session(self, tracking_uri: str) -> None:
        """Persist MLflow session metadata inside the local artifact directory."""
        artifact_manager = getattr(self.trainer, "artifact_manager", None)
        if artifact_manager is None:
            return
        if not hasattr(artifact_manager, "save_tracking_session"):
            return
        if self.run is None:
            return

        parent_run_id = self._resolve_parent_run_id()
        session_data = {
            "backend": "mlflow",
            "callback_id": getattr(self, "callback_id", "mlflow"),
            "run_id": self.run.info.run_id,
            "run_name": self._resolve_run_name(),
            "tracking_uri": tracking_uri,
            "experiment_name": self._resolve_experiment_name(),
            "parent_run_id": parent_run_id,
        }
        artifact_manager.save_tracking_session(session_data)

    def on_training_start(self, logs: dict[str, Any] | None = None) -> None:
        """Initialize the MLflow run at the beginning of training."""

        super().on_training_start(logs)
        if not self.is_main_process():
            return
        if self.run is not None:
            return

        tracking_uri = self._resolve_tracking_uri()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(self._resolve_experiment_name())

        parent_run_id = self._resolve_parent_run_id()
        if parent_run_id:
            self.run = mlflow.start_run(
                run_name=self._resolve_run_name(),
                parent_run_id=parent_run_id,
                nested=True,
            )
        else:
            self.run = mlflow.start_run(run_name=self._resolve_run_name())

        self._evaluations.clear()
        self._uploaded_manifest = None
        self._write_run_id_file()
        self._write_tracking_session(tracking_uri)
        if self.log_config:
            self._log_params()

    def on_snapshot(
        self,
        split: str,
        index: int,
        evaluation_id: str | int,
        results: Mapping[str, MetricResult],
    ) -> None:
        """Publish valid outputs once, even when several evaluations share a step."""
        if not self.is_main_process() or self.run is None:
            return
        seen = self._evaluations.setdefault(split, set())
        if evaluation_id in seen:
            return
        seen.add(evaluation_id)
        scalars = {
            key: result.value
            for key, result in results.items()
            if result.value is not None
        }
        if scalars:
            try:
                mlflow.log_metrics(scalars, step=index)
            except Exception as exc:
                self.logger.warning(f"Failed to log MLflow metrics: {exc}")

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Log non-phase epoch metrics to MLflow."""
        super().on_epoch_end(epoch, logs)
        self._log_metrics(epoch, logs, phase=None)

    def on_train_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Log train metrics to MLflow."""
        super().on_train_end(epoch, logs)
        self._log_metrics(epoch, logs, phase="train")

    def on_validation_end(
        self,
        epoch: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        """Log validation metrics to MLflow."""
        super().on_validation_end(epoch, logs)
        self._log_metrics(epoch, logs, phase="validation")

    def on_test_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        """Log test metrics to MLflow."""
        super().on_test_end(epoch, logs)
        self._log_metrics(epoch, logs, phase="test")

    def on_episode_end(
        self,
        episode: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        """Log one completed training episode."""
        if logs and logs.get("phase") == "evaluation":
            return
        step = int(logs.get("global_step", episode)) if logs else episode
        self._log_metrics(step, logs)

    def on_update_end(
        self,
        update: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        """Log one completed RL optimizer update."""
        step = int(logs.get("global_step", update)) if logs else update
        self._log_metrics(step, logs)

    def on_evaluation_end(
        self,
        step: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        """Log one aggregate RL evaluation."""
        self._log_metrics(step, logs)

    def _log_metrics(
        self,
        epoch: int,
        logs: dict[str, Any] | None,
        *,
        phase: str | None = None,
    ) -> None:
        """Log scalar metrics to MLflow with consistent step numbering."""
        if not self.is_main_process():
            return
        if self.run is None or phase in self._evaluations:
            return

        scalars = _extract_scalars(logs)
        if phase is None:
            scalars = {
                key: value
                for key, value in scalars.items()
                if not key.startswith(("train/", "validation/", "test/"))
            }
        else:
            scalars = {
                f"{phase}/{key}": value
                for key, value in scalars.items()
            }
        if not scalars:
            return

        try:
            mlflow.log_metrics(scalars, step=epoch)
        except Exception as exc:
            self.logger.warning(f"Failed to log MLflow metrics: {exc}")

    def on_training_end(self, logs: dict[str, Any] | None = None) -> None:
        """Handle end-of-training bookkeeping before trainer finalization."""

        super().on_training_end(logs)
        if not self.is_main_process():
            return
        if self.run is None:
            return

    def on_training_finalized(self, logs: dict[str, Any] | None = None) -> None:
        """Upload final artifacts after trainer finalization and close the run."""

        super().on_training_finalized(logs)
        if not self.is_main_process():
            return
        if self.run is None:
            return

        artifact_manager = getattr(self.trainer, "artifact_manager", None)
        if artifact_manager is not None:
            run_dir = Path(artifact_manager.run_dir)
            self._log_reports(run_dir / "final")
            self._log_artifact_if_exists(run_dir / "config.yaml", None)
        run_status = (logs or {}).get("status", "completed")
        mlflow_status = {
            "completed": "FINISHED",
            "failed": "FAILED",
            "interrupted": "KILLED",
        }.get(str(run_status), "FAILED")
        try:
            mlflow.end_run(status=mlflow_status)
        finally:
            self.run = None

    def on_checkpoint(self, epoch: int, metrics: dict[str, Any]) -> None:
        """Upload only files covered by a published recovery manifest."""
        super().on_checkpoint(epoch, metrics)
        if not self.is_main_process() or self.run is None:
            return
        recovery = getattr(self.trainer, "recovery", None)
        if recovery is None:
            manager = getattr(self.trainer, "artifact_manager", None)
            if manager is not None and hasattr(manager, "get_epoch_dir"):
                self._log_reports(Path(manager.get_epoch_dir(epoch)))
            return
        manifest = getattr(recovery, "latest_manifest", None)
        if manifest is None or manifest == self._uploaded_manifest:
            return

        from dl_core.recovery.store import committed_files

        try:
            files = committed_files(manifest)
            # The manifest is last. A failed data upload must not publish it.
            for path in files:
                destination = path.parent.relative_to(manifest.parent.parent)
                mlflow.log_artifact(str(path), artifact_path=destination.as_posix())
        except Exception as exc:
            self.logger.warning(f"Failed to upload recovery {manifest}: {exc}")
            return
        self._uploaded_manifest = manifest

"""Offline tracking checks using real core snapshots and recovery commits."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock, call

import pytest

from dl_core.core.base_callback import CallbackList
from dl_core.core.registry import CALLBACK_REGISTRY
from dl_core.execution.monitoring import MetricResult, MetricStatus
from dl_core.recovery.store import RecoveryStore

import dl_mlflow  # noqa: F401


@pytest.fixture
def tracker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[CallbackList, Mock]:
    """Create a named tracker with an offline SDK and local run directory."""
    sdk = Mock()
    sdk.start_run.return_value.info.run_id = "offline"
    monkeypatch.setattr("dl_mlflow.callbacks.mlflow.mlflow", sdk)
    callback = CALLBACK_REGISTRY.get("mlflow", log_config=False)
    callback.configure(callback_id="experiment_log")
    assert callback.scope == "main_rank"
    callbacks = CallbackList([callback])
    callbacks.set_trainer(
        SimpleNamespace(
            accelerator=Mock(is_main_process=Mock(return_value=True)),
            artifact_manager=Mock(run_dir=tmp_path),
            recovery=SimpleNamespace(latest_manifest=None),
        )
    )
    return callbacks, sdk


def test_snapshot_is_logged_once(tracker: tuple[CallbackList, Mock]) -> None:
    """Count distinct evaluations and exclude invalid siblings and duplicate logs."""
    callbacks, sdk = tracker
    callbacks.on_training_start()
    session = callbacks.trainer.artifact_manager.save_tracking_session.call_args.args[0]
    assert session["callback_id"] == "experiment_log"
    assert session["run_id"] == "offline"
    results = MappingProxyType(
        {
            "validation/loss": MetricResult(0.25),
            "validation/accuracy": MetricResult(status=MetricStatus.SKIPPED),
            "validation/auc": MetricResult(float("nan")),
        }
    )
    callbacks.on_snapshot("train", 4, "train:4", {"train/loss": MetricResult(1.0)})
    callbacks.on_train_end(4, {"loss": 1.0})
    for identity in ("a", "b", "a"):
        callbacks.on_snapshot("validation", 4, identity, results)
        callbacks.on_validation_end(4, {"loss": 0.25})
    callbacks.on_snapshot("test", 4, "a", {"test/loss": MetricResult(0.5)})
    callbacks.on_test_end(4, {"loss": 0.5})
    callbacks.on_iteration_end(
        4, {"train/loss": 1.0, "validation/loss": 0.25, "test/loss": 0.5}
    )
    callbacks.on_iteration_end(5, {"validation/loss": 0.25, "test/loss": 0.5})
    assert sdk.log_metrics.call_args_list == [
        call({"train/loss": 1.0}, step=4),
        call({"validation/loss": 0.25}, step=4),
        call({"validation/loss": 0.25}, step=4),
        call({"test/loss": 0.5}, step=4),
    ]


def test_only_verified_commits_are_uploaded(
    tracker: tuple[CallbackList, Mock], tmp_path: Path
) -> None:
    """An uncommitted generation and unrelated files are never uploaded."""
    callbacks, sdk = tracker
    callbacks.on_training_start()
    store = RecoveryStore(
        tmp_path / "recovery",
        run_id="run",
        attempt_id="attempt",
        config_fingerprint="cfg",
    )
    manifest = store.save(4, {"state": 1}, {"local": 2})
    (manifest.parent / "extra.pth").write_text("unpublished")
    recovery = callbacks.trainer.recovery
    callbacks.on_checkpoint(4, {})
    recovery.latest_manifest = tmp_path / "unpublished" / "manifest.json"
    recovery.latest_manifest.parent.mkdir()
    recovery.latest_manifest.write_text(manifest.read_text())
    callbacks.on_checkpoint(4, {})
    sdk.log_artifact.assert_not_called()
    recovery.latest_manifest = manifest
    shared = manifest.parent / "shared.pth"
    payload = shared.read_bytes()
    shared.write_bytes(b"corrupt")
    callbacks.on_checkpoint(4, {})
    sdk.log_artifact.assert_not_called()
    shared.write_bytes(payload)

    # An upload error cannot advertise a complete checkpoint or prevent retry.
    upload = sdk.log_artifact
    upload.side_effect = OSError("simulated storage failure")
    callbacks.on_checkpoint(4, {})
    upload.assert_called_once()
    assert upload.call_args.args[0] != str(manifest)
    sdk.reset_mock(side_effect=True)
    callbacks.on_checkpoint(4, {})
    callbacks.on_checkpoint(4, {})
    uploads = sdk.log_artifact.call_args_list
    assert uploads[-1] == call(str(manifest), artifact_path=manifest.parent.name)
    assert len(uploads) == 3
    assert {
        (Path(event.args[0]).name, event.kwargs["artifact_path"]) for event in uploads
    } == {
        ("shared.pth", manifest.parent.name),
        ("rank_0.pth", f"{manifest.parent.name}/ranks"),
        ("manifest.json", manifest.parent.name),
    }


def test_non_main_rank_has_no_side_effects(tracker: tuple[CallbackList, Mock]) -> None:
    """Only the main process can initialize a run, log, upload or finish."""
    callbacks, sdk = tracker
    callbacks.trainer.accelerator.is_main_process.return_value = False
    callbacks.on_training_start()
    callbacks.on_snapshot("test", 2, 1, {"test/loss": MetricResult(0.5)})
    callbacks.on_checkpoint(2, {})
    callbacks.on_training_finalized()
    assert not sdk.mock_calls
    callbacks.trainer.artifact_manager.save_tracking_session.assert_not_called()


def test_final_reports_exclude_checkpoint_aliases(
    tracker: tuple[CallbackList, Mock], tmp_path: Path
) -> None:
    """Legacy summaries remain available without publishing uncommitted weights."""
    callbacks, sdk = tracker
    callbacks.on_training_start()
    reports = (
        "config.yaml",
        "final/run_info.json",
        "final/metrics/summary.json",
        "final/metrics/history.json",
        "final/report.html",
    )
    for name in (
        *reports,
        "final/checkpoints/latest.pth",
        "final/metrics/.pending.tmp",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("data")
    callbacks.on_training_finalized()
    assert {
        Path(event.args[0]).relative_to(tmp_path).as_posix()
        for event in sdk.log_artifact.call_args_list
    } == set(reports)
    sdk.log_artifacts.assert_not_called()

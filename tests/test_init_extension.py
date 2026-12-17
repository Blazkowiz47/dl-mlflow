"""Tests for the local MLflow init extension plugin."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dl_core.init_extensions import ProjectNames, ScaffoldContext

from dl_mlflow.init_extension import MlflowInitExtension


@pytest.fixture
def context(tmp_path: Path) -> ScaffoldContext:
    """A project with no metric logger and custom sweep settings."""
    return ScaffoldContext(
        target_dir=tmp_path,
        templates_dir=tmp_path,
        project=ProjectNames(
            project_name="demo",
            project_slug="demo",
            component_name="demo",
            dataset_name="demo",
            dataset_class_name="DemoDataset",
            model_name="resnet_example",
            model_class_name="ResNetExample",
            trainer_name="demo",
            trainer_class_name="DemoTrainer",
        ),
        files={
            Path("pyproject.toml"): (
                "[project]\n"
                "dependencies = [\n"
                '    "deep-learning-core",\n'
                "]\n"
            ),
            Path("README.md"): "# demo\n",
            Path("src") / "bootstrap.py": (
                '"""Project bootstrap hooks for local component loading."""\n'
            ),
            Path("configs/base.yaml"): "callbacks: {custom: {type: logger}}\n",
            Path("configs/base_sweep.yaml"): (
                "tracking:\n"
                "  # experiment_name: demo\n"
                "  # Optional tracker destination override. Defaults to the repository root name.\n"
                "  # sweep_name: demo\n"
                "  # Optional sweep grouping override. Defaults to the sweep filename.\n"
                '  run_name_template: "lr_${optimizers.classifier.lr}"\n'
                '  description_template: "learning_rate=${optimizers.classifier.lr}"\n'
            ),
        },
        enabled_extensions={"mlflow"},
    )


def test_mlflow_tracking_rejects_conflicting_backend(context: ScaffoldContext) -> None:
    """Reject a different sweep backend even with an inline mapping."""
    context.set_file("configs/base_sweep.yaml", "tracking: {backend: wandb}\n")
    with pytest.raises(ValueError, match="backend"):
        MlflowInitExtension().apply(context)


def test_mlflow_init_extension_updates_scaffold_files(context: ScaffoldContext) -> None:
    """Merge the callback and sweep configuration exactly once."""
    extension = MlflowInitExtension()
    extension.apply(context)
    files = context.files.copy()
    extension.apply(context)
    assert context.files == files

    callbacks = yaml.safe_load(context.get_file("configs/base.yaml"))["callbacks"]
    assert callbacks["custom"] == {"type": "logger"}
    assert callbacks["mlflow"] == {
        "type": "mlflow",
        "run_name": None,
        "tracking_uri": "./mlruns",
        "log_config": True,
    }

    pyproject_text = context.get_file("pyproject.toml")
    assert '"deep-learning-core"' in pyproject_text
    assert '"deep-learning-core[mlflow]"' not in pyproject_text
    assert '"deep-learning-mlflow>=0.0.17,<0.1"' in pyproject_text
    assert "mlruns/" in context.get_file(".gitignore")
    assert "import dl_mlflow" in context.get_file(Path("src") / "bootstrap.py")
    assert "backend: mlflow" in context.get_file(
        Path("configs") / "base_sweep.yaml"
    )
    assert "# experiment_name: demo" in context.get_file(
        Path("configs") / "base_sweep.yaml"
    )
    assert "# sweep_name: demo" in context.get_file(
        Path("configs") / "base_sweep.yaml"
    )
    assert "callbacks:" in context.get_file(Path("configs") / "base.yaml")
    assert "experiment_name:" not in context.get_file(Path("configs") / "base.yaml")


def test_preserves_project_settings(context: ScaffoldContext) -> None:
    """Project-specific mlflow options take precedence over defaults."""
    context.set_file(
        "configs/base.yaml", "callbacks: {mlflow: {type: mlflow, log_config: false}}\n"
    )
    context.set_file("configs/base_sweep.yaml", "tracking: {tracking_uri: ./local}\n")
    MlflowInitExtension().apply(context)

    callbacks = yaml.safe_load(context.get_file("configs/base.yaml"))["callbacks"]
    assert callbacks["mlflow"]["log_config"] is False
    tracking = yaml.safe_load(context.get_file("configs/base_sweep.yaml"))["tracking"]
    assert tracking["tracking_uri"] == "./local"

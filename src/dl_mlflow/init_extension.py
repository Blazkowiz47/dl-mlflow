"""MLflow scaffold extension for dl-init."""

from __future__ import annotations

import argparse

from dl_core.init_extensions import InitExtension, ScaffoldContext


class MlflowInitExtension(InitExtension):
    """Expose local MLflow scaffold wiring when dl-mlflow is installed."""

    name = "mlflow"
    tracking_backend = "mlflow"

    def display_name(self) -> str:
        """Return the prompt label for MLflow support."""
        return "MLflow"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Register the local MLflow scaffold flag."""
        group = parser.add_mutually_exclusive_group()
        group.add_argument(
            "--with-mlflow",
            dest="with_mlflow",
            action="store_true",
            default=None,
            help="Include local MLflow callback wiring and tracking defaults.",
        )
        group.add_argument(
            "--without-mlflow",
            dest="with_mlflow",
            action="store_false",
            default=None,
            help="Exclude local MLflow scaffold wiring even when dl-mlflow is installed.",
        )

    def is_enabled(
        self,
        args: argparse.Namespace,
        discovered_extensions: dict[str, InitExtension],
    ) -> bool:
        """Enable MLflow wiring when explicitly requested."""

        del discovered_extensions
        return self.selection_state(args) is True

    def apply(self, context: ScaffoldContext) -> None:
        """Apply local MLflow-specific scaffold mutations."""

        if not hasattr(context, "add_callback") or not hasattr(context, "set_tracking"):
            raise RuntimeError(
                "Upgrade deep-learning-core to a version with structured scaffold "
                "support before running dl-init --with-mlflow."
            )
        context.add_dependency("deep-learning-mlflow>=0.0.17,<0.1")
        context.add_gitignore_patterns("mlruns/")
        context.append_bootstrap_import("import dl_mlflow  # noqa: F401")
        context.append_readme_note(
            "Local MLflow support is enabled. Review the `callbacks.mlflow` "
            "block in `configs/base.yaml` before training."
        )
        context.add_callback(
            "mlflow",
            "mlflow",
            run_name=None,
            tracking_uri="./mlruns",
            log_config=True,
        )
        context.set_tracking("mlflow", tracking_uri="./mlruns")

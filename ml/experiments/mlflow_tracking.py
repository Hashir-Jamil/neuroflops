from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow

from ml.experiments.config import ExperimentConfig
from ml.experiments.run_manager import RunContext


def setup_mlflow(config: ExperimentConfig) -> None:
    settings = config.mlflow_settings

    if not settings.enabled:
        return

    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_experiment(settings.experiment_name)


def flatten_dict(
        payload: dict[str, Any],
        prefix: str = "",
) -> dict[str, str | int | float | bool]:
    flattened: dict[str, str | int | float | bool] = {}

    for key, value in payload.items():
        full_key = f"{prefix}.{key}" if prefix else key

        if isinstance(value, dict):
            flattened.update(flatten_dict(value, prefix=full_key))

        elif isinstance(value, list):
            flattened[full_key] = json.dumps(value)

        elif isinstance(value, (str, int, float, bool)):
            flattened[full_key] = value

        elif value is None:
            flattened[full_key] = "null"

        else:
            flattened[full_key] = str(value)

    return flattened


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def log_metrics_from_mapping(
        metrics: dict[str, Any],
        prefix: str,
) -> None:
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            mlflow.log_metric(f"{prefix}.{key}", float(value))


def log_experiment_to_mlflow(
        config: ExperimentConfig,
        run_context: RunContext,
) -> None:
    settings = config.mlflow_settings

    if not settings.enabled:
        return

    setup_mlflow(config)

    with mlflow.start_run(run_name=run_context.run_id):
        mlflow.set_tags(
            {
                "project": "neuroflops",
                "run_id": run_context.run_id,
                "experiment_name": config.name,
                "dataset_namespace": config.dataset_namespace,
                "tracking_layer": "orchestration",
            }
        )

        mlflow.log_params(flatten_dict(config.raw))

        summary_path = run_context.run_dir / "experiment_summary.json"
        comparison_path = run_context.run_dir / "reports" / "training_comparison_report.json"
        promotion_path = run_context.run_dir / "registry" / "federated_promotion_decision.json"

        if summary_path.exists():
            mlflow.log_artifact(str(summary_path), artifact_path="summary")

        if comparison_path.exists():
            comparison = read_json(comparison_path)

            centralized_metrics = comparison["summaries"]["centralized"]["metrics"]
            local_metrics = comparison["summaries"]["local_only"]["metrics"]
            federated_metrics = comparison["summaries"]["federated"]["metrics"]

            log_metrics_from_mapping(centralized_metrics, prefix="centralized")
            log_metrics_from_mapping(local_metrics, prefix="local_only")
            log_metrics_from_mapping(federated_metrics, prefix="federated")

            if "deltas" in comparison:
                log_metrics_from_mapping(comparison["deltas"], prefix="delta")

        if promotion_path.exists():
            promotion = read_json(promotion_path)

            mlflow.log_metric(
                "promotion.approved",
                1.0 if promotion.get("approved") else 0.0,
            )

            evaluated_metrics = promotion.get("evaluated_metrics", {})

            for key, value in evaluated_metrics.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"promotion.{key}", float(value))

        if run_context.run_dir.exists():
            mlflow.log_artifacts(str(run_context.run_dir), artifact_path="run_snapshot")


import json
from pathlib import Path

from ml.reporting.comparison_report import (
    build_comparison_report,
    generate_and_write_comparison_report,
)


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file)


def test_build_comparison_report(tmp_path: Path) -> None:
    write_json(
        tmp_path / "artifacts/metrics/synthetic_centralized_metrics.json",
        {
            "dataset": "synthetic_neuro_v0",
            "model": "Simple3DCNN",
            "num_epochs": 5,
            "device": "cuda",
            "final": {
                "val_accuracy": 0.90,
                "val_precision": 0.88,
                "val_recall": 0.92,
                "val_f1": 0.90,
                "val_loss": 0.20,
            },
        },
        )

    write_json(
        tmp_path / "artifacts/metrics/local/all_local_site_metrics.json",
        [
            {
                "site_id": "site_a",
                "model": "Simple3DCNN",
                "num_samples": 100,
                "num_control": 50,
                "num_dementia": 50,
                "final": {
                    "val_accuracy": 0.80,
                    "val_precision": 0.78,
                    "val_recall": 0.82,
                    "val_f1": 0.80,
                    "val_loss": 0.35,
                },
            },
            {
                "site_id": "site_b",
                "model": "Simple3DCNN",
                "num_samples": 50,
                "num_control": 35,
                "num_dementia": 15,
                "final": {
                    "val_accuracy": 0.70,
                    "val_precision": 0.68,
                    "val_recall": 0.72,
                    "val_f1": 0.70,
                    "val_loss": 0.45,
                },
            },
        ],
        )

    write_json(
        tmp_path / "artifacts/metrics/federated/federated_summary.json",
        {
            "dataset": "synthetic_neuro_v0",
            "model": "Simple3DCNN",
            "aggregation_strategy": "weighted_fedavg",
            "num_rounds": 5,
            "local_epochs": 1,
            "num_clients": 2,
            "device": "cuda",
            "final": {
                "round": 5,
                "global_metrics": {
                    "val_accuracy": 0.86,
                    "val_precision": 0.84,
                    "val_recall": 0.88,
                    "val_f1": 0.86,
                    "val_loss": 0.25,
                },
                "eval_metrics_by_site": [
                    {
                        "site_id": "site_a",
                        "num_val_examples": 20,
                        "val_accuracy": 0.85,
                        "val_precision": 0.83,
                        "val_recall": 0.87,
                        "val_f1": 0.85,
                        "val_loss": 0.26,
                    }
                ],
            },
        },
        )

    report = build_comparison_report(tmp_path)

    assert report["summaries"]["centralized"]["metrics"]["val_f1"] == 0.90
    assert report["summaries"]["federated"]["metrics"]["val_f1"] == 0.86

    local_metrics = report["summaries"]["local_only"]["metrics"]

    assert round(local_metrics["weighted_val_f1"], 4) == 0.7667
    assert report["best_by_val_f1"]["training_mode"] == "centralized"


def test_generate_and_write_comparison_report(tmp_path: Path) -> None:
    write_json(
        tmp_path / "artifacts/metrics/synthetic_centralized_metrics.json",
        {
            "dataset": "synthetic_neuro_v0",
            "model": "Simple3DCNN",
            "num_epochs": 5,
            "device": "cuda",
            "final": {
                "val_accuracy": 0.90,
                "val_precision": 0.88,
                "val_recall": 0.92,
                "val_f1": 0.90,
                "val_loss": 0.20,
            },
        },
        )

    write_json(
        tmp_path / "artifacts/metrics/local/all_local_site_metrics.json",
        [
            {
                "site_id": "site_a",
                "model": "Simple3DCNN",
                "num_samples": 100,
                "num_control": 50,
                "num_dementia": 50,
                "final": {
                    "val_accuracy": 0.80,
                    "val_precision": 0.78,
                    "val_recall": 0.82,
                    "val_f1": 0.80,
                    "val_loss": 0.35,
                },
            }
        ],
        )

    write_json(
        tmp_path / "artifacts/metrics/federated/federated_summary.json",
        {
            "dataset": "synthetic_neuro_v0",
            "model": "Simple3DCNN",
            "aggregation_strategy": "weighted_fedavg",
            "num_rounds": 5,
            "local_epochs": 1,
            "num_clients": 1,
            "device": "cuda",
            "final": {
                "round": 5,
                "global_metrics": {
                    "val_accuracy": 0.86,
                    "val_precision": 0.84,
                    "val_recall": 0.88,
                    "val_f1": 0.86,
                    "val_loss": 0.25,
                },
                "eval_metrics_by_site": [],
            },
        },
        )

    json_path, markdown_path = generate_and_write_comparison_report(tmp_path)

    assert json_path.exists()
    assert markdown_path.exists()
    assert "Training Comparison Report" in markdown_path.read_text(encoding="utf-8")
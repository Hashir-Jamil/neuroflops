from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


METRIC_KEYS = [
    "val_accuracy",
    "val_precision",
    "val_recall",
    "val_f1",
    "val_loss",
]


@dataclass(frozen=True)
class TrainingModeSummary:
    training_mode: str
    model: str
    metrics: dict[str, float]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "training_mode": self.training_mode,
            "model": self.model,
            "metrics": self.metrics,
            "metadata": self.metadata,
        }


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required artifact not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    return path


def extract_metrics(payload: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(payload[key])
        for key in METRIC_KEYS
        if key in payload
    }


def summarize_centralized(metrics_path: Path) -> TrainingModeSummary:
    payload = read_json(metrics_path)
    final_metrics = payload["final"]

    return TrainingModeSummary(
        training_mode="centralized",
        model=payload.get("model", "unknown"),
        metrics=extract_metrics(final_metrics),
        metadata={
            "dataset": payload.get("dataset"),
            "num_epochs": payload.get("num_epochs"),
            "device": payload.get("device"),
            "source_path": str(metrics_path),
        },
    )


def summarize_local_only(metrics_path: Path) -> TrainingModeSummary:
    payload = read_json(metrics_path)

    if not isinstance(payload, list):
        raise ValueError("Local-only metrics payload must be a list of site results.")

    site_summaries = []

    for site_payload in payload:
        final_metrics = site_payload["final"]

        site_summaries.append(
            {
                "site_id": site_payload["site_id"],
                "num_samples": int(site_payload["num_samples"]),
                "num_control": int(site_payload["num_control"]),
                "num_dementia": int(site_payload["num_dementia"]),
                "metrics": extract_metrics(final_metrics),
            }
        )

    site_count = len(site_summaries)

    if site_count == 0:
        raise ValueError("Local-only metrics payload contains no site results.")

    unweighted_metrics = average_site_metrics(site_summaries)
    weighted_metrics = weighted_average_site_metrics(site_summaries)

    return TrainingModeSummary(
        training_mode="local_only",
        model=payload[0].get("model", "unknown"),
        metrics={
            **{f"unweighted_{key}": value for key, value in unweighted_metrics.items()},
            **{f"weighted_{key}": value for key, value in weighted_metrics.items()},
        },
        metadata={
            "num_sites": site_count,
            "source_path": str(metrics_path),
            "sites": site_summaries,
        },
    )


def summarize_federated(metrics_path: Path) -> TrainingModeSummary:
    payload = read_json(metrics_path)
    final_round = payload["final"]

    return TrainingModeSummary(
        training_mode="federated",
        model=payload.get("model", "unknown"),
        metrics=extract_metrics(final_round["global_metrics"]),
        metadata={
            "dataset": payload.get("dataset"),
            "aggregation_strategy": payload.get("aggregation_strategy"),
            "num_rounds": payload.get("num_rounds"),
            "successful_rounds": payload.get("successful_rounds"),
            "failed_rounds": payload.get("failed_rounds"),
            "local_epochs": payload.get("local_epochs"),
            "num_clients": payload.get("num_clients"),
            "client_dropout": payload.get("client_dropout"),
            "device": payload.get("device"),
            "source_path": str(metrics_path),
            "final_round": final_round.get("round"),
            "final_round_status": final_round.get("status"),
            "site_metrics": final_round.get("eval_metrics_by_site", []),
        },
    )


def average_site_metrics(site_summaries: list[dict[str, Any]]) -> dict[str, float]:
    metric_names = sorted(
        {
            metric_name
            for site in site_summaries
            for metric_name in site["metrics"].keys()
        }
    )

    return {
        metric_name: sum(site["metrics"].get(metric_name, 0.0) for site in site_summaries)
                     / len(site_summaries)
        for metric_name in metric_names
    }


def weighted_average_site_metrics(site_summaries: list[dict[str, Any]]) -> dict[str, float]:
    total_samples = sum(site["num_samples"] for site in site_summaries)

    if total_samples <= 0:
        raise ValueError("Total local-only site samples must be positive.")

    metric_names = sorted(
        {
            metric_name
            for site in site_summaries
            for metric_name in site["metrics"].keys()
        }
    )

    return {
        metric_name: sum(
            site["metrics"].get(metric_name, 0.0) * site["num_samples"]
            for site in site_summaries
        )
                     / total_samples
        for metric_name in metric_names
    }


def select_best_mode(report_payload: dict[str, Any], metric_name: str = "val_f1") -> dict[str, Any]:
    candidates = []

    centralized = report_payload["summaries"]["centralized"]["metrics"]
    federated = report_payload["summaries"]["federated"]["metrics"]
    local_only = report_payload["summaries"]["local_only"]["metrics"]

    if metric_name in centralized:
        candidates.append(
            {
                "training_mode": "centralized",
                "metric": metric_name,
                "value": centralized[metric_name],
            }
        )

    if metric_name in federated:
        candidates.append(
            {
                "training_mode": "federated",
                "metric": metric_name,
                "value": federated[metric_name],
            }
        )

    weighted_local_metric = f"weighted_{metric_name}"

    if weighted_local_metric in local_only:
        candidates.append(
            {
                "training_mode": "local_only_weighted_average",
                "metric": weighted_local_metric,
                "value": local_only[weighted_local_metric],
            }
        )

    if not candidates:
        raise ValueError(f"No candidates found for metric: {metric_name}")

    return max(candidates, key=lambda candidate: candidate["value"])


def build_comparison_report(project_root: Path) -> dict[str, Any]:
    centralized = summarize_centralized(
        project_root / "artifacts/metrics/synthetic_centralized_metrics.json"
    )

    local_only = summarize_local_only(
        project_root / "artifacts/metrics/local/all_local_site_metrics.json"
    )

    federated = summarize_federated(
        project_root / "artifacts/metrics/federated/federated_summary.json"
    )

    report_payload = {
        "project": "neuroflops",
        "report_name": "centralized_vs_local_only_vs_federated",
        "summaries": {
            "centralized": centralized.to_dict(),
            "local_only": local_only.to_dict(),
            "federated": federated.to_dict(),
        },
        "comparison_notes": [
            "Centralized training acts as the upper-bound control because all data is pooled.",
            "Local-only training shows isolated site performance without collaboration.",
            "Federated training evaluates whether shared learning improves over isolated local models without moving raw site data.",
            "Local-only metrics include both unweighted and sample-weighted site averages.",
        ],
    }

    report_payload["best_by_val_f1"] = select_best_mode(report_payload, metric_name="val_f1")
    report_payload["deltas"] = compute_metric_deltas(report_payload)

    return report_payload


def compute_metric_deltas(report_payload: dict[str, Any]) -> dict[str, float]:
    centralized = report_payload["summaries"]["centralized"]["metrics"]
    federated = report_payload["summaries"]["federated"]["metrics"]
    local_only = report_payload["summaries"]["local_only"]["metrics"]

    deltas: dict[str, float] = {}

    for metric_name in ["val_accuracy", "val_precision", "val_recall", "val_f1"]:
        if metric_name in federated and metric_name in centralized:
            deltas[f"federated_minus_centralized_{metric_name}"] = (
                    federated[metric_name] - centralized[metric_name]
            )

        weighted_local_metric = f"weighted_{metric_name}"

        if metric_name in federated and weighted_local_metric in local_only:
            deltas[f"federated_minus_local_weighted_{metric_name}"] = (
                    federated[metric_name] - local_only[weighted_local_metric]
            )

    return deltas


def format_metric(value: float | None) -> str:
    if value is None:
        return "n/a"

    return f"{value:.4f}"


def generate_markdown_report(report_payload: dict[str, Any]) -> str:
    centralized = report_payload["summaries"]["centralized"]
    local_only = report_payload["summaries"]["local_only"]
    federated = report_payload["summaries"]["federated"]

    centralized_metrics = centralized["metrics"]
    local_metrics = local_only["metrics"]
    federated_metrics = federated["metrics"]
    federated_metadata = federated["metadata"]

    best = report_payload["best_by_val_f1"]

    lines = [
        "# Training Comparison Report",
        "",
        "## Summary",
        "",
        "| Training mode | Accuracy | Precision | Recall | F1 | Loss |",
        "|---|---:|---:|---:|---:|---:|",
        (
            "| Centralized | "
            f"{format_metric(centralized_metrics.get('val_accuracy'))} | "
            f"{format_metric(centralized_metrics.get('val_precision'))} | "
            f"{format_metric(centralized_metrics.get('val_recall'))} | "
            f"{format_metric(centralized_metrics.get('val_f1'))} | "
            f"{format_metric(centralized_metrics.get('val_loss'))} |"
        ),
        (
            "| Local-only weighted avg | "
            f"{format_metric(local_metrics.get('weighted_val_accuracy'))} | "
            f"{format_metric(local_metrics.get('weighted_val_precision'))} | "
            f"{format_metric(local_metrics.get('weighted_val_recall'))} | "
            f"{format_metric(local_metrics.get('weighted_val_f1'))} | "
            f"{format_metric(local_metrics.get('weighted_val_loss'))} |"
        ),
        (
            "| Federated | "
            f"{format_metric(federated_metrics.get('val_accuracy'))} | "
            f"{format_metric(federated_metrics.get('val_precision'))} | "
            f"{format_metric(federated_metrics.get('val_recall'))} | "
            f"{format_metric(federated_metrics.get('val_f1'))} | "
            f"{format_metric(federated_metrics.get('val_loss'))} |"
        ),
        "",
        "## Best mode by validation F1",
        "",
        (
            f"- **{best['training_mode']}** achieved "
            f"**{best['value']:.4f}** on **{best['metric']}**."
        ),
        "",
        "## Federated run health",
        "",
        f"- Total rounds: **{federated_metadata.get('num_rounds')}**",
        f"- Successful rounds: **{federated_metadata.get('successful_rounds')}**",
        f"- Failed rounds: **{federated_metadata.get('failed_rounds')}**",
        f"- Final round status: **{federated_metadata.get('final_round_status')}**",
        f"- Client dropout: **{federated_metadata.get('client_dropout')}**",
        "",
        "## Federated deltas",
        "",
        "| Delta | Value |",
        "|---|---:|",
    ]

    for delta_name, delta_value in report_payload["deltas"].items():
        lines.append(f"| {delta_name} | {delta_value:.4f} |")

    lines.extend(
        [
            "",
            "## Local-only site details",
            "",
            "| Site | Samples | Control | Dementia | Accuracy | F1 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for site in local_only["metadata"]["sites"]:
        site_metrics = site["metrics"]
        lines.append(
            "| "
            f"{site['site_id']} | "
            f"{site['num_samples']} | "
            f"{site['num_control']} | "
            f"{site['num_dementia']} | "
            f"{format_metric(site_metrics.get('val_accuracy'))} | "
            f"{format_metric(site_metrics.get('val_f1'))} |"
        )

    lines.extend(
        [
            "",
            "## Federated site details from final round",
            "",
            "| Site | Validation examples | Accuracy | Precision | Recall | F1 | Loss |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for site in federated["metadata"]["site_metrics"]:
        lines.append(
            "| "
            f"{site['site_id']} | "
            f"{site['num_val_examples']} | "
            f"{format_metric(site.get('val_accuracy'))} | "
            f"{format_metric(site.get('val_precision'))} | "
            f"{format_metric(site.get('val_recall'))} | "
            f"{format_metric(site.get('val_f1'))} | "
            f"{format_metric(site.get('val_loss'))} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Centralized training is the pooled-data reference point.",
            "- Local-only training shows how isolated sites perform without collaboration.",
            "- Federated training should be evaluated against the local-only weighted average, not only against centralized training.",
            "- In a real neuroimaging workflow, deployment should be blocked if global metrics improve while one site regresses severely.",
        ]
    )

    return "\n".join(lines) + "\n"


def generate_and_write_comparison_report(project_root: Path) -> tuple[Path, Path]:
    report_payload = build_comparison_report(project_root)

    json_path = project_root / "artifacts/reports/training_comparison_report.json"
    markdown_path = project_root / "artifacts/reports/training_comparison_report.md"

    write_json(report_payload, json_path)

    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(
        generate_markdown_report(report_payload),
        encoding="utf-8",
    )

    return json_path, markdown_path


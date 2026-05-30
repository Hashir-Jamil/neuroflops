from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PromotionPolicy:
    min_federated_f1: float = 0.75
    min_site_f1: float = 0.65
    min_improvement_over_local_weighted_f1: float = 0.00
    max_site_f1_drop_vs_local: float = 0.10


@dataclass(frozen=True)
class PromotionDecision:
    status: str
    approved: bool
    reasons: list[str]
    policy: dict[str, Any]
    evaluated_metrics: dict[str, Any]
    registry_record: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "approved": self.approved,
            "reasons": self.reasons,
            "policy": self.policy,
            "evaluated_metrics": self.evaluated_metrics,
            "registry_record": self.registry_record,
        }


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    return path


def get_local_site_metrics(report_payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    sites = report_payload["summaries"]["local_only"]["metadata"]["sites"]

    return {
        site["site_id"]: site["metrics"]
        for site in sites
    }


def get_federated_site_metrics(report_payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    sites = report_payload["summaries"]["federated"]["metadata"]["site_metrics"]

    return {
        site["site_id"]: {
            "val_accuracy": float(site.get("val_accuracy", 0.0)),
            "val_precision": float(site.get("val_precision", 0.0)),
            "val_recall": float(site.get("val_recall", 0.0)),
            "val_f1": float(site.get("val_f1", 0.0)),
            "val_loss": float(site.get("val_loss", 0.0)),
        }
        for site in sites
    }


def evaluate_promotion_policy(
        report_payload: dict[str, Any],
        policy: PromotionPolicy,
) -> PromotionDecision:
    federated_metrics = report_payload["summaries"]["federated"]["metrics"]
    local_metrics = report_payload["summaries"]["local_only"]["metrics"]

    federated_f1 = float(federated_metrics["val_f1"])
    local_weighted_f1 = float(local_metrics["weighted_val_f1"])

    local_site_metrics = get_local_site_metrics(report_payload)
    federated_site_metrics = get_federated_site_metrics(report_payload)

    reasons: list[str] = []
    site_evaluations: list[dict[str, Any]] = []

    if federated_f1 < policy.min_federated_f1:
        reasons.append(
            f"Federated F1 {federated_f1:.4f} is below minimum "
            f"{policy.min_federated_f1:.4f}."
        )

    improvement_over_local = federated_f1 - local_weighted_f1

    if improvement_over_local < policy.min_improvement_over_local_weighted_f1:
        reasons.append(
            f"Federated F1 improvement over local weighted average is "
            f"{improvement_over_local:.4f}, below required "
            f"{policy.min_improvement_over_local_weighted_f1:.4f}."
        )

    for site_id, fed_metrics in federated_site_metrics.items():
        federated_site_f1 = float(fed_metrics["val_f1"])
        local_site_f1 = float(local_site_metrics.get(site_id, {}).get("val_f1", 0.0))
        site_f1_drop = local_site_f1 - federated_site_f1

        site_status = "passed"

        if federated_site_f1 < policy.min_site_f1:
            site_status = "failed"
            reasons.append(
                f"{site_id} federated F1 {federated_site_f1:.4f} is below "
                f"site minimum {policy.min_site_f1:.4f}."
            )

        if site_id in local_site_metrics and site_f1_drop > policy.max_site_f1_drop_vs_local:
            site_status = "failed"
            reasons.append(
                f"{site_id} F1 dropped by {site_f1_drop:.4f} versus local-only "
                f"baseline, exceeding allowed drop "
                f"{policy.max_site_f1_drop_vs_local:.4f}."
            )

        site_evaluations.append(
            {
                "site_id": site_id,
                "status": site_status,
                "local_only_val_f1": local_site_f1,
                "federated_val_f1": federated_site_f1,
                "f1_drop_vs_local": site_f1_drop,
            }
        )

    approved = len(reasons) == 0

    if approved:
        reasons.append("Federated model passed all promotion criteria.")

    evaluated_metrics = {
        "federated_val_f1": federated_f1,
        "local_weighted_val_f1": local_weighted_f1,
        "improvement_over_local_weighted_val_f1": improvement_over_local,
        "site_evaluations": site_evaluations,
    }

    return PromotionDecision(
        status="approved" if approved else "rejected",
        approved=approved,
        reasons=reasons,
        policy=asdict(policy),
        evaluated_metrics=evaluated_metrics,
    )


def promote_federated_model(
        project_root: Path,
        policy: PromotionPolicy | None = None,
) -> PromotionDecision:
    policy = policy or PromotionPolicy()

    report_path = project_root / "artifacts/reports/training_comparison_report.json"
    source_model_path = project_root / "artifacts/models/federated/global_final.pt"

    decision_dir = project_root / "artifacts/registry"
    approved_model_dir = project_root / "artifacts/models/registry"

    decision_path = decision_dir / "federated_promotion_decision.json"
    registry_record_path = decision_dir / "federated_model_registry_record.json"
    approved_model_path = approved_model_dir / "global_federated_approved.pt"

    report_payload = read_json(report_path)

    decision = evaluate_promotion_policy(
        report_payload=report_payload,
        policy=policy,
    )

    registry_record = None

    if decision.approved:
        if not source_model_path.exists():
            raise FileNotFoundError(f"Federated model artifact not found: {source_model_path}")

        approved_model_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_model_path, approved_model_path)

        registry_record = {
            "model_name": "synthetic_neuro_federated_global",
            "model_version": "v1",
            "status": "approved",
            "source_model_path": str(source_model_path),
            "approved_model_path": str(approved_model_path),
            "decision_path": str(decision_path),
            "training_mode": "federated",
            "approval_metric": "val_f1",
            "approval_metric_value": decision.evaluated_metrics["federated_val_f1"],
        }

        write_json(registry_record, registry_record_path)

    final_decision = PromotionDecision(
        status=decision.status,
        approved=decision.approved,
        reasons=decision.reasons,
        policy=decision.policy,
        evaluated_metrics=decision.evaluated_metrics,
        registry_record=registry_record,
    )

    write_json(final_decision.to_dict(), decision_path)

    return final_decision


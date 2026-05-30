from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ml.experiments.config import ExperimentConfig


@dataclass(frozen=True)
class RunContext:
    run_id: str
    run_dir: Path
    config_path: Path
    started_at: str

    def to_dict(self) -> dict[str, str]:
        return {
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "config_path": str(self.config_path),
            "started_at": self.started_at,
        }


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_")


def create_run_context(
        project_root: Path,
        config: ExperimentConfig,
) -> RunContext:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"{slugify(config.name)}_{timestamp}"

    run_dir = project_root / "artifacts" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    started_at = datetime.now(timezone.utc).isoformat()

    context = RunContext(
        run_id=run_id,
        run_dir=run_dir,
        config_path=config.path,
        started_at=started_at,
    )

    write_yaml(config.raw, run_dir / "config.yaml")
    write_json(context.to_dict(), run_dir / "run_metadata.json")

    return context


def write_json(payload: dict[str, Any] | list[Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    return path


def write_yaml(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, sort_keys=False)

    return path


def append_audit_event(
        run_context: RunContext,
        event_type: str,
        resource_type: str,
        resource_id: str,
        metadata: dict[str, Any] | None = None,
) -> None:
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": run_context.run_id,
        "event_type": event_type,
        "resource_type": resource_type,
        "resource_id": resource_id,
        "metadata": metadata or {},
    }

    audit_path = run_context.run_dir / "audit_events.jsonl"

    with audit_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event) + "\n")


def reset_generated_artifacts(project_root: Path) -> None:
    """
    Removes generated synthetic artifacts from the fixed legacy output locations.

    This prevents stale files from being snapshotted into a new experiment run.
    Raw datasets are intentionally not touched.
    """
    generated_paths = [
        project_root / "artifacts" / "models" / "local",
        project_root / "artifacts" / "models" / "federated",
        project_root / "artifacts" / "models" / "registry",
        project_root / "artifacts" / "metrics" / "local",
        project_root / "artifacts" / "metrics" / "federated",
        project_root / "artifacts" / "metrics" / "synthetic_centralized_metrics.json",
        project_root / "artifacts" / "reports",
        project_root / "artifacts" / "registry",
        project_root / "data" / "manifests" / "local",
        project_root / "data" / "manifests" / "synthetic_centralized_manifest.json",
        ]

    for path in generated_paths:
        if path.is_dir():
            shutil.rmtree(path)

        elif path.exists():
            path.unlink()


def snapshot_generated_outputs(project_root: Path, run_context: RunContext) -> None:
    """
    Copies generated artifacts into the run-specific directory.
    """
    snapshot_specs = [
        (
            project_root / "artifacts" / "models",
            run_context.run_dir / "models",
        ),
        (
            project_root / "artifacts" / "metrics",
            run_context.run_dir / "metrics",
        ),
        (
            project_root / "artifacts" / "reports",
            run_context.run_dir / "reports",
        ),
        (
            project_root / "artifacts" / "registry",
            run_context.run_dir / "registry",
        ),
        (
            project_root / "data" / "manifests",
            run_context.run_dir / "manifests",
        ),
    ]

    for source, destination in snapshot_specs:
        if not source.exists():
            continue

        if destination.exists():
            shutil.rmtree(destination)

        if source.is_dir():
            shutil.copytree(source, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)


def write_experiment_summary(
        run_context: RunContext,
        config: ExperimentConfig,
        status: str,
        completed_at: str,
) -> Path:
    summary = {
        "run_id": run_context.run_id,
        "status": status,
        "started_at": run_context.started_at,
        "completed_at": completed_at,
        "experiment": {
            "name": config.name,
            "description": config.description,
            "dataset_namespace": config.dataset_namespace,
        },
        "artifacts": {
            "config": str(run_context.run_dir / "config.yaml"),
            "metadata": str(run_context.run_dir / "run_metadata.json"),
            "audit_events": str(run_context.run_dir / "audit_events.jsonl"),
            "models": str(run_context.run_dir / "models"),
            "metrics": str(run_context.run_dir / "metrics"),
            "reports": str(run_context.run_dir / "reports"),
            "registry": str(run_context.run_dir / "registry"),
            "manifests": str(run_context.run_dir / "manifests"),
        },
        "note": (
            "This orchestration layer snapshots the current synthetic pipeline. "
            "Training scripts can be refactored next to consume every config value directly."
        ),
    }

    return write_json(summary, run_context.run_dir / "experiment_summary.json")
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentRunSummary:
    run_id: str
    status: str
    started_at: str | None
    completed_at: str | None
    experiment_name: str | None
    dataset_namespace: str | None
    run_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "experiment_name": self.experiment_name,
            "dataset_namespace": self.dataset_namespace,
            "run_dir": self.run_dir,
        }


class ArtifactStore:
    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root)
        self.runs_dir = self.project_root / "artifacts" / "runs"

    def list_runs(self) -> list[ExperimentRunSummary]:
        if not self.runs_dir.exists():
            return []

        runs: list[ExperimentRunSummary] = []

        for run_dir in sorted(self.runs_dir.iterdir(), reverse=True):
            if not run_dir.is_dir():
                continue

            summary_path = run_dir / "experiment_summary.json"

            if not summary_path.exists():
                runs.append(
                    ExperimentRunSummary(
                        run_id=run_dir.name,
                        status="unknown",
                        started_at=None,
                        completed_at=None,
                        experiment_name=None,
                        dataset_namespace=None,
                        run_dir=str(run_dir),
                    )
                )
                continue

            payload = self.read_json(summary_path)
            experiment = payload.get("experiment", {})

            runs.append(
                ExperimentRunSummary(
                    run_id=str(payload.get("run_id", run_dir.name)),
                    status=str(payload.get("status", "unknown")),
                    started_at=payload.get("started_at"),
                    completed_at=payload.get("completed_at"),
                    experiment_name=experiment.get("name"),
                    dataset_namespace=experiment.get("dataset_namespace"),
                    run_dir=str(run_dir),
                )
            )

        return runs

    def get_run_dir(self, run_id: str) -> Path:
        run_dir = self.runs_dir / run_id

        if not run_dir.exists() or not run_dir.is_dir():
            raise FileNotFoundError(f"Experiment run not found: {run_id}")

        return run_dir

    def get_experiment_summary(self, run_id: str) -> dict[str, Any]:
        run_dir = self.get_run_dir(run_id)
        return self.read_json(run_dir / "experiment_summary.json")

    def get_comparison_report(self, run_id: str) -> dict[str, Any]:
        run_dir = self.get_run_dir(run_id)
        return self.read_json(run_dir / "reports" / "training_comparison_report.json")

    def get_promotion_decision(self, run_id: str) -> dict[str, Any]:
        run_dir = self.get_run_dir(run_id)
        return self.read_json(
            run_dir / "registry" / "federated_promotion_decision.json"
        )

    def get_audit_events(self, run_id: str) -> list[dict[str, Any]]:
        run_dir = self.get_run_dir(run_id)
        audit_path = run_dir / "audit_events.jsonl"

        if not audit_path.exists():
            return []

        events: list[dict[str, Any]] = []

        with audit_path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()

                if not line:
                    continue

                events.append(json.loads(line))

        return events

    def get_federated_rounds(self, run_id: str) -> list[dict[str, Any]]:
        run_dir = self.get_run_dir(run_id)
        federated_metrics_dir = run_dir / "metrics" / "federated"

        if not federated_metrics_dir.exists():
            return []

        round_paths = sorted(federated_metrics_dir.glob("round_*_metrics.json"))

        return [self.read_json(path) for path in round_paths]

    @staticmethod
    def read_json(path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Required artifact not found: {path}")

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)


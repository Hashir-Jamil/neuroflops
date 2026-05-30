import json
from pathlib import Path

from fastapi.testclient import TestClient

from apps.api.dependencies import get_artifact_store
from apps.api.main import create_app
from apps.api.artifact_store import ArtifactStore


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file)


def make_test_app(project_root: Path) -> TestClient:
    app = create_app()

    def override_artifact_store() -> ArtifactStore:
        return ArtifactStore(project_root=project_root)

    app.dependency_overrides[get_artifact_store] = override_artifact_store

    return TestClient(app)


def test_health_endpoint(tmp_path: Path) -> None:
    client = make_test_app(tmp_path)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_list_experiments(tmp_path: Path) -> None:
    run_id = "synthetic_non_iid_test"

    write_json(
        tmp_path / "artifacts" / "runs" / run_id / "experiment_summary.json",
        {
            "run_id": run_id,
            "status": "completed",
            "started_at": "2026-05-30T00:00:00Z",
            "completed_at": "2026-05-30T00:05:00Z",
            "experiment": {
                "name": "synthetic_non_iid",
                "dataset_namespace": "synthetic",
            },
        },
        )

    client = make_test_app(tmp_path)

    response = client.get("/experiments")

    assert response.status_code == 200

    payload = response.json()

    assert payload["count"] == 1
    assert payload["experiments"][0]["run_id"] == run_id
    assert payload["experiments"][0]["status"] == "completed"


def test_get_experiment_summary(tmp_path: Path) -> None:
    run_id = "synthetic_non_iid_test"

    write_json(
        tmp_path / "artifacts" / "runs" / run_id / "experiment_summary.json",
        {
            "run_id": run_id,
            "status": "completed",
            "experiment": {
                "name": "synthetic_non_iid",
                "dataset_namespace": "synthetic",
            },
        },
        )

    client = make_test_app(tmp_path)

    response = client.get(f"/experiments/{run_id}")

    assert response.status_code == 200
    assert response.json()["run_id"] == run_id


def test_get_missing_experiment_returns_404(tmp_path: Path) -> None:
    client = make_test_app(tmp_path)

    response = client.get("/experiments/missing_run")

    assert response.status_code == 404


def test_get_audit_events(tmp_path: Path) -> None:
    run_id = "synthetic_non_iid_test"

    audit_path = tmp_path / "artifacts" / "runs" / run_id / "audit_events.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    audit_path.write_text(
        json.dumps(
            {
                "event_type": "EXPERIMENT_STARTED",
                "run_id": run_id,
            }
        )
        + "\n",
        encoding="utf-8",
        )

    client = make_test_app(tmp_path)

    response = client.get(f"/experiments/{run_id}/audit-events")

    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert response.json()["events"][0]["event_type"] == "EXPERIMENT_STARTED"


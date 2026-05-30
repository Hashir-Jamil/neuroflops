from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from apps.api.artifact_store import ArtifactStore
from apps.api.dependencies import get_artifact_store


router = APIRouter(prefix="/experiments", tags=["experiments"])


def not_found_response(exc: FileNotFoundError) -> HTTPException:
    return HTTPException(status_code=404, detail=str(exc))


@router.get("")
def list_experiments(
        artifact_store: ArtifactStore = Depends(get_artifact_store),
) -> dict:
    runs = artifact_store.list_runs()

    return {
        "count": len(runs),
        "experiments": [run.to_dict() for run in runs],
    }


@router.get("/{run_id}")
def get_experiment(
        run_id: str,
        artifact_store: ArtifactStore = Depends(get_artifact_store),
) -> dict:
    try:
        return artifact_store.get_experiment_summary(run_id)
    except FileNotFoundError as exc:
        raise not_found_response(exc) from exc


@router.get("/{run_id}/comparison")
def get_comparison_report(
        run_id: str,
        artifact_store: ArtifactStore = Depends(get_artifact_store),
) -> dict:
    try:
        return artifact_store.get_comparison_report(run_id)
    except FileNotFoundError as exc:
        raise not_found_response(exc) from exc


@router.get("/{run_id}/promotion-decision")
def get_promotion_decision(
        run_id: str,
        artifact_store: ArtifactStore = Depends(get_artifact_store),
) -> dict:
    try:
        return artifact_store.get_promotion_decision(run_id)
    except FileNotFoundError as exc:
        raise not_found_response(exc) from exc


@router.get("/{run_id}/audit-events")
def get_audit_events(
        run_id: str,
        artifact_store: ArtifactStore = Depends(get_artifact_store),
) -> dict:
    try:
        events = artifact_store.get_audit_events(run_id)
    except FileNotFoundError as exc:
        raise not_found_response(exc) from exc

    return {
        "run_id": run_id,
        "count": len(events),
        "events": events,
    }


@router.get("/{run_id}/federated-rounds")
def get_federated_rounds(
        run_id: str,
        artifact_store: ArtifactStore = Depends(get_artifact_store),
) -> dict:
    try:
        rounds = artifact_store.get_federated_rounds(run_id)
    except FileNotFoundError as exc:
        raise not_found_response(exc) from exc

    return {
        "run_id": run_id,
        "count": len(rounds),
        "rounds": rounds,
    }


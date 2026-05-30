from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from ml.experiments.config import load_experiment_config
from ml.experiments.mlflow_tracking import log_experiment_to_mlflow
from ml.experiments.run_manager import (
    append_audit_event,
    create_run_context,
    reset_generated_artifacts,
    snapshot_generated_outputs,
    write_experiment_summary,
)
from ml.registry.model_promotion import PromotionPolicy, promote_federated_model
from ml.reporting.comparison_report import generate_and_write_comparison_report
from ml.training.train_centralized import run_training
from ml.training.train_local_sites import run_local_site_training
from ml.federated.server import run_federated_simulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a full NeuroFL synthetic experiment pipeline."
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Path to experiment YAML config.",
    )

    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not delete previous generated artifacts before running.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = Path.cwd()
    config = load_experiment_config(args.config)
    run_context = create_run_context(project_root=project_root, config=config)

    print(f"Run ID: {run_context.run_id}")
    print(f"Run directory: {run_context.run_dir}")

    status = "completed"

    append_audit_event(
        run_context=run_context,
        event_type="EXPERIMENT_STARTED",
        resource_type="experiment",
        resource_id=run_context.run_id,
        metadata={
            "config_path": str(config.path),
            "experiment_name": config.name,
        },
    )

    try:
        if not args.no_clean:
            append_audit_event(
                run_context=run_context,
                event_type="GENERATED_ARTIFACTS_RESET",
                resource_type="artifact_workspace",
                resource_id="legacy_generated_paths",
            )
            reset_generated_artifacts(project_root)

        append_audit_event(
            run_context=run_context,
            event_type="CENTRALIZED_TRAINING_STARTED",
            resource_type="training_job",
            resource_id="centralized",
        )
        run_training(config=config)
        append_audit_event(
            run_context=run_context,
            event_type="CENTRALIZED_TRAINING_COMPLETED",
            resource_type="training_job",
            resource_id="centralized",
        )

        append_audit_event(
            run_context=run_context,
            event_type="LOCAL_SITE_TRAINING_STARTED",
            resource_type="training_job",
            resource_id="local_only",
        )
        run_local_site_training(config=config)
        append_audit_event(
            run_context=run_context,
            event_type="LOCAL_SITE_TRAINING_COMPLETED",
            resource_type="training_job",
            resource_id="local_only",
        )

        append_audit_event(
            run_context=run_context,
            event_type="FEDERATED_TRAINING_STARTED",
            resource_type="training_job",
            resource_id="federated",
        )
        run_federated_simulation(config=config)
        append_audit_event(
            run_context=run_context,
            event_type="FEDERATED_TRAINING_COMPLETED",
            resource_type="training_job",
            resource_id="federated",
        )

        append_audit_event(
            run_context=run_context,
            event_type="COMPARISON_REPORT_STARTED",
            resource_type="report",
            resource_id="training_comparison",
        )
        json_report_path, markdown_report_path = generate_and_write_comparison_report(
            project_root
        )
        append_audit_event(
            run_context=run_context,
            event_type="COMPARISON_REPORT_COMPLETED",
            resource_type="report",
            resource_id="training_comparison",
            metadata={
                "json_report_path": str(json_report_path),
                "markdown_report_path": str(markdown_report_path),
            },
        )

        policy = PromotionPolicy(**config.promotion_policy_kwargs)

        append_audit_event(
            run_context=run_context,
            event_type="MODEL_PROMOTION_STARTED",
            resource_type="model",
            resource_id="federated_global",
            metadata={"policy": config.promotion_policy_kwargs},
        )
        decision = promote_federated_model(
            project_root=project_root,
            policy=policy,
        )
        append_audit_event(
            run_context=run_context,
            event_type=(
                "MODEL_PROMOTION_APPROVED"
                if decision.approved
                else "MODEL_PROMOTION_REJECTED"
            ),
            resource_type="model",
            resource_id="federated_global",
            metadata={
                "status": decision.status,
                "reasons": decision.reasons,
            },
        )

        snapshot_generated_outputs(
            project_root=project_root,
            run_context=run_context,
        )

        append_audit_event(
            run_context=run_context,
            event_type="ARTIFACTS_SNAPSHOTTED",
            resource_type="experiment_run",
            resource_id=run_context.run_id,
        )

    except Exception as exc:
        status = "failed"

        append_audit_event(
            run_context=run_context,
            event_type="EXPERIMENT_FAILED",
            resource_type="experiment",
            resource_id=run_context.run_id,
            metadata={
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            },
        )

        snapshot_generated_outputs(
            project_root=project_root,
            run_context=run_context,
        )

        completed_at = datetime.now(timezone.utc).isoformat()

        write_experiment_summary(
            run_context=run_context,
            config=config,
            status=status,
            completed_at=completed_at,
        )

        raise

    completed_at = datetime.now(timezone.utc).isoformat()

    write_experiment_summary(
        run_context=run_context,
        config=config,
        status=status,
        completed_at=completed_at,
    )

    append_audit_event(
        run_context=run_context,
        event_type="MLFLOW_LOGGING_STARTED",
        resource_type="experiment_tracking",
        resource_id=run_context.run_id,
    )

    log_experiment_to_mlflow(
        config=config,
        run_context=run_context,
    )

    append_audit_event(
        run_context=run_context,
        event_type="MLFLOW_LOGGING_COMPLETED",
        resource_type="experiment_tracking",
        resource_id=run_context.run_id,
    )

    append_audit_event(
        run_context=run_context,
        event_type="EXPERIMENT_COMPLETED",
        resource_type="experiment",
        resource_id=run_context.run_id,
    )

    print(f"\nExperiment completed: {run_context.run_id}")
    print(f"Artifacts snapshotted to: {run_context.run_dir}")


if __name__ == "__main__":
    main()

    
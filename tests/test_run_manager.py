from pathlib import Path

from ml.experiments.config import ExperimentConfig
from ml.experiments.run_manager import (
    append_audit_event,
    create_run_context,
    slugify,
)


def test_slugify() -> None:
    assert slugify("Synthetic Non-IID Experiment!") == "synthetic_non_iid_experiment"


def test_create_run_context(tmp_path: Path) -> None:
    config = ExperimentConfig(
        path=tmp_path / "config.yaml",
        raw={
            "experiment": {
                "name": "synthetic_non_iid",
                "description": "test",
                "dataset_namespace": "synthetic",
            }
        },
    )

    context = create_run_context(
        project_root=tmp_path,
        config=config,
    )

    assert context.run_id.startswith("synthetic_non_iid_")
    assert context.run_dir.exists()
    assert (context.run_dir / "config.yaml").exists()
    assert (context.run_dir / "run_metadata.json").exists()


def test_append_audit_event(tmp_path: Path) -> None:
    config = ExperimentConfig(
        path=tmp_path / "config.yaml",
        raw={
            "experiment": {
                "name": "synthetic_non_iid",
                "description": "test",
                "dataset_namespace": "synthetic",
            }
        },
    )

    context = create_run_context(
        project_root=tmp_path,
        config=config,
    )

    append_audit_event(
        run_context=context,
        event_type="TEST_EVENT",
        resource_type="test",
        resource_id="test_resource",
        metadata={"x": 1},
    )

    audit_path = context.run_dir / "audit_events.jsonl"

    assert audit_path.exists()
    assert "TEST_EVENT" in audit_path.read_text(encoding="utf-8")
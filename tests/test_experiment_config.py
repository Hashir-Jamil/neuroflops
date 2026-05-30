from pathlib import Path

import yaml

from ml.experiments.config import load_experiment_config


def test_load_experiment_config(tmp_path: Path) -> None:
    config_path = tmp_path / "experiment.yaml"

    payload = {
        "experiment": {
            "name": "synthetic_non_iid",
            "description": "test config",
            "dataset_namespace": "synthetic",
        },
        "dataset": {
            "name": "synthetic_neuro_v0",
            "num_samples": 10,
            "image_shape": [32, 32, 32],
            "dementia_ratio": 0.5,
            "noise_std": 0.25,
            "signal_strength": 1.75,
            "seed": 42,
        },
        "model": {
            "name": "Simple3DCNN",
            "num_classes": 2,
        },
        "training": {
            "batch_size": 2,
            "num_epochs": 1,
            "learning_rate": 0.001,
        },
        "federated": {
            "num_rounds": 1,
            "local_epochs": 1,
            "aggregation_strategy": "weighted_fedavg",
            "min_clients": 1,
        },
        "sites": [
            {
                "site_id": "site_a",
                "num_samples": 10,
                "dementia_ratio": 0.5,
            }
        ],
        "promotion": {
            "min_federated_f1": 0.75,
            "min_site_f1": 0.65,
            "min_improvement_over_local_weighted_f1": 0.0,
            "max_site_f1_drop_vs_local": 0.10,
        },
    }

    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    config = load_experiment_config(config_path)

    assert config.name == "synthetic_non_iid"
    assert config.dataset_namespace == "synthetic"
    assert config.promotion_policy_kwargs == {
        "min_federated_f1": 0.75,
        "min_site_f1": 0.65,
        "min_improvement_over_local_weighted_f1": 0.0,
        "max_site_f1_drop_vs_local": 0.10,
    }


def test_load_experiment_config_rejects_bad_site_total(tmp_path: Path) -> None:
    config_path = tmp_path / "experiment.yaml"

    payload = {
        "experiment": {
            "name": "bad_config",
        },
        "dataset": {
            "name": "synthetic_neuro_v0",
            "num_samples": 10,
            "image_shape": [32, 32, 32],
            "dementia_ratio": 0.5,
            "noise_std": 0.25,
            "signal_strength": 1.75,
            "seed": 42,
        },
        "model": {
            "name": "Simple3DCNN",
            "num_classes": 2,
        },
        "training": {
            "batch_size": 2,
            "num_epochs": 1,
            "learning_rate": 0.001,
        },
        "federated": {
            "num_rounds": 1,
            "local_epochs": 1,
            "aggregation_strategy": "weighted_fedavg",
            "min_clients": 1,
        },
        "sites": [
            {
                "site_id": "site_a",
                "num_samples": 5,
                "dementia_ratio": 0.5,
            }
        ],
        "promotion": {
            "min_federated_f1": 0.75,
            "min_site_f1": 0.65,
            "min_improvement_over_local_weighted_f1": 0.0,
            "max_site_f1_drop_vs_local": 0.10,
        },
    }

    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    try:
        load_experiment_config(config_path)
    except ValueError as exc:
        assert "Total site samples" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
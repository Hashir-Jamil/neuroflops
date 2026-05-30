from ml.experiments.mlflow_tracking import flatten_dict


def test_flatten_dict() -> None:
    payload = {
        "experiment": {
            "name": "synthetic_non_iid",
            "enabled": True,
        },
        "training": {
            "batch_size": 16,
            "learning_rate": 0.001,
        },
        "sites": [
            {"site_id": "site_a"},
            {"site_id": "site_b"},
        ],
    }

    flattened = flatten_dict(payload)

    assert flattened["experiment.name"] == "synthetic_non_iid"
    assert flattened["experiment.enabled"] is True
    assert flattened["training.batch_size"] == 16
    assert flattened["training.learning_rate"] == 0.001
    assert "site_a" in flattened["sites"]


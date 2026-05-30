from ml.data.dataset_manifest import build_dataset_manifest, compute_config_hash


def test_compute_config_hash_is_stable() -> None:
    config_a = {
        "dataset": "synthetic_neuro_v0",
        "site_id": "site_a",
        "image_shape": [64, 64, 64],
    }

    config_b = {
        "image_shape": [64, 64, 64],
        "site_id": "site_a",
        "dataset": "synthetic_neuro_v0",
    }

    assert compute_config_hash(config_a) == compute_config_hash(config_b)


def test_build_dataset_manifest_counts_labels() -> None:
    labels = ["control", "control", "dementia"]

    manifest = build_dataset_manifest(
        dataset_name="synthetic_neuro_v0",
        site_id="site_a",
        labels=labels,
        preprocessing_version="none",
        config={"example": True},
    )

    assert manifest.num_samples == 3
    assert manifest.label_distribution == {
        "control": 2,
        "dementia": 1,
    }
    assert manifest.dataset_name == "synthetic_neuro_v0"
    assert manifest.site_id == "site_a"
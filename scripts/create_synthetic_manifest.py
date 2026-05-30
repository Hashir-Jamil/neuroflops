from pathlib import Path

from ml.data.dataset_manifest import build_dataset_manifest, write_manifest


def main() -> None:
    labels = (
            ["control"] * 55
            + ["dementia"] * 45
    )

    config = {
        "dataset_name": "synthetic_neuro_v0",
        "site_id": "site_a_memory_clinic",
        "preprocessing_version": "none",
        "image_shape": [64, 64, 64],
        "label_source": "synthetic",
        "partition_strategy": "manual_demo",
    }

    manifest = build_dataset_manifest(
        dataset_name="synthetic_neuro_v0",
        site_id="site_a_memory_clinic",
        labels=labels,
        preprocessing_version="none",
        config=config,
        code_version="dev",
        metadata={
            "description": "Synthetic neuro dataset placeholder for manifest testing.",
            "contains_real_patient_data": False,
        },
    )

    output_path = Path("data/manifests/site_a_manifest.json")
    write_manifest(manifest, output_path)

    print(f"Manifest written to: {output_path}")


if __name__ == "__main__":
    main()
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split

from ml.data.dataset_manifest import build_dataset_manifest, write_manifest
from ml.data.partition_sites import (
    SitePartition,
    create_non_iid_site_partitions,
)
from ml.data.synthetic_neuro_dataset import SyntheticNeuroDataset
from ml.experiments.config import ExperimentConfig, load_default_experiment_config
from ml.models.simple_3d_cnn import Simple3DCNN
from ml.training.train_centralized import evaluate, get_device, train_one_epoch


def labels_for_indices(
        dataset: SyntheticNeuroDataset,
        indices: list[int],
) -> list[str]:
    labels: list[str] = []

    for index in indices:
        label = int(dataset.labels[index])
        labels.append("dementia" if label == 1 else "control")

    return labels


def train_site_model(
        dataset: SyntheticNeuroDataset,
        partition: SitePartition,
        seed: int,
        num_epochs: int,
        batch_size: int,
        learning_rate: float,
        num_classes: int,
        model_name: str,
        device: torch.device,
) -> dict:
    local_dataset = Subset(dataset, partition.indices)

    train_size = int(0.8 * len(local_dataset))
    val_size = len(local_dataset) - train_size

    train_dataset, val_dataset = random_split(
        local_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = Simple3DCNN(num_classes=num_classes).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history: list[dict[str, float | int]] = []

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
        )

        val_loss, val_metrics = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )

        epoch_result = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }

        history.append(epoch_result)

        print(
            f"{partition.site_id} | "
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"val_accuracy={val_metrics['accuracy']:.4f}"
        )

    model_dir = Path("artifacts/models/local")
    metrics_dir = Path("artifacts/metrics/local")
    manifest_dir = Path("data/manifests/local")

    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"{partition.site_id}_baseline.pt"
    metrics_path = metrics_dir / f"{partition.site_id}_metrics.json"
    manifest_path = manifest_dir / f"{partition.site_id}_manifest.json"

    torch.save(model.state_dict(), model_path)

    result = {
        "site_id": partition.site_id,
        "training_mode": "local_only",
        "model": model_name,
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "num_samples": partition.num_samples,
        "num_control": partition.num_control,
        "num_dementia": partition.num_dementia,
        "train_size": train_size,
        "val_size": val_size,
        "device": str(device),
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "manifest_path": str(manifest_path),
        "history": history,
        "final": history[-1],
    }

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    site_labels = labels_for_indices(dataset, partition.indices)

    manifest = build_dataset_manifest(
        dataset_name="synthetic_neuro_v0",
        site_id=partition.site_id,
        labels=site_labels,
        preprocessing_version="synthetic-v0",
        config={
            "site_id": partition.site_id,
            "num_samples": partition.num_samples,
            "num_control": partition.num_control,
            "num_dementia": partition.num_dementia,
            "train_size": train_size,
            "val_size": val_size,
            "seed": seed,
            "training_mode": "local_only",
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
        },
        code_version="dev",
        metadata={
            "contains_real_patient_data": False,
            "site_type": "simulated_research_site",
            "model": model_name,
            "partition_type": "non_iid",
        },
    )

    write_manifest(manifest, manifest_path)

    return result


def run_local_site_training(config: ExperimentConfig | None = None) -> None:
    config = config or load_default_experiment_config()

    dataset_config = config.dataset_config
    training_settings = config.training_settings
    model_settings = config.model_settings

    seed = dataset_config.seed
    torch.manual_seed(seed)

    device = get_device()
    print(f"Using device: {device}")
    print(f"Experiment config: {config.path}")
    print(
        f"Local-site config | "
        f"samples={dataset_config.num_samples} | "
        f"epochs={training_settings.num_epochs} | "
        f"batch_size={training_settings.batch_size} | "
        f"lr={training_settings.learning_rate}"
    )

    dataset = SyntheticNeuroDataset(dataset_config)

    partitions = create_non_iid_site_partitions(
        labels=[int(label) for label in dataset.labels],
        site_specs=config.site_partition_specs,
        seed=seed,
    )

    all_results = []

    for site_id, partition in partitions.items():
        print(f"\nTraining local model for {site_id}")
        print(
            f"Samples={partition.num_samples}, "
            f"control={partition.num_control}, "
            f"dementia={partition.num_dementia}"
        )

        result = train_site_model(
            dataset=dataset,
            partition=partition,
            seed=seed,
            num_epochs=training_settings.num_epochs,
            batch_size=training_settings.batch_size,
            learning_rate=training_settings.learning_rate,
            num_classes=model_settings.num_classes,
            model_name=model_settings.name,
            device=device,
        )

        all_results.append(result)

    summary_path = Path("artifacts/metrics/local/all_local_site_metrics.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=2)

    print(f"\nLocal site training summary saved to: {summary_path}")


if __name__ == "__main__":
    run_local_site_training()


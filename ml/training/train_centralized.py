from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from ml.data.dataset_manifest import build_dataset_manifest, write_manifest
from ml.data.synthetic_neuro_dataset import SyntheticNeuroDataset
from ml.experiments.config import ExperimentConfig, load_default_experiment_config
from ml.models.simple_3d_cnn import Simple3DCNN
from ml.training.metrics import compute_classification_metrics


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(
        model: nn.Module,
        dataloader: DataLoader,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        loss = loss_fn(logits, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x_batch.size(0)

    return total_loss / len(dataloader.dataset)


@torch.inference_mode()
def evaluate(
        model: nn.Module,
        dataloader: DataLoader,
        loss_fn: nn.Module,
        device: torch.device,
) -> tuple[float, dict[str, float]]:
    model.eval()

    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(x_batch)
        loss = loss_fn(logits, y_batch)

        predictions = torch.argmax(logits, dim=1)

        total_loss += loss.item() * x_batch.size(0)
        y_true.extend(y_batch.cpu().tolist())
        y_pred.extend(predictions.cpu().tolist())

    avg_loss = total_loss / len(dataloader.dataset)
    metrics = compute_classification_metrics(y_true, y_pred)

    return avg_loss, metrics.to_dict()


def run_training(config: ExperimentConfig | None = None) -> None:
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
        f"Centralized config | "
        f"samples={dataset_config.num_samples} | "
        f"epochs={training_settings.num_epochs} | "
        f"batch_size={training_settings.batch_size} | "
        f"lr={training_settings.learning_rate}"
    )

    dataset = SyntheticNeuroDataset(dataset_config)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_settings.batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=training_settings.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = Simple3DCNN(num_classes=model_settings.num_classes).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_settings.learning_rate,
    )

    history: list[dict[str, float | int]] = []

    for epoch in range(1, training_settings.num_epochs + 1):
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
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"val_accuracy={val_metrics['accuracy']:.4f}"
        )

    artifacts_dir = Path("artifacts")
    model_dir = artifacts_dir / "models"
    metrics_dir = artifacts_dir / "metrics"
    manifests_dir = Path("data") / "manifests"

    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "synthetic_centralized_baseline.pt"
    metrics_path = metrics_dir / "synthetic_centralized_metrics.json"
    manifest_path = manifests_dir / "synthetic_centralized_manifest.json"

    torch.save(model.state_dict(), model_path)

    final_metrics = {
        "experiment_name": config.name,
        "dataset": dataset_config.__dict__,
        "model": model_settings.name,
        "training_mode": "centralized",
        "num_epochs": training_settings.num_epochs,
        "batch_size": training_settings.batch_size,
        "learning_rate": training_settings.learning_rate,
        "device": str(device),
        "history": history,
        "final": history[-1],
    }

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(final_metrics, file, indent=2)

    labels = ["dementia" if int(label) == 1 else "control" for label in dataset.labels]

    manifest = build_dataset_manifest(
        dataset_name=dataset_config.__class__.__name__,
        site_id="centralized_baseline",
        labels=labels,
        preprocessing_version="synthetic-v0",
        config={
            "experiment_name": config.name,
            "dataset_config": dataset_config.__dict__,
            "training_settings": training_settings.__dict__,
            "model_settings": model_settings.__dict__,
            "train_size": train_size,
            "val_size": val_size,
            "seed": seed,
        },
        code_version="dev",
        metadata={
            "contains_real_patient_data": False,
            "training_mode": "centralized",
            "model": model_settings.name,
        },
    )

    write_manifest(manifest, manifest_path)

    print(f"Model saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    run_training()


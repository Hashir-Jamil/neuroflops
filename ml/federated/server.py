from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset, random_split

from ml.data.partition_sites import (
    SitePartition,
    create_non_iid_site_partitions,
)
from ml.data.synthetic_neuro_dataset import SyntheticNeuroDataset
from ml.experiments.config import ExperimentConfig, load_default_experiment_config
from ml.federated.client import NeuroFlowerClient
from ml.federated.client_selection import select_available_clients
from ml.federated.strategy import (
    get_model_parameters,
    set_model_parameters,
    weighted_average_metrics,
    weighted_average_parameters,
)
from ml.models.simple_3d_cnn import Simple3DCNN
from ml.training.train_centralized import get_device


def create_site_dataloaders(
        dataset: SyntheticNeuroDataset,
        partition: SitePartition,
        seed: int,
        batch_size: int,
) -> tuple[DataLoader, DataLoader]:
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

    return train_loader, val_loader


def create_clients(
        dataset: SyntheticNeuroDataset,
        partitions: dict[str, SitePartition],
        seed: int,
        batch_size: int,
        device: torch.device,
        local_epochs: int,
        learning_rate: float,
        num_classes: int,
) -> dict[str, NeuroFlowerClient]:
    clients: dict[str, NeuroFlowerClient] = {}

    for site_id, partition in partitions.items():
        train_loader, val_loader = create_site_dataloaders(
            dataset=dataset,
            partition=partition,
            seed=seed,
            batch_size=batch_size,
        )

        clients[site_id] = NeuroFlowerClient(
            site_id=site_id,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            local_epochs=local_epochs,
            learning_rate=learning_rate,
            num_classes=num_classes,
        )

    return clients


def save_json(payload: dict[str, Any] | list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def run_federated_simulation(config: ExperimentConfig | None = None) -> None:
    config = config or load_default_experiment_config()

    dataset_config = config.dataset_config
    training_settings = config.training_settings
    federated_settings = config.federated_settings
    model_settings = config.model_settings

    seed = dataset_config.seed
    torch.manual_seed(seed)

    device = get_device()
    print(f"Using device: {device}")
    print(f"Experiment config: {config.path}")
    print(
        f"Federated config | "
        f"rounds={federated_settings.num_rounds} | "
        f"local_epochs={federated_settings.local_epochs} | "
        f"batch_size={training_settings.batch_size} | "
        f"lr={training_settings.learning_rate} | "
        f"min_clients={federated_settings.min_clients}"
    )

    dataset = SyntheticNeuroDataset(dataset_config)

    partitions = create_non_iid_site_partitions(
        labels=[int(label) for label in dataset.labels],
        site_specs=config.site_partition_specs,
        seed=seed,
    )

    clients = create_clients(
        dataset=dataset,
        partitions=partitions,
        seed=seed,
        batch_size=training_settings.batch_size,
        device=device,
        local_epochs=federated_settings.local_epochs,
        learning_rate=training_settings.learning_rate,
        num_classes=model_settings.num_classes,
    )

    if len(clients) < federated_settings.min_clients:
        raise ValueError(
            f"Not enough clients for federated run. "
            f"Required {federated_settings.min_clients}, got {len(clients)}."
        )

    global_model = Simple3DCNN(num_classes=model_settings.num_classes).to(device)
    global_parameters = get_model_parameters(global_model)

    model_dir = Path("artifacts/models/federated")
    metrics_dir = Path("artifacts/metrics/federated")

    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    federated_history: list[dict[str, Any]] = []

    successful_rounds = 0
    failed_rounds = 0

    site_ids = list(clients.keys())

    for round_number in range(1, federated_settings.num_rounds + 1):
        print(f"\nFederated round {round_number:03d}")

        available_site_ids, availability_records = select_available_clients(
            site_ids=site_ids,
            round_number=round_number,
            dropout_enabled=federated_settings.client_dropout.enabled,
            dropout_probability=federated_settings.client_dropout.dropout_probability,
            seed=federated_settings.client_dropout.seed,
        )

        print(
            f"Available clients: {len(available_site_ids)}/{len(site_ids)} | "
            f"min_clients={federated_settings.min_clients}"
        )

        fit_results = []
        fit_metrics = []

        quorum_met = len(available_site_ids) >= federated_settings.min_clients

        if quorum_met:
            for site_id in available_site_ids:
                client = clients[site_id]

                updated_parameters, num_examples, metrics = client.fit(
                    parameters=global_parameters,
                    config={"local_epochs": federated_settings.local_epochs},
                )

                fit_results.append((updated_parameters, num_examples))
                fit_metrics.append(
                    {
                        "site_id": site_id,
                        "status": "completed",
                        "num_train_examples": num_examples,
                        **metrics,
                    }
                )

                print(
                    f"{site_id} | "
                    f"train_loss={float(metrics['train_loss']):.4f} | "
                    f"val_f1={float(metrics['val_f1']):.4f} | "
                    f"val_accuracy={float(metrics['val_accuracy']):.4f}"
                )

            global_parameters = weighted_average_parameters(fit_results)
            set_model_parameters(global_model, global_parameters)
            successful_rounds += 1
            round_status = "aggregated"

        else:
            failed_rounds += 1
            round_status = "failed_quorum"

            print(
                f"Round {round_number:03d} failed quorum. "
                f"Keeping previous global model."
            )

        eval_results = []
        eval_metrics_by_site = []

        for site_id, client in clients.items():
            val_loss, num_examples, metrics = client.evaluate(
                parameters=global_parameters,
                config={},
            )

            site_eval_metrics = {
                "site_id": site_id,
                "num_val_examples": num_examples,
                "val_loss": float(val_loss),
                "val_accuracy": float(metrics["val_accuracy"]),
                "val_precision": float(metrics["val_precision"]),
                "val_recall": float(metrics["val_recall"]),
                "val_f1": float(metrics["val_f1"]),
            }

            eval_metrics_by_site.append(site_eval_metrics)

            eval_results.append(
                (
                    num_examples,
                    {
                        "val_loss": float(val_loss),
                        "val_accuracy": float(metrics["val_accuracy"]),
                        "val_precision": float(metrics["val_precision"]),
                        "val_recall": float(metrics["val_recall"]),
                        "val_f1": float(metrics["val_f1"]),
                    },
                )
            )

        global_metrics = weighted_average_metrics(eval_results)

        round_payload = {
            "round": round_number,
            "status": round_status,
            "quorum_met": quorum_met,
            "training_mode": "federated",
            "aggregation_strategy": federated_settings.aggregation_strategy,
            "num_clients": len(clients),
            "num_available_clients": len(available_site_ids),
            "min_clients": federated_settings.min_clients,
            "local_epochs": federated_settings.local_epochs,
            "client_dropout": {
                "enabled": federated_settings.client_dropout.enabled,
                "dropout_probability": federated_settings.client_dropout.dropout_probability,
                "seed": federated_settings.client_dropout.seed,
            },
            "client_availability": [
                {
                    "site_id": record.site_id,
                    "available": record.available,
                    "reason": record.reason,
                }
                for record in availability_records
            ],
            "fit_metrics_by_site": fit_metrics,
            "eval_metrics_by_site": eval_metrics_by_site,
            "global_metrics": global_metrics,
        }

        federated_history.append(round_payload)

        model_path = model_dir / f"global_round_{round_number:03d}.pt"
        round_metrics_path = metrics_dir / f"round_{round_number:03d}_metrics.json"

        torch.save(global_model.state_dict(), model_path)
        save_json(round_payload, round_metrics_path)

        print(
            f"Global | "
            f"val_loss={global_metrics['val_loss']:.4f} | "
            f"val_f1={global_metrics['val_f1']:.4f} | "
            f"val_accuracy={global_metrics['val_accuracy']:.4f}"
        )

    summary_path = metrics_dir / "federated_summary.json"

    summary = {
        "experiment_name": config.name,
        "dataset": dataset_config.__dict__,
        "model": model_settings.name,
        "training_mode": "federated",
        "aggregation_strategy": federated_settings.aggregation_strategy,
        "num_rounds": federated_settings.num_rounds,
        "successful_rounds": successful_rounds,
        "failed_rounds": failed_rounds,
        "local_epochs": federated_settings.local_epochs,
        "min_clients": federated_settings.min_clients,
        "num_clients": len(clients),
        "client_dropout": {
            "enabled": federated_settings.client_dropout.enabled,
            "dropout_probability": federated_settings.client_dropout.dropout_probability,
            "seed": federated_settings.client_dropout.seed,
        },
        "batch_size": training_settings.batch_size,
        "learning_rate": training_settings.learning_rate,
        "device": str(device),
        "history": federated_history,
        "final": federated_history[-1],
    }

    save_json(summary, summary_path)

    final_model_path = model_dir / "global_final.pt"
    torch.save(global_model.state_dict(), final_model_path)

    print(f"\nFederated summary saved to: {summary_path}")
    print(f"Final global model saved to: {final_model_path}")


if __name__ == "__main__":
    run_federated_simulation()


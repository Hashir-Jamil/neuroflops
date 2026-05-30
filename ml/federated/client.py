from __future__ import annotations

import flwr as fl
import torch
from torch import nn
from torch.utils.data import DataLoader

from ml.models.simple_3d_cnn import Simple3DCNN
from ml.training.train_centralized import evaluate, train_one_epoch

from .strategy import ModelParameters, get_model_parameters, set_model_parameters


Scalar = bool | bytes | float | int | str


class NeuroFlowerClient(fl.client.NumPyClient):
    def __init__(
            self,
            site_id: str,
            train_loader: DataLoader,
            val_loader: DataLoader,
            device: torch.device,
            local_epochs: int = 1,
            learning_rate: float = 1e-3,
            num_classes: int = 2,
    ) -> None:
        self.site_id = site_id
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.local_epochs = local_epochs

        self.model = Simple3DCNN(num_classes=num_classes).to(device)
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
        )

    def get_parameters(self, config: dict[str, Scalar]) -> ModelParameters:
        return get_model_parameters(self.model)

    def fit(
            self,
            parameters: ModelParameters,
            config: dict[str, Scalar],
    ) -> tuple[ModelParameters, int, dict[str, Scalar]]:
        set_model_parameters(self.model, parameters)

        local_epochs = int(config.get("local_epochs", self.local_epochs))

        train_loss = 0.0

        for _ in range(local_epochs):
            train_loss = train_one_epoch(
                model=self.model,
                dataloader=self.train_loader,
                loss_fn=self.loss_fn,
                optimizer=self.optimizer,
                device=self.device,
            )

        val_loss, val_metrics = evaluate(
            model=self.model,
            dataloader=self.val_loader,
            loss_fn=self.loss_fn,
            device=self.device,
        )

        metrics: dict[str, Scalar] = {
            "site_id": self.site_id,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_precision": float(val_metrics["precision"]),
            "val_recall": float(val_metrics["recall"]),
            "val_f1": float(val_metrics["f1"]),
        }

        return get_model_parameters(self.model), len(self.train_loader.dataset), metrics

    def evaluate(
            self,
            parameters: ModelParameters,
            config: dict[str, Scalar],
    ) -> tuple[float, int, dict[str, Scalar]]:
        set_model_parameters(self.model, parameters)

        val_loss, val_metrics = evaluate(
            model=self.model,
            dataloader=self.val_loader,
            loss_fn=self.loss_fn,
            device=self.device,
        )

        metrics: dict[str, Scalar] = {
            "site_id": self.site_id,
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_precision": float(val_metrics["precision"]),
            "val_recall": float(val_metrics["recall"]),
            "val_f1": float(val_metrics["f1"]),
        }

        return float(val_loss), len(self.val_loader.dataset), metrics

    
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ml.data.partition_sites import SitePartitionSpec
from ml.data.synthetic_neuro_dataset import SyntheticNeuroConfig


REQUIRED_TOP_LEVEL_KEYS = {
    "experiment",
    "dataset",
    "model",
    "training",
    "federated",
    "sites",
    "promotion",
    "tracking",
}


DEFAULT_EXPERIMENT_CONFIG_PATH = Path("configs/experiments/synthetic_non_iid.yaml")


@dataclass(frozen=True)
class TrainingSettings:
    batch_size: int
    num_epochs: int
    learning_rate: float


@dataclass(frozen=True)
class FederatedSettings:
    num_rounds: int
    local_epochs: int
    aggregation_strategy: str
    min_clients: int
    client_dropout: ClientDropoutSettings


@dataclass(frozen=True)
class ModelSettings:
    name: str
    num_classes: int

@dataclass(frozen=True)
class ClientDropoutSettings:
    enabled: bool
    dropout_probability: float
    seed: int

@dataclass(frozen=True)
class MLflowSettings:
    enabled: bool
    tracking_uri: str
    experiment_name: str

@dataclass(frozen=True)
class ExperimentConfig:
    path: Path
    raw: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.raw["experiment"]["name"])

    @property
    def description(self) -> str:
        return str(self.raw["experiment"].get("description", ""))

    @property
    def dataset_namespace(self) -> str:
        return str(self.raw["experiment"].get("dataset_namespace", "synthetic"))

    @property
    def dataset_config(self) -> SyntheticNeuroConfig:
        dataset = self.raw["dataset"]

        return SyntheticNeuroConfig(
            num_samples=int(dataset["num_samples"]),
            image_shape=tuple(int(value) for value in dataset["image_shape"]),
            dementia_ratio=float(dataset["dementia_ratio"]),
            noise_std=float(dataset["noise_std"]),
            signal_strength=float(dataset["signal_strength"]),
            seed=int(dataset["seed"]),
        )

    @property
    def model_settings(self) -> ModelSettings:
        model = self.raw["model"]

        return ModelSettings(
            name=str(model["name"]),
            num_classes=int(model["num_classes"]),
        )

    @property
    def training_settings(self) -> TrainingSettings:
        training = self.raw["training"]

        return TrainingSettings(
            batch_size=int(training["batch_size"]),
            num_epochs=int(training["num_epochs"]),
            learning_rate=float(training["learning_rate"]),
        )

    @property
    def federated_settings(self) -> FederatedSettings:
        federated = self.raw["federated"]
        dropout = federated.get("client_dropout", {})

        return FederatedSettings(
            num_rounds=int(federated["num_rounds"]),
            local_epochs=int(federated["local_epochs"]),
            aggregation_strategy=str(federated["aggregation_strategy"]),
            min_clients=int(federated["min_clients"]),
            client_dropout=ClientDropoutSettings(
                enabled=bool(dropout.get("enabled", False)),
                dropout_probability=float(dropout.get("dropout_probability", 0.0)),
                seed=int(dropout.get("seed", self.raw["dataset"]["seed"])),
            ),
        )

    @property
    def site_partition_specs(self) -> list[SitePartitionSpec]:
        return [
            SitePartitionSpec(
                site_id=str(site["site_id"]),
                num_samples=int(site["num_samples"]),
                dementia_ratio=float(site["dementia_ratio"]),
            )
            for site in self.raw["sites"]
        ]

    @property
    def promotion_policy_kwargs(self) -> dict[str, float]:
        promotion = self.raw["promotion"]

        return {
            "min_federated_f1": float(promotion["min_federated_f1"]),
            "min_site_f1": float(promotion["min_site_f1"]),
            "min_improvement_over_local_weighted_f1": float(
                promotion["min_improvement_over_local_weighted_f1"]
            ),
            "max_site_f1_drop_vs_local": float(
                promotion["max_site_f1_drop_vs_local"]
            ),
        }

    @property
    def mlflow_settings(self) -> MLflowSettings:
        mlflow_config = self.raw["tracking"]["mlflow"]

        return MLflowSettings(
            enabled=bool(mlflow_config.get("enabled", False)),
            tracking_uri=str(mlflow_config.get("tracking_uri", "mlruns")),
            experiment_name=str(
                mlflow_config.get("experiment_name", "neuroflops")
            ),
        )

def load_default_experiment_config() -> ExperimentConfig:
    return load_experiment_config(DEFAULT_EXPERIMENT_CONFIG_PATH)


def load_experiment_config(config_path: str | Path) -> ExperimentConfig:
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    if not isinstance(raw, dict):
        raise ValueError("Experiment config must be a YAML mapping.")

    missing_keys = REQUIRED_TOP_LEVEL_KEYS - set(raw.keys())

    if missing_keys:
        raise ValueError(
            f"Experiment config is missing required top-level keys: "
            f"{sorted(missing_keys)}"
        )

    validate_experiment_config(raw)

    return ExperimentConfig(path=config_path, raw=raw)


def validate_experiment_config(raw: dict[str, Any]) -> None:
    experiment = raw["experiment"]

    if not experiment.get("name"):
        raise ValueError("experiment.name is required.")

    dataset = raw["dataset"]

    if int(dataset["num_samples"]) <= 0:
        raise ValueError("dataset.num_samples must be positive.")

    if len(dataset["image_shape"]) != 3:
        raise ValueError("dataset.image_shape must contain three dimensions.")

    if not 0.0 <= float(dataset["dementia_ratio"]) <= 1.0:
        raise ValueError("dataset.dementia_ratio must be between 0 and 1.")

    training = raw["training"]

    if int(training["batch_size"]) <= 0:
        raise ValueError("training.batch_size must be positive.")

    if int(training["num_epochs"]) <= 0:
        raise ValueError("training.num_epochs must be positive.")

    if float(training["learning_rate"]) <= 0:
        raise ValueError("training.learning_rate must be positive.")

    federated = raw["federated"]

    if int(federated["num_rounds"]) <= 0:
        raise ValueError("federated.num_rounds must be positive.")

    if int(federated["local_epochs"]) <= 0:
        raise ValueError("federated.local_epochs must be positive.")

    if int(federated["min_clients"]) <= 0:
        raise ValueError("federated.min_clients must be positive.")

    sites = raw["sites"]

    if not isinstance(sites, list) or not sites:
        raise ValueError("sites must be a non-empty list.")

    total_site_samples = sum(int(site["num_samples"]) for site in sites)

    if total_site_samples != int(dataset["num_samples"]):
        raise ValueError(
            f"Total site samples {total_site_samples} must equal "
            f"dataset.num_samples {dataset['num_samples']}."
        )

    for site in sites:
        if not site.get("site_id"):
            raise ValueError("Each site requires site_id.")

        if int(site["num_samples"]) <= 0:
            raise ValueError(f"Site {site['site_id']} has non-positive num_samples.")

        dementia_ratio = float(site["dementia_ratio"])

        if dementia_ratio < 0.0 or dementia_ratio > 1.0:
            raise ValueError(
                f"Site {site['site_id']} dementia_ratio must be between 0 and 1."
            )

    dropout = federated.get("client_dropout", {})
    dropout_probability = float(dropout.get("dropout_probability", 0.0))

    if dropout_probability < 0.0 or dropout_probability > 1.0:
        raise ValueError(
            "federated.client_dropout.dropout_probability must be between 0 and 1."
        )

    tracking = raw["tracking"]

    if "mlflow" not in tracking:
        raise ValueError("tracking.mlflow config is required.")

    mlflow_config = tracking["mlflow"]

    if bool(mlflow_config.get("enabled", False)):
        if not mlflow_config.get("tracking_uri"):
            raise ValueError("tracking.mlflow.tracking_uri is required when enabled.")

        if not mlflow_config.get("experiment_name"):
            raise ValueError(
                "tracking.mlflow.experiment_name is required when enabled."
            )


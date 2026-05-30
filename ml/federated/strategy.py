from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
from torch import nn


ModelParameters = list[np.ndarray]


def get_model_parameters(model: nn.Module) -> ModelParameters:
    return [
        parameter.detach().cpu().numpy()
        for parameter in model.state_dict().values()
    ]


def set_model_parameters(model: nn.Module, parameters: ModelParameters) -> None:
    state_dict_keys = list(model.state_dict().keys())

    if len(state_dict_keys) != len(parameters):
        raise ValueError(
            f"Parameter length mismatch. "
            f"Model expected {len(state_dict_keys)}, got {len(parameters)}."
        )

    new_state_dict = OrderedDict(
        {
            key: torch.tensor(value)
            for key, value in zip(state_dict_keys, parameters, strict=True)
        }
    )

    model.load_state_dict(new_state_dict, strict=True)


def weighted_average_parameters(
        client_parameters: list[tuple[ModelParameters, int]],
) -> ModelParameters:
    if not client_parameters:
        raise ValueError("Cannot aggregate an empty list of client parameters.")

    total_examples = sum(num_examples for _, num_examples in client_parameters)

    if total_examples <= 0:
        raise ValueError("Total number of client examples must be positive.")

    num_layers = len(client_parameters[0][0])
    averaged_parameters: ModelParameters = []

    for layer_index in range(num_layers):
        weighted_layer_sum = sum(
            parameters[layer_index] * num_examples
            for parameters, num_examples in client_parameters
        )

        averaged_layer = weighted_layer_sum / total_examples
        averaged_layer = averaged_layer.astype(client_parameters[0][0][layer_index].dtype)

        averaged_parameters.append(averaged_layer)

    return averaged_parameters


def weighted_average_metrics(
        client_metrics: list[tuple[int, dict[str, float]]],
) -> dict[str, float]:
    if not client_metrics:
        raise ValueError("Cannot aggregate an empty list of client metrics.")

    total_examples = sum(num_examples for num_examples, _ in client_metrics)

    if total_examples <= 0:
        raise ValueError("Total number of examples must be positive.")

    metric_names = client_metrics[0][1].keys()

    return {
        metric_name: sum(
            metrics[metric_name] * num_examples
            for num_examples, metrics in client_metrics
        )
                     / total_examples
        for metric_name in metric_names
    }


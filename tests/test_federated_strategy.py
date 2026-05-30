import numpy as np
import torch

from ml.federated.strategy import (
    get_model_parameters,
    set_model_parameters,
    weighted_average_metrics,
    weighted_average_parameters,
)
from ml.models.simple_3d_cnn import Simple3DCNN


def test_weighted_average_parameters() -> None:
    client_a = [np.array([1.0, 3.0], dtype=np.float32)]
    client_b = [np.array([3.0, 5.0], dtype=np.float32)]

    averaged = weighted_average_parameters(
        [
            (client_a, 1),
            (client_b, 3),
        ]
    )

    np.testing.assert_allclose(
        averaged[0],
        np.array([2.5, 4.5], dtype=np.float32),
    )


def test_weighted_average_metrics() -> None:
    averaged = weighted_average_metrics(
        [
            (10, {"val_accuracy": 0.8, "val_f1": 0.7}),
            (30, {"val_accuracy": 1.0, "val_f1": 0.9}),
        ]
    )

    assert averaged["val_accuracy"] == 0.95
    assert averaged["val_f1"] == 0.85


def test_model_parameter_round_trip() -> None:
    model = Simple3DCNN(num_classes=2)
    parameters = get_model_parameters(model)

    new_model = Simple3DCNN(num_classes=2)
    set_model_parameters(new_model, parameters)

    x = torch.randn(2, 1, 32, 32, 32)

    model.eval()
    new_model.eval()

    with torch.inference_mode():
        original_logits = model(x)
        restored_logits = new_model(x)

    assert torch.allclose(original_logits, restored_logits)
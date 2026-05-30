from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SyntheticNeuroConfig:
    num_samples: int = 240
    image_shape: tuple[int, int, int] = (32, 32, 32)
    dementia_ratio: float = 0.5
    noise_std: float = 0.25
    signal_strength: float = 1.75
    seed: int = 42


class SyntheticNeuroDataset(Dataset):
    """
    Synthetic 3D neuro dataset.

    Label 0 = control
    Label 1 = dementia-like synthetic pattern

    This is not medical data. It creates a learnable 3D pattern so the ML,
    metrics, manifest, and MLOps pipeline can be tested before real MRI data.
    """

    def __init__(self, config: SyntheticNeuroConfig) -> None:
        self.config = config
        self.images, self.labels = self._generate_dataset()

    def __len__(self) -> int:
        return self.config.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.labels[index]

    def _generate_dataset(self) -> tuple[torch.Tensor, torch.Tensor]:
        generator = torch.Generator().manual_seed(self.config.seed)

        num_dementia = int(self.config.num_samples * self.config.dementia_ratio)
        num_control = self.config.num_samples - num_dementia

        labels = torch.cat(
            [
                torch.zeros(num_control, dtype=torch.long),
                torch.ones(num_dementia, dtype=torch.long),
            ]
        )

        permutation = torch.randperm(self.config.num_samples, generator=generator)
        labels = labels[permutation]

        images = torch.empty(
            (
                self.config.num_samples,
                1,
                *self.config.image_shape,
            ),
            dtype=torch.float32,
        )

        for idx, label in enumerate(labels):
            images[idx] = self._generate_volume(label=int(label), index=idx)

        return images, labels

    def _generate_volume(self, label: int, index: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(self.config.seed + index)

        depth, height, width = self.config.image_shape

        volume = torch.randn(
            (1, depth, height, width),
            generator=generator,
            dtype=torch.float32,
        ) * self.config.noise_std

        # Add a weak shared "brain-like" central structure.
        volume[
            :,
            depth // 4 : 3 * depth // 4,
            height // 4 : 3 * height // 4,
            width // 4 : 3 * width // 4,
        ] += 0.35

        if label == 1:
            # Add class-specific synthetic signal.
            volume[
                :,
                depth // 2 - 4 : depth // 2 + 4,
                height // 2 - 4 : height // 2 + 4,
                width // 2 - 4 : width // 2 + 4,
            ] += self.config.signal_strength

        return volume
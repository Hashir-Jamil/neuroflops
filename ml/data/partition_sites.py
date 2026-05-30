from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SitePartitionSpec:
    site_id: str
    num_samples: int
    dementia_ratio: float


@dataclass(frozen=True)
class SitePartition:
    site_id: str
    indices: list[int]
    num_samples: int
    num_control: int
    num_dementia: int


def create_non_iid_site_partitions(
        labels: Sequence[int],
        site_specs: list[SitePartitionSpec],
        seed: int = 42,
) -> dict[str, SitePartition]:
    """
    Create non-IID site partitions from a labeled dataset.

    Label convention:
    0 = control
    1 = dementia-like synthetic class
    """
    rng = random.Random(seed)

    control_indices = [idx for idx, label in enumerate(labels) if int(label) == 0]
    dementia_indices = [idx for idx, label in enumerate(labels) if int(label) == 1]

    rng.shuffle(control_indices)
    rng.shuffle(dementia_indices)

    control_cursor = 0
    dementia_cursor = 0

    partitions: dict[str, SitePartition] = {}

    for spec in site_specs:
        num_dementia = int(round(spec.num_samples * spec.dementia_ratio))
        num_control = spec.num_samples - num_dementia

        next_control_cursor = control_cursor + num_control
        next_dementia_cursor = dementia_cursor + num_dementia

        if next_control_cursor > len(control_indices):
            raise ValueError(
                f"Not enough control samples for site {spec.site_id}. "
                f"Requested {num_control}, available {len(control_indices) - control_cursor}."
            )

        if next_dementia_cursor > len(dementia_indices):
            raise ValueError(
                f"Not enough dementia samples for site {spec.site_id}. "
                f"Requested {num_dementia}, available {len(dementia_indices) - dementia_cursor}."
            )

        site_indices = (
                control_indices[control_cursor:next_control_cursor]
                + dementia_indices[dementia_cursor:next_dementia_cursor]
        )

        rng.shuffle(site_indices)

        partitions[spec.site_id] = SitePartition(
            site_id=spec.site_id,
            indices=site_indices,
            num_samples=len(site_indices),
            num_control=num_control,
            num_dementia=num_dementia,
        )

        control_cursor = next_control_cursor
        dementia_cursor = next_dementia_cursor

    return partitions


def get_default_site_specs() -> list[SitePartitionSpec]:
    """
    Default simulated research network.

    Total:
    - 240 samples
    - 120 control
    - 120 dementia-like
    """
    return [
        SitePartitionSpec(
            site_id="site_a_memory_clinic",
            num_samples=80,
            dementia_ratio=0.50,
        ),
        SitePartitionSpec(
            site_id="site_b_research_hospital",
            num_samples=60,
            dementia_ratio=0.25,
        ),
        SitePartitionSpec(
            site_id="site_c_neuroimaging_lab",
            num_samples=60,
            dementia_ratio=0.75,
        ),
        SitePartitionSpec(
            site_id="site_d_small_partner_site",
            num_samples=40,
            dementia_ratio=0.50,
        ),
    ]
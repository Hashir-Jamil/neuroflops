from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class ClientAvailability:
    site_id: str
    available: bool
    reason: str


def select_available_clients(
        site_ids: list[str],
        round_number: int,
        dropout_enabled: bool,
        dropout_probability: float,
        seed: int,
) -> tuple[list[str], list[ClientAvailability]]:
    """
    Deterministically simulate client availability for a federated round.

    Deterministic behavior matters for reproducible FL experiments.
    """
    if not dropout_enabled:
        availability = [
            ClientAvailability(
                site_id=site_id,
                available=True,
                reason="dropout_disabled",
            )
            for site_id in site_ids
        ]

        return site_ids, availability

    rng = random.Random(seed + round_number)

    available_site_ids: list[str] = []
    availability: list[ClientAvailability] = []

    for site_id in site_ids:
        dropped = rng.random() < dropout_probability

        if dropped:
            availability.append(
                ClientAvailability(
                    site_id=site_id,
                    available=False,
                    reason="simulated_dropout",
                )
            )
        else:
            available_site_ids.append(site_id)
            availability.append(
                ClientAvailability(
                    site_id=site_id,
                    available=True,
                    reason="available",
                )
            )

    return available_site_ids, availability


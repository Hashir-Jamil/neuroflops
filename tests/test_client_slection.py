from ml.federated.client_selection import select_available_clients


def test_select_available_clients_returns_all_when_dropout_disabled() -> None:
    site_ids = ["site_a", "site_b", "site_c"]

    available, availability = select_available_clients(
        site_ids=site_ids,
        round_number=1,
        dropout_enabled=False,
        dropout_probability=1.0,
        seed=42,
    )

    assert available == site_ids
    assert all(record.available for record in availability)
    assert all(record.reason == "dropout_disabled" for record in availability)


def test_select_available_clients_can_drop_everyone() -> None:
    site_ids = ["site_a", "site_b", "site_c"]

    available, availability = select_available_clients(
        site_ids=site_ids,
        round_number=1,
        dropout_enabled=True,
        dropout_probability=1.0,
        seed=42,
    )

    assert available == []
    assert all(not record.available for record in availability)
    assert all(record.reason == "simulated_dropout" for record in availability)


def test_select_available_clients_is_deterministic() -> None:
    site_ids = ["site_a", "site_b", "site_c", "site_d"]

    first_available, first_availability = select_available_clients(
        site_ids=site_ids,
        round_number=3,
        dropout_enabled=True,
        dropout_probability=0.25,
        seed=42,
    )

    second_available, second_availability = select_available_clients(
        site_ids=site_ids,
        round_number=3,
        dropout_enabled=True,
        dropout_probability=0.25,
        seed=42,
    )

    assert first_available == second_available
    assert first_availability == second_availability
from ml.data.partition_sites import (
    SitePartitionSpec,
    create_non_iid_site_partitions,
    get_default_site_specs,
)


def test_create_non_iid_site_partitions_uses_unique_indices() -> None:
    labels = [0] * 120 + [1] * 120

    partitions = create_non_iid_site_partitions(
        labels=labels,
        site_specs=get_default_site_specs(),
        seed=42,
    )

    all_indices: list[int] = []

    for partition in partitions.values():
        all_indices.extend(partition.indices)

    assert len(all_indices) == 240
    assert len(set(all_indices)) == 240


def test_create_non_iid_site_partitions_respects_site_sizes() -> None:
    labels = [0] * 120 + [1] * 120

    partitions = create_non_iid_site_partitions(
        labels=labels,
        site_specs=get_default_site_specs(),
        seed=42,
    )

    assert partitions["site_a_memory_clinic"].num_samples == 80
    assert partitions["site_b_research_hospital"].num_samples == 60
    assert partitions["site_c_neuroimaging_lab"].num_samples == 60
    assert partitions["site_d_small_partner_site"].num_samples == 40


def test_create_non_iid_site_partitions_respects_label_ratios() -> None:
    labels = [0] * 120 + [1] * 120

    partitions = create_non_iid_site_partitions(
        labels=labels,
        site_specs=get_default_site_specs(),
        seed=42,
    )

    assert partitions["site_a_memory_clinic"].num_control == 40
    assert partitions["site_a_memory_clinic"].num_dementia == 40

    assert partitions["site_b_research_hospital"].num_control == 45
    assert partitions["site_b_research_hospital"].num_dementia == 15

    assert partitions["site_c_neuroimaging_lab"].num_control == 15
    assert partitions["site_c_neuroimaging_lab"].num_dementia == 45

    assert partitions["site_d_small_partner_site"].num_control == 20
    assert partitions["site_d_small_partner_site"].num_dementia == 20


def test_create_non_iid_site_partitions_raises_when_not_enough_samples() -> None:
    labels = [0] * 5 + [1] * 5

    site_specs = [
        SitePartitionSpec(
            site_id="site_a",
            num_samples=20,
            dementia_ratio=0.5,
        )
    ]

    try:
        create_non_iid_site_partitions(
            labels=labels,
            site_specs=site_specs,
            seed=42,
        )
    except ValueError as exc:
        assert "Not enough" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
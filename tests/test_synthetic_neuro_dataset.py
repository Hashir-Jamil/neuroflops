from ml.data.synthetic_neuro_dataset import SyntheticNeuroConfig, SyntheticNeuroDataset


def test_synthetic_neuro_dataset_shapes() -> None:
    config = SyntheticNeuroConfig(
        num_samples=10,
        image_shape=(32, 32, 32),
        dementia_ratio=0.5,
        seed=42,
    )

    dataset = SyntheticNeuroDataset(config)

    image, label = dataset[0]

    assert len(dataset) == 10
    assert image.shape == (1, 32, 32, 32)
    assert label.item() in {0, 1}


def test_synthetic_neuro_dataset_label_counts() -> None:
    config = SyntheticNeuroConfig(
        num_samples=10,
        image_shape=(32, 32, 32),
        dementia_ratio=0.4,
        seed=42,
    )

    dataset = SyntheticNeuroDataset(config)

    labels = [int(label) for label in dataset.labels]

    assert labels.count(1) == 4
    assert labels.count(0) == 6
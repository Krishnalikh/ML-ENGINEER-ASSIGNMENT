import pytest
import torch
import numpy as np
from dataset import CachedImageDataset
from dataloader import PrefetchDataLoader
from augmentations import get_train_transforms, get_val_transforms
from utils import generate_synthetic_dataset


def test_cached_dataset_creation():
    image_paths, labels = generate_synthetic_dataset(num_samples=100, image_size=(64, 64))

    dataset = CachedImageDataset(
        image_paths=image_paths,
        labels=labels,
        cache_size=50,
        image_size=(64, 64)
    )

    assert len(dataset) == 100
    img, label = dataset[0]
    assert img.shape == (3, 64, 64)
    assert isinstance(label, int)


def test_dataloader_iteration():
    image_paths, labels = generate_synthetic_dataset(num_samples=100, image_size=(64, 64))

    dataset = CachedImageDataset(
        image_paths=image_paths,
        labels=labels,
        cache_size=50,
        image_size=(64, 64)
    )

    dataloader = PrefetchDataLoader(
        dataset=dataset,
        batch_size=16,
        shuffle=True,
        num_workers=2,
        prefetch_factor=2
    )

    batch_count = 0
    for images, labels_batch in dataloader:
        assert images.shape[0] <= 16
        assert images.shape[1:] == (3, 64, 64)
        assert labels_batch.shape[0] == images.shape[0]
        batch_count += 1

    assert batch_count > 0
    dataloader.shutdown()


def test_caching_mechanism():
    image_paths, labels = generate_synthetic_dataset(num_samples=10, image_size=(64, 64))

    dataset = CachedImageDataset(
        image_paths=image_paths,
        labels=labels,
        cache_size=5,
        image_size=(64, 64)
    )

    for _ in range(3):
        _ = dataset[0]

    assert 0 in dataset.cache
    assert dataset.access_count[0] == 3


def test_augmentations():
    image_paths, labels = generate_synthetic_dataset(num_samples=10, image_size=(64, 64))

    dataset = CachedImageDataset(
        image_paths=image_paths,
        labels=labels,
        transform=get_train_transforms(),
        cache_size=10,
        image_size=(64, 64)
    )

    img, label = dataset[0]
    assert img.shape == (3, 64, 64)
    assert img.dtype == torch.float32


def test_prefetch_dataloader_shutdown():
    image_paths, labels = generate_synthetic_dataset(num_samples=50, image_size=(64, 64))

    dataset = CachedImageDataset(
        image_paths=image_paths,
        labels=labels,
        cache_size=25,
        image_size=(64, 64)
    )

    dataloader = PrefetchDataLoader(
        dataset=dataset,
        batch_size=10,
        shuffle=True,
        num_workers=2
    )

    batch_count = 0
    for _ in dataloader:
        batch_count += 1
        if batch_count >= 2:
            break

    dataloader.shutdown()
    assert dataloader.stop_prefetch.is_set()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

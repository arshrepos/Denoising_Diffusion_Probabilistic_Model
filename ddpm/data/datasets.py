"""
Dataset loaders.

Phase 1 only needs MNIST. CIFAR-10 (with horizontal-flip augmentation on the
train split) is added in Phase 4.

Both datasets come from torchvision and we always use their OWN official
train/test splits - no custom splitting logic anywhere in this project.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import MNIST

# The scale of MNIST images as the model sees them: 1 grayscale channel, 28x28.
MNIST_IMAGE_SHAPE: Tuple[int, int, int] = (1, 28, 28)
MNIST_NUM_CLASSES: int = 10


def mnist_transform() -> transforms.Compose:
    """Build the MNIST preprocessing pipeline.

    Returns:
        A torchvision transform mapping a PIL image to a float tensor of shape
        (1, 28, 28) with values in [-1, 1].

    Why it exists:
        ToTensor() gives [0, 1]; the diffusion forward process adds standard
        normal noise, so the data must be centred around 0 with a comparable
        scale. Normalize(0.5, 0.5) computes (x - 0.5) / 0.5, i.e. [0,1] -> [-1,1].
    """
    return transforms.Compose(
        [
            transforms.ToTensor(),              # (1, 28, 28) float in [0, 1]
            transforms.Normalize((0.5,), (0.5,)),  # -> [-1, 1]
        ]
    )


def get_mnist_dataset(
    root: str = "data",
    train: bool = True,
    download: bool = True,
) -> Dataset:
    """Load an MNIST split, normalized to [-1, 1].

    Args:
        root: directory the raw files are downloaded to / read from.
        train: True for the official train split, False for the official test
            split. No custom splitting is performed.
        download: download the files if they are missing.

    Returns:
        A torchvision MNIST dataset yielding (image, label) pairs where image
        has shape (1, 28, 28) with values in [-1, 1] and label is an int in
        [0, 9].

    Why it exists:
        One place defines what "MNIST for this project" means, so the
        visualization script, the training loop and the evaluation code can
        never disagree about normalization.
    """
    return MNIST(root=root, train=train, download=download, transform=mnist_transform())


def get_mnist_dataloader(
    root: str = "data",
    train: bool = True,
    batch_size: int = 128,
    shuffle: bool | None = None,
    num_workers: int = 0,
    download: bool = True,
) -> DataLoader:
    """Wrap an MNIST split in a DataLoader.

    Args:
        root: directory the raw files are downloaded to / read from.
        train: which official split to load.
        batch_size: number of images per batch.
        shuffle: whether to shuffle. If None, shuffling follows `train`
            (shuffle the train split, keep the test split in order).
        num_workers: dataloader worker processes. 0 is the safe default on
            Windows and inside notebooks.
        download: download the files if they are missing.

    Returns:
        A DataLoader yielding batches of shape (B, 1, 28, 28) in [-1, 1] and
        integer labels of shape (B,).

    Why it exists:
        Keeps dataloader settings (and the Windows-friendly num_workers=0
        default) in one place instead of repeating them in every script.
    """
    dataset = get_mnist_dataset(root=root, train=train, download=download)
    if shuffle is None:
        shuffle = train
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
    )

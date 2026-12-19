"""
Dataset loaders.

Phase 1 only needs MNIST. Phase 4 adds CIFAR-10 (with horizontal-flip
augmentation on the train split only) and a small `get_dataset` factory so the
same training script can switch datasets purely through the config.

Both datasets come from torchvision and we always use their OWN official
train/test splits - no custom splitting logic anywhere in this project.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10, MNIST

# The scale of MNIST images as the model sees them: 1 grayscale channel, 32x32.
MNIST_IMAGE_SHAPE: Tuple[int, int, int] = (1, 32, 32)
MNIST_NUM_CLASSES: int = 10

# CIFAR-10 is natively 3-channel 32x32, so no resizing is needed.
CIFAR10_IMAGE_SHAPE: Tuple[int, int, int] = (3, 32, 32)
CIFAR10_NUM_CLASSES: int = 10

# Datasets the factory below knows about, with the shape the model will see.
DATASET_IMAGE_SHAPES: dict[str, Tuple[int, int, int]] = {
    "mnist": MNIST_IMAGE_SHAPE,
    "cifar10": CIFAR10_IMAGE_SHAPE,
}


def mnist_transform() -> transforms.Compose:
    """Build the MNIST preprocessing pipeline.

    Returns:
        A torchvision transform mapping a PIL image to a float tensor of shape
        (1, 32, 32) with values in [-1, 1].

    Why it exists:
        ToTensor() gives [0, 1]; the diffusion forward process adds standard
        normal noise, so the data must be centred around 0 with a comparable
        scale. Normalize(0.5, 0.5) computes (x - 0.5) / 0.5, i.e. [0,1] -> [-1,1].
    """
    return transforms.Compose(
        [
            transforms.Resize(32),
            transforms.ToTensor(),              # (1, 32, 32) float in [0, 1]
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
        has shape (1, 32, 32) with values in [-1, 1] and label is an int in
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
        A DataLoader yielding batches of shape (B, 1, 32, 32) in [-1, 1] and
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


def cifar10_transform(train: bool = True) -> transforms.Compose:
    """Build the CIFAR-10 preprocessing pipeline for one official split.

    Args:
        train: True for the official train split, which additionally gets the
            random horizontal flip used by Ho et al. 2020 (Appendix B); the
            test split is never augmented so evaluation stays deterministic.

    Returns:
        A torchvision transform mapping a PIL image to a float tensor of shape
        (3, 32, 32) with values in [-1, 1].

    Why it exists:
        CIFAR-10 is small, so flipping doubles the effective amount of training
        data for free; normalizing to [-1, 1] keeps the data scale compatible
        with the standard-normal noise of the forward process.
    """
    steps = []
    if train:
        steps.append(transforms.RandomHorizontalFlip(p=0.5))  # train split only
    steps.append(transforms.ToTensor())                       # (3, 32, 32) in [0, 1]
    steps.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))  # -> [-1, 1]
    return transforms.Compose(steps)


def get_cifar10_dataset(
    root: str = "data",
    train: bool = True,
    download: bool = True,
) -> Dataset:
    """Load a CIFAR-10 split, normalized to [-1, 1].

    Args:
        root: directory the raw files are downloaded to / read from.
        train: True for the official train split (with horizontal flips), False
            for the official test split. No custom splitting is performed.
        download: download the files if they are missing.

    Returns:
        A torchvision CIFAR-10 dataset yielding (image, label) pairs where the
        image has shape (3, 32, 32) with values in [-1, 1] and the label is an
        int in [0, 9].

    Why it exists:
        Mirrors :func:`get_mnist_dataset` so Phase 4 only changes the config,
        never the training code.
    """
    return CIFAR10(
        root=root,
        train=train,
        download=download,
        transform=cifar10_transform(train=train),
    )


def get_dataset(
    name: str = "mnist",
    root: str = "data",
    train: bool = True,
    download: bool = True,
) -> Dataset:
    """Return the dataset selected by name, using its official split.

    Args:
        name: ``"mnist"`` or ``"cifar10"`` (case-insensitive); the value comes
            from the config key ``data.name`` and defaults to MNIST.
        root: directory the raw files are downloaded to / read from.
        train: True for the official train split, False for the official test
            split. No custom splitting is performed.
        download: download the files if they are missing.

    Returns:
        A dataset yielding (image, label) pairs where image has shape
        (1, 32, 32) for MNIST or (3, 32, 32) for CIFAR-10, with values in
        [-1, 1], and label is an int in [0, 9].

    Why it exists:
        One factory keeps the training script dataset-agnostic, so switching
        from MNIST to CIFAR-10 is a config change instead of duplicated code.
    """
    key = str(name).lower()
    if key == "mnist":
        return get_mnist_dataset(root=root, train=train, download=download)
    if key == "cifar10":
        return get_cifar10_dataset(root=root, train=train, download=download)
    known = ", ".join(sorted(DATASET_IMAGE_SHAPES))
    raise ValueError(f"unknown dataset {name!r}; expected one of: {known}")

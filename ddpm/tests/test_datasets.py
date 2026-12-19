"""Tests for the dataset factory and the CIFAR-10 preprocessing pipeline.

These tests never download CIFAR-10: torchvision's dataset classes are replaced
by recorders, and image pipelines are exercised on synthetic PIL images.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torchvision import transforms
from torchvision.datasets import FakeData

from ddpm.data import datasets
from ddpm.data.datasets import cifar10_transform, get_dataset, mnist_transform
from ddpm.models import UNet
from ddpm.scripts.train import parse_args, run_training


class _RecordingDataset:
    """Stand-in for a torchvision dataset that only records its arguments."""

    def __init__(self, root, train, download, transform):
        self.root = root
        self.train = train
        self.download = download
        self.transform = transform

    def __len__(self):
        return 0


def _patch_torchvision(monkeypatch):
    """Replace both torchvision dataset classes so no files are downloaded."""
    monkeypatch.setattr(datasets, "MNIST", _RecordingDataset)
    monkeypatch.setattr(datasets, "CIFAR10", _RecordingDataset)


def _synthetic_rgb_image():
    """Build a deterministic 32x32 RGB PIL image with a left/right asymmetry."""
    array = np.zeros((32, 32, 3), dtype=np.uint8)
    array[:, :16] = 255  # left half white, right half black -> flips are visible
    return Image.fromarray(array)


def test_factory_defaults_to_mnist_and_dispatches_by_name(monkeypatch):
    """``data.name`` selects the dataset; a missing name must stay MNIST."""
    _patch_torchvision(monkeypatch)

    default = get_dataset(root="data", train=True, download=False)
    cifar = get_dataset("CIFAR10", root="data", train=False, download=False)

    assert isinstance(default.transform, transforms.Compose)
    assert default.train is True
    assert cifar.train is False
    assert cifar.download is False
    # The two datasets must use different pipelines (resize vs flip/3-channel).
    assert len(default.transform.transforms) == len(mnist_transform().transforms)
    assert len(cifar.transform.transforms) == len(cifar10_transform(train=False).transforms)


def test_unknown_dataset_name_is_rejected():
    """An unsupported name must fail loudly instead of silently using MNIST."""
    with pytest.raises(ValueError, match="unknown dataset"):
        get_dataset("imagenet")


def test_cifar10_transform_normalizes_to_minus_one_one():
    """CIFAR-10 images must become (3, 32, 32) float tensors in [-1, 1]."""
    image = cifar10_transform(train=False)(_synthetic_rgb_image())

    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32
    assert torch.isclose(image.max(), torch.tensor(1.0))
    assert torch.isclose(image.min(), torch.tensor(-1.0))


def test_horizontal_flip_is_applied_to_the_train_split_only():
    """Augmentation belongs to the official train split; test stays deterministic."""
    source = _synthetic_rgb_image()

    test_pipeline = cifar10_transform(train=False)
    deterministic = [test_pipeline(source) for _ in range(8)]
    assert all(torch.equal(deterministic[0], image) for image in deterministic)

    torch.manual_seed(0)
    train_pipeline = cifar10_transform(train=True)
    augmented = [train_pipeline(source) for _ in range(20)]
    assert any(not torch.equal(deterministic[0], image) for image in augmented)


def test_training_runs_on_cifar_shaped_images(tmp_path):
    """The same training script must handle 3-channel 32x32 data unchanged."""
    config = {
        "data": {"name": "cifar10", "root": "data"},
        "model": {
            "in_channels": 3,
            "image_size": 32,
            "base_channels": 4,
            "channel_mults": [1, 2],
            "num_res_blocks": 1,
            "attention_resolutions": [16],
            "dropout": 0.0,
        },
        "diffusion": {
            "schedule": "linear",
            "timesteps": 4,
            "beta_start": 0.0001,
            "beta_end": 0.02,
        },
        "train": {
            "batch_size": 4,
            "learning_rate": 0.002,
            "epochs": 1,
            "ema_decay": 0.9,
            "gradient_clip": 1.0,
            "checkpoint_every": 1,
            "sample_every": 1,
            "num_sample_images": 1,
            "max_train_images": 8,
            "num_workers": 0,
            "overfit_steps": 10,
        },
        "smoke": {"model": {}, "diffusion": {}, "train": {}},
    }
    config_path = tmp_path / "cifar10.yaml"
    with config_path.open("w", encoding="utf-8") as config_file:
        yaml.safe_dump(config, config_file)

    # FakeData generates random PIL images offline, so nothing is downloaded.
    dataset = FakeData(
        size=8,
        image_size=(3, 32, 32),
        num_classes=10,
        transform=cifar10_transform(train=True),
        random_offset=0,
    )
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        args = parse_args(
            [
                "--config", str(config_path),
                "--smoke",
                "--seed", "11",
                "--device", "cpu",
                "--out-dir", str(tmp_path / "run"),
            ]
        )
        result = run_training(args, dataset_override=dataset)
    finally:
        torch.set_num_threads(old_threads)

    assert result["epoch"] == 1
    assert result["config"]["data"]["name"] == "cifar10"
    assert result["model"].get_config()["in_channels"] == 3
    assert (tmp_path / "run" / "last.pt").is_file()
    assert (tmp_path / "run" / "samples" / "epoch_0001.png").is_file()


def test_cifar10_config_builds_the_documented_unet():
    """configs/cifar10.yaml must describe a 3-channel 32x32 attention U-Net."""
    config_path = Path(__file__).resolve().parents[2] / "configs" / "cifar10.yaml"
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    assert config["data"]["name"] == "cifar10"
    model = UNet.from_config(config["model"])
    live = model.get_config()
    assert live["in_channels"] == 3
    assert live["image_size"] == 32
    assert tuple(live["channel_mults"]) == (1, 2, 2, 2)
    assert tuple(live["attention_resolutions"]) == (16,)
    assert sum(parameter.numel() for parameter in model.parameters()) > 0

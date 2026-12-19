"""Tests for full checkpoint serialization and exact model reconstruction."""

import torch

from ddpm.models import UNet
from ddpm.utils.checkpoint import (
    build_model_from_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from ddpm.utils.ema import EMA


def _tiny_model():
    """Build a small 32x32 MNIST U-Net to keep checkpoint tests CPU-fast."""
    return UNet(
        in_channels=1,
        base_channels=4,
        channel_mults=(1, 2),
        num_res_blocks=1,
        attention_resolutions=(),
        dropout=0.0,
        image_size=32,
    )


def test_checkpoint_rebuilds_identical_model_output(tmp_path):
    """Saved config and weights must reproduce the source model's prediction."""
    torch.manual_seed(19)
    model = _tiny_model().eval()
    ema = EMA(model, decay=0.9)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    train_config = {
        "model": model.get_config(),
        "diffusion": {"schedule": "linear", "timesteps": 8},
        "train": {"learning_rate": 2e-4, "num_sample_images": 2},
    }
    path = save_checkpoint(
        tmp_path / "model.pt",
        model,
        ema,
        model.get_config(),
        train_config,
        epoch=3,
        seed=19,
        optimizer=optimizer,
        loss_history=[0.8, 0.6],
    )
    checkpoint = load_checkpoint(path, device="cpu")
    rebuilt = build_model_from_checkpoint(checkpoint, device="cpu").eval()
    images = torch.randn(2, 1, 32, 32)
    timesteps = torch.tensor([1, 6], dtype=torch.long)

    assert {"model_state_dict", "ema_state_dict", "model_config", "train_config", "epoch", "seed"} <= checkpoint.keys()
    assert checkpoint["epoch"] == 3
    assert checkpoint["seed"] == 19
    assert rebuilt.get_config() == checkpoint["model_config"]
    assert torch.equal(rebuilt(images, timesteps), model(images, timesteps))
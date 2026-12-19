"""CPU-sized integration tests for training, loss progress and checkpoint resume."""

import copy

import torch
import yaml
from torch.utils.data import TensorDataset

from ddpm.scripts.train import parse_args, run_training
from ddpm.utils.checkpoint import load_checkpoint


def _write_tiny_config(path, epochs=1, overfit_steps=40):
    """Write a small explicit smoke config with only CPU-feasible settings."""
    config = {
        "model": {
            "in_channels": 1,
            "image_size": 32,
            "base_channels": 4,
            "channel_mults": [1, 2],
            "num_res_blocks": 1,
            "attention_resolutions": [],
            "dropout": 0.0,
        },
        "diffusion": {
            "schedule": "linear",
            "timesteps": 4,
            "beta_start": 0.001,
            "beta_end": 0.02,
        },
        "train": {
            "batch_size": 4,
            "learning_rate": 0.002,
            "epochs": epochs,
            "ema_decay": 0.9,
            "gradient_clip": 1.0,
            "checkpoint_every": 1,
            "sample_every": 1,
            "num_sample_images": 1,
            "max_train_images": 8,
            "data_root": "data",
            "num_workers": 0,
            "overfit_steps": overfit_steps,
        },
        "smoke": {
            "model": {},
            "diffusion": {},
            "train": {},
        },
    }
    with path.open("w", encoding="utf-8") as config_file:
        yaml.safe_dump(config, config_file)
    return config


def _tiny_dataset(count=8):
    """Create normalized MNIST-shaped test images and dummy class labels."""
    images = torch.linspace(-1.0, 1.0, count * 32 * 32).reshape(count, 1, 32, 32)
    labels = torch.zeros(count, dtype=torch.long)
    return TensorDataset(images, labels)


def test_tiny_smoke_overfit_loss_decreases_and_updates_ema(tmp_path):
    """A deterministic tiny fixed-batch run should reduce MSE and update EMA."""
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config_path = tmp_path / "mnist.yaml"
        _write_tiny_config(config_path, overfit_steps=40)
        args = parse_args(
            [
                "--config", str(config_path),
                "--smoke",
                "--overfit_batch", "8",
                "--overfit_steps", "40",
                "--seed", "17",
                "--device", "cpu",
                "--out-dir", str(tmp_path / "run"),
            ]
        )
        result = run_training(args, dataset_override=_tiny_dataset())
    finally:
        torch.set_num_threads(old_threads)

    losses = result["overfit_losses"]
    assert len(losses) == 40
    assert sum(losses[:10]) / 10 > sum(losses[-10:]) / 10
    assert result["ema"].num_updates == 40
    assert any(
        not torch.equal(value, result["ema"].shadow[name])
        for name, value in result["model"].state_dict().items()
    )
    assert (tmp_path / "run" / "last.pt").is_file()
    assert (tmp_path / "run" / "samples" / "overfit.png").is_file()
    assert (tmp_path / "run" / "loss_curve.png").is_file()


def test_resume_continues_from_last_completed_epoch(tmp_path):
    """Resuming an epoch-one checkpoint with target epoch two must complete epoch two."""
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config_path = tmp_path / "mnist.yaml"
        _write_tiny_config(config_path, epochs=1, overfit_steps=20)
        out_dir = tmp_path / "run"
        initial_args = parse_args(
            [
                "--config", str(config_path), "--smoke", "--seed", "23",
                "--device", "cpu", "--out-dir", str(out_dir),
            ]
        )
        first = run_training(initial_args, dataset_override=_tiny_dataset())
        saved = load_checkpoint(first["checkpoint"], device="cpu")
        assert saved["epoch"] == 1
        assert saved["seed"] == 23

        resume_args = parse_args(
            [
                "--resume", str(first["checkpoint"]), "--epochs", "2",
                "--device", "cpu", "--out-dir", str(out_dir),
            ]
        )
        resumed = run_training(resume_args, dataset_override=_tiny_dataset())
    finally:
        torch.set_num_threads(old_threads)

    assert resumed["epoch"] == 2
    assert load_checkpoint(resumed["checkpoint"], device="cpu")["epoch"] == 2
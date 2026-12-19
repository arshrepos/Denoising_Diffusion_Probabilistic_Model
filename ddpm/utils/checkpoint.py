"""Saving and rebuilding complete DDPM training checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch import nn

from ddpm.models import UNet
from ddpm.utils.ema import EMA


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    ema: EMA,
    model_config: Dict[str, Any],
    train_config: Dict[str, Any],
    epoch: int,
    seed: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    loss_history: Optional[list[float]] = None,
) -> Path:
    """Write model, EMA, live configs, epoch, and seed to a checkpoint file.

    Args:
        path: destination path; parent folders are created as needed.
        model: trained PyTorch model with any state-dict tensor shapes.
        ema: matching moving-average tracker.
        model_config: live architecture config, normally ``model.get_config()``.
        train_config: complete resolved experiment config (model/diffusion/train).
        epoch: last fully completed epoch, using one-based numbering.
        seed: random seed used by the run.
        optimizer: optional optimizer state required to continue training.
        loss_history: optional per-batch or per-step scalar losses.

    Returns:
        Path to the written checkpoint.

    Why it exists:
        A checkpoint must be sufficient to rebuild the exact trained network,
        continue optimization, and identify the experiment that produced it.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "model_config": dict(model_config),
        "train_config": train_config,
        "epoch": int(epoch),
        "seed": int(seed),
        "loss_history": list(loss_history or []),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict:
    """Load a complete checkpoint and map its tensors to a selected device.

    Args:
        path: checkpoint file written by :func:`save_checkpoint`.
        device: destination device for model, EMA, and optimizer tensors.

    Returns:
        Checkpoint dictionary containing model/EMA weights, configs, epoch,
        seed, and optional optimizer/loss-history entries.
    """
    # Configs include ordinary Python tuples and mappings alongside tensors.
    return torch.load(path, map_location=device, weights_only=False)


def build_model_from_checkpoint(
    checkpoint: Dict[str, Any],
    device: torch.device | str = "cpu",
    use_ema: bool = False,
) -> UNet:
    """Rebuild the checkpoint's exact U-Net and load raw or averaged weights.

    Args:
        checkpoint: mapping with ``model_config``, ``model_state_dict`` and
            ``ema_state_dict`` entries.
        device: device where the rebuilt model's parameters should live.
        use_ema: when True, load the saved EMA shadow instead of raw weights.

    Returns:
        A U-Net on ``device`` rebuilt solely from the saved model config.
    """
    model = UNet.from_config(checkpoint["model_config"]).to(device)
    if use_ema:
        model.load_state_dict(checkpoint["ema_state_dict"]["shadow"])
    else:
        model.load_state_dict(checkpoint["model_state_dict"])
    return model
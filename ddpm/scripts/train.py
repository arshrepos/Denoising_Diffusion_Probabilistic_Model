"""Train the hand-written DDPM noise predictor on an official dataset train split.

The dataset is chosen by the config key ``data.name`` ("mnist" or "cifar10"),
so MNIST and CIFAR-10 share this single training script.

Examples:
    python -m ddpm.scripts.train --smoke
    python -m ddpm.scripts.train --config configs/mnist.yaml --seed 123
    python -m ddpm.scripts.train --config configs/cifar10.yaml --smoke
    python -m ddpm.scripts.train --overfit_batch 16 --seed 123
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
import yaml
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset

from ddpm.data.datasets import get_dataset
from ddpm.diffusion.forward import q_sample
from ddpm.diffusion.samplers import ddpm_sample
from ddpm.diffusion.schedules import make_noise_schedule
from ddpm.models import UNet
from ddpm.utils.checkpoint import load_checkpoint, save_checkpoint
from ddpm.utils.ema import EMA
from ddpm.utils.seed import get_device, seed_everything
from ddpm.utils.visualize import plot_loss_curve, save_image_grid

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Define and parse training command-line options.

    Args:
        argv: optional argument list, useful for tests; None reads process args.

    Returns:
        Namespace with config, smoke, resume, seed, overfit, device and output
        settings.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(PROJECT_ROOT / "configs" / "mnist.yaml"),
        help="YAML file containing model, diffusion and training settings",
    )
    parser.add_argument("--smoke", action="store_true", help="use a tiny CPU-friendly configuration")
    parser.add_argument("--resume", type=str, default=None, help="checkpoint path to continue from")
    parser.add_argument("--seed", type=int, default=None, help="random seed (default: 0 or checkpoint seed)")
    parser.add_argument(
        "--overfit_batch", nargs="?", const=16, type=int, default=None,
        help="repeatedly train on N fixed official-train images (default N=16)",
    )
    parser.add_argument("--overfit_steps", type=int, default=None, help="optimizer updates in overfit mode")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a specific CUDA device")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs"), help="directory for checkpoints and plots")
    parser.add_argument("--epochs", type=int, default=None, help="override the total epoch count")
    return parser.parse_args(argv)


def _merge_settings(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge config mappings while preserving unrelated configuration.

    Args:
        base: base nested config mapping.
        override: nested values that take priority over base values.

    Returns:
        New nested dictionary containing the recursive merge.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_settings(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path, smoke: bool = False) -> Dict[str, Any]:
    """Load a YAML config and optionally apply only its explicit smoke overrides.

    Args:
        path: YAML file path.
        smoke: whether to merge the file's ``smoke`` block into model,
            diffusion and train settings.

    Returns:
        Complete parsed config mapping; the ``smoke`` block remains present for
        transparency even after its overrides are applied.
    """
    with Path(path).open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"configuration at {path} must be a YAML mapping")
    for section in ("model", "diffusion", "train"):
        if section not in config:
            raise ValueError(f"configuration is missing the {section!r} section")
    if smoke:
        config = _merge_settings(config, config.get("smoke", {}))
    return config


def _build_loader(
    dataset: Dataset,
    train_config: Dict[str, Any],
    overfit_batch: Optional[int],
) -> DataLoader:
    """Create a loader over the official training data or a fixed prefix subset.

    Args:
        dataset: official train split of the configured dataset, or a synthetic
            test dataset.
        train_config: resolved ``train`` config mapping.
        overfit_batch: if set, number of initial images to repeatedly train on.

    Returns:
        DataLoader yielding image tensors ``(B,C,32,32)`` and label vectors
        ``(B,)``. No train/test split is created here.
    """
    if overfit_batch is not None:
        if overfit_batch < 1 or overfit_batch > len(dataset):
            raise ValueError(f"overfit_batch must be in [1, {len(dataset)}]")
        dataset = Subset(dataset, range(overfit_batch))
        return DataLoader(dataset, batch_size=overfit_batch, shuffle=False, num_workers=0)
    max_images = train_config.get("max_train_images")
    if max_images is not None:
        dataset = Subset(dataset, range(min(int(max_images), len(dataset))))
    return DataLoader(
        dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
        num_workers=int(train_config.get("num_workers", 0)),
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
    )


def _train_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    ema: EMA,
    schedule: Any,
    images: Tensor,
    gradient_clip: float,
) -> float:
    """Apply one simplified-DDPM objective update and update EMA weights.

    Args:
        model: noise predictor mapping ``(B,C,32,32), (B,)`` to image-shaped
            noise predictions.
        optimizer: optimizer whose state is updated in place.
        ema: moving average updated after the optimizer step.
        schedule: noise schedule used by :func:`q_sample`.
        images: clean batch ``(B,C,32,32)`` normalized to [-1,1].
        gradient_clip: maximum global gradient norm; non-positive disables it.

    Returns:
        Scalar mean squared noise prediction loss for this optimizer update.

    Why it exists:
        Ho et al. 2020 eq. 14 trains epsilon_theta to predict the exact Gaussian
        noise used to produce x_t, using the simplified MSE objective.
    """
    batch_size = images.shape[0]
    t = torch.randint(0, schedule.timesteps, (batch_size,), device=images.device)
    noise = torch.randn_like(images)
    noisy_images = q_sample(images, t, schedule, noise)
    predicted_noise = model(noisy_images, t)
    loss = F.mse_loss(predicted_noise, noise)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if gradient_clip > 0:
        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
    optimizer.step()
    ema.update(model)
    return float(loss.detach())


def _train_overfit_steps(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    ema: EMA,
    schedule: Any,
    loader: DataLoader,
    device: torch.device,
    gradient_clip: float,
    steps: int,
) -> list[float]:
    """Train for an exact update count while repeatedly using a fixed image set.

    Args:
        model: trainable denoising model.
        optimizer: optimizer updated at each step.
        ema: shadow weights updated at each step.
        schedule: forward-noising constants.
        loader: fixed-subset loader created with ``overfit_batch``.
        device: computation device.
        gradient_clip: maximum gradient norm.
        steps: requested number of optimizer updates.

    Returns:
        Loss list with one scalar per update; logs the loss every 20 updates.
    """
    if steps < 1:
        raise ValueError("overfit steps must be positive")
    batch = next(iter(loader))[0].to(device)
    losses = []
    model.train()
    for step in range(1, steps + 1):
        loss = _train_update(model, optimizer, ema, schedule, batch, gradient_clip)
        losses.append(loss)
        if step % 20 == 0:
            print(f"overfit step {step}/{steps} loss={loss:.6f}")
    return losses


def _sample_and_save(
    model: nn.Module,
    ema: EMA,
    schedule: Any,
    model_config: Dict[str, Any],
    count: int,
    device: torch.device,
    out_path: Path,
    seed: int,
) -> Path:
    """Generate and save one sample grid while temporarily using EMA weights.

    Args:
        model: trained raw model.
        ema: matching moving-average tracker used for all generated samples.
        schedule: trained model's diffusion schedule.
        model_config: live architecture config with image and channel counts.
        count: requested number of images in the grid.
        device: sampling device.
        out_path: destination PNG path.
        seed: sample-specific seed to make checkpoint grids reproducible.

    Returns:
        Path of the saved grid; generated samples have shape
        ``(count, in_channels, image_size, image_size)``.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    initial_noise = torch.randn(
        count,
        model_config["in_channels"],
        model_config["image_size"],
        model_config["image_size"],
        device=device,
        generator=generator,
    )
    with ema.average_parameters(model):
        samples = ddpm_sample(
            model,
            schedule,
            tuple(initial_noise.shape),
            device=device,
            initial_noise=initial_noise,
            generator=generator,
        )
    return save_image_grid(samples, out_path, title=f"EMA samples (seed={seed})")


def run_training(
    args: argparse.Namespace,
    dataset_override: Optional[Dataset] = None,
) -> Dict[str, Any]:
    """Run training, save checkpoints/plots, and return run state for tests.

    Args:
        args: parsed namespace from :func:`parse_args`.
        dataset_override: optional offline dataset injection; production runs
            use torchvision's official train split for the configured dataset.

    Returns:
        Mapping with final model, EMA, epoch, losses, resolved config and
        checkpoint path. All model/image tensors use ``args.device``.
    """
    checkpoint = load_checkpoint(args.resume, device="cpu") if args.resume else None
    if checkpoint is not None:
        config = copy.deepcopy(checkpoint["train_config"])
        if args.smoke and args.resume:
            print("resume uses the model and training config stored in the checkpoint")
    else:
        config = load_config(args.config, smoke=args.smoke)
    if args.epochs is not None:
        config["train"]["epochs"] = int(args.epochs)
    if args.overfit_steps is not None:
        config["train"]["overfit_steps"] = int(args.overfit_steps)

    seed = int(args.seed if args.seed is not None else (checkpoint["seed"] if checkpoint else 0))
    seed_everything(seed)
    device = get_device(args.device)
    print(f"[train] seed={seed} device={device}")

    if checkpoint is not None:
        model = UNet.from_config(checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model = UNet.from_config(config["model"]).to(device)
    model_config = model.get_config()
    model.print_summary()
    diffusion_config = config["diffusion"]
    schedule = make_noise_schedule(
        schedule=diffusion_config["schedule"],
        timesteps=int(diffusion_config["timesteps"]),
        device=device,
        **{
            key: diffusion_config[key]
            for key in ("beta_start", "beta_end")
            if key in diffusion_config
        },
    )

    train_config = config["train"]
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_config["learning_rate"]))
    ema = EMA(model, decay=float(train_config["ema_decay"]))
    if checkpoint is not None:
        ema.load_state_dict(checkpoint["ema_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = int(checkpoint["epoch"]) + 1 if checkpoint is not None else 1
    loss_history = list(checkpoint.get("loss_history", [])) if checkpoint else []
    out_dir = Path(args.out_dir)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    dataset = dataset_override
    if dataset is None:
        data_config = config.get("data", {}) or {}
        # Default to MNIST so older configs without a data section keep working.
        dataset_name = str(data_config.get("name", "mnist"))
        data_root = Path(data_config.get("root", train_config.get("data_root", "data")))
        if not data_root.is_absolute():
            data_root = PROJECT_ROOT / data_root
        print(f"[train] dataset={dataset_name} root={data_root}")
        dataset = get_dataset(dataset_name, root=str(data_root), train=True, download=True)
    loader = _build_loader(dataset, train_config, args.overfit_batch)
    if args.overfit_batch is not None:
        total_steps = int(train_config.get("overfit_steps", 300))
        if total_steps < 1:
            raise ValueError("overfit_steps must be positive")
        overfit_losses = _train_overfit_steps(
            model,
            optimizer,
            ema,
            schedule,
            loader,
            device,
            float(train_config["gradient_clip"]),
            total_steps,
        )
        loss_history.extend(overfit_losses)
        completed_epoch = int(checkpoint["epoch"]) if checkpoint else 0
        ckpt_path = save_checkpoint(
            out_dir / "last.pt", model, ema, model_config, config,
            completed_epoch, seed, optimizer, loss_history,
        )
        _sample_and_save(
            model, ema, schedule, model_config, int(train_config["num_sample_images"]),
            device, samples_dir / "overfit.png", seed,
        )
        plot_loss_curve(loss_history, out_dir / "loss_curve.png")
        return {
            "model": model, "ema": ema, "epoch": completed_epoch,
            "loss_history": loss_history, "overfit_losses": overfit_losses,
            "config": config, "checkpoint": ckpt_path,
        }

    target_epochs = int(train_config["epochs"])
    if start_epoch > target_epochs:
        raise ValueError(
            f"checkpoint is at epoch {start_epoch - 1}, not before target epoch {target_epochs}"
        )
    completed_epoch = start_epoch - 1
    for epoch in range(start_epoch, target_epochs + 1):
        model.train()
        epoch_losses = []
        for batch in loader:
            images = batch[0].to(device, non_blocking=True)
            loss = _train_update(
                model,
                optimizer,
                ema,
                schedule,
                images,
                float(train_config["gradient_clip"]),
            )
            epoch_losses.append(loss)
            loss_history.append(loss)
        if not epoch_losses:
            raise ValueError("training loader produced no image batches")
        epoch_loss = sum(epoch_losses) / len(epoch_losses)
        completed_epoch = epoch
        print(f"epoch {epoch}/{target_epochs} loss={epoch_loss:.6f}")
        plot_loss_curve(loss_history, out_dir / "loss_curve.png")

        should_checkpoint = epoch % int(train_config["checkpoint_every"]) == 0
        should_sample = epoch % int(train_config["sample_every"]) == 0
        if should_checkpoint:
            save_checkpoint(
                out_dir / f"checkpoint_epoch_{epoch:04d}.pt",
                model,
                ema,
                model_config,
                config,
                epoch,
                seed,
                optimizer,
                loss_history,
            )
        if should_sample:
            _sample_and_save(
                model,
                ema,
                schedule,
                model_config,
                int(train_config["num_sample_images"]),
                device,
                samples_dir / f"epoch_{epoch:04d}.png",
                seed + epoch,
            )

    last_checkpoint = save_checkpoint(
        out_dir / "last.pt",
        model,
        ema,
        model_config,
        config,
        completed_epoch,
        seed,
        optimizer,
        loss_history,
    )
    if completed_epoch % int(train_config["sample_every"]) != 0:
        _sample_and_save(
            model,
            ema,
            schedule,
            model_config,
            int(train_config["num_sample_images"]),
            device,
            samples_dir / f"epoch_{completed_epoch:04d}.png",
            seed + completed_epoch,
        )
    return {
        "model": model,
        "ema": ema,
        "epoch": completed_epoch,
        "loss_history": loss_history,
        "config": config,
        "checkpoint": last_checkpoint,
    }


def main(argv: Optional[list[str]] = None) -> Dict[str, Any]:
    """Parse command-line arguments and execute the configured training run.

    Args:
        argv: optional command-line argument list used by tests.

    Returns:
        The final run-state mapping returned by :func:`run_training`.
    """
    return run_training(parse_args(argv))


if __name__ == "__main__":
    main()
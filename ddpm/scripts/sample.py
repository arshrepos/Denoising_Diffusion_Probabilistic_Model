"""Generate a sample grid from a saved DDPM checkpoint using EMA weights."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import torch

from ddpm.diffusion.samplers import ddpm_sample
from ddpm.diffusion.schedules import make_noise_schedule
from ddpm.utils.checkpoint import build_model_from_checkpoint, load_checkpoint
from ddpm.utils.seed import get_device, seed_everything
from ddpm.utils.visualize import save_image_grid


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse options for standalone checkpoint sampling.

    Args:
        argv: optional argument list, useful for tests; None reads process args.

    Returns:
        Namespace containing checkpoint path, output path, seed, count, device.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="training checkpoint path")
    parser.add_argument("--out", default="outputs/samples/generated.png", help="PNG output path")
    parser.add_argument("--num-images", type=int, default=None, help="number of generated images")
    parser.add_argument("--seed", type=int, default=0, help="sampling random seed")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a specific CUDA device")
    return parser.parse_args(argv)


def sample_checkpoint(
    checkpoint_path: str | Path,
    out_path: str | Path,
    count: Optional[int] = None,
    seed: int = 0,
    device: str = "auto",
) -> Path:
    """Rebuild a checkpoint model and save generated images from its EMA state.

    Args:
        checkpoint_path: checkpoint containing saved model and train configs.
        out_path: destination PNG path.
        count: image count; defaults to checkpoint training config.
        seed: random seed controlling initial noise and reverse noise.
        device: auto-selected or explicit PyTorch device string.

    Returns:
        Path to the generated grid with image tensor shape
        ``(count, in_channels, image_size, image_size)``.
    """
    seed_everything(seed)
    selected_device = get_device(device)
    checkpoint = load_checkpoint(checkpoint_path, device=selected_device)
    model = build_model_from_checkpoint(checkpoint, selected_device, use_ema=True)
    model.eval()
    diffusion_config = checkpoint["train_config"]["diffusion"]
    schedule = make_noise_schedule(
        schedule=diffusion_config["schedule"],
        timesteps=int(diffusion_config["timesteps"]),
        device=selected_device,
        **{
            key: diffusion_config[key]
            for key in ("beta_start", "beta_end")
            if key in diffusion_config
        },
    )
    model_config = checkpoint["model_config"]
    if count is None:
        count = int(checkpoint["train_config"]["train"]["num_sample_images"])
    generator = torch.Generator(device=selected_device).manual_seed(seed)
    noise = torch.randn(
        count,
        model_config["in_channels"],
        model_config["image_size"],
        model_config["image_size"],
        device=selected_device,
        generator=generator,
    )
    images = ddpm_sample(
        model,
        schedule,
        tuple(noise.shape),
        device=selected_device,
        initial_noise=noise,
        generator=generator,
    )
    return save_image_grid(images, out_path, title=f"EMA samples (seed={seed})")


def main(argv: Optional[list[str]] = None) -> Path:
    """Parse CLI options and sample one checkpoint.

    Args:
        argv: optional command-line argument list used by tests.

    Returns:
        Destination image-grid path.
    """
    args = parse_args(argv)
    return sample_checkpoint(args.checkpoint, args.out, args.num_images, args.seed, args.device)


if __name__ == "__main__":
    main()
"""Ancestral reverse diffusion sampling for the original DDPM."""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch import Tensor, nn

from ddpm.diffusion.forward import extract
from ddpm.diffusion.schedules import NoiseSchedule


def ddpm_sample(
    model: nn.Module,
    schedule: NoiseSchedule,
    shape: Tuple[int, int, int, int],
    device: torch.device | str | None = None,
    initial_noise: Tensor | None = None,
    return_trajectory: bool = False,
    generator: torch.Generator | None = None,
) -> Tensor | tuple[Tensor, List[Tensor]]:
    """Draw images by iterating the DDPM ancestral reverse process.

    Args:
        model: noise predictor, mapping ``(B,C,H,W)`` and ``(B,)`` timestep
            tensors to a predicted-noise tensor of shape ``(B,C,H,W)``.
        schedule: precomputed schedule with ``T`` entries.
        shape: output shape ``(B,C,H,W)``.
        device: output device; inferred from the model's first parameter if None.
        initial_noise: optional standard-normal start tensor of shape ``shape``.
        return_trajectory: if True, also return cloned images from x_T through
            x_0; this is optional because retaining all steps uses extra memory.
        generator: optional random generator controlling the initial and
            per-step Gaussian noise draws.

    Returns:
        Samples of shape ``(B,C,H,W)`` in model space, or a pair containing
        those samples and a list of ``T+1`` trajectory tensors when requested.

    Why it exists:
        DDPM generation reverses the gradual noising process one timestep at a
        time using the learned noise estimate (Ho et al. 2020, Algorithm 2).
    """
    if len(shape) != 4 or any(dimension < 1 for dimension in shape):
        raise ValueError(f"shape must be positive (B,C,H,W), got {shape}")
    if schedule.timesteps < 1:
        raise ValueError("schedule must contain at least one timestep")
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    device = torch.device(device)
    schedule = schedule.to(device)
    if initial_noise is None:
        image = torch.randn(shape, device=device, generator=generator)
    else:
        if tuple(initial_noise.shape) != tuple(shape):
            raise ValueError(
                f"initial_noise shape {tuple(initial_noise.shape)} does not match {shape}"
            )
        image = initial_noise.to(device=device).clone()

    trajectory: List[Tensor] = [image.detach().clone()] if return_trajectory else []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for step in reversed(range(schedule.timesteps)):
                t = torch.full((shape[0],), step, device=device, dtype=torch.long)
                predicted_noise = model(image, t)
                beta_t = extract(schedule.betas, t, image.shape)
                alpha_t = extract(schedule.alphas, t, image.shape)
                sqrt_one_minus_alpha_bar_t = extract(
                    schedule.sqrt_one_minus_alphas_bar, t, image.shape
                )

                # Algorithm 2: posterior mean using epsilon_theta(x_t, t).
                image = (image - beta_t / sqrt_one_minus_alpha_bar_t * predicted_noise) / torch.sqrt(
                    alpha_t
                )
                if step > 0:
                    # The paper's ancestral update adds sigma_t z; this phase
                    # follows the plan's sigma_t^2 = beta_t parameterization.
                    random_noise = torch.randn(
                        image.shape,
                        device=image.device,
                        dtype=image.dtype,
                        generator=generator,
                    )
                    image = image + torch.sqrt(beta_t) * random_noise
                if return_trajectory:
                    trajectory.append(image.detach().clone())
    finally:
        model.train(was_training)

    if return_trajectory:
        return image, trajectory
    return image
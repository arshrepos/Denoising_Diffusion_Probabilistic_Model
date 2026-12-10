"""
The forward (noising) process q(x_t | x_0).

Naively, getting a noisy image at step t means applying t small noising steps
one after another. The key trick of DDPM (Ho et al. 2020, eq. 4) is that the
composition of all those Gaussian steps is itself a Gaussian, so we can jump
straight to any t in one line:

    q(x_t | x_0) = N(x_t ; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)

which, with the reparameterization trick, becomes

    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps,  eps ~ N(0, I)

That single formula is what makes training cheap: for each image we pick one
random t and do exactly one forward pass.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from ddpm.diffusion.schedules import NoiseSchedule


def extract(values: Tensor, t: Tensor, x_shape: torch.Size) -> Tensor:
    """Pick one per-sample constant out of a schedule and make it broadcastable.

    Args:
        values: (T,) tensor of per-timestep constants, e.g. sqrt_alphas_bar.
        t: (B,) int64 tensor with one timestep index per image in the batch.
            Different images in a batch may use completely different t values.
        x_shape: shape of the image tensor the result will multiply, typically
            (B, C, H, W).

    Returns:
        Tensor of shape (B, 1, 1, ...) with `len(x_shape)` dimensions, holding
        values[t[i]] for each sample i, ready to broadcast against x.

    Why it exists:
        Training samples a *different* t per image, so the schedule constants
        must be gathered per sample and then reshaped so PyTorch broadcasting
        multiplies them against whole images. Doing this in one audited helper
        avoids subtle shape bugs everywhere else.
    """
    if values.ndim != 1:
        raise ValueError(f"values must be 1-D, got shape {tuple(values.shape)}")
    if t.ndim != 1:
        raise ValueError(f"t must be 1-D of shape (B,), got {tuple(t.shape)}")
    if t.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"t must be an integer tensor, got dtype {t.dtype}")

    batch_size = t.shape[0]
    # gather() reads values at the given indices: out[i] = values[t[i]].
    out = values.to(t.device).gather(0, t.long())
    # Reshape to (B, 1, 1, 1) for images so the multiply broadcasts over C,H,W.
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


def q_sample(
    x0: Tensor,
    t: Tensor,
    schedule: NoiseSchedule,
    noise: Optional[Tensor] = None,
) -> Tensor:
    """Sample x_t ~ q(x_t | x_0) in closed form (Ho et al. 2020, eq. 4).

    Implements
        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise

    Args:
        x0: (B, C, H, W) clean images, expected to be normalized to [-1, 1].
        t: (B,) int64 timestep indices in [0, T - 1], one per image.
        schedule: NoiseSchedule holding the precomputed sqrt(alpha_bar_t) and
            sqrt(1 - alpha_bar_t) tensors of shape (T,).
        noise: (B, C, H, W) standard normal noise. If None, fresh noise is
            drawn with torch.randn_like. Pass it explicitly during training,
            because the training loss compares the model's prediction against
            exactly this tensor.

    Returns:
        (B, C, H, W) noisy images x_t, same dtype and device as x0.

    Why it exists:
        This is the entire forward process. It is used by the training loop to
        build (x_t, t, noise) triples and by the visualization script to show
        an image dissolving into noise.
    """
    if t.shape[0] != x0.shape[0]:
        raise ValueError(
            f"batch mismatch: x0 has {x0.shape[0]} images but t has {t.shape[0]} entries"
        )
    if int(t.min()) < 0 or int(t.max()) >= schedule.timesteps:
        raise ValueError(
            f"t must lie in [0, {schedule.timesteps - 1}], "
            f"got min={int(t.min())} max={int(t.max())}"
        )

    if noise is None:
        noise = torch.randn_like(x0)
    elif noise.shape != x0.shape:
        raise ValueError(
            f"noise shape {tuple(noise.shape)} must match x0 shape {tuple(x0.shape)}"
        )

    # Per-image coefficients, shaped (B, 1, 1, 1) so they scale whole images.
    sqrt_alpha_bar_t = extract(schedule.sqrt_alphas_bar, t, x0.shape)
    sqrt_one_minus_alpha_bar_t = extract(schedule.sqrt_one_minus_alphas_bar, t, x0.shape)

    # eq. (4): keep sqrt(alpha_bar_t) of the signal, add sqrt(1-alpha_bar_t) of noise.
    return sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise

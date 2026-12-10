"""
Noise schedules.

A diffusion model slowly destroys an image by adding a little Gaussian noise at
every one of T steps. "How much noise at step t" is the *beta schedule*
(beta_1 ... beta_T). Everything else in DDPM is derived from those numbers, so
this file is the foundation of the whole project.

Paper reference: Ho et al. 2020, Section 2 and Section 4. The paper uses
T = 1000 and betas increasing linearly from 1e-4 to 0.02.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import torch
from torch import Tensor


def linear_beta_schedule(
    timesteps: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return the linear beta schedule used in the original DDPM paper.

    The betas grow linearly from `beta_start` at t = 0 to `beta_end` at
    t = T - 1. Small betas early on mean the image is barely touched at the
    start; larger betas later mean it is quickly destroyed near the end.

    Args:
        timesteps: number of diffusion steps T (paper: 1000).
        beta_start: beta at t = 0 (paper: 1e-4).
        beta_end: beta at t = T - 1 (paper: 0.02).
        dtype: floating point dtype of the returned tensor.

    Returns:
        Tensor of shape (T,) with betas in increasing order, all in (0, 1).

    Why it exists:
        This is the only schedule required by Phase 1; the cosine schedule of
        Nichol & Dhariwal arrives in Phase 5 as an opt-in flag.
    """
    if timesteps < 1:
        raise ValueError(f"timesteps must be >= 1, got {timesteps}")
    if not 0.0 < beta_start < 1.0 or not 0.0 < beta_end < 1.0:
        raise ValueError("betas must lie strictly inside (0, 1)")
    if beta_start > beta_end:
        raise ValueError("beta_start must be <= beta_end for a linear schedule")

    # torch.linspace is inclusive on both ends, which matches the paper's
    # "linearly increasing constants from 1e-4 to 0.02".
    return torch.linspace(beta_start, beta_end, timesteps, dtype=dtype)


def make_beta_schedule(
    schedule: str = "linear",
    timesteps: int = 1000,
    **kwargs: Any,
) -> Tensor:
    """Dispatch to a named beta schedule.

    Args:
        schedule: name of the schedule. Only "linear" exists in Phase 1.
        timesteps: number of diffusion steps T.
        **kwargs: forwarded to the concrete schedule function
            (e.g. beta_start / beta_end for "linear").

    Returns:
        Tensor of shape (T,) with the betas.

    Why it exists:
        Config files name a schedule as a string ("linear", later "cosine"), so
        one lookup point keeps the rest of the code free of if/else chains.
    """
    if schedule == "linear":
        return linear_beta_schedule(timesteps=timesteps, **kwargs)
    raise ValueError(
        f"Unknown schedule {schedule!r}. Available in Phase 1: 'linear'. "
        "('cosine' is added in Phase 5.)"
    )


@dataclass(frozen=True)
class NoiseSchedule:
    """All per-timestep constants of the forward diffusion process.

    Every field is a 1-D tensor of shape (T,) indexed by the timestep t, where
    t = 0 is "one step of noise" and t = T - 1 is "fully noised".

    Fields:
        betas: (T,) variance added at each step, beta_t.
        alphas: (T,) alpha_t = 1 - beta_t, i.e. the signal kept at step t.
        alphas_bar: (T,) cumulative product alpha_bar_t = prod_{s<=t} alpha_s.
            This is the fraction of the *original* signal variance that
            survives after t steps.
        sqrt_alphas_bar: (T,) sqrt(alpha_bar_t), the x_0 coefficient in eq. (4).
        sqrt_one_minus_alphas_bar: (T,) sqrt(1 - alpha_bar_t), the noise
            coefficient in eq. (4).
        schedule: name of the schedule that produced the betas.
        timesteps: T, kept as a plain int for convenience.

    Why it exists:
        These constants are used in the training loop, in q_sample and in both
        samplers. Computing them once (rather than inside the hot loop) keeps
        the math in one auditable place and keeps training fast.
    """

    betas: Tensor
    alphas: Tensor
    alphas_bar: Tensor
    sqrt_alphas_bar: Tensor
    sqrt_one_minus_alphas_bar: Tensor
    schedule: str
    timesteps: int

    @staticmethod
    def from_betas(betas: Tensor, schedule: str = "custom") -> "NoiseSchedule":
        """Build the derived quantities from a (T,) tensor of betas.

        Args:
            betas: (T,) tensor with all values strictly inside (0, 1).
            schedule: human readable name stored for logging / checkpoints.

        Returns:
            A NoiseSchedule whose tensors all have shape (T,) and share the
            dtype and device of `betas`.
        """
        if betas.ndim != 1:
            raise ValueError(f"betas must be 1-D, got shape {tuple(betas.shape)}")
        if not bool(((betas > 0) & (betas < 1)).all()):
            raise ValueError("every beta must lie strictly inside (0, 1)")

        alphas = 1.0 - betas                       # alpha_t = 1 - beta_t
        alphas_bar = torch.cumprod(alphas, dim=0)  # alpha_bar_t = prod_{s<=t} alpha_s
        return NoiseSchedule(
            betas=betas,
            alphas=alphas,
            alphas_bar=alphas_bar,
            sqrt_alphas_bar=torch.sqrt(alphas_bar),
            sqrt_one_minus_alphas_bar=torch.sqrt(1.0 - alphas_bar),
            schedule=schedule,
            timesteps=int(betas.shape[0]),
        )

    def to(self, device: torch.device | str) -> "NoiseSchedule":
        """Return a copy of this schedule with all tensors moved to `device`.

        Args:
            device: target torch device ("cpu", "cuda", ...).

        Returns:
            A new NoiseSchedule; the original is left untouched (the dataclass
            is frozen, so schedules are safe to share).
        """
        return NoiseSchedule(
            betas=self.betas.to(device),
            alphas=self.alphas.to(device),
            alphas_bar=self.alphas_bar.to(device),
            sqrt_alphas_bar=self.sqrt_alphas_bar.to(device),
            sqrt_one_minus_alphas_bar=self.sqrt_one_minus_alphas_bar.to(device),
            schedule=self.schedule,
            timesteps=self.timesteps,
        )

    def get_config(self) -> Dict[str, Any]:
        """Describe this schedule with plain Python values.

        Returns:
            Dict with the schedule name, T, and the first/last beta. Read from
            the live tensors, never from hardcoded constants, so it stays true
            even for a hand-built schedule. Saved inside every checkpoint.
        """
        return {
            "schedule": self.schedule,
            "timesteps": self.timesteps,
            "beta_start": float(self.betas[0]),
            "beta_end": float(self.betas[-1]),
        }

    def __len__(self) -> int:
        """Number of diffusion steps T, so that `len(schedule)` reads naturally."""
        return self.timesteps


def make_noise_schedule(
    schedule: str = "linear",
    timesteps: int = 1000,
    device: torch.device | str = "cpu",
    **kwargs: Any,
) -> NoiseSchedule:
    """Build a ready-to-use NoiseSchedule from a config-style description.

    Args:
        schedule: schedule name, currently only "linear".
        timesteps: number of diffusion steps T.
        device: device the precomputed tensors should live on.
        **kwargs: forwarded to the concrete schedule (beta_start, beta_end).

    Returns:
        NoiseSchedule with tensors of shape (T,) on `device`.

    Why it exists:
        This is the single entry point the rest of the code (training loop,
        samplers, visualization script) uses, so swapping schedules later is a
        one-line config change.
    """
    betas = make_beta_schedule(schedule=schedule, timesteps=timesteps, **kwargs)
    return NoiseSchedule.from_betas(betas, schedule=schedule).to(device)

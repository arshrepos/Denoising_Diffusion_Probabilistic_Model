"""
Phase 1 tests for the noise schedule.

These check the mathematical properties the rest of the project silently
relies on: betas are a valid variance schedule, and alpha_bar decays smoothly
from "almost all signal" to "almost no signal".
"""

import pytest
import torch

from ddpm.diffusion.schedules import (
    NoiseSchedule,
    linear_beta_schedule,
    make_beta_schedule,
    make_noise_schedule,
)

T = 1000


def test_linear_betas_match_the_paper():
    """Shape and endpoints must be exactly the paper's 1e-4 -> 0.02 over T=1000."""
    betas = linear_beta_schedule(timesteps=T)
    assert betas.shape == (T,)
    assert betas[0].item() == pytest.approx(1e-4, abs=1e-9)
    assert betas[-1].item() == pytest.approx(0.02, abs=1e-9)
    # Strictly increasing: later steps destroy more signal than earlier ones.
    assert bool((betas[1:] > betas[:-1]).all())


def test_betas_are_valid_variances():
    """Every beta must stay strictly inside (0, 1) or alpha_t would be invalid."""
    betas = linear_beta_schedule(timesteps=T)
    assert bool((betas > 0).all())
    assert bool((betas < 1).all())


def test_alpha_bar_is_strictly_decreasing_and_in_the_unit_interval():
    """alpha_bar is a product of numbers in (0, 1), so it must fall monotonically."""
    schedule = make_noise_schedule(timesteps=T)
    alphas_bar = schedule.alphas_bar

    assert alphas_bar.shape == (T,)
    assert bool((alphas_bar > 0).all()), "alpha_bar must stay positive"
    assert bool((alphas_bar < 1).all()), "alpha_bar must be below 1 (noise was added)"
    assert bool((alphas_bar[1:] < alphas_bar[:-1]).all()), "alpha_bar must decrease"


def test_alpha_bar_endpoints_make_sense():
    """Almost all signal survives the first step; almost none survives the last."""
    schedule = make_noise_schedule(timesteps=T)
    assert schedule.alphas_bar[0].item() == pytest.approx(1 - 1e-4, abs=1e-6)
    # With the paper's schedule alpha_bar_T is ~4e-5, i.e. x_T is basically noise.
    assert schedule.alphas_bar[-1].item() < 1e-3


def test_derived_quantities_are_consistent():
    """alphas, sqrt(alpha_bar) and sqrt(1-alpha_bar) must agree with the betas."""
    schedule = make_noise_schedule(timesteps=T)

    assert torch.allclose(schedule.alphas, 1.0 - schedule.betas)
    assert torch.allclose(schedule.alphas_bar, torch.cumprod(schedule.alphas, dim=0))
    assert torch.allclose(schedule.sqrt_alphas_bar, schedule.alphas_bar.sqrt())
    assert torch.allclose(
        schedule.sqrt_one_minus_alphas_bar, (1.0 - schedule.alphas_bar).sqrt()
    )
    # The two coefficients of eq. (4) square-sum to 1: variance is preserved.
    total = schedule.sqrt_alphas_bar**2 + schedule.sqrt_one_minus_alphas_bar**2
    assert torch.allclose(total, torch.ones_like(total), atol=1e-6)


def test_get_config_reads_live_values():
    """get_config() must report the actual tensors, not hardcoded constants."""
    betas = torch.tensor([0.1, 0.2, 0.3])
    schedule = NoiseSchedule.from_betas(betas, schedule="handmade")
    config = schedule.get_config()

    assert config == {
        "schedule": "handmade",
        "timesteps": 3,
        "beta_start": pytest.approx(0.1),
        "beta_end": pytest.approx(0.3),
    }
    assert len(schedule) == 3


def test_schedule_length_and_custom_endpoints_are_configurable():
    """A short schedule (used by --smoke runs) must behave like the long one."""
    schedule = make_noise_schedule(timesteps=50, beta_start=1e-3, beta_end=0.1)
    assert schedule.timesteps == 50
    assert schedule.betas[0].item() == pytest.approx(1e-3)
    assert schedule.betas[-1].item() == pytest.approx(0.1)
    assert bool((schedule.alphas_bar[1:] < schedule.alphas_bar[:-1]).all())


def test_unknown_schedule_name_raises():
    """A typo in the config must fail loudly instead of silently using linear."""
    with pytest.raises(ValueError, match="Unknown schedule"):
        make_beta_schedule(schedule="cosine", timesteps=10)


def test_invalid_betas_are_rejected():
    """Betas outside (0, 1) are not a valid variance schedule."""
    with pytest.raises(ValueError):
        NoiseSchedule.from_betas(torch.tensor([0.1, 1.5]))
    with pytest.raises(ValueError):
        linear_beta_schedule(timesteps=0)

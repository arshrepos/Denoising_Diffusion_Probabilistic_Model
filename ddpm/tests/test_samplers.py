"""Tests for the hand-written ancestral reverse-diffusion sampler."""

import torch

from ddpm.diffusion.samplers import ddpm_sample
from ddpm.diffusion.schedules import make_noise_schedule
from ddpm.models import UNet


def test_ddpm_sampler_shape_finiteness_and_trajectory_length():
    """Sampling should preserve image shape and optionally retain x_T through x_0."""
    model = UNet(
        in_channels=1,
        base_channels=4,
        channel_mults=(1, 2),
        num_res_blocks=1,
        attention_resolutions=(),
        dropout=0.0,
        image_size=32,
    )
    schedule = make_noise_schedule(timesteps=4)
    initial_noise = torch.randn(2, 1, 32, 32)

    samples, trajectory = ddpm_sample(
        model,
        schedule,
        (2, 1, 32, 32),
        device="cpu",
        initial_noise=initial_noise,
        return_trajectory=True,
    )

    assert samples.shape == (2, 1, 32, 32)
    assert torch.isfinite(samples).all()
    assert len(trajectory) == schedule.timesteps + 1
    assert all(image.shape == samples.shape for image in trajectory)
"""
Phase 1 tests for the forward process q(x_t | x_0).

The important behaviours:
  * shapes survive untouched,
  * t = 0 barely changes the image,
  * t = T - 1 produces something indistinguishable from standard normal noise,
  * a batch may carry a different t per image (this is what training does).
"""

import pytest
import torch

from ddpm.diffusion.forward import extract, q_sample
from ddpm.diffusion.schedules import make_noise_schedule
from ddpm.utils.seed import seed_everything

T = 1000


@pytest.fixture()
def schedule():
    """The paper's linear schedule with T = 1000, shared by the tests below."""
    return make_noise_schedule(schedule="linear", timesteps=T)


@pytest.fixture()
def x0():
    """A fake batch of 8 MNIST-sized images in [-1, 1], shape (8, 1, 28, 28)."""
    seed_everything(0)
    # rand() gives [0, 1); rescale to [-1, 1) to mimic normalized image data.
    return torch.rand(8, 1, 28, 28) * 2.0 - 1.0


def test_extract_picks_the_right_value_and_shape():
    """extract() must gather per-sample values and reshape them for broadcasting."""
    values = torch.arange(10, dtype=torch.float32)  # (10,)
    t = torch.tensor([0, 3, 9])                      # (3,)

    out = extract(values, t, torch.Size([3, 1, 28, 28]))

    assert out.shape == (3, 1, 1, 1)
    assert out.flatten().tolist() == [0.0, 3.0, 9.0]


def test_extract_rejects_float_timesteps():
    """A float t would silently round in gather(); fail loudly instead."""
    with pytest.raises(TypeError):
        extract(torch.arange(5.0), torch.tensor([1.0, 2.0]), torch.Size([2, 1, 4, 4]))


def test_q_sample_preserves_shape_dtype_and_device(schedule, x0):
    """x_t must look exactly like x0 to the rest of the pipeline."""
    t = torch.randint(0, T, (x0.shape[0],))
    x_t = q_sample(x0=x0, t=t, schedule=schedule)

    assert x_t.shape == x0.shape
    assert x_t.dtype == x0.dtype
    assert x_t.device == x0.device


@pytest.mark.parametrize("shape", [(1, 1, 28, 28), (4, 3, 32, 32), (2, 1, 8, 8)])
def test_q_sample_shapes_for_several_image_sizes(schedule, shape):
    """Grayscale 28x28 (MNIST) and RGB 32x32 (CIFAR-10) must both work."""
    x = torch.randn(shape)
    t = torch.randint(0, T, (shape[0],))
    assert q_sample(x0=x, t=t, schedule=schedule).shape == shape


def test_q_sample_at_t0_is_almost_x0(schedule, x0):
    """At t = 0 only sqrt(beta_0) = 1% noise is added, so x_0 must survive."""
    t = torch.zeros(x0.shape[0], dtype=torch.long)
    noise = torch.randn_like(x0)

    x_t = q_sample(x0=x0, t=t, schedule=schedule, noise=noise)

    # sqrt(1 - alpha_bar_0) = sqrt(1e-4) = 0.01, so the deviation is tiny.
    assert torch.allclose(x_t, x0, atol=0.05)
    assert (x_t - x0).abs().mean().item() < 0.01


def test_q_sample_at_last_step_is_almost_pure_noise(schedule):
    """At t = T - 1 the signal is gone: mean ~ 0 and std ~ 1."""
    seed_everything(0)
    # Many samples so the sample statistics are reliable; a constant image is
    # used so that any surviving signal would clearly shift the mean.
    x0 = torch.full((64, 1, 28, 28), 0.8)
    t = torch.full((64,), T - 1, dtype=torch.long)

    x_t = q_sample(x0=x0, t=t, schedule=schedule)

    assert x_t.mean().item() == pytest.approx(0.0, abs=0.02)
    assert x_t.std().item() == pytest.approx(1.0, abs=0.02)


def test_q_sample_noise_level_grows_with_t(schedule, x0):
    """The further along the chain, the less of the original image is left."""
    noise = torch.randn_like(x0)
    errors = []
    for t_value in (0, 100, 250, 500, 750, 999):
        t = torch.full((x0.shape[0],), t_value, dtype=torch.long)
        x_t = q_sample(x0=x0, t=t, schedule=schedule, noise=noise)
        errors.append((x_t - x0).pow(2).mean().item())

    assert errors == sorted(errors), f"distance from x0 must grow with t, got {errors}"


def test_q_sample_handles_a_different_t_per_image(schedule):
    """Per-image timesteps (what the training loop does) must be gathered correctly."""
    x0 = torch.randn(4, 1, 28, 28)
    noise = torch.randn_like(x0)
    t = torch.tensor([0, 10, 500, 999])

    batched = q_sample(x0=x0, t=t, schedule=schedule, noise=noise)

    # Recompute each image on its own with a batch of size 1 and compare.
    for i in range(4):
        single = q_sample(
            x0=x0[i : i + 1],
            t=t[i : i + 1],
            schedule=schedule,
            noise=noise[i : i + 1],
        )
        assert torch.allclose(batched[i : i + 1], single, atol=1e-6)


def test_q_sample_matches_the_closed_form_formula(schedule, x0):
    """Explicitly recompute eq. (4) by hand and compare, coefficient by coefficient."""
    t = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
    noise = torch.randn_like(x0)

    x_t = q_sample(x0=x0, t=t, schedule=schedule, noise=noise)

    expected = torch.stack(
        [
            schedule.sqrt_alphas_bar[t[i]] * x0[i]
            + schedule.sqrt_one_minus_alphas_bar[t[i]] * noise[i]
            for i in range(x0.shape[0])
        ]
    )
    assert torch.allclose(x_t, expected, atol=1e-6)


def test_q_sample_is_reproducible_under_a_fixed_seed(schedule, x0):
    """Same seed, same noise: results must be identical (engineering rule 5)."""
    t = torch.full((x0.shape[0],), 300, dtype=torch.long)

    seed_everything(123)
    first = q_sample(x0=x0, t=t, schedule=schedule)
    seed_everything(123)
    second = q_sample(x0=x0, t=t, schedule=schedule)

    assert torch.equal(first, second)


def test_q_sample_rejects_bad_inputs(schedule, x0):
    """Out-of-range timesteps and mismatched shapes must raise, not corrupt data."""
    good_t = torch.zeros(x0.shape[0], dtype=torch.long)

    with pytest.raises(ValueError, match="t must lie in"):
        q_sample(x0=x0, t=torch.full_like(good_t, T), schedule=schedule)
    with pytest.raises(ValueError, match="batch mismatch"):
        q_sample(x0=x0, t=torch.zeros(3, dtype=torch.long), schedule=schedule)
    with pytest.raises(ValueError, match="noise shape"):
        q_sample(x0=x0, t=good_t, schedule=schedule, noise=torch.randn(8, 1, 14, 14))

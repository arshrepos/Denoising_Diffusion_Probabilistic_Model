"""Tests for the U-Net timestep embeddings."""

import pytest
import torch

from ddpm.models.embeddings import TimeEmbedding, sinusoidal_time_embedding


@pytest.mark.parametrize("dim", [1, 4, 5, 8])
def test_sinusoidal_embedding_has_requested_shape_and_bounded_values(dim):
    """Sinusoidal features should have the requested width and stay in [-1, 1]."""
    t = torch.tensor([0, 1, 10, 999], dtype=torch.long)

    embedding = sinusoidal_time_embedding(t, dim)

    assert embedding.shape == (4, dim)
    assert torch.all(embedding >= -1.0)
    assert torch.all(embedding <= 1.0)


def test_sinusoidal_embedding_is_deterministic_and_changes_with_timestep():
    """Equal timesteps encode equally while different timesteps remain distinct."""
    t = torch.tensor([25, 25, 26], dtype=torch.long)

    embedding = sinusoidal_time_embedding(t, dim=8)

    assert torch.equal(embedding[0], embedding[1])
    assert not torch.equal(embedding[0], embedding[2])


def test_sinusoidal_embedding_rejects_non_integer_or_non_batch_timesteps():
    """Invalid timestep shapes and dtypes should fail with actionable errors."""
    with pytest.raises(ValueError, match=r"shape \(B,\)"):
        sinusoidal_time_embedding(torch.tensor(1), dim=8)
    with pytest.raises(TypeError, match="integer dtype"):
        sinusoidal_time_embedding(torch.tensor([1.0]), dim=8)


def test_time_embedding_mlp_has_expected_dimensions():
    """The learned MLP should produce four times its sinusoidal width."""
    module = TimeEmbedding(dim=8)
    t = torch.tensor([0, 1, 999], dtype=torch.long)

    embedding = module(t)

    assert module.dim == 8
    assert module.out_dim == 32
    assert embedding.shape == (3, 32)
    assert not torch.equal(embedding[0], embedding[1])
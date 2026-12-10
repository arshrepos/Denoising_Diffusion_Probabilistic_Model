"""Tests for the U-Net residual, attention, and resolution-change blocks."""

import torch

from ddpm.models.blocks import AttentionBlock, Downsample, ResBlock, Upsample


def test_resblock_preserves_shape_and_handles_channel_projection():
    """Residual blocks should preserve space and project mismatched channels."""
    x = torch.randn(2, 4, 8, 8)
    time_embedding = torch.randn(2, 12)

    same_channels = ResBlock(4, 4, time_emb_dim=12)
    changed_channels = ResBlock(4, 6, time_emb_dim=12)

    assert same_channels(x, time_embedding).shape == (2, 4, 8, 8)
    assert isinstance(same_channels.skip, torch.nn.Identity)
    assert changed_channels(x, time_embedding).shape == (2, 6, 8, 8)
    assert isinstance(changed_channels.skip, torch.nn.Conv2d)


def test_resblock_uses_time_embedding():
    """Different timestep vectors should affect the residual block output."""
    torch.manual_seed(5)
    block = ResBlock(4, 4, time_emb_dim=12).eval()
    x = torch.randn(2, 4, 8, 8)
    first_time = torch.zeros(2, 12)
    second_time = torch.ones(2, 12)

    first_output = block(x, first_time)
    second_output = block(x, second_time)

    assert not torch.allclose(first_output, second_output)


def test_attention_preserves_shape_and_is_spatially_permutation_equivariant():
    """Attention should mix positions while respecting arbitrary spatial order."""
    torch.manual_seed(7)
    block = AttentionBlock(channels=4, num_heads=2).eval()
    x = torch.randn(2, 4, 3, 5)
    permutation = torch.randperm(x.shape[-2] * x.shape[-1])
    permuted_x = x.flatten(2)[:, :, permutation].reshape_as(x)

    output = block(x)
    permuted_output = block(permuted_x)

    assert output.shape == x.shape
    assert not torch.allclose(output, x)
    assert torch.allclose(
        permuted_output.flatten(2), output.flatten(2)[:, :, permutation], atol=1e-5
    )


def test_downsample_and_upsample_change_resolution_as_expected():
    """Resolution blocks should halve and double both spatial dimensions."""
    x = torch.randn(2, 4, 8, 10)

    downsampled = Downsample(channels=4)(x)
    restored = Upsample(channels=4)(downsampled)

    assert downsampled.shape == (2, 4, 4, 5)
    assert restored.shape == x.shape
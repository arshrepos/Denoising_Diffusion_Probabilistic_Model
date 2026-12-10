"""Readable building blocks used by the hand-written diffusion U-Net.

Residual blocks follow the DDPM U-Net design: GroupNorm, SiLU and 3x3
convolutions, with a projected timestep embedding added between convolutions.
Self-attention is optional because it can be expensive at high image
resolutions; down/up blocks change spatial resolution in the encoder/decoder.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _group_count(channels: int, requested_groups: int) -> int:
    """Choose the largest valid GroupNorm group count not exceeding a request.

    Args:
        channels: number of channels to normalize.
        requested_groups: preferred number of groups.

    Returns:
        A positive divisor of ``channels`` no larger than ``requested_groups``.

    Why it exists:
        The usual 32 groups do not divide tiny smoke-test channel counts, so
        choosing a safe divisor keeps the same architecture usable on CPU.
    """
    if channels < 1 or requested_groups < 1:
        raise ValueError("channels and requested_groups must both be >= 1")
    for groups in range(min(channels, requested_groups), 0, -1):
        if channels % groups == 0:
            return groups
    raise RuntimeError("could not find a valid GroupNorm group count")


class ResBlock(nn.Module):
    """Residual convolution block with additive timestep conditioning.

    Args:
        in_channels: input feature-map channel count.
        out_channels: output feature-map channel count.
        time_emb_dim: width of the (B, time_emb_dim) conditioning tensor.
        dropout: dropout probability between the second normalization and conv.
        num_groups: preferred GroupNorm group count, reduced when necessary.

    Inputs:
        x: (B, in_channels, H, W) feature map.
        time_embedding: (B, time_emb_dim) learned timestep representation.

    Output:
        (B, out_channels, H, W) feature map.

    Why it exists:
        It gives the network a stable residual path while injecting the
        timestep into every resolution of the denoiser (DDPM, Ho et al. 2020).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        dropout: float = 0.0,
        num_groups: int = 32,
    ) -> None:
        """Build the two-convolution residual block and its channel skip.

        Why it exists:
            Construction centralizes normalization and projection choices so
            every U-Net level uses the same timestep-conditioned pattern.
        """
        super().__init__()
        if min(in_channels, out_channels, time_emb_dim) < 1:
            raise ValueError("channel counts and time_emb_dim must be >= 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_emb_dim = time_emb_dim
        self.norm1 = nn.GroupNorm(_group_count(in_channels, num_groups), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_projection = nn.Linear(time_emb_dim, out_channels)
        self.norm2 = nn.GroupNorm(_group_count(out_channels, num_groups), out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: Tensor, time_embedding: Tensor) -> Tensor:
        """Apply convolutions, timestep conditioning, and the residual skip.

        Args:
            x: (B, in_channels, H, W) input features.
            time_embedding: (B, time_emb_dim) conditioning vectors.

        Returns:
            (B, out_channels, H, W) transformed features.

        Why it exists:
            The time vector changes the denoising computation at each diffusion
            step while the skip path keeps optimization stable.
        """
        if x.ndim != 4:
            raise ValueError(f"x must have shape (B, C, H, W), got {tuple(x.shape)}")
        if time_embedding.ndim != 2 or time_embedding.shape[0] != x.shape[0]:
            raise ValueError("time_embedding must have shape (B, time_emb_dim)")
        if time_embedding.shape[1] != self.time_emb_dim:
            raise ValueError(
                f"time_embedding width must be {self.time_emb_dim}, "
                f"got {time_embedding.shape[1]}"
            )

        h = self.conv1(F.silu(self.norm1(x)))
        # The projected (B,C) timestep vector is broadcast over H and W.
        h = h + self.time_projection(F.silu(time_embedding))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Spatial multi-head self-attention with a residual connection.

    Args:
        channels: input/output channel count.
        num_heads: number of attention heads; must divide ``channels``.
        num_groups: preferred GroupNorm group count.

    Input/output:
        (B, channels, H, W) feature maps.

    Why it exists:
        Convolutions communicate locally; attention lets distant image regions
        exchange information at selected U-Net resolutions.
    """

    def __init__(self, channels: int, num_heads: int = 1, num_groups: int = 32) -> None:
        """Create normalized query/key/value projections for spatial attention.

        Why it exists:
            The projections learn which spatial locations should communicate.
        """
        super().__init__()
        if channels < 1 or num_heads < 1:
            raise ValueError("channels and num_heads must both be >= 1")
        if channels % num_heads != 0:
            raise ValueError(
                f"channels ({channels}) must be divisible by num_heads ({num_heads})"
            )
        self.channels = channels
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(_group_count(channels, num_groups), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.projection = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """Apply scaled dot-product attention over all spatial positions.

        Args:
            x: (B, channels, H, W) input feature map.

        Returns:
            (B, channels, H, W) attended feature map with a residual connection.

        Why it exists:
            It communicates information between distant image regions without
            changing the feature-map resolution.
        """
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(
                f"x must have shape (B, {self.channels}, H, W), got {tuple(x.shape)}"
            )
        batch, channels, height, width = x.shape
        positions = height * width
        head_dim = channels // self.num_heads
        qkv = self.qkv(self.norm(x)).reshape(
            batch, 3, self.num_heads, head_dim, positions
        )
        query = qkv[:, 0].transpose(-1, -2)  # (B, heads, positions, head_dim)
        key = qkv[:, 1]  # (B, heads, head_dim, positions)
        value = qkv[:, 2].transpose(-1, -2)  # (B, heads, positions, head_dim)
        weights = torch.matmul(query, key) / math.sqrt(head_dim)
        weights = torch.softmax(weights, dim=-1)
        attended = torch.matmul(weights, value).transpose(-1, -2)
        attended = attended.reshape(batch, channels, height, width)
        return x + self.projection(attended)


class Downsample(nn.Module):
    """Halve feature-map height and width using a learned strided convolution.

    Args:
        channels: input and output channel count.

    Input/output:
        Input (B, channels, H, W) with even H/W; output (B, channels, H/2, W/2).

    Why it exists:
        The encoder reduces spatial resolution so later U-Net levels can process
        larger receptive fields at lower compute cost.
    """

    def __init__(self, channels: int) -> None:
        """Create a stride-2, 3x3 convolution for spatial downsampling.

        Why it exists:
            A learned stride-2 convolution lets the encoder reduce resolution
            while adapting the downsampling filters to the data.
        """
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        self.channels = channels
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        """Downsample a feature map, rejecting channel or spatial mismatches.

        Args:
            x: (B, channels, H, W) input with even H and W.

        Returns:
            (B, channels, H/2, W/2) lower-resolution features.

        Why it exists:
            It increases the encoder receptive field while reducing compute.
        """
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(
                f"x must have shape (B, {self.channels}, H, W), got {tuple(x.shape)}"
            )
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError("Downsample requires even height and width")
        return self.conv(x)


class Upsample(nn.Module):
    """Double feature-map height and width with nearest interpolation + conv.

    Args:
        channels: input and output channel count.

    Input/output:
        Input (B, channels, H, W); output (B, channels, 2H, 2W).

    Why it exists:
        The decoder restores image resolution while combining deeper features
        with encoder skip connections.
    """

    def __init__(self, channels: int) -> None:
        """Create a 3x3 convolution applied after nearest-neighbor upsampling.

        Why it exists:
            The convolution refines interpolated features as the decoder
            returns to finer spatial resolutions.
        """
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        self.channels = channels
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        """Upsample by two and refine the result with a convolution.

        Args:
            x: (B, channels, H, W) lower-resolution input.

        Returns:
            (B, channels, 2H, 2W) higher-resolution features.

        Why it exists:
            It restores spatial detail in the decoder before skip features are
            combined at the next U-Net level.
        """
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(
                f"x must have shape (B, {self.channels}, H, W), got {tuple(x.shape)}"
            )
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)
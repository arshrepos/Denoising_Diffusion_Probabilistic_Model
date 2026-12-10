"""Time embeddings used to tell the denoiser which diffusion step it sees.

The sinusoidal encoding follows the positional-embedding idea from the
Transformer (Vaswani et al., 2017, §3.5), as used for timesteps in DDPM
(Ho et al., 2020, Appendix B). The embedding is projected by an MLP so residual
blocks can use a learned, richer representation of time.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def sinusoidal_time_embedding(t: Tensor, dim: int, max_period: float = 10_000.0) -> Tensor:
    """Encode each diffusion timestep with a deterministic sinusoidal vector.

    Args:
        t: (B,) tensor of integer timestep indices, one per image.
        dim: positive size of the output embedding.
        max_period: largest wavelength used by the sinusoidal frequencies.

    Returns:
        (B, dim) floating-point tensor containing sine and cosine features.

    Why it exists:
        The denoiser must know how much noise has been added; sinusoidal
        features let it distinguish every timestep without a learned lookup
        table and work for timestep values not seen during training.
    """
    if t.ndim != 1:
        raise ValueError(f"t must have shape (B,), got {tuple(t.shape)}")
    if t.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"t must have an integer dtype, got {t.dtype}")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if max_period <= 0:
        raise ValueError(f"max_period must be > 0, got {max_period}")

    half_dim = dim // 2
    if half_dim == 0:
        # A one-dimensional encoding still varies with t and avoids an empty
        # frequency tensor in the degenerate dim=1 case.
        return torch.sin(t.to(torch.float32).unsqueeze(1))

    exponent = -math.log(max_period) * torch.arange(
        half_dim, dtype=torch.float32, device=t.device
    ) / max(half_dim - 1, 1)
    frequencies = torch.exp(exponent)
    angles = t.to(torch.float32).unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat((torch.sin(angles), torch.cos(angles)), dim=1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class TimeEmbedding(nn.Module):
    """Map integer timesteps to learned conditioning vectors for ResBlocks.

    Args:
        dim: size of the raw sinusoidal representation and first Linear input.

    Input:
        t: (B,) int32 or int64 tensor of diffusion timestep indices.

    Output:
        (B, 4 * dim) learned time-conditioning tensor.

    Why it exists:
        The sinusoidal features provide a useful starting representation, while
        this small MLP learns how each timestep should affect the denoiser.
    """

    def __init__(self, dim: int) -> None:
        """Create the sinusoidal-to-MLP timestep encoder for a base width.

        Why it exists:
            It gives the model a trainable transformation of deterministic
            timestep features.
        """
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.linear1 = nn.Linear(dim, dim * 4)
        self.linear2 = nn.Linear(dim * 4, dim * 4)

    @property
    def dim(self) -> int:
        """Return the live sinusoidal width, read from the first Linear layer."""
        return self.linear1.in_features

    @property
    def out_dim(self) -> int:
        """Return the live MLP output width, read from the final Linear layer."""
        return self.linear2.out_features

    def forward(self, t: Tensor) -> Tensor:
        """Return learned timestep features.

        Args:
            t: (B,) int32/int64 timestep indices.

        Returns:
            (B, 4 * dim) conditioning vectors for residual blocks.

        Why it exists:
            It lets each convolutional block adapt its behavior to the current
            diffusion noise level.
        """
        embedding = sinusoidal_time_embedding(t, self.dim)
        return self.linear2(F.silu(self.linear1(embedding)))
"""A configurable U-Net denoiser for predicting DDPM noise.

This module assembles timestep-conditioned residual blocks into an encoder,
bottleneck and decoder with skip connections. It is deliberately implemented
from basic PyTorch layers rather than a prebuilt diffusion/U-Net package.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ddpm.models.blocks import AttentionBlock, Downsample, ResBlock, Upsample, _group_count
from ddpm.models.embeddings import TimeEmbedding


def _validate_positive_int(name: str, value: int) -> None:
    """Raise a readable error unless a U-Net integer option is positive.

    Why it exists:
        Invalid architecture sizes otherwise fail later inside unrelated
        PyTorch layers with less helpful error messages.
    """
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


class UNet(nn.Module):
    """Predict Gaussian noise from a noisy image and its diffusion timestep.

    Args:
        in_channels: number of channels in each input image.
        base_channels: feature width at the first U-Net level.
        channel_mults: multiplier for each successive spatial level.
        num_res_blocks: number of encoder residual blocks per level; the
            decoder uses one additional block at every level for skip features.
        attention_resolutions: spatial resolutions at which self-attention is
            enabled. Empty by default, so attention is fully off.
        dropout: dropout probability inside residual blocks (default 0).
        num_heads: attention heads; must divide channels at enabled resolutions.
        num_groups: preferred GroupNorm groups, reduced to a channel divisor
            for small channel counts.
        image_size: configured square input size, used to place attention and
            validate the downsampling path.
        out_channels: predicted noise channels; defaults to ``in_channels``.

    Inputs:
        x: (B, in_channels, image_size, image_size) noisy images x_t.
        t: (B,) int32/int64 tensor containing one timestep index per image.

    Output:
        (B, out_channels, image_size, image_size) predicted noise epsilon.

    Why it exists:
        The network learns epsilon_theta(x_t, t), the DDPM simplified-objective
        target (Ho et al. 2020, eq. 14); skip connections preserve fine image
        detail while the bottleneck captures broad context.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Sequence[int] = (1, 2, 4, 8),
        num_res_blocks: int = 2,
        attention_resolutions: Sequence[int] = (),
        dropout: float = 0.0,
        num_heads: int = 1,
        num_groups: int = 32,
        image_size: int = 32,
        out_channels: int | None = None,
    ) -> None:
        """Build the encoder, bottleneck, skip decoder, and noise-prediction head.

        Why it exists:
            This constructor turns readable architecture settings into the
            complete trainable network described by the DDPM U-Net design.
        """
        super().__init__()
        _validate_positive_int("in_channels", in_channels)
        _validate_positive_int("base_channels", base_channels)
        _validate_positive_int("num_res_blocks", num_res_blocks)
        _validate_positive_int("num_heads", num_heads)
        _validate_positive_int("num_groups", num_groups)
        _validate_positive_int("image_size", image_size)
        if out_channels is not None:
            _validate_positive_int("out_channels", out_channels)
        if not channel_mults or any(
            not isinstance(mult, int) or isinstance(mult, bool) or mult < 1
            for mult in channel_mults
        ):
            raise ValueError("channel_mults must be a non-empty sequence of positive integers")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.image_size = image_size
        self.input_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.time_embedding = TimeEmbedding(base_channels)
        time_emb_dim = self.time_embedding.out_dim
        levels = len(channel_mults)
        downsample_factor = 2 ** (levels - 1)
        if image_size % downsample_factor != 0:
            raise ValueError(
                f"image_size={image_size} must be divisible by {downsample_factor} "
                f"for {levels} channel levels"
            )
        available_resolutions = {image_size // (2**level) for level in range(levels)}
        unknown_resolutions = set(attention_resolutions) - available_resolutions
        if unknown_resolutions:
            raise ValueError(
                f"attention_resolutions {sorted(unknown_resolutions)} are not among "
                f"available resolutions {sorted(available_resolutions)}"
            )
        attention_resolutions = set(attention_resolutions)

        # Track the channels of every feature placed on the encoder skip stack.
        skip_channels = [base_channels]
        encoder_levels = nn.ModuleList()
        current_channels = base_channels
        for level, multiplier in enumerate(channel_mults):
            level_channels = base_channels * multiplier
            resolution = image_size // (2**level)
            resblocks = nn.ModuleList()
            attentions = nn.ModuleList()
            for _ in range(num_res_blocks):
                resblocks.append(
                    ResBlock(
                        current_channels,
                        level_channels,
                        time_emb_dim,
                        dropout=dropout,
                        num_groups=num_groups,
                    )
                )
                current_channels = level_channels
                attentions.append(
                    AttentionBlock(current_channels, num_heads, num_groups)
                    if resolution in attention_resolutions
                    else nn.Identity()
                )
                skip_channels.append(current_channels)

            downsample: nn.Module
            if level < levels - 1:
                downsample = Downsample(current_channels)
                skip_channels.append(current_channels)
            else:
                downsample = nn.Identity()
            encoder_levels.append(
                nn.ModuleDict(
                    {"resblocks": resblocks, "attentions": attentions, "downsample": downsample}
                )
            )

        self.encoder_levels = encoder_levels
        self.mid_block1 = ResBlock(
            current_channels, current_channels, time_emb_dim, dropout, num_groups
        )
        bottleneck_resolution = image_size // (2 ** (levels - 1))
        self.mid_attention = (
            AttentionBlock(current_channels, num_heads, num_groups)
            if bottleneck_resolution in attention_resolutions
            else nn.Identity()
        )
        self.mid_block2 = ResBlock(
            current_channels, current_channels, time_emb_dim, dropout, num_groups
        )

        decoder_levels = nn.ModuleList()
        for level in reversed(range(levels)):
            level_channels = base_channels * channel_mults[level]
            resolution = image_size // (2**level)
            resblocks = nn.ModuleList()
            attentions = nn.ModuleList()
            # There are num_res_blocks encoder outputs plus one incoming skip
            # from the stem/downsample path at each level.
            for _ in range(num_res_blocks + 1):
                if not skip_channels:
                    raise RuntimeError("decoder requested more skip features than encoder created")
                skip_channels_count = skip_channels.pop()
                resblocks.append(
                    ResBlock(
                        current_channels + skip_channels_count,
                        level_channels,
                        time_emb_dim,
                        dropout=dropout,
                        num_groups=num_groups,
                    )
                )
                current_channels = level_channels
                attentions.append(
                    AttentionBlock(current_channels, num_heads, num_groups)
                    if resolution in attention_resolutions
                    else nn.Identity()
                )
            upsample: nn.Module = (
                Upsample(current_channels) if level > 0 else nn.Identity()
            )
            decoder_levels.append(
                nn.ModuleDict(
                    {"resblocks": resblocks, "attentions": attentions, "upsample": upsample}
                )
            )
        if skip_channels:
            raise RuntimeError(f"encoder left {len(skip_channels)} unused skip features")
        self.decoder_levels = decoder_levels

        self.output_norm = nn.GroupNorm(
            _group_count(current_channels, num_groups), current_channels
        )
        self.output_conv = nn.Conv2d(
            current_channels,
            out_channels if out_channels is not None else in_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        """Predict noise epsilon from a batch of noisy images and timesteps.

        Args:
            x: (B, in_channels, image_size, image_size) noisy images x_t.
            t: (B,) integer timestep indices.

        Returns:
            (B, out_channels, image_size, image_size) predicted Gaussian noise.

        Why it exists:
            Training minimizes the difference between this prediction and the
            noise used to create x_t (DDPM simplified objective, eq. 14).
        """
        if x.ndim != 4:
            raise ValueError(f"x must have shape (B, C, H, W), got {tuple(x.shape)}")
        if x.shape[1] != self.input_conv.in_channels:
            raise ValueError(
                f"x must have {self.input_conv.in_channels} channels, got {x.shape[1]}"
            )
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"x spatial shape must be ({self.image_size}, {self.image_size}), "
                f"got {tuple(x.shape[-2:])}"
            )
        if t.ndim != 1 or t.shape[0] != x.shape[0]:
            raise ValueError("t must have shape (B,) with one timestep per image")
        if t.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"t must have an integer dtype, got {t.dtype}")

        time_embedding = self.time_embedding(t)
        h = self.input_conv(x)
        skips = [h]
        for level in self.encoder_levels:
            for resblock, attention in zip(level["resblocks"], level["attentions"]):
                h = attention(resblock(h, time_embedding))
                skips.append(h)
            if not isinstance(level["downsample"], nn.Identity):
                h = level["downsample"](h)
                skips.append(h)

        h = self.mid_block1(h, time_embedding)
        h = self.mid_attention(h)
        h = self.mid_block2(h, time_embedding)

        for level in self.decoder_levels:
            for resblock, attention in zip(level["resblocks"], level["attentions"]):
                if not skips:
                    raise RuntimeError("decoder ran out of encoder skip features")
                skip = skips.pop()
                if skip.shape[-2:] != h.shape[-2:]:
                    raise RuntimeError(
                        f"skip spatial shape {tuple(skip.shape[-2:])} does not match "
                        f"decoder shape {tuple(h.shape[-2:])}"
                    )
                h = attention(resblock(torch.cat((h, skip), dim=1), time_embedding))
            if not isinstance(level["upsample"], nn.Identity):
                h = level["upsample"](h)
        if skips:
            raise RuntimeError(f"decoder left {len(skips)} unused skip features")
        return self.output_conv(F.silu(self.output_norm(h)))

    def get_config(self) -> Dict[str, Any]:
        """Describe the architecture from the live layers for exact rebuilding.

        Returns:
            A JSON/YAML-friendly dictionary of constructor arguments. Channel
            widths, dropout, normalization groups, and attention placement are
            read from the actual modules rather than assumed constants.

        Why it exists:
            Checkpoints must rebuild the model that was actually trained, even
            if the architecture was customized or later defaults change.
        """
        first_encoder = self.encoder_levels[0]
        base_channels = self.input_conv.out_channels
        channel_mults = tuple(
            stage["resblocks"][0].conv2.out_channels // base_channels
            for stage in self.encoder_levels
        )
        num_res_blocks = len(first_encoder["resblocks"])
        dropout_values = [module.p for module in self.modules() if isinstance(module, nn.Dropout)]
        group_counts = [
            module.num_groups for module in self.modules() if isinstance(module, nn.GroupNorm)
        ]
        attention_resolutions = set()
        for level_index, stage in enumerate(self.encoder_levels):
            if any(isinstance(attention, AttentionBlock) for attention in stage["attentions"]):
                attention_resolutions.add(self.image_size // (2**level_index))
        for decoder_index, stage in enumerate(self.decoder_levels):
            level_index = len(self.decoder_levels) - decoder_index - 1
            if any(isinstance(attention, AttentionBlock) for attention in stage["attentions"]):
                attention_resolutions.add(self.image_size // (2**level_index))
        if isinstance(self.mid_attention, AttentionBlock):
            attention_resolutions.add(self.image_size // (2 ** (len(self.encoder_levels) - 1)))
        active_attentions = [
            module for module in self.modules() if isinstance(module, AttentionBlock)
        ]

        return {
            "in_channels": self.input_conv.in_channels,
            "base_channels": base_channels,
            "channel_mults": channel_mults,
            "num_res_blocks": num_res_blocks,
            "attention_resolutions": tuple(sorted(attention_resolutions)),
            "dropout": dropout_values[0] if dropout_values else 0.0,
            "num_heads": active_attentions[0].num_heads if active_attentions else 1,
            "num_groups": max(group_counts),
            "image_size": self.image_size,
            "out_channels": self.output_conv.out_channels,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "UNet":
        """Rebuild a U-Net from the complete dictionary returned by get_config.

        Args:
            config: mapping of constructor names to architecture values.

        Returns:
            New UNet with the exact architecture described by ``config``.

        Why it exists:
            A checkpoint can carry its own model configuration so sampling does
            not depend on hand-written or current project defaults.
        """
        return cls(**dict(config))

    def print_summary(self) -> int:
        """Print parameter counts and return the total number of parameters.

        Why it exists:
            A beginner-friendly size summary makes model capacity visible
            before training begins.
        """
        total_parameters = sum(parameter.numel() for parameter in self.parameters())
        trainable_parameters = sum(
            parameter.numel() for parameter in self.parameters() if parameter.requires_grad
        )
        print(f"Total parameters: {total_parameters:,}")
        print(f"Trainable parameters: {trainable_parameters:,}")
        return total_parameters
"""Time-conditioned UNet adapted from diffusion UNet patterns used by SAR-C2QM."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.dimension = dimension

    def forward(self, timesteps: Tensor) -> Tensor:
        half = self.dimension // 2
        frequency = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        angles = timesteps.float()[:, None] * frequency[None]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=1)
        if embedding.shape[1] < self.dimension:
            embedding = F.pad(embedding, (0, self.dimension - embedding.shape[1]))
        return embedding


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_channels: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_projection = nn.Linear(time_channels, out_channels)
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: Tensor, time_embedding: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(x)))
        hidden = hidden + self.time_projection(F.silu(time_embedding))[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return hidden + self.skip(x)


class UNetModel(nn.Module):
    """Two-resolution time-conditioned UNet with no observation conditioning."""

    def __init__(
        self,
        in_channels: int = 9,
        out_channels: int = 9,
        base_channels: int = 64,
    ):
        super().__init__()
        time_channels = base_channels * 4
        self.time = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_channels),
            nn.SiLU(),
            nn.Linear(time_channels, time_channels),
        )
        self.input = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        self.high = ResidualBlock(base_channels, base_channels, time_channels)
        self.down = nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1)
        self.low = ResidualBlock(base_channels * 2, base_channels * 2, time_channels)
        self.middle = ResidualBlock(base_channels * 2, base_channels * 2, time_channels)
        self.up = nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1)
        self.merge = ResidualBlock(base_channels * 2, base_channels, time_channels)
        self.output_norm = nn.GroupNorm(_group_count(base_channels), base_channels)
        self.output = nn.Conv2d(base_channels, out_channels, 3, padding=1)

    def forward(self, x: Tensor, timesteps: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"UNet input must be [B,C,H,W], got {tuple(x.shape)}")
        time_embedding = self.time(timesteps)
        high = self.high(self.input(x), time_embedding)
        low = self.low(self.down(high), time_embedding)
        low = self.middle(low, time_embedding)
        up = self.up(low)
        if up.shape[-2:] != high.shape[-2:]:
            up = F.interpolate(up, size=high.shape[-2:], mode="nearest")
        merged = self.merge(torch.cat((up, high), dim=1), time_embedding)
        return self.output(F.silu(self.output_norm(merged)))

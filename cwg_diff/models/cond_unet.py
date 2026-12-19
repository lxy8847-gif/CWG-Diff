"""Observation-conditioned UNet built on the established diffusion backbone."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from cwg_diff.operator_conditioning import CONDITION_CHANNELS, DATA_CHANNELS
from cwg_diff.models.unet import UNetModel


class OperatorConditionedUNet(nn.Module):
    """Predict diffusion velocity from x_t and a spatial operator condition."""

    def __init__(
        self,
        data_channels: int = DATA_CHANNELS,
        condition_channels: int = CONDITION_CHANNELS,
        base_channels: int = 64,
    ):
        super().__init__()
        if data_channels < 1 or condition_channels < 1:
            raise ValueError("data and condition channels must be positive")
        self.data_channels = int(data_channels)
        self.condition_channels = int(condition_channels)
        self.backbone = UNetModel(
            in_channels=self.data_channels + self.condition_channels,
            out_channels=self.data_channels,
            base_channels=base_channels,
        )

    def forward(
        self, x: Tensor, timesteps: Tensor, condition: Tensor
    ) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.data_channels:
            raise ValueError(
                f"x must have shape [B,{self.data_channels},H,W]"
            )
        expected = (
            x.shape[0],
            self.condition_channels,
            x.shape[2],
            x.shape[3],
        )
        if condition.shape != expected:
            raise ValueError(f"condition must have shape {expected}")
        if condition.device != x.device:
            raise ValueError("condition and x must be on the same device")
        if condition.dtype != x.dtype:
            condition = condition.to(dtype=x.dtype)
        return self.backbone(torch.cat((x, condition), dim=1), timesteps)

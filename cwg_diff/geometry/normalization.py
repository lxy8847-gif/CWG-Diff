"""Training-split channel normalization."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class ChannelStandardizer:
    mean: Tensor
    std: Tensor
    source_split: str

    @classmethod
    def fit(
        cls,
        channels: Tensor,
        source_split: str,
        minimum_std: float = 1e-6,
    ) -> "ChannelStandardizer":
        if source_split not in {"uavsar_train", "synthetic_train"}:
            raise ValueError("normalization statistics must come from a training split")
        if channels.ndim != 4 or channels.shape[1] != 9:
            raise ValueError(f"expected [N,9,H,W], got {tuple(channels.shape)}")
        mean = channels.mean(dim=(0, 2, 3), keepdim=True)
        std = channels.std(dim=(0, 2, 3), keepdim=True, unbiased=False)
        return cls(mean=mean, std=std.clamp_min(minimum_std), source_split=source_split)

    def encode(self, channels: Tensor) -> Tensor:
        return (channels - self.mean.to(channels)) / self.std.to(channels)

    def decode(self, channels: Tensor) -> Tensor:
        return channels * self.std.to(channels) + self.mean.to(channels)

    def state_dict(self) -> dict[str, object]:
        return {
            "mean": self.mean.detach().cpu(),
            "std": self.std.detach().cpu(),
            "source_split": self.source_split,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "ChannelStandardizer":
        return cls(
            mean=torch.as_tensor(state["mean"]),
            std=torch.as_tensor(state["std"]),
            source_split=str(state["source_split"]),
        )

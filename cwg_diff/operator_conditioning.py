"""Bounded observation encoding used by the final Condition-v3 model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import Tensor

from cwg_diff.geometry.hermitian import (
    hermitian_to_channels,
    hermitianize,
)


DATA_CHANNELS = 9
LIFT_CHANNELS = 9
PROJECTOR_CHANNELS = 9
CONDITION_CHANNELS = LIFT_CHANNELS + PROJECTOR_CHANNELS
ENCODING_VERSION = "raw_minimum_norm_lift_plus_row_projector_v2"
MODE_SPECIFIC_NORMALIZATION_VERSION = "mode_specific_condition_v1"


@dataclass
class ModeSpecificConditionStandardizer:
    """An ordered, checkpoint-safe collection of per-observation-mode statistics."""

    modes: tuple[str, ...]
    by_mode: dict[str, Any]

    def __post_init__(self) -> None:
        self.modes = tuple(str(mode).upper() for mode in self.modes)
        if not self.modes or len(set(self.modes)) != len(self.modes):
            raise ValueError("condition standardizer modes must be nonempty and unique")
        if tuple(self.by_mode) != self.modes:
            raise ValueError(
                "condition standardizer mode keys must exactly match the stored mode order"
            )
        standardizers = list(self.by_mode.values())
        if any(type(item) is not type(standardizers[0]) for item in standardizers[1:]):
            raise ValueError("all mode-specific condition standardizers must share a type")
        if len({item.source_split for item in standardizers}) != 1:
            raise ValueError("all mode-specific condition standardizers need one source split")
        if len({float(item.clip) for item in standardizers}) != 1:
            raise ValueError("all mode-specific condition standardizers need one clip value")

    @property
    def source_split(self) -> str:
        return str(self.by_mode[self.modes[0]].source_split)

    @property
    def clip(self) -> float:
        return float(self.by_mode[self.modes[0]].clip)

    @property
    def mean(self) -> Tensor:
        return torch.cat([self.by_mode[mode].mean for mode in self.modes], dim=0)

    @property
    def std(self) -> Tensor:
        return torch.cat([self.by_mode[mode].std for mode in self.modes], dim=0)

    def for_mode(self, mode: str) -> Any:
        normalized = str(mode).upper()
        if normalized not in self.by_mode:
            raise ValueError(
                f"condition standardizer has no statistics for mode {normalized!r}"
            )
        return self.by_mode[normalized]

    def state_dict(self) -> dict[str, object]:
        return {
            "normalization_version": MODE_SPECIFIC_NORMALIZATION_VERSION,
            "modes": list(self.modes),
            "by_mode": {
                mode: self.by_mode[mode].state_dict() for mode in self.modes
            },
        }

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, object],
        loader: Callable[[dict[str, object]], Any],
        *,
        expected_modes: tuple[str, ...] | list[str] | None = None,
    ) -> "ModeSpecificConditionStandardizer":
        version = str(state.get("normalization_version", ""))
        if version != MODE_SPECIFIC_NORMALIZATION_VERSION:
            raise ValueError(
                f"unsupported condition normalization version: {version!r}"
            )
        raw_modes = state.get("modes")
        if not isinstance(raw_modes, (list, tuple)):
            raise ValueError("condition standardizer modes must be a sequence")
        modes = tuple(str(mode).upper() for mode in raw_modes)
        if expected_modes is not None:
            expected = tuple(str(mode).upper() for mode in expected_modes)
            if modes != expected:
                raise ValueError(
                    "condition standardizer mode order does not match conditioning.modes"
                )
        raw_by_mode = state.get("by_mode")
        if not isinstance(raw_by_mode, dict) or tuple(raw_by_mode) != modes:
            raise ValueError(
                "condition standardizer mode keys must exactly match the stored mode order"
            )
        return cls(
            modes=modes,
            by_mode={mode: loader(raw_by_mode[mode]) for mode in modes},
        )


@dataclass
class ConditionStandardizer:
    """Training-split statistics dedicated to the 18-channel condition."""

    mean: Tensor
    std: Tensor
    source_split: str
    clip: float = 5.0

    def __post_init__(self) -> None:
        if self.mean.shape != (1, CONDITION_CHANNELS, 1, 1):
            raise ValueError("condition mean must have shape [1,18,1,1]")
        if self.std.shape != self.mean.shape or bool((self.std <= 0).any()):
            raise ValueError("condition std must be positive with shape [1,18,1,1]")
        if self.source_split not in {"uavsar_train", "synthetic_train"}:
            raise ValueError("condition statistics must come from a training split")
        if not math.isfinite(float(self.clip)) or self.clip <= 0:
            raise ValueError("condition clip must be finite and positive")

    @classmethod
    def fit(
        cls,
        conditions: Tensor,
        source_split: str,
        *,
        clip: float = 5.0,
        minimum_std: float = 1e-6,
    ) -> "ConditionStandardizer":
        moments = ConditionMoments()
        moments.update(conditions)
        return moments.finalize(
            source_split,
            clip=clip,
            minimum_std=minimum_std,
            dtype=conditions.dtype,
        )

    def encode(self, condition: Tensor) -> Tensor:
        normalized = (condition - self.mean.to(condition)) / self.std.to(condition)
        return normalized.clamp(min=-self.clip, max=self.clip)

    def state_dict(self) -> dict[str, object]:
        return {
            "mean": self.mean.detach().cpu(),
            "std": self.std.detach().cpu(),
            "source_split": self.source_split,
            "clip": float(self.clip),
            "encoding_version": ENCODING_VERSION,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "ConditionStandardizer":
        version = str(state.get("encoding_version", ""))
        if version != ENCODING_VERSION:
            raise ValueError(
                f"unsupported operator-conditioning encoding version: {version!r}"
            )
        return cls(
            mean=torch.as_tensor(state["mean"]),
            std=torch.as_tensor(state["std"]),
            source_split=str(state["source_split"]),
            clip=float(state["clip"]),
        )


class ConditionMoments:
    """Streaming population moments for condition channels."""

    def __init__(self) -> None:
        self.count = 0
        self.total = torch.zeros(CONDITION_CHANNELS, dtype=torch.float64)
        self.square_total = torch.zeros(CONDITION_CHANNELS, dtype=torch.float64)

    def update(self, condition: Tensor) -> None:
        if condition.ndim != 4 or condition.shape[1] != CONDITION_CHANNELS:
            raise ValueError(
                f"expected [N,{CONDITION_CHANNELS},H,W], got {tuple(condition.shape)}"
            )
        if not bool(torch.isfinite(condition).all()):
            raise ValueError("raw condition contains non-finite values")
        values = condition.detach().to(device="cpu", dtype=torch.float64)
        self.total += values.sum(dim=(0, 2, 3))
        self.square_total += values.square().sum(dim=(0, 2, 3))
        self.count += values.shape[0] * values.shape[2] * values.shape[3]

    def finalize(
        self,
        source_split: str,
        *,
        clip: float,
        minimum_std: float = 1e-6,
        dtype: torch.dtype = torch.float32,
    ) -> ConditionStandardizer:
        if self.count <= 0:
            raise ValueError("cannot finalize empty condition statistics")
        mean = self.total / self.count
        variance = (self.square_total / self.count - mean.square()).clamp_min(0.0)
        std = variance.sqrt().clamp_min(float(minimum_std))
        return ConditionStandardizer(
            mean=mean.to(dtype).view(1, CONDITION_CHANNELS, 1, 1),
            std=std.to(dtype).view(1, CONDITION_CHANNELS, 1, 1),
            source_split=source_split,
            clip=clip,
        )


def raw_operator_condition(
    observation: Tensor,
    operator: Tensor,
    noise_covariance: Tensor,
) -> Tensor:
    """Return a raw minimum-norm lift and the observable row-space projector."""
    if observation.ndim != 5 or not observation.is_complex():
        raise ValueError("observation must be complex [B,H,W,m,m]")
    measurement_dimension = observation.shape[-1]
    if observation.shape[-2] != measurement_dimension:
        raise ValueError("observation matrices must be square")
    if operator.shape != (measurement_dimension, 3) or not operator.is_complex():
        raise ValueError("operator must be complex [m,3]")
    if noise_covariance.shape != (
        measurement_dimension,
        measurement_dimension,
    ) or not noise_covariance.is_complex():
        raise ValueError("noise_covariance must be complex [m,m]")

    operator = operator.to(device=observation.device, dtype=observation.dtype)
    noise_covariance = noise_covariance.to(
        device=observation.device, dtype=observation.dtype
    )
    signal = hermitianize(observation - noise_covariance)
    pseudoinverse = torch.linalg.pinv(operator)
    lifted = hermitianize(pseudoinverse @ signal @ pseudoinverse.mH)
    lifted_channels = hermitian_to_channels(lifted)

    projector = hermitianize(pseudoinverse @ operator)
    batch, height, width = observation.shape[:3]
    projector_field = projector.view(1, 1, 1, 3, 3).expand(
        batch, height, width, 3, 3
    )
    projector_channels = hermitian_to_channels(projector_field)
    condition = torch.cat((lifted_channels, projector_channels), dim=1)
    if condition.shape[1] != CONDITION_CHANNELS or not bool(
        torch.isfinite(condition).all()
    ):
        raise RuntimeError("raw operator-condition tensor is invalid")
    return condition


def build_operator_condition(
    observation: Tensor,
    operator: Tensor,
    noise_covariance: Tensor,
    standardizer: ConditionStandardizer,
) -> Tensor:
    """Build the normalized and bounded Condition-v3 observation tensor."""
    condition = standardizer.encode(
        raw_operator_condition(observation, operator, noise_covariance)
    )
    if not bool(torch.isfinite(condition).all()):
        raise RuntimeError("operator-condition tensor contains non-finite values")
    return condition

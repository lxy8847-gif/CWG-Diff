"""Scale-separated C3 target and observation representations."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from cwg_diff.geometry.hermitian import (
    channels_to_hermitian,
    hermitian_to_channels,
    hermitianize,
)
from cwg_diff.geometry.hpd import (
    chunked_eigvalsh,
    ensure_hpd,
    matrix_log_hpd,
)


SHAPE_CHANNELS = 9
SCALE_SHAPE_TARGET_CHANNELS = 10
PROJECTOR_CHANNELS = 9
SCALE_SHAPE_CONDITION_CHANNELS = 19
SCALE_SHAPE_TARGET_VERSION = "trace_normalized_log_shape_plus_log_span_v1"
SCALE_SHAPE_CONDITION_VERSION = "trace_normalized_lift_plus_log_span_raw_projector"
# Historical checkpoint tags describe the stored statistics only.
# They never select a different encoder.
SCALE_SHAPE_CONDITION_VERSIONS = frozenset({
    SCALE_SHAPE_CONDITION_VERSION,
    "trace_normalized_lift_plus_log_span_row_projector_v1",
    "trace_normalized_lift_plus_log_span_raw_projector_v2",
})


def _validate_training_source(source_split: str) -> None:
    if source_split not in {"uavsar_train", "synthetic_train"}:
        raise ValueError("statistics must come from a training split")


def _validate_quantiles(quantiles: tuple[float, float]) -> None:
    lower, upper = (float(value) for value in quantiles)
    if not (0.0 <= lower < upper <= 1.0):
        raise ValueError("quantiles must satisfy 0 <= lower < upper <= 1")


def _trace(matrix: Tensor) -> Tensor:
    return matrix.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1)


def scale_shape_channels(c3: Tensor, epsilon: float = 1e-6) -> Tensor:
    """Encode C3 as nine log-shape channels and one log-span channel."""
    c3, _ = ensure_hpd(c3, epsilon=epsilon)
    span = _trace(c3).clamp_min(float(epsilon))
    shape = hermitianize(c3 / span[..., None, None])
    log_shape = matrix_log_hpd(shape, epsilon=epsilon)
    return torch.cat(
        (hermitian_to_channels(log_shape), span.log().unsqueeze(1)), dim=1
    )


@dataclass
class ScaleShapeStandardizer:
    """Training statistics and physical bounds for scale-shape coordinates."""

    mean: Tensor
    std: Tensor
    source_split: str
    log_span_bounds: tuple[float, float]
    shape_log_eigenvalue_bounds: tuple[float, float]
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        expected = (1, SCALE_SHAPE_TARGET_CHANNELS, 1, 1)
        if self.mean.shape != expected or self.std.shape != expected:
            raise ValueError(f"scale-shape statistics must have shape {expected}")
        if bool((self.std <= 0).any()):
            raise ValueError("scale-shape standard deviations must be positive")
        _validate_training_source(self.source_split)
        for name, bounds in (
            ("log-span", self.log_span_bounds),
            ("shape log-eigenvalue", self.shape_log_eigenvalue_bounds),
        ):
            if len(bounds) != 2 or not all(math.isfinite(float(x)) for x in bounds):
                raise ValueError(f"{name} bounds must contain two finite values")
            if float(bounds[0]) >= float(bounds[1]):
                raise ValueError(f"{name} lower bound must be below upper bound")
        if not math.isfinite(float(self.epsilon)) or self.epsilon <= 0:
            raise ValueError("scale-shape epsilon must be finite and positive")

    @classmethod
    def fit(
        cls,
        c3: Tensor,
        source_split: str,
        *,
        epsilon: float = 1e-6,
        quantiles: tuple[float, float] = (0.001, 0.999),
        minimum_std: float = 1e-6,
    ) -> "ScaleShapeStandardizer":
        moments = ScaleShapeMoments(expected_updates=1, quantiles=quantiles)
        moments.update(c3, epsilon=epsilon)
        return moments.finalize(
            source_split,
            epsilon=epsilon,
            minimum_std=minimum_std,
            dtype=c3.real.dtype,
        )

    def encode_channels(self, channels: Tensor) -> Tensor:
        if channels.ndim != 4 or channels.shape[1] != SCALE_SHAPE_TARGET_CHANNELS:
            raise ValueError(
                f"expected [N,{SCALE_SHAPE_TARGET_CHANNELS},H,W], "
                f"got {tuple(channels.shape)}"
            )
        return (channels - self.mean.to(channels)) / self.std.to(channels)

    def decode_channels(self, coordinates: Tensor) -> Tensor:
        if coordinates.ndim != 4 or coordinates.shape[1] != SCALE_SHAPE_TARGET_CHANNELS:
            raise ValueError(
                f"expected [N,{SCALE_SHAPE_TARGET_CHANNELS},H,W], "
                f"got {tuple(coordinates.shape)}"
            )
        return coordinates * self.std.to(coordinates) + self.mean.to(coordinates)

    def encode_c3(self, c3: Tensor) -> Tensor:
        return self.encode_channels(scale_shape_channels(c3, epsilon=self.epsilon))

    def decode_c3(self, coordinates: Tensor) -> tuple[Tensor, dict[str, float | int]]:
        channels = self.decode_channels(coordinates)
        shape_log = channels_to_hermitian(channels[:, :SHAPE_CHANNELS])
        # CUDA's batched eigh can allocate a very large workspace when H*W is
        # large (for example, 256x256 AIRSAR patches).  Decompose in bounded
        # chunks so memory use scales linearly with the number of pixels.
        flat_shape_log = hermitianize(shape_log).reshape(-1, 3, 3)
        eigenvalue_chunks: list[Tensor] = []
        eigenvector_chunks: list[Tensor] = []
        for chunk in flat_shape_log.split(4096, dim=0):
            values, vectors = torch.linalg.eigh(chunk)
            eigenvalue_chunks.append(values)
            eigenvector_chunks.append(vectors)
        eigenvalues = torch.cat(eigenvalue_chunks, dim=0).reshape(
            *shape_log.shape[:-2], 3
        )
        eigenvectors = torch.cat(eigenvector_chunks, dim=0).reshape(
            *shape_log.shape[:-2], 3, 3
        )
        shape_low, shape_high = self.shape_log_eigenvalue_bounds
        bounded_eigenvalues = eigenvalues.clamp(
            min=float(shape_low), max=float(shape_high)
        )
        shape = hermitianize(
            eigenvectors
            @ torch.diag_embed(bounded_eigenvalues.exp()).to(eigenvectors.dtype)
            @ eigenvectors.mH
        )
        shape = shape / _trace(shape).clamp_min(self.epsilon)[..., None, None]

        log_span = channels[:, SHAPE_CHANNELS]
        span_low, span_high = self.log_span_bounds
        bounded_log_span = log_span.clamp(min=float(span_low), max=float(span_high))
        c3 = hermitianize(shape * bounded_log_span.exp()[..., None, None])
        span_clipped = log_span.ne(bounded_log_span)
        shape_clipped = eigenvalues.ne(bounded_eigenvalues)
        diagnostics: dict[str, float | int] = {
            "log_span_values_seen": log_span.numel(),
            "log_span_values_clipped": int(span_clipped.sum().item()),
            "log_span_min_before_clip": float(log_span.amin().item()),
            "log_span_max_before_clip": float(log_span.amax().item()),
            "shape_log_eigenvalues_seen": eigenvalues.numel(),
            "shape_log_eigenvalues_clipped": int(shape_clipped.sum().item()),
            "shape_log_eigenvalue_min_before_clip": float(eigenvalues.amin().item()),
            "shape_log_eigenvalue_max_before_clip": float(eigenvalues.amax().item()),
        }
        return c3, diagnostics

    def state_dict(self) -> dict[str, object]:
        return {
            "mean": self.mean.detach().cpu(),
            "std": self.std.detach().cpu(),
            "source_split": self.source_split,
            "log_span_bounds": list(self.log_span_bounds),
            "shape_log_eigenvalue_bounds": list(
                self.shape_log_eigenvalue_bounds
            ),
            "epsilon": float(self.epsilon),
            "encoding_version": SCALE_SHAPE_TARGET_VERSION,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> "ScaleShapeStandardizer":
        version = str(state.get("encoding_version", ""))
        if version != SCALE_SHAPE_TARGET_VERSION:
            raise ValueError(f"unsupported target encoding version: {version!r}")
        return cls(
            mean=torch.as_tensor(state["mean"]),
            std=torch.as_tensor(state["std"]),
            source_split=str(state["source_split"]),
            log_span_bounds=tuple(float(x) for x in state["log_span_bounds"]),
            shape_log_eigenvalue_bounds=tuple(
                float(x) for x in state["shape_log_eigenvalue_bounds"]
            ),
            epsilon=float(state["epsilon"]),
        )


class ScaleShapeMoments:
    """Streaming moments plus bounded samples for physical decode limits."""

    def __init__(
        self,
        expected_updates: int,
        *,
        quantiles: tuple[float, float] = (0.001, 0.999),
        sample_budget: int = 262_144,
    ) -> None:
        if expected_updates < 1:
            raise ValueError("expected_updates must be positive")
        _validate_quantiles(quantiles)
        self.quantiles = tuple(float(x) for x in quantiles)
        self.samples_per_update = max(1, sample_budget // expected_updates)
        self.count = 0
        self.total = torch.zeros(SCALE_SHAPE_TARGET_CHANNELS, dtype=torch.float64)
        self.square_total = torch.zeros(
            SCALE_SHAPE_TARGET_CHANNELS, dtype=torch.float64
        )
        self.log_span_samples: list[Tensor] = []
        self.shape_eigenvalue_samples: list[Tensor] = []

    def _sample_rows(self, values: Tensor) -> Tensor:
        values = values.reshape(-1, values.shape[-1])
        if values.shape[0] <= self.samples_per_update:
            return values
        indices = torch.linspace(
            0, values.shape[0] - 1, self.samples_per_update, device=values.device
        ).round().long()
        return values[indices]

    def update(self, c3: Tensor, *, epsilon: float) -> Tensor:
        channels = scale_shape_channels(c3, epsilon=epsilon)
        if not bool(torch.isfinite(channels).all()):
            raise ValueError("scale-shape channels contain non-finite values")
        values = channels.detach().to(device="cpu", dtype=torch.float64)
        self.total += values.sum(dim=(0, 2, 3))
        self.square_total += values.square().sum(dim=(0, 2, 3))
        self.count += values.shape[0] * values.shape[2] * values.shape[3]

        log_span = channels[:, SHAPE_CHANNELS].reshape(-1, 1)
        log_shape = channels_to_hermitian(channels[:, :SHAPE_CHANNELS])
        shape_eigenvalues = chunked_eigvalsh(log_shape)
        self.log_span_samples.append(
            self._sample_rows(log_span).reshape(-1).detach().double().cpu()
        )
        self.shape_eigenvalue_samples.append(
            self._sample_rows(shape_eigenvalues).reshape(-1).detach().double().cpu()
        )
        return channels

    def finalize(
        self,
        source_split: str,
        *,
        epsilon: float,
        minimum_std: float = 1e-6,
        dtype: torch.dtype = torch.float32,
    ) -> ScaleShapeStandardizer:
        if self.count <= 0:
            raise ValueError("cannot finalize empty scale-shape statistics")
        _validate_training_source(source_split)
        mean = self.total / self.count
        variance = (self.square_total / self.count - mean.square()).clamp_min(0.0)
        quantiles = torch.tensor(self.quantiles, dtype=torch.float64)
        span_bounds = torch.quantile(
            torch.cat(self.log_span_samples), quantiles
        ).tolist()
        shape_bounds = torch.quantile(
            torch.cat(self.shape_eigenvalue_samples), quantiles
        ).tolist()

        def with_numerical_margin(bounds: list[float]) -> tuple[float, float]:
            scale = max(1.0, abs(float(bounds[0])), abs(float(bounds[1])))
            margin = 1e-6 * scale
            return float(bounds[0]) - margin, float(bounds[1]) + margin

        return ScaleShapeStandardizer(
            mean=mean.to(dtype).view(1, SCALE_SHAPE_TARGET_CHANNELS, 1, 1),
            std=variance.sqrt()
            .clamp_min(float(minimum_std))
            .to(dtype)
            .view(1, SCALE_SHAPE_TARGET_CHANNELS, 1, 1),
            source_split=source_split,
            log_span_bounds=with_numerical_margin(span_bounds),
            shape_log_eigenvalue_bounds=with_numerical_margin(shape_bounds),
            epsilon=float(epsilon),
        )


@dataclass
class ScaleShapeConditionStandardizer:
    """Training-split statistics for scale-separated observation conditions."""

    mean: Tensor
    std: Tensor
    source_split: str
    clip: float = 5.0
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        expected = (1, SCALE_SHAPE_CONDITION_CHANNELS, 1, 1)
        if self.mean.shape != expected or self.std.shape != expected:
            raise ValueError(f"scale-shape condition statistics must have shape {expected}")
        if bool((self.std <= 0).any()):
            raise ValueError("condition standard deviations must be positive")
        _validate_training_source(self.source_split)
        if not math.isfinite(float(self.clip)) or self.clip <= 0:
            raise ValueError("condition clip must be finite and positive")
        if not math.isfinite(float(self.epsilon)) or self.epsilon <= 0:
            raise ValueError("condition epsilon must be finite and positive")

    def encode(self, condition: Tensor) -> Tensor:
        normalized = (condition[:, :10] - self.mean[:, :10].to(condition)) / self.std[:, :10].to(condition)
        normalized = normalized.clamp(min=-self.clip, max=self.clip)
        return torch.cat((normalized, condition[:, 10:]), dim=1)

    def state_dict(self) -> dict[str, object]:
        return {
            "mean": self.mean.detach().cpu(),
            "std": self.std.detach().cpu(),
            "source_split": self.source_split,
            "clip": float(self.clip),
            "epsilon": float(self.epsilon),
            "encoding_version": SCALE_SHAPE_CONDITION_VERSION,
        }

    @classmethod
    def from_state_dict(
        cls, state: dict[str, object]
    ) -> "ScaleShapeConditionStandardizer":
        version = str(state.get("encoding_version", ""))
        if version not in SCALE_SHAPE_CONDITION_VERSIONS:
            raise ValueError(f"unsupported condition encoding version: {version!r}")
        return cls(
            mean=torch.as_tensor(state["mean"]),
            std=torch.as_tensor(state["std"]),
            source_split=str(state["source_split"]),
            clip=float(state["clip"]),
            epsilon=float(state["epsilon"]),
        )


class ScaleShapeConditionMoments:
    def __init__(self) -> None:
        self.count = 0
        self.total = torch.zeros(SCALE_SHAPE_CONDITION_CHANNELS, dtype=torch.float64)
        self.square_total = torch.zeros(
            SCALE_SHAPE_CONDITION_CHANNELS, dtype=torch.float64
        )

    def update(self, condition: Tensor) -> None:
        if condition.ndim != 4 or condition.shape[1] != SCALE_SHAPE_CONDITION_CHANNELS:
            raise ValueError(
                f"expected [N,{SCALE_SHAPE_CONDITION_CHANNELS},H,W], "
                f"got {tuple(condition.shape)}"
            )
        if not bool(torch.isfinite(condition).all()):
            raise ValueError("raw scale-shape condition contains non-finite values")
        values = condition.detach().to(device="cpu", dtype=torch.float64)
        self.total += values.sum(dim=(0, 2, 3))
        self.square_total += values.square().sum(dim=(0, 2, 3))
        self.count += values.shape[0] * values.shape[2] * values.shape[3]

    def finalize(
        self,
        source_split: str,
        *,
        clip: float,
        epsilon: float,
        minimum_std: float = 1e-6,
        dtype: torch.dtype = torch.float32,
    ) -> ScaleShapeConditionStandardizer:
        if self.count <= 0:
            raise ValueError("cannot finalize empty condition statistics")
        mean = self.total / self.count
        variance = (self.square_total / self.count - mean.square()).clamp_min(0.0)
        return ScaleShapeConditionStandardizer(
            mean=mean.to(dtype).view(1, SCALE_SHAPE_CONDITION_CHANNELS, 1, 1),
            std=variance.sqrt()
            .clamp_min(float(minimum_std))
            .to(dtype)
            .view(1, SCALE_SHAPE_CONDITION_CHANNELS, 1, 1),
            source_split=source_split,
            clip=float(clip),
            epsilon=float(epsilon),
        )


def raw_scale_shape_operator_condition(
    observation: Tensor,
    operator: Tensor,
    noise_covariance: Tensor,
    *,
    epsilon: float = 1e-6,
) -> Tensor:
    """Return normalized lifted shape, lifted log-span, and row projector."""
    if observation.ndim != 5 or not observation.is_complex():
        raise ValueError("observation must be complex [B,H,W,m,m]")
    measurement_dimension = observation.shape[-1]
    if observation.shape[-2] != measurement_dimension:
        raise ValueError("observation matrices must be square")
    if operator.shape != (measurement_dimension, 3) or not operator.is_complex():
        raise ValueError(
            "operator must be complex [m,3]; got "
            f"shape={tuple(operator.shape)} dtype={operator.dtype} "
            f"m={measurement_dimension}"
        )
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
    lifted, _ = ensure_hpd(lifted, epsilon=epsilon)
    span = _trace(lifted).clamp_min(float(epsilon))
    shape = hermitianize(lifted / span[..., None, None])

    projector = hermitianize(pseudoinverse @ operator)
    batch, height, width = observation.shape[:3]
    projector_field = projector.view(1, 1, 1, 3, 3).expand(
        batch, height, width, 3, 3
    )
    condition = torch.cat(
        (
            hermitian_to_channels(shape),
            span.log().unsqueeze(1),
            hermitian_to_channels(projector_field),
        ),
        dim=1,
    )
    if condition.shape[1] != SCALE_SHAPE_CONDITION_CHANNELS or not bool(
        torch.isfinite(condition).all()
    ):
        raise RuntimeError("raw scale-shape condition tensor is invalid")
    return condition


def build_scale_shape_operator_condition(
    observation: Tensor,
    operator: Tensor,
    noise_covariance: Tensor,
    standardizer: ScaleShapeConditionStandardizer,
) -> Tensor:
    condition = standardizer.encode(
        raw_scale_shape_operator_condition(
            observation,
            operator,
            noise_covariance,
            epsilon=standardizer.epsilon,
        )
    )
    if not bool(torch.isfinite(condition).all()):
        raise RuntimeError("scale-shape operator condition contains non-finite values")
    return condition

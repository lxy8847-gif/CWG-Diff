"""Condition-v3 v-prediction sampling with Riemannian data consistency."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from cwg_diff.operator_conditioning import (
    CONDITION_CHANNELS,
    ConditionStandardizer,
    build_operator_condition,
)
from cwg_diff.geometry.hermitian import (
    channels_to_hermitian,
    hermitian_to_channels,
)
from cwg_diff.geometry.hpd import matrix_exp_hermitian, matrix_log_hpd
from cwg_diff.geometry.normalization import ChannelStandardizer
from cwg_diff.inference.riemann_prox import (
    RiemannianProxOptions,
    riemannian_prox,
)
from cwg_diff.inference.sampler import ReconstructionEnsemble
from cwg_diff.models.v_ddpm import (
    OperatorConditionedVPredictionGaussianDDPM,
)
from cwg_diff.scale_shape import (
    SCALE_SHAPE_TARGET_VERSION,
    SCALE_SHAPE_CONDITION_CHANNELS,
    ScaleShapeConditionStandardizer,
    ScaleShapeStandardizer,
    build_scale_shape_operator_condition,
)


class OperatorConditionedV3GuidedSampler:
    def __init__(
        self,
        diffusion: OperatorConditionedVPredictionGaussianDDPM,
        target_standardizer: ChannelStandardizer | ScaleShapeStandardizer,
        condition_standardizer: (
            ConditionStandardizer | ScaleShapeConditionStandardizer
        ),
        eta: float,
        prox_options: RiemannianProxOptions | None = None,
        prediction_clip: float | None = None,
        use_prox: bool = True,
        use_observation_condition: bool = True,
    ):
        if eta <= 0:
            raise ValueError("eta must be positive")
        if prediction_clip is not None and (
            not math.isfinite(float(prediction_clip))
            or float(prediction_clip) <= 0
        ):
            raise ValueError("prediction_clip must be finite and positive")
        self.diffusion = diffusion
        self.target_standardizer = target_standardizer
        self.condition_standardizer = condition_standardizer
        self.eta = eta
        self.prox_options = prox_options or RiemannianProxOptions()
        self.prediction_clip = (
            None if prediction_clip is None else float(prediction_clip)
        )
        self.use_prox = bool(use_prox)
        self.use_observation_condition = bool(use_observation_condition)
        self.last_sampling_diagnostics: dict[str, object] = {}

    def _decode(self, coordinates: Tensor) -> Tensor:
        if isinstance(self.target_standardizer, ScaleShapeStandardizer):
            return self.target_standardizer.decode_c3(coordinates)[0]
        channels = self.target_standardizer.decode(coordinates)
        return matrix_exp_hermitian(channels_to_hermitian(channels))

    def _encode(self, sigma: Tensor) -> Tensor:
        if isinstance(self.target_standardizer, ScaleShapeStandardizer):
            return self.target_standardizer.encode_c3(sigma)
        channels = hermitian_to_channels(matrix_log_hpd(sigma))
        return self.target_standardizer.encode(channels)

    @torch.no_grad()
    def sample(
        self,
        y: Tensor,
        b: Tensor,
        rn: Tensor,
        enl: float,
        num_samples: int,
        seeds: list[int],
        show_progress: bool = False,
    ) -> ReconstructionEnsemble:
        if num_samples < 1 or len(seeds) != num_samples:
            raise ValueError("seeds must contain exactly num_samples integers")
        if y.ndim < 5:
            raise ValueError("Y must have shape [B,H,W,m,m]")
        batch, height, width = y.shape[:3]
        device = y.device
        real_dtype = (
            torch.float64 if y.dtype == torch.complex128 else torch.float32
        )
        if not self.use_observation_condition:
            continuous_channels = (
                SCALE_SHAPE_CONDITION_CHANNELS
                if isinstance(
                    self.condition_standardizer, ScaleShapeConditionStandardizer
                )
                else CONDITION_CHANNELS
            )
            condition = torch.zeros(
                batch,
                continuous_channels,
                height,
                width,
                dtype=real_dtype,
                device=device,
            )
        elif isinstance(
            self.condition_standardizer, ScaleShapeConditionStandardizer
        ):
            condition = build_scale_shape_operator_condition(
                y.cpu(),
                b.cpu(),
                rn.cpu(),
                self.condition_standardizer,
            ).to(device)
        else:
            condition = build_operator_condition(
                y.cpu(),
                b.cpu(),
                rn.cpu(),
                self.condition_standardizer,
            ).to(device)
        condition = condition.repeat(num_samples, 1, 1, 1)
        repeated_y = y.repeat(num_samples, 1, 1, 1, 1)
        generators = [
            torch.Generator(device=device).manual_seed(int(seed))
            for seed in seeds
        ]
        clip_elements = 0
        clip_total = 0
        clip_calls = 0
        decode_calls = 0
        maximum_before_clip = 0.0
        physical_diagnostics = {
            "log_span_values_seen": 0,
            "log_span_values_clipped": 0,
            "log_span_min_before_clip": math.inf,
            "log_span_max_before_clip": -math.inf,
            "shape_log_eigenvalues_seen": 0,
            "shape_log_eigenvalues_clipped": 0,
            "shape_log_eigenvalue_min_before_clip": math.inf,
            "shape_log_eigenvalue_max_before_clip": -math.inf,
        }

        def bounded(coordinates: Tensor) -> Tensor:
            nonlocal clip_elements
            nonlocal clip_total
            nonlocal clip_calls
            nonlocal decode_calls
            nonlocal maximum_before_clip
            decode_calls += 1
            if self.prediction_clip is None:
                return coordinates
            changed = coordinates.abs() > self.prediction_clip
            changed_count = int(changed.sum().item())
            clip_elements += changed_count
            clip_total += coordinates.numel()
            clip_calls += int(changed_count > 0)
            maximum_before_clip = max(
                maximum_before_clip,
                float(coordinates.abs().max().item()),
            )
            return coordinates.clamp(
                min=-self.prediction_clip,
                max=self.prediction_clip,
            )

        def decode(coordinates: Tensor) -> Tensor:
            if not isinstance(self.target_standardizer, ScaleShapeStandardizer):
                return self._decode(coordinates)
            decoded, diagnostics = self.target_standardizer.decode_c3(coordinates)
            for key in (
                "log_span_values_seen",
                "log_span_values_clipped",
                "shape_log_eigenvalues_seen",
                "shape_log_eigenvalues_clipped",
            ):
                physical_diagnostics[key] += int(diagnostics[key])
            for key in (
                "log_span_min_before_clip",
                "shape_log_eigenvalue_min_before_clip",
            ):
                physical_diagnostics[key] = min(
                    physical_diagnostics[key], float(diagnostics[key])
                )
            for key in (
                "log_span_max_before_clip",
                "shape_log_eigenvalue_max_before_clip",
            ):
                physical_diagnostics[key] = max(
                    physical_diagnostics[key], float(diagnostics[key])
                )
            return decoded

        def random_seed_batch() -> Tensor:
            return torch.cat(
                [
                    torch.randn(
                        batch,
                        self.diffusion.model.data_channels,
                        height,
                        width,
                        dtype=real_dtype,
                        device=device,
                        generator=generator,
                    )
                    for generator in generators
                ],
                dim=0,
            )

        xt = random_seed_batch()
        trajectory_batch = num_samples * batch
        for timestep in reversed(range(self.diffusion.timesteps)):
            t = torch.full(
                (trajectory_batch,), timestep, dtype=torch.long, device=device
            )
            predicted_velocity = self.diffusion.model(xt, t, condition)
            predicted_x0 = self.diffusion.predict_x0(
                xt, t, predicted_velocity
            )
            bounded_x0 = bounded(predicted_x0)
            if self.use_prox:
                prior = decode(bounded_x0)
                corrected = riemannian_prox(
                    prior,
                    repeated_y,
                    b,
                    rn,
                    enl=enl,
                    eta=self.eta,
                    options=self.prox_options,
                ).sigma
                corrected_x0 = self._encode(corrected)
            else:
                corrected_x0 = bounded_x0
            mean, variance, _ = self.diffusion.p_mean_variance(
                xt,
                t,
                condition,
                corrected_x0=corrected_x0,
                predicted_velocity=predicted_velocity,
            )
            if timestep > 0:
                xt = mean + torch.sqrt(variance) * random_seed_batch()
            else:
                xt = mean
            if show_progress:
                total = self.diffusion.timesteps
                done = total - timestep
                if done == 1 or done % 100 == 0 or done == total:
                    print(f"Reverse sampling: {done}/{total}", flush=True)

        self.last_sampling_diagnostics = {
            "prediction_type": self.diffusion.prediction_type,
            "prediction_clip": self.prediction_clip,
            "decode_calls": decode_calls,
            "decode_calls_clipped": clip_calls,
            "coordinates_seen": clip_total,
            "coordinates_clipped": clip_elements,
            "coordinate_clip_fraction": (
                clip_elements / clip_total if clip_total else 0.0
            ),
            "maximum_abs_before_clip": (
                maximum_before_clip
                if self.prediction_clip is not None
                else None
            ),
        }
        if isinstance(self.target_standardizer, ScaleShapeStandardizer):
            self.last_sampling_diagnostics.update(physical_diagnostics)
            span_seen = int(physical_diagnostics["log_span_values_seen"])
            shape_seen = int(
                physical_diagnostics["shape_log_eigenvalues_seen"]
            )
            self.last_sampling_diagnostics.update(
                {
                    "target_representation": SCALE_SHAPE_TARGET_VERSION,
                    "log_span_clip_fraction": (
                        int(physical_diagnostics["log_span_values_clipped"])
                        / span_seen
                        if span_seen
                        else 0.0
                    ),
                    "shape_log_eigenvalue_clip_fraction": (
                        int(
                            physical_diagnostics[
                                "shape_log_eigenvalues_clipped"
                            ]
                        )
                        / shape_seen
                        if shape_seen
                        else 0.0
                    ),
                }
            )

        stacked = decode(bounded(xt)).reshape(
            num_samples, batch, height, width, 3, 3
        )
        mean = stacked.mean(dim=0)
        variance = (
            ((stacked - mean).abs() ** 2).sum(dim=0) / (num_samples - 1)
            if num_samples > 1
            else torch.zeros_like(mean.real)
        )
        return ReconstructionEnsemble(
            samples=stacked,
            mean=mean,
            variance=variance,
            distribution_label=(
                "q_alg_operator_conditioned_v3_scale_shape_v_prediction"
                if isinstance(self.target_standardizer, ScaleShapeStandardizer)
                else "q_alg_operator_conditioned_v3_v_prediction"
            ),
        )

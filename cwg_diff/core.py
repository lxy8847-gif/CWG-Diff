"""Model, target and observation configuration."""

from __future__ import annotations

import math
from typing import Any

import torch

from cwg_diff import support as base
from cwg_diff.operator_conditioning import (
    CONDITION_CHANNELS,
    DATA_CHANNELS,
    ENCODING_VERSION,
    ConditionStandardizer,
    ModeSpecificConditionStandardizer,
)
from cwg_diff.geometry.normalization import ChannelStandardizer
from cwg_diff.models.v_ddpm import (
    OperatorConditionedVPredictionGaussianDDPM,
)
from cwg_diff.models.cond_unet import (
    OperatorConditionedUNet,
)
from cwg_diff.physics.observation import preset_operator
from cwg_diff.scale_shape import (
    SCALE_SHAPE_CONDITION_VERSION,
    SCALE_SHAPE_CONDITION_VERSIONS,
    SCALE_SHAPE_TARGET_CHANNELS,
    SCALE_SHAPE_TARGET_VERSION,
    ScaleShapeConditionStandardizer,
    ScaleShapeStandardizer,
)


ARCHITECTURE = "operator_conditioned_v3"
PREDICTION_TYPE = "v"
MODEL_FAMILY = "operator_conditioned_v3_v_prediction_riemannian_diffusion"
DEFAULT_MODES = ("SP-HH", "DP-HH/HV", "CP-RH")
LOG_C3_TARGET_VERSION = "matrix_log_c3_v1"
SINGLE_MODE_BATCHING = "single_mode_per_update"
ALL_MODES_BATCHING = "all_modes_per_update"


TargetStandardizer = ChannelStandardizer | ScaleShapeStandardizer
OperatorConditionStandardizer = (
    ConditionStandardizer
    | ScaleShapeConditionStandardizer
    | ModeSpecificConditionStandardizer
)


def _mode_batching_config(
    training: dict[str, Any], modes: list[str] | tuple[str, ...]
) -> tuple[str, int]:
    """Resolve the backward-compatible mode batches in one optimizer update."""
    strategy = str(training.get("mode_batching", SINGLE_MODE_BATCHING))
    if strategy not in {SINGLE_MODE_BATCHING, ALL_MODES_BATCHING}:
        raise ValueError(
            "training.mode_batching must be single_mode_per_update or "
            "all_modes_per_update"
        )
    return strategy, len(modes) if strategy == ALL_MODES_BATCHING else 1


def _backward_scaled_mode_loss(
    loss: torch.Tensor, mode_count: int, scaler
) -> torch.Tensor:
    """Backpropagate one mode's equal contribution and return its raw loss."""
    if isinstance(mode_count, bool) or mode_count < 1:
        raise ValueError("mode_count must be a positive integer")
    scaled_loss = loss / mode_count
    if scaler is None:
        scaled_loss.backward()
    else:
        scaler.scale(scaled_loss).backward()
    return loss.detach()


def _target_representation_config(config: dict[str, Any]) -> dict[str, Any]:
    raw = config.get("target_representation", {})
    if not isinstance(raw, dict):
        raise ValueError("target_representation must be a mapping")
    version = str(raw.get("version", LOG_C3_TARGET_VERSION))
    if version == LOG_C3_TARGET_VERSION:
        if set(raw) - {"version"}:
            raise ValueError(
                "matrix_log_c3_v1 target representation only accepts version"
            )
        return {"version": version, "data_channels": DATA_CHANNELS}
    if version != SCALE_SHAPE_TARGET_VERSION:
        raise ValueError(f"unsupported target representation: {version!r}")
    quantiles = tuple(float(x) for x in raw.get("quantiles", (0.001, 0.999)))
    if len(quantiles) != 2 or not 0.0 <= quantiles[0] < quantiles[1] <= 1.0:
        raise ValueError(
            "target_representation.quantiles must satisfy "
            "0 <= lower < upper <= 1"
        )
    return {
        "version": version,
        "data_channels": SCALE_SHAPE_TARGET_CHANNELS,
        "quantiles": list(quantiles),
    }


def _target_standardizer_from_state(
    state: dict[str, object],
) -> TargetStandardizer:
    if state.get("encoding_version") == SCALE_SHAPE_TARGET_VERSION:
        return ScaleShapeStandardizer.from_state_dict(state)
    return ChannelStandardizer.from_state_dict(state)


def _encode_target(
    c3: torch.Tensor,
    standardizer: TargetStandardizer,
    epsilon: float,
) -> torch.Tensor:
    if isinstance(standardizer, ScaleShapeStandardizer):
        return standardizer.encode_c3(c3)
    return standardizer.encode(base._hpd_channels(c3, epsilon))


def _model_family(target_representation: dict[str, Any]) -> str:
    if target_representation["version"] == SCALE_SHAPE_TARGET_VERSION:
        return (
            "operator_conditioned_v3_scale_shape_v_prediction_"
            "riemannian_diffusion"
        )
    return MODEL_FAMILY



def _build_diffusion(
    model_config: dict[str, Any], diffusion_config: dict[str, Any]
) -> OperatorConditionedVPredictionGaussianDDPM:
    if str(model_config.get("architecture", "")) != ARCHITECTURE:
        raise ValueError(f"CWG-Diff checkpoint requires architecture={ARCHITECTURE!r}")
    if str(model_config.get("prediction_type", "")) != PREDICTION_TYPE:
        raise ValueError(
            f"CWG-Diff checkpoint requires prediction_type={PREDICTION_TYPE!r}"
        )
    if str(diffusion_config.get("prediction_type", "")) != PREDICTION_TYPE:
        raise ValueError(
            f"CWG-Diff diffusion requires prediction_type={PREDICTION_TYPE!r}"
        )
    model = OperatorConditionedUNet(
        data_channels=int(model_config.get("data_channels", DATA_CHANNELS)),
        condition_channels=int(
            model_config.get("condition_channels", CONDITION_CHANNELS)
        ),
        base_channels=int(model_config.get("base_channels", 64)),
    )
    return OperatorConditionedVPredictionGaussianDDPM(
        model,
        timesteps=int(diffusion_config.get("timesteps", 1000)),
        beta_start=float(diffusion_config.get("beta_start", 1e-4)),
        beta_end=float(diffusion_config.get("beta_end", 2e-2)),
    )


def _conditioning_config(
    config: dict[str, Any],
    target_representation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw = config.get("conditioning")
    if not isinstance(raw, dict):
        raise ValueError("conditioning must be a mapping")
    modes = [str(mode).upper() for mode in raw.get("modes", DEFAULT_MODES)]
    if not modes or len(set(modes)) != len(modes):
        raise ValueError("conditioning.modes must be nonempty and unique")
    operators = [preset_operator(mode) for mode in modes]
    noise_power = float(raw.get("noise_power", 0.01))
    epsilon = float(raw.get("epsilon", 1e-6))
    num_looks = raw.get("num_looks", 4)
    if not math.isfinite(noise_power) or noise_power < 0:
        raise ValueError("conditioning.noise_power must be finite and nonnegative")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("conditioning.epsilon must be finite and positive")
    if (
        isinstance(num_looks, bool)
        or not isinstance(num_looks, int)
        or num_looks < max(operator.shape[0] for operator in operators)
    ):
        raise ValueError("conditioning.num_looks is invalid for the selected modes")
    clip = float(raw.get("clip", 5.0))
    statistics_seed = int(
        raw.get("statistics_seed", int(config.get("seed", 0)) + 3001)
    )
    if not math.isfinite(clip) or clip <= 0:
        raise ValueError("conditioning.clip must be finite and positive")
    target_version = (
        LOG_C3_TARGET_VERSION
        if target_representation is None
        else str(target_representation["version"])
    )
    encoding_version = (
        SCALE_SHAPE_CONDITION_VERSION
        if target_version == SCALE_SHAPE_TARGET_VERSION
        else ENCODING_VERSION
    )
    result = {
        "modes": modes,
        "noise_power": noise_power,
        "num_looks": num_looks,
        "epsilon": epsilon,
        "clip": clip,
        "statistics_seed": statistics_seed,
        "encoding_version": encoding_version,
    }
    if "normalization" in raw:
        normalization = str(raw["normalization"]).lower()
        if normalization not in {"shared", "per_mode"}:
            raise ValueError(
                "conditioning.normalization must be 'shared' or 'per_mode'"
            )
        result["normalization"] = normalization
    # Keep the condition tensor shape fixed for a controlled ablation;
    # disabling this flag replaces the observation-derived tensor with zeros
    # while leaving model capacity unchanged.  Omit the field for ordinary
    # configs so older checkpoints remain resumable.
    if "enabled" in raw:
        result["observation_condition_enabled"] = bool(raw["enabled"])
    standardizer_checkpoint = raw.get("standardizer_checkpoint")
    statistics_manifest = raw.get("statistics_manifest")
    if standardizer_checkpoint is not None and statistics_manifest is not None:
        raise ValueError(
            "conditioning may use standardizer_checkpoint or statistics_manifest, "
            "not both"
        )
    if standardizer_checkpoint is not None:
        result["standardizer_checkpoint"] = str(standardizer_checkpoint)
    if statistics_manifest is not None:
        if target_version != SCALE_SHAPE_TARGET_VERSION:
            raise ValueError(
                "conditioning.statistics_manifest requires scale-shape targets"
            )
        result["statistics_manifest"] = str(statistics_manifest)
    return result


def _condition_standardizer_from_state(
    state: dict[str, object], conditioning: dict[str, Any]
) -> OperatorConditionStandardizer:
    version = conditioning["encoding_version"]

    def loader(saved):
        if version in SCALE_SHAPE_CONDITION_VERSIONS:
            if saved.get("encoding_version") != version:
                raise ValueError("checkpoint and condition statistics encoding versions differ")
            return ScaleShapeConditionStandardizer.from_state_dict(saved)
        if version != ENCODING_VERSION:
            raise ValueError(f"unsupported condition encoding version: {version!r}")
        return ConditionStandardizer.from_state_dict(saved)

    if conditioning.get("normalization", "shared") == "per_mode":
        return ModeSpecificConditionStandardizer.from_state_dict(
            state,
            loader,
            expected_modes=conditioning["modes"],
        )
    return loader(state)


def _condition_standardizer_for_mode(
    standardizer: OperatorConditionStandardizer, mode: str
) -> ConditionStandardizer | ScaleShapeConditionStandardizer:
    if isinstance(standardizer, ModeSpecificConditionStandardizer):
        return standardizer.for_mode(mode)
    return standardizer

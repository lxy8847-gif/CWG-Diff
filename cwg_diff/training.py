"""Multi-mode CWG-Diff training and validation."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from cwg_diff import support as base
from cwg_diff.checkpointing import (
    SHANGHAI_TIME_ZONE,
    create_training_run,
    publish_latest_checkpoint,
)
from cwg_diff.operator_conditioning import (
    CONDITION_CHANNELS,
    DATA_CHANNELS,
    ConditionMoments,
    ModeSpecificConditionStandardizer,
    build_operator_condition,
    raw_operator_condition,
)
from cwg_diff.data.c3_dataset import load_c3
from cwg_diff.geometry.hpd import ensure_hpd
from cwg_diff.geometry.normalization import ChannelStandardizer
from cwg_diff.models.v_ddpm import (
    OperatorConditionedVPredictionGaussianDDPM,
)
from cwg_diff.physics.observation import preset_operator
from cwg_diff.physics.wishart import simulate_wishart_observation
from cwg_diff.scale_shape import (
    SCALE_SHAPE_CONDITION_CHANNELS,
    SCALE_SHAPE_CONDITION_VERSION,
    SCALE_SHAPE_TARGET_VERSION,
    ScaleShapeConditionMoments,
    ScaleShapeConditionStandardizer,
    ScaleShapeMoments,
    ScaleShapeStandardizer,
    build_scale_shape_operator_condition,
    raw_scale_shape_operator_condition,
)
from cwg_diff.training_curve import save_loss_artifacts


from .core import (
    ALL_MODES_BATCHING,
    ARCHITECTURE,
    LOG_C3_TARGET_VERSION,
    OperatorConditionStandardizer,
    PREDICTION_TYPE,
    SINGLE_MODE_BATCHING,
    TargetStandardizer,
    _backward_scaled_mode_loss,
    _build_diffusion,
    _condition_standardizer_for_mode,
    _condition_standardizer_from_state,
    _conditioning_config,
    _encode_target,
    _mode_batching_config,
    _model_family,
    _target_representation_config,
    _target_standardizer_from_state,
)


def _anchored_condition_standardizer(
    conditioning: dict[str, Any], source_split: str
) -> OperatorConditionStandardizer | None:
    checkpoint_value = conditioning.get("standardizer_checkpoint")
    if checkpoint_value is None:
        return None
    checkpoint_path = Path(str(checkpoint_value))
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"condition standardizer checkpoint does not exist: {checkpoint_path}"
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint_conditioning = checkpoint.get("conditioning")
    if not isinstance(checkpoint_conditioning, dict) or (
        checkpoint_conditioning.get("encoding_version")
        != conditioning["encoding_version"]
    ):
        raise ValueError(
            "condition standardizer checkpoint uses an incompatible encoding"
        )
    standardizer = _condition_standardizer_from_state(
        checkpoint["condition_standardizer"], conditioning
    )
    if standardizer.source_split != source_split:
        raise ValueError(
            "condition standardizer checkpoint uses a different source split"
        )
    if not math.isclose(
        standardizer.clip,
        float(conditioning["clip"]),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "condition standardizer checkpoint uses a different clip value"
        )
    return standardizer

def _observation_components(
    reference: torch.Tensor,
    mode: str,
    conditioning: dict[str, Any],
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    operator = preset_operator(
        mode, dtype=reference.dtype, device=reference.device
    )
    noise_covariance = conditioning["noise_power"] * torch.eye(
        operator.shape[0], dtype=reference.dtype, device=reference.device
    )
    observation = simulate_wishart_observation(
        reference,
        operator,
        noise_covariance,
        num_looks=conditioning["num_looks"],
        generator=generator,
    )
    return observation, operator, noise_covariance


def _simulate_raw_condition(
    reference: torch.Tensor,
    mode: str,
    conditioning: dict[str, Any],
    generator: torch.Generator,
) -> torch.Tensor:
    observation, operator, noise_covariance = _observation_components(
        reference, mode, conditioning, generator
    )
    if conditioning["encoding_version"] == SCALE_SHAPE_CONDITION_VERSION:
        return raw_scale_shape_operator_condition(
            observation,
            operator,
            noise_covariance,
            epsilon=float(conditioning["epsilon"]),
        )
    return raw_operator_condition(observation, operator, noise_covariance)


def _simulate_condition(
    reference: torch.Tensor,
    mode: str,
    standardizer: OperatorConditionStandardizer,
    conditioning: dict[str, Any],
    generator: torch.Generator,
) -> torch.Tensor:
    if not conditioning.get("observation_condition_enabled", True):
        channels = (
            SCALE_SHAPE_CONDITION_CHANNELS
            if conditioning["encoding_version"] == SCALE_SHAPE_CONDITION_VERSION
            else CONDITION_CHANNELS
        )
        condition = torch.zeros(
            reference.shape[0],
            channels,
            reference.shape[1],
            reference.shape[2],
            dtype=reference.real.dtype,
            device=reference.device,
        )
    else:
        observation, operator, noise_covariance = _observation_components(
            reference, mode, conditioning, generator
        )
        standardizer = _condition_standardizer_for_mode(standardizer, mode)
        if isinstance(standardizer, ScaleShapeConditionStandardizer):
            condition = build_scale_shape_operator_condition(
                observation, operator, noise_covariance, standardizer
            )
        else:
            condition = build_operator_condition(
                observation, operator, noise_covariance, standardizer
            )
    return condition


def _prepare_training_batch(
    batch_c3: torch.Tensor,
    target_standardizer: TargetStandardizer,
    epsilon: float,
    mode: str,
    condition_standardizer: OperatorConditionStandardizer,
    conditioning: dict[str, Any],
    observation_generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move a real-data batch to the training device before physics encoding."""
    batch_c3 = batch_c3.to(device)
    x0 = _encode_target(batch_c3, target_standardizer, epsilon)
    reference, _ = ensure_hpd(batch_c3, epsilon=epsilon)
    with torch.no_grad():
        condition = _simulate_condition(
            reference,
            mode,
            condition_standardizer,
            conditioning,
            observation_generator,
        )
    return x0, condition


def _validation_loss(
    diffusion: OperatorConditionedVPredictionGaussianDDPM,
    x0: torch.Tensor,
    condition: torch.Tensor,
    timesteps: torch.Tensor,
    noise: torch.Tensor,
    batch_size: int,
    device: torch.device,
    mixed_precision: bool,
    prediction_target: str = "velocity",
) -> float:
    """Preserve the validation calculation used by the completed V3 run."""
    was_training = diffusion.training
    squared_error = 0.0
    element_count = 0
    try:
        diffusion.eval()
        with torch.no_grad():
            for start in range(0, x0.shape[0], batch_size):
                stop = min(start + batch_size, x0.shape[0])
                batch_x0 = x0[start:stop].to(device)
                batch_condition = condition[start:stop].to(device)
                batch_t = timesteps[start:stop].to(device)
                batch_noise = noise[start:stop].to(device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=mixed_precision,
                ):
                    xt = diffusion.q_sample(batch_x0, batch_t, batch_noise)
                    prediction = diffusion.model(xt, batch_t, batch_condition)
                    target = (
                        diffusion.velocity_target(
                            batch_x0, batch_t, batch_noise
                        )
                        if prediction_target == "velocity"
                        else batch_noise
                    )
                squared_error += float(
                    (prediction.float() - target.float())
                    .square()
                    .sum()
                    .cpu()
                )
                element_count += batch_noise.numel()
    finally:
        diffusion.train(was_training)
    loss = squared_error / element_count
    if not math.isfinite(loss):
        raise RuntimeError("CWG-Diff validation loss is not finite")
    return float(loss)


def _fit_real_scale_shape_standardizer_impl(
    dataset,
    source_split: str,
    epsilon: float,
    target_representation: dict[str, Any],
    device: torch.device = torch.device("cpu"),
) -> tuple[ScaleShapeStandardizer, list[int], dict[str, Any]]:
    if source_split != "uavsar_train":
        raise ValueError("real-data normalization must be fitted from uavsar_train")
    moments = ScaleShapeMoments(
        expected_updates=len(dataset),
        quantiles=tuple(target_representation["quantiles"]),
    )
    valid_indices: list[int] = []
    metric_protocol = base._MetricProtocolAccumulator(
        source_split, epsilon, expected_updates=len(dataset)
    )
    progress = base._ProgressReporter(
        "Scale-shape预处理", len(dataset), unit="patch"
    )
    progress_interval = max(1, len(dataset) // 40)
    raw_dtype = torch.float32
    for index in range(len(dataset)):
        sample = dataset[index]
        if bool(torch.as_tensor(sample["valid_mask"]).all()):
            c3, _ = ensure_hpd(
                torch.as_tensor(sample["c3"]).unsqueeze(0).to(device),
                epsilon=epsilon,
            )
            raw_dtype = moments.update(c3, epsilon=epsilon).dtype
            metric_protocol.update(c3)
            valid_indices.append(index)
        processed = index + 1
        if (
            processed == 1
            or processed % progress_interval == 0
            or processed == len(dataset)
        ):
            progress.update(processed, details=f"有效patch={len(valid_indices)}")
    standardizer = moments.finalize(
        source_split,
        epsilon=epsilon,
        dtype=raw_dtype,
    )
    progress.message(
        "[Scale-shape预处理完成] "
        f"有效patch={len(valid_indices)}/{len(dataset)}"
        f" | log_span={standardizer.log_span_bounds}"
        f" | shape_log_eig={standardizer.shape_log_eigenvalue_bounds}"
    )
    return standardizer, valid_indices, metric_protocol.finalize()


def _fit_real_scale_shape_standardizer(
    dataset,
    source_split: str,
    epsilon: float,
    target_representation: dict[str, Any],
    preprocessing_threads: int,
    device: torch.device = torch.device("cpu"),
) -> tuple[ScaleShapeStandardizer, list[int], dict[str, Any]]:
    with base._temporary_torch_threads(preprocessing_threads):
        return _fit_real_scale_shape_standardizer_impl(
            dataset,
            source_split,
            epsilon,
            target_representation,
            device,
        )


def _fit_condition_standardizer_impl(
    dataset,
    valid_indices: list[int] | None,
    fixed_c3: torch.Tensor | None,
    source_split: str,
    epsilon: float,
    conditioning: dict[str, Any],
    device: torch.device = torch.device("cpu"),
) -> OperatorConditionStandardizer:
    total = (
        (len(dataset) if valid_indices is None else len(valid_indices))
        if dataset is not None
        else int(fixed_c3.shape[0])
    )
    if total <= 0:
        raise ValueError("no training patches are available for condition statistics")
    generator = torch.Generator(device=device).manual_seed(
        conditioning["statistics_seed"]
    )
    moments_factory = (
        ScaleShapeConditionMoments
        if conditioning["encoding_version"] == SCALE_SHAPE_CONDITION_VERSION
        else ConditionMoments
    )
    per_mode = conditioning.get("normalization", "shared") == "per_mode"
    moments = (
        {mode: moments_factory() for mode in conditioning["modes"]}
        if per_mode
        else moments_factory()
    )
    progress = base._ProgressReporter(
        "CWG-Diff统计", total, unit="patch"
    )
    progress_interval = max(1, total // 40)
    raw_dtype = torch.float32
    accepted = 0
    for ordinal in range(total):
        if dataset is None:
            c3 = fixed_c3[ordinal : ordinal + 1].to(device)
        else:
            dataset_index = (
                ordinal if valid_indices is None else valid_indices[ordinal]
            )
            sample = dataset[dataset_index]
            if not bool(torch.as_tensor(sample["valid_mask"]).all()):
                processed = ordinal + 1
                if (
                    processed == 1
                    or processed % progress_interval == 0
                    or processed == total
                ):
                    progress.update(processed, details=f"有效patch={accepted}")
                continue
            c3 = torch.as_tensor(sample["c3"]).unsqueeze(0).to(device)
        reference, _ = ensure_hpd(c3, epsilon=epsilon)
        if per_mode:
            for mode in conditioning["modes"]:
                raw = _simulate_raw_condition(reference, mode, conditioning, generator)
                raw_dtype = raw.dtype
                moments[mode].update(raw)
            displayed_mode = "all"
        else:
            mode = conditioning["modes"][accepted % len(conditioning["modes"])]
            raw = _simulate_raw_condition(reference, mode, conditioning, generator)
            raw_dtype = raw.dtype
            moments.update(raw)
            displayed_mode = mode
        accepted += 1
        processed = ordinal + 1
        if processed == 1 or processed % progress_interval == 0 or processed == total:
            progress.update(
                processed, details=f"有效patch={accepted} | mode={displayed_mode}"
            )

    def finalize(one_moments):
        if isinstance(one_moments, ScaleShapeConditionMoments):
            return one_moments.finalize(
                source_split,
                clip=conditioning["clip"],
                epsilon=conditioning["epsilon"],
                dtype=raw_dtype,
            )
        return one_moments.finalize(
            source_split,
            clip=conditioning["clip"],
            dtype=raw_dtype,
        )

    if per_mode:
        standardizer = ModeSpecificConditionStandardizer(
            tuple(conditioning["modes"]),
            {mode: finalize(moments[mode]) for mode in conditioning["modes"]},
        )
    else:
        standardizer = finalize(moments)
    progress.message(
        "[CWG-Diff统计完成] "
        f"patch={accepted} | clip={standardizer.clip:.2f}"
        f" | std_min={float(standardizer.std.min()):.6g}"
        f" | std_max={float(standardizer.std.max()):.6g}"
    )
    return standardizer


def _fit_condition_standardizer(
    dataset,
    valid_indices: list[int] | None,
    fixed_c3: torch.Tensor | None,
    source_split: str,
    epsilon: float,
    conditioning: dict[str, Any],
    preprocessing_threads: int,
    device: torch.device = torch.device("cpu"),
) -> OperatorConditionStandardizer:
    with base._temporary_torch_threads(preprocessing_threads):
        return _fit_condition_standardizer_impl(
            dataset,
            valid_indices,
            fixed_c3,
            source_split,
            epsilon,
            conditioning,
            device,
        )


def _prepare_validation_impl(
    dataset,
    target_standardizer: TargetStandardizer,
    condition_standardizer: OperatorConditionStandardizer,
    epsilon: float,
    diffusion_steps: int,
    seed: int,
    conditioning: dict[str, Any],
    device: torch.device = torch.device("cpu"),
):
    counts = {scene_id: 0 for scene_id in dataset.candidate_counts_by_scene}
    mode_counts = {mode: 0 for mode in conditioning["modes"]}
    encoded_patches: list[torch.Tensor] = []
    conditions: list[torch.Tensor] = []
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    progress = base._ProgressReporter(
        "CWG-Diff验证预处理", len(dataset), unit="patch"
    )
    progress_interval = max(1, len(dataset) // 40)
    for index in range(len(dataset)):
        sample = dataset[index]
        if bool(torch.as_tensor(sample["valid_mask"]).all()):
            reference, _ = ensure_hpd(
                torch.as_tensor(sample["c3"]).unsqueeze(0).to(device),
                epsilon=epsilon,
            )
            encoded = _encode_target(reference, target_standardizer, epsilon)
            mode = conditioning["modes"][
                len(encoded_patches) % len(conditioning["modes"])
            ]
            condition = _simulate_condition(
                reference,
                mode,
                condition_standardizer,
                conditioning,
                generator,
            )
            encoded_patches.append(encoded.squeeze(0).cpu())
            conditions.append(condition.squeeze(0).cpu())
            scene_id = str(sample["scene_id"])
            counts[scene_id] = counts.get(scene_id, 0) + 1
            mode_counts[mode] += 1
        processed = index + 1
        if processed == 1 or processed % progress_interval == 0 or processed == len(dataset):
            progress.update(processed, details=f"有效patch={len(encoded_patches)}")
    if not encoded_patches:
        raise ValueError("no fully valid CWG-Diff validation patches were found")
    x0 = torch.stack(encoded_patches)
    condition = torch.stack(conditions)
    noise_generator = torch.Generator(device="cpu").manual_seed(seed + 2)
    timesteps = torch.randint(
        0, diffusion_steps, (x0.shape[0],), generator=noise_generator
    )
    noise = torch.randn(x0.shape, generator=noise_generator, dtype=x0.dtype)
    progress.message(
        f"[CWG-Diff验证预处理完成] 有效patch={x0.shape[0]}/{len(dataset)}"
        f" | modes={json.dumps(mode_counts, sort_keys=True)}"
    )
    return x0, condition, timesteps, noise, counts, mode_counts


def _prepare_validation(
    dataset,
    target_standardizer: TargetStandardizer,
    condition_standardizer: OperatorConditionStandardizer,
    epsilon: float,
    diffusion_steps: int,
    seed: int,
    conditioning: dict[str, Any],
    preprocessing_threads: int,
    device: torch.device = torch.device("cpu"),
):
    with base._temporary_torch_threads(preprocessing_threads):
        return _prepare_validation_impl(
            dataset,
            target_standardizer,
            condition_standardizer,
            epsilon,
            diffusion_steps,
            seed,
            conditioning,
            device,
        )


def train(config: dict[str, Any]) -> Path:
    """Train or resume a CWG-Diff model to a global target step."""
    run_started_at = datetime.now(SHANGHAI_TIME_ZONE)
    seed = int(config.get("seed", 0))
    torch.manual_seed(seed)
    target_representation = _target_representation_config(config)
    conditioning = _conditioning_config(config, target_representation)
    # The CWG-Diff model always predicts velocity (enforced in
    # ``_build_diffusion``), so validation must compare against the same
    # velocity target for every target representation.  Comparing against raw
    # noise would make the matrix-log ablation select checkpoints on a loss that
    # the network was never trained to minimise.
    validation_prediction_target = "velocity"
    training = config.get("training", {})
    resume_from_value = training.get("resume_from")
    resume_from = Path(resume_from_value) if resume_from_value else None
    resume_checkpoint = None
    resume_training: dict[str, Any] = {}
    start_step = 0
    if resume_from is not None:
        if not resume_from.is_file():
            raise FileNotFoundError(f"resume checkpoint does not exist: {resume_from}")
        resume_checkpoint = torch.load(
            resume_from, map_location="cpu", weights_only=True
        )
        resume_training = dict(resume_checkpoint.get("training", {}))
        start_step = int(resume_training.get("steps", 0))
        if start_step < 1:
            raise ValueError("resume checkpoint lacks a positive training.steps value")
    log_every = int(training.get("log_every", 100))
    validation = config.get("validation", {})
    validation_enabled = bool(validation.get("enabled", False))
    validation_interval = int(validation.get("interval", 0))
    validation_batch_size = int(validation.get("batch_size", 0))
    validation_seed = int(validation.get("seed", 0))
    data_config = config["data"]
    data_format = str(data_config.get("format", "canonical_c3")).lower()
    preprocessing_threads = int(data_config.get("preprocessing_threads", 1))
    epsilon = float(data_config.get("hpd_epsilon", 1e-6))
    source_split = str(data_config["source_split"])
    requested_device = str(training.get("device", "auto"))
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested_device == "auto"
        else torch.device(requested_device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA CWG-Diff training was requested but unavailable")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    if device.type == "cuda" and os.environ.get("WR_POLSAR_ENABLE_CUDNN") != "1":
        # The conda ``sar`` environment may expose a cuDNN sublibrary mismatch;
        # native CUDA convolutions remain available with cuDNN disabled.
        torch.backends.cudnn.enabled = False

    dataset = None
    validation_dataset = None
    spatial_split = None
    valid_indices: list[int] = []
    fixed_c3 = None
    fixed_x0 = None
    num_training_patches_by_scene = None
    num_validation_patches_by_scene = None
    validation_mode_counts = None
    if data_format == "canonical_c3":
        fixed_c3 = load_c3(
            data_config["path"], layout=data_config.get("layout")
        ).to(device)
        fixed_c3, _ = ensure_hpd(fixed_c3, epsilon=epsilon)
        if target_representation["version"] == SCALE_SHAPE_TARGET_VERSION:
            target_standardizer = ScaleShapeStandardizer.fit(
                fixed_c3,
                source_split,
                epsilon=epsilon,
                quantiles=tuple(target_representation["quantiles"]),
            )
        else:
            channels = base._hpd_channels(fixed_c3, epsilon)
            target_standardizer = ChannelStandardizer.fit(channels, source_split)
        fixed_x0 = _encode_target(fixed_c3, target_standardizer, epsilon)
        num_training_patches = int(fixed_x0.shape[0])
        accumulator = base._MetricProtocolAccumulator(
            source_split, epsilon, expected_updates=1
        )
        accumulator.update(fixed_c3)
        metric_protocol = accumulator.finalize()
    elif data_format == "uavsar_mlc":
        if validation_enabled:
            if validation.get("manifest"):
                dataset, validation_dataset, spatial_split = (
                    base._independent_validation_datasets(
                        data_config, validation, seed
                    )
                )
            else:
                dataset, validation_dataset, spatial_split = (
                    base._spatial_train_validation_datasets(
                        data_config, validation, seed
                    )
                )
        else:
            dataset = base._real_patch_dataset(data_config, seed)
        if target_representation["version"] == SCALE_SHAPE_TARGET_VERSION:
            target_standardizer, valid_indices, metric_protocol = (
                _fit_real_scale_shape_standardizer(
                    dataset,
                    source_split,
                    epsilon,
                    target_representation,
                    preprocessing_threads,
                    device,
                )
            )
        else:
            target_standardizer, valid_indices, metric_protocol = (
                base._fit_real_standardizer(
                    dataset,
                    source_split,
                    epsilon,
                    preprocessing_threads,
                )
            )
        num_training_patches = len(valid_indices)
        if validation_enabled:
            num_training_patches_by_scene = {
                scene_id: 0 for scene_id in dataset.candidate_counts_by_scene
            }
            for valid_index in valid_indices:
                scene_index = dataset.index[valid_index][0]
                scene_id = dataset.scenes[scene_index].scene_id
                num_training_patches_by_scene[scene_id] += 1
    else:
        raise ValueError(
            "CWG-Diff training supports canonical_c3 or uavsar_mlc"
        )
    if resume_checkpoint is not None:
        if str(resume_training.get("data_format", "")) != data_format:
            raise ValueError(
                "resume checkpoint data format does not match the config"
            )
        if int(resume_training.get("seed", -1)) != seed:
            raise ValueError("resume checkpoint seed does not match the config")
        expected_training_patches = int(
            resume_training.get("num_training_patches", -1)
        )
        if expected_training_patches != num_training_patches:
            raise ValueError(
                "resume checkpoint training Patch count does not match the "
                f"current data: {expected_training_patches} != {num_training_patches}"
            )
        expected_spatial_split = resume_training.get("spatial_split")
        if expected_spatial_split is not None and expected_spatial_split != spatial_split:
            raise ValueError(
                "resume checkpoint spatial split does not match the current data"
            )
        expected_training_by_scene = resume_training.get(
            "num_training_patches_by_scene"
        )
        if (
            expected_training_by_scene is not None
            and expected_training_by_scene != num_training_patches_by_scene
        ):
            raise ValueError(
                "resume checkpoint per-scene training Patch counts do not match "
                "the current data"
            )

    condition_dataset = dataset
    condition_valid_indices: list[int] | None = valid_indices
    condition_fixed_c3 = fixed_c3
    statistics_manifest = conditioning.get("statistics_manifest")
    if statistics_manifest is not None:
        if data_format != "uavsar_mlc":
            raise ValueError(
                "conditioning.statistics_manifest requires data.format uavsar_mlc"
            )
        statistics_data_config = {
            **data_config,
            "manifest": str(statistics_manifest),
        }
        if validation_enabled and not validation.get("manifest"):
            condition_dataset, _, _ = base._spatial_train_validation_datasets(
                statistics_data_config, validation, seed
            )
        else:
            # Independent validation scenes must never reach the statistics:
            # fit them from the training manifest alone.
            condition_dataset = base._real_patch_dataset(
                statistics_data_config, seed
            )
        condition_valid_indices = None
        condition_fixed_c3 = None
        print(
            "[CWG-Diff统计] 使用锚定训练清单"
            f" | manifest={statistics_manifest}"
            f" | candidates={len(condition_dataset)}",
            flush=True,
        )

    condition_standardizer = _anchored_condition_standardizer(
        conditioning, source_split
    )
    if condition_standardizer is None:
        condition_standardizer = _fit_condition_standardizer(
            condition_dataset,
            condition_valid_indices,
            condition_fixed_c3,
            source_split,
            epsilon,
            conditioning,
            preprocessing_threads,
            device,
        )
    else:
        print(
            "[CWG-Diff统计] 使用锚定条件标准化"
            f" | source={conditioning['standardizer_checkpoint']}"
            f" | std_min={float(condition_standardizer.std.min()):.6g}"
            f" | std_max={float(condition_standardizer.std.max()):.6g}",
            flush=True,
        )
    model_config = {
        "architecture": ARCHITECTURE,
        "prediction_type": PREDICTION_TYPE,
        "data_channels": int(target_representation["data_channels"]),
        "condition_channels": (
            SCALE_SHAPE_CONDITION_CHANNELS
            if conditioning["encoding_version"] == SCALE_SHAPE_CONDITION_VERSION
            else CONDITION_CHANNELS
        ),
        **config.get("model", {}),
    }
    if int(model_config["data_channels"]) != int(
        target_representation["data_channels"]
    ):
        raise ValueError(
            "model.data_channels must match target_representation.data_channels"
        )
    expected_condition_channels = (
        SCALE_SHAPE_CONDITION_CHANNELS
        if conditioning["encoding_version"] == SCALE_SHAPE_CONDITION_VERSION
        else CONDITION_CHANNELS
    )
    if int(model_config["condition_channels"]) != expected_condition_channels:
        raise ValueError(
            "model.condition_channels must match the condition encoding"
        )
    diffusion_config = {
        "prediction_type": PREDICTION_TYPE,
        **config.get("diffusion", {}),
    }
    if resume_checkpoint is not None:
        checkpoint_target_representation = dict(
            resume_checkpoint.get(
                "target_representation",
                {
                    "version": LOG_C3_TARGET_VERSION,
                    "data_channels": DATA_CHANNELS,
                },
            )
        )
        if checkpoint_target_representation != target_representation:
            raise ValueError(
                "resume checkpoint target representation does not match the config"
            )
        checkpoint_model_config = dict(resume_checkpoint.get("model_config", {}))
        checkpoint_diffusion_config = dict(
            resume_checkpoint.get("diffusion_config", {})
        )
        _build_diffusion(checkpoint_model_config, checkpoint_diffusion_config)
        for key in ("data_channels", "condition_channels", "base_channels"):
            if int(model_config.get(key, 0)) != int(
                checkpoint_model_config.get(key, 0)
            ):
                raise ValueError(
                    f"resume checkpoint model.{key} does not match the config"
                )
        if int(diffusion_config.get("timesteps", 1000)) != int(
            checkpoint_diffusion_config.get("timesteps", 1000)
        ):
            raise ValueError(
                "resume checkpoint diffusion.timesteps does not match the config"
            )
        for key, default in (("beta_start", 1e-4), ("beta_end", 2e-2)):
            if not math.isclose(
                float(diffusion_config.get(key, default)),
                float(checkpoint_diffusion_config.get(key, default)),
                rel_tol=1e-6,
                abs_tol=1e-8,
            ):
                raise ValueError(
                    f"resume checkpoint diffusion.{key} does not match the config"
                )
        checkpoint_conditioning = dict(resume_checkpoint.get("conditioning", {}))
        if checkpoint_conditioning != conditioning:
            raise ValueError(
                "resume checkpoint conditioning does not match the config"
            )
        checkpoint_target_standardizer = _target_standardizer_from_state(
            resume_checkpoint["standardizer"]
        )
        checkpoint_condition_standardizer = _condition_standardizer_from_state(
            resume_checkpoint["condition_standardizer"], conditioning
        )
        if type(target_standardizer) is not type(checkpoint_target_standardizer):
            raise ValueError(
                "resume checkpoint target standardizer type does not match"
            )
        if not torch.allclose(
            target_standardizer.mean,
            checkpoint_target_standardizer.mean,
            rtol=1e-5,
            atol=1e-6,
        ) or not torch.allclose(
            target_standardizer.std,
            checkpoint_target_standardizer.std,
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError(
                "resume checkpoint target standardizer does not match current data"
            )
        if isinstance(target_standardizer, ScaleShapeStandardizer) and (
            target_standardizer.log_span_bounds
            != checkpoint_target_standardizer.log_span_bounds
            or target_standardizer.shape_log_eigenvalue_bounds
            != checkpoint_target_standardizer.shape_log_eigenvalue_bounds
        ):
            raise ValueError(
                "resume checkpoint target physical bounds do not match current data"
            )
        if not torch.allclose(
            condition_standardizer.mean,
            checkpoint_condition_standardizer.mean,
            rtol=1e-5,
            atol=1e-6,
        ) or not torch.allclose(
            condition_standardizer.std,
            checkpoint_condition_standardizer.std,
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError(
                "resume checkpoint condition standardizer does not match current data"
            )
        target_standardizer = checkpoint_target_standardizer
        condition_standardizer = checkpoint_condition_standardizer
        metric_protocol = dict(resume_checkpoint["metric_protocol"])
        if str(metric_protocol.get("source_split", "")) != source_split:
            raise ValueError(
                "resume checkpoint metric protocol uses a different source split"
            )
        if not math.isclose(
            float(metric_protocol.get("hpd_epsilon", math.nan)),
            epsilon,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "resume checkpoint metric protocol uses a different HPD epsilon"
            )
        if target_standardizer.source_split != source_split:
            raise ValueError(
                "resume checkpoint target standardizer uses a different source split"
            )
        if condition_standardizer.source_split != source_split:
            raise ValueError(
                "resume checkpoint condition standardizer uses a different source split"
            )
        if fixed_c3 is not None:
            fixed_x0 = _encode_target(
                fixed_c3, target_standardizer, epsilon
            )
    diffusion = _build_diffusion(model_config, diffusion_config)
    if resume_checkpoint is not None:
        diffusion.model.load_state_dict(resume_checkpoint["model"])

    validation_fixed = None
    if validation_enabled:
        if validation_dataset is None:
            raise ValueError("CWG-Diff validation requires a validation dataset")
        validation_fixed = _prepare_validation(
            validation_dataset,
            target_standardizer,
            condition_standardizer,
            epsilon,
            diffusion.timesteps,
            validation_seed,
            conditioning,
            preprocessing_threads,
            device,
        )
        num_validation_patches_by_scene = validation_fixed[4]
        validation_mode_counts = validation_fixed[5]
        if resume_checkpoint is not None:
            expected_validation_by_scene = resume_training.get(
                "num_validation_patches_by_scene"
            )
            if (
                expected_validation_by_scene is not None
                and expected_validation_by_scene
                != num_validation_patches_by_scene
            ):
                raise ValueError(
                    "resume checkpoint per-scene validation Patch counts do not "
                    "match the current data"
                )
            expected_mode_counts = resume_training.get("validation_mode_counts")
            if (
                expected_mode_counts is not None
                and expected_mode_counts != validation_mode_counts
            ):
                raise ValueError(
                    "resume checkpoint validation mode counts do not match the config"
                )

    steps = int(training.get("steps", 1))
    batch_size = int(training.get("batch_size", num_training_patches))
    mode_batching, mode_batches_per_update = _mode_batching_config(
        training, conditioning["modes"]
    )
    if steps < 1 or batch_size < 1:
        raise ValueError("training.steps and training.batch_size must be positive")
    if start_step >= steps:
        raise ValueError(
            "training.steps must be greater than the resume checkpoint step "
            f"({start_step})"
        )
    diffusion.to(device)
    optimizer = torch.optim.Adam(
        diffusion.model.parameters(), lr=float(training.get("learning_rate", 1e-4))
    )
    mixed_precision = bool(training.get("mixed_precision", device.type == "cuda"))
    if mixed_precision and device.type != "cuda":
        raise ValueError("mixed_precision currently requires a CUDA device")
    scaler = torch.amp.GradScaler("cuda") if mixed_precision else None
    if resume_checkpoint is not None:
        checkpoint_mode_batching = str(
            resume_training.get("mode_batching", SINGLE_MODE_BATCHING)
        )
        checkpoint_mode_batches = int(
            resume_training.get("mode_batches_per_update", 1)
        )
        if (
            checkpoint_mode_batching != mode_batching
            or checkpoint_mode_batches != mode_batches_per_update
        ):
            raise ValueError(
                "resume checkpoint mode_batching does not match the config"
            )
        checkpoint_mixed_precision = bool(
            resume_training.get("mixed_precision", mixed_precision)
        )
        if checkpoint_mixed_precision != mixed_precision:
            raise ValueError(
                "resume checkpoint mixed_precision does not match the config"
            )
        optimizer_state = resume_checkpoint.get("optimizer")
        if not isinstance(optimizer_state, dict):
            raise ValueError("resume checkpoint lacks optimizer state")
        requested_learning_rate = float(training.get("learning_rate", 1e-4))
        saved_learning_rates = {
            float(group["lr"]) for group in optimizer_state.get("param_groups", [])
        }
        if saved_learning_rates != {requested_learning_rate}:
            raise ValueError(
                "resume checkpoint learning rate does not match the config"
            )
        optimizer.load_state_dict(optimizer_state)
        checkpoint_scaler = resume_checkpoint.get("scaler")
        if scaler is not None:
            if not isinstance(checkpoint_scaler, dict):
                raise ValueError("resume checkpoint lacks AMP scaler state")
            scaler.load_state_dict(checkpoint_scaler)
    checkpoint_every = int(training.get("checkpoint_every", 0))
    if checkpoint_every < 0:
        raise ValueError("training.checkpoint_every must be nonnegative")
    checkpoint_path = Path(config["checkpoint"])
    run = create_training_run(checkpoint_path, started_at=run_started_at)
    print(
        f"[CWG-Diff运行] run_id={run.run_id} | 归档目录={run.directory}"
        f" | 固定最新模型={run.latest_checkpoint}",
        flush=True,
    )
    print(
        f"[CWG-Diff配置] device={device} | modes={conditioning['modes']}"
        f" | batch_size={batch_size} | steps={steps}"
        f" | prediction={PREDICTION_TYPE}"
        f" | target={target_representation['version']}"
        f" | encoding={conditioning['encoding_version']}"
        f" | mode_batching={mode_batching}"
        f" | mode_batches/update={mode_batches_per_update}"
        f" | clip={conditioning['clip']}",
        flush=True,
    )
    if resume_from is not None:
        print(
            f"[CWG-Diff恢复] source={resume_from}"
            f" | start_step={start_step} | target_step={steps}"
            f" | additional_steps={steps - start_step}",
            flush=True,
        )

    best_validation_loss = math.inf
    best_step = None
    last_validation_loss = None
    last_v_prediction_loss = float("nan")
    generator = torch.Generator(device="cpu")
    observation_generator = torch.Generator(device=device)
    diffusion_generator = torch.Generator(device=device)
    resume_rng_restored = False
    resume_rng_seed = None
    if resume_checkpoint is None:
        generator.manual_seed(seed + 1)
        observation_generator.manual_seed(seed + 2)
        diffusion_generator.manual_seed(seed + 3)
    else:
        rng_state = resume_checkpoint.get("rng_state")
        required_rng_keys = {
            "training_generator",
            "observation_generator",
            "diffusion_generator",
            "torch_cpu",
        }
        if isinstance(rng_state, dict) and required_rng_keys.issubset(rng_state):
            generator.set_state(rng_state["training_generator"])
            observation_generator.set_state(rng_state["observation_generator"])
            diffusion_generator.set_state(rng_state["diffusion_generator"])
            torch.set_rng_state(rng_state["torch_cpu"])
            if device.type == "cuda" and rng_state.get("torch_cuda") is not None:
                torch.cuda.set_rng_state(rng_state["torch_cuda"], device=device)
            resume_rng_restored = True
        else:
            resume_rng_seed = int(
                training.get("resume_rng_seed", seed + start_step * 1_000_003)
            )
            generator.manual_seed(resume_rng_seed + 1)
            observation_generator.manual_seed(resume_rng_seed + 2)
            diffusion_generator.manual_seed(resume_rng_seed + 3)
            torch.manual_seed(resume_rng_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed(resume_rng_seed)
            print(
                "[CWG-Diff恢复] source checkpoint has no RNG state; "
                f"using deterministic resume_rng_seed={resume_rng_seed}",
                flush=True,
            )

    def checkpoint_state(current_steps: int, loss, validation_loss=None):
        metadata = {
            "steps": current_steps,
            "seed": seed,
            "final_loss": float(loss.detach().cpu()),
            "num_training_patches": num_training_patches,
            "data_format": data_format,
            "device": str(device),
            "mixed_precision": mixed_precision,
            "run_id": run.run_id,
            "run_started_at": run.started_at.isoformat(timespec="seconds"),
            "run_directory": str(run.directory),
            "latest_checkpoint": str(run.latest_checkpoint),
            "published_checkpoint_kind": "final",
            "model_family": _model_family(target_representation),
            "prediction_type": PREDICTION_TYPE,
            "target_representation": target_representation,
            "validation_prediction_target": validation_prediction_target,
            "screening_steps": steps,
            "initial_step": start_step,
            "target_steps": steps,
            "additional_steps": steps - start_step,
            "mode_batching": mode_batching,
            "mode_batches_per_update": mode_batches_per_update,
            "total_mode_batches": current_steps * mode_batches_per_update,
            "initial_mode_batches": start_step * mode_batches_per_update,
            "additional_mode_batches": (
                current_steps - start_step
            ) * mode_batches_per_update,
            "resumed_from": str(resume_from) if resume_from is not None else None,
            "parent_run_id": resume_training.get("run_id"),
            "resume_rng_restored": resume_rng_restored,
            "resume_rng_seed": resume_rng_seed,
            "conditioning": conditioning,
            "final_v_prediction_loss": last_v_prediction_loss,
        }
        if validation_enabled:
            metadata.update(
                {
                    "validation_loss": validation_loss,
                    "best_validation_loss": best_validation_loss,
                    "best_step": best_step,
                    "num_training_patches_by_scene": num_training_patches_by_scene,
                    "num_validation_patches_by_scene": num_validation_patches_by_scene,
                    "validation_mode_counts": validation_mode_counts,
                    "spatial_split": spatial_split,
                }
            )
        return {
            "model": diffusion.model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "model_config": model_config,
            "diffusion_config": {
                "prediction_type": PREDICTION_TYPE,
                "timesteps": diffusion.timesteps,
                "beta_start": float(diffusion.betas[0]),
                "beta_end": float(diffusion.betas[-1]),
            },
            "standardizer": target_standardizer.state_dict(),
            "condition_standardizer": condition_standardizer.state_dict(),
            "metric_protocol": metric_protocol,
            "conditioning": conditioning,
            "target_representation": target_representation,
            "training": metadata,
            "rng_state": {
                "training_generator": generator.get_state(),
                "observation_generator": observation_generator.get_state(),
                "diffusion_generator": diffusion_generator.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": (
                    torch.cuda.get_rng_state(device) if device.type == "cuda" else None
                ),
            },
        }

    diffusion.train()
    final_loss = torch.tensor(float("nan"))
    progress = base._ProgressReporter(
        "CWG-Diff训练", steps, unit="step", persistent=True
    )
    training_loss_history = []
    validation_loss_history = []
    for step in range(start_step + 1, steps + 1):
        modes_this_update = (
            conditioning["modes"]
            if mode_batching == ALL_MODES_BATCHING
            else [
                conditioning["modes"][
                    (step - 1) % len(conditioning["modes"])
                ]
            ]
        )
        if dataset is not None:
            chosen = torch.randint(
                0, len(valid_indices), (batch_size,), generator=generator
            ).tolist()
            batch_c3 = torch.stack(
                [
                    torch.as_tensor(dataset[valid_indices[index]]["c3"])
                    for index in chosen
                ]
            )
        else:
            batch_c3 = fixed_c3
        optimizer.zero_grad()
        mode_losses = []
        for mode in modes_this_update:
            if dataset is None:
                x0 = fixed_x0
                reference, _ = ensure_hpd(batch_c3, epsilon=epsilon)
                with torch.no_grad():
                    condition = _simulate_condition(
                        reference,
                        mode,
                        condition_standardizer,
                        conditioning,
                        observation_generator,
                    )
            else:
                x0, condition = _prepare_training_batch(
                    batch_c3,
                    target_standardizer,
                    epsilon,
                    mode,
                    condition_standardizer,
                    conditioning,
                    observation_generator,
                    device,
                )
            timesteps = torch.randint(
                0,
                diffusion.timesteps,
                (x0.shape[0],),
                generator=diffusion_generator,
                device=device,
            )
            noise = torch.randn(
                x0.shape,
                generator=diffusion_generator,
                device=device,
                dtype=x0.dtype,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=mixed_precision,
            ):
                xt = diffusion.q_sample(x0, timesteps, noise)
                prediction = diffusion.model(xt, timesteps, condition)
                target = diffusion.velocity_target(x0, timesteps, noise)
                v_prediction_loss = F.mse_loss(prediction, target)
            mode_losses.append(
                _backward_scaled_mode_loss(
                    v_prediction_loss, len(modes_this_update), scaler
                )
            )
        final_loss = torch.stack(mode_losses).mean()
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
        should_log = step % log_every == 0 or step == steps
        should_validate = validation_enabled and (
            step % validation_interval == 0 or step == steps
        )
        should_checkpoint = bool(checkpoint_every and step % checkpoint_every == 0)
        if should_log or should_validate or should_checkpoint:
            loss_value = float(final_loss.detach().cpu())
            last_v_prediction_loss = loss_value
        if should_log:
            mode_label = (
                "all" if mode_batching == ALL_MODES_BATCHING else modes_this_update[0]
            )
            details = (
                f"mode={mode_label} | mode_batches={len(modes_this_update)}"
                f" | loss={loss_value:.6f}"
                f" | v_mse={last_v_prediction_loss:.6f}"
            )
            progress.update(step, details=details)
            training_loss_history.append((step, loss_value))
        if should_validate:
            validation_x0, validation_condition, validation_t, validation_noise = (
                validation_fixed[:4]
            )
            last_validation_loss = _validation_loss(
                diffusion,
                validation_x0,
                validation_condition,
                validation_t,
                validation_noise,
                validation_batch_size,
                device,
                mixed_precision,
                validation_prediction_target,
            )
            validation_loss_history.append((step, last_validation_loss))
            progress.message(
                f"[CWG-Diff验证] step={step}/{steps}"
                f" | val_loss={last_validation_loss:.6f}"
                f" | 有效patch={validation_x0.shape[0]}"
            )
            if last_validation_loss < best_validation_loss:
                best_validation_loss = last_validation_loss
                best_step = step
                temporary = run.best_checkpoint.with_name(
                    f".{run.best_checkpoint.name}.tmp"
                )
                try:
                    torch.save(
                        checkpoint_state(step, final_loss, last_validation_loss),
                        temporary,
                    )
                    temporary.replace(run.best_checkpoint)
                finally:
                    temporary.unlink(missing_ok=True)
                progress.message(
                    f"[CWG-Diff最佳] step={step} | 已保存 {run.best_checkpoint}"
                )
        if should_checkpoint:
            periodic = run.periodic_checkpoint(step)
            torch.save(
                checkpoint_state(step, final_loss, last_validation_loss), periodic
            )
            progress.message(f"[CWG-Diff检查点] 已保存 {periodic}")

    torch.save(
        checkpoint_state(steps, final_loss, last_validation_loss),
        run.final_checkpoint,
    )
    if validation_enabled:
        if best_step is None:
            raise RuntimeError("CWG-Diff validation did not produce a best model")
        # Publish the validation-selected weights, not the last step: the final
        # step can be worse than the best one, and downstream evaluation must
        # use the same checkpoint the selection protocol implies.
        publish_latest_checkpoint(run, run.best_checkpoint)
    else:
        publish_latest_checkpoint(run, run.final_checkpoint)
    history_path, curve_path = save_loss_artifacts(
        run.directory, training_loss_history, validation_loss_history
    )
    progress.message(f"[CWG-Diff损失曲线] 已保存 {curve_path}")
    progress.message(f"[CWG-Diff损失数据] 已保存 {history_path}")
    return checkpoint_path

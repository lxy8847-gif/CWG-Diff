"""CWG-Diff reconstruction and fixed-patch evaluation."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from cwg_diff import support as base
from cwg_diff.checkpointing import SHANGHAI_TIME_ZONE
from cwg_diff.operator_conditioning import DATA_CHANNELS, ENCODING_VERSION
from cwg_diff.experiment_runs import (
    create_experiment_run,
    publish_latest_experiment,
)
from cwg_diff.geometry.hpd import chunked_eigvalsh
from cwg_diff.inference.cond_sampler import (
    OperatorConditionedV3GuidedSampler,
)
from cwg_diff.inference.riemann_prox import RiemannianProxOptions
from cwg_diff.metrics.polsar_metrics import (
    airm_mean_distance,
    cw_nll,
    empirical_interval_metrics,
    log_amplitude_psnr,
    log_amplitude_ssim,
    mean_wishart_distance,
    nmse,
    phase_mae,
)
from cwg_diff.outputs import save_ensemble
from cwg_diff.physics.wishart import simulate_wishart_observation
from cwg_diff.scale_shape import SCALE_SHAPE_CONDITION_VERSION, SCALE_SHAPE_TARGET_VERSION
from cwg_diff.visualization.pauli_rgb import save_pauli_visualizations


from .core import (
    LOG_C3_TARGET_VERSION,
    PREDICTION_TYPE,
    _build_diffusion,
    _condition_standardizer_for_mode,
    _condition_standardizer_from_state,
    _model_family,
    _target_standardizer_from_state,
)


def read_pair(config):
    """Load a NISAR Frequency A pair. Never synthesize missing measured data."""
    path = Path(config["pairs"]) / f"{config['patch_index']:04d}.pt"
    return torch.load(path, map_location="cpu", weights_only=True)


def reconstruct(config: dict[str, Any]) -> Path:
    """Reconstruct a C3 ensemble with CWG-Diff and Riemannian Prox."""
    requested_device = str(config.get("device", "auto"))
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested_device == "auto"
        else torch.device(requested_device)
    )
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    if device.type == "cuda" and os.environ.get("WR_POLSAR_ENABLE_CUDNN") != "1":
        # Keep evaluation usable in the conda ``sar`` environment when its
        # cuDNN sublibrary is mismatched with the installed PyTorch build.
        torch.backends.cudnn.enabled = False
    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    target_representation = dict(
        checkpoint.get(
            "target_representation",
            {
                "version": LOG_C3_TARGET_VERSION,
                "data_channels": DATA_CHANNELS,
            },
        )
    )
    diffusion = _build_diffusion(
        checkpoint["model_config"], checkpoint["diffusion_config"]
    )
    if int(checkpoint["model_config"]["data_channels"]) != int(
        target_representation["data_channels"]
    ):
        raise ValueError(
            "checkpoint data channels do not match its target representation"
        )
    diffusion.model.load_state_dict(checkpoint["model"])
    diffusion.to(device)
    diffusion.eval()
    target_standardizer = _target_standardizer_from_state(
        checkpoint["standardizer"]
    )
    metric_protocol = base._validated_metric_protocol(config, checkpoint)
    conditioning = checkpoint.get("conditioning")
    if not isinstance(conditioning, dict) or conditioning.get(
        "encoding_version"
    ) not in {ENCODING_VERSION, SCALE_SHAPE_CONDITION_VERSION}:
        raise ValueError("checkpoint lacks valid CWG-Diff metadata")
    expected_condition_version = (
        SCALE_SHAPE_CONDITION_VERSION
        if target_representation["version"] == SCALE_SHAPE_TARGET_VERSION
        else ENCODING_VERSION
    )
    if conditioning["encoding_version"] != expected_condition_version:
        raise ValueError(
            "checkpoint target and condition representations are incompatible"
        )
    condition_standardizer = _condition_standardizer_from_state(
        checkpoint["condition_standardizer"], conditioning
    )

    pair = None
    if config.get("observation_source") == "measured_gcov":
        pair = read_pair(config)
        reference = pair["reference"]
        reference_info = {"patch_index": config["patch_index"], "reference_format": "GCOV"}
    else:
        reference, reference_info = base._reference_from_config(config)
    reference = reference.to(device)
    mode = str(config.get("mode", "custom"))
    condition_standardizer = _condition_standardizer_for_mode(
        condition_standardizer, mode
    )
    operator = base.operator_from_config(config).to(device)
    measurement_dimension = operator.shape[0]
    if "Rn" in config:
        noise_covariance = base._complex_matrix(config["Rn"], "Rn").to(
            device=device, dtype=reference.dtype
        )
    else:
        noise_covariance = float(config.get("noise_power", 0.0)) * torch.eye(
            measurement_dimension, dtype=reference.dtype, device=device
        )
    num_looks = int(config["num_looks"])
    observation_y_dir = config.get("observation_y_dir")
    if pair is not None:
        observation = pair["observations"][mode].to(reference)
    elif observation_y_dir:
        # Shared observation for paired comparisons: reuse an exported Y so two
        # methods are scored on the exact same finite-look draw.  ``{mode}`` and
        # ``{mode_tag}`` let one suite config serve several polarization modes.
        mode_tag = str(mode).lower().replace("-", "_").replace("/", "_")
        resolved = (
            str(observation_y_dir)
            .replace("{mode_tag}", mode_tag)
            .replace("{mode}", str(mode))
        )
        y_path = Path(resolved) / f"patch_{int(config.get('patch_index', 0)):04d}.pt"
        if not y_path.is_file():
            raise FileNotFoundError(f"missing shared observation: {y_path}")
        observation = torch.load(
            y_path, map_location=device, weights_only=True
        ).to(device=device, dtype=reference.dtype)
    else:
        observation = simulate_wishart_observation(
            reference,
            operator,
            noise_covariance,
            num_looks=num_looks,
            generator=torch.Generator(device=device).manual_seed(
                int(config.get("observation_seed", 0))
            ),
        )
    sampler = OperatorConditionedV3GuidedSampler(
        diffusion,
        target_standardizer,
        condition_standardizer,
        eta=float(config["eta"]),
        prox_options=RiemannianProxOptions(**config.get("prox", {})),
        prediction_clip=config.get("prediction_clip"),
        use_prox=bool(config.get("use_prox", True)),
        use_observation_condition=bool(
            conditioning.get("observation_condition_enabled", True)
        ),
    )
    seeds = [int(seed) for seed in config["seeds"]]
    ensemble = sampler.sample(
        observation,
        operator,
        noise_covariance,
        enl=float(config["enl"]),
        num_samples=int(config["num_samples"]),
        seeds=seeds,
        show_progress="input_c3" in config,
    )
    output = Path(config["output"])
    save_ensemble(
        output,
        ensemble,
        observation,
        {
            "mode": mode,
            "B": operator,
            "Rn": noise_covariance,
            "enl": float(config["enl"]),
            "num_looks": num_looks,
            "observation_source": config.get("observation_source", "wishart_from_c3"),
            "seeds": seeds,
            "device": str(device),
            "prediction_clip": sampler.prediction_clip,
            "prediction_type": PREDICTION_TYPE,
            "use_prox": bool(config.get("use_prox", True)),
            "observation_condition_enabled": bool(
                conditioning.get("observation_condition_enabled", True)
            ),
            "sampling_diagnostics": sampler.last_sampling_diagnostics,
            "model_family": _model_family(target_representation),
            "conditioning": conditioning,
            "target_representation": target_representation,
            **reference_info,
        },
    )
    coverage, width = empirical_interval_metrics(ensemble.samples, reference)
    ranges = metric_protocol["log_amplitude_ranges_db"]
    thresholds = metric_protocol["phase_amplitude_thresholds"]
    hpd_epsilon = metric_protocol["hpd_epsilon"]
    log_epsilon = metric_protocol["log_amplitude_epsilon"]
    reference_energy = reference.abs().square().sum()
    output_energy = ensemble.mean.abs().square().sum()
    metrics = {
        "NMSE": float(nmse(ensemble.mean, reference)),
        "PSNR": float(
            log_amplitude_psnr(
                ensemble.mean, reference, ranges, epsilon=log_epsilon
            )
        ),
        "SSIM": float(
            log_amplitude_ssim(
                ensemble.mean, reference, ranges, epsilon=log_epsilon
            )
        ),
        "Phase-MAE": float(
            phase_mae(ensemble.mean, reference, thresholds)
        ),
        "AIRM-MD": float(
            airm_mean_distance(
                ensemble.mean, reference, epsilon=hpd_epsilon
            )
        ),
        "Mean-Wd": float(
            mean_wishart_distance(
                ensemble.mean, reference, epsilon=hpd_epsilon
            )
        ),
        "CW-NLL": float(
            cw_nll(
                ensemble.mean,
                observation,
                operator,
                noise_covariance,
                float(config["enl"]),
            )
        ),
        "PICP": float(coverage),
        "MPIW": float(width),
        "Output-Energy-Ratio": float(output_energy / reference_energy),
        "Output-Max-Abs": float(ensemble.mean.abs().amax()),
        "Reference-Max-Abs": float(reference.abs().amax()),
        "Output-Max-Eigenvalue": float(
            chunked_eigvalsh(ensemble.mean).amax()
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    save_pauli_visualizations(output, reference, ensemble.mean)
    return output


def evaluate(
    config: dict[str, Any]
) -> Path:
    """Run CWG-Diff over configured modes and patches."""
    from cwg_diff.quality_filter import ReferenceSNRFilter

    common = dict(config.get("common", {}))
    if "metric_protocol" in config:
        common["metric_protocol"] = dict(config["metric_protocol"])
    experiments = list(config.get("experiments", []))
    patch_indices = [int(value) for value in config.get("patch_indices", [])]
    if not experiments or not patch_indices:
        raise ValueError("experiments and patch_indices must be nonempty")
    output_root = Path(config["output_root"])
    stable_summary = Path(config["summary"])
    run_paths = create_experiment_run(
        output_root,
        stable_summary,
        started_at=datetime.now(SHANGHAI_TIME_ZONE),
    )
    dataset_label = base._dataset_label(config, common)
    quality_filter = ReferenceSNRFilter.from_config(
        config, run_paths.directory / "quality_filter.json"
    )
    checkpoint_metadata = torch.load(
        common["checkpoint"], map_location="cpu", weights_only=True
    )
    target_representation = dict(
        checkpoint_metadata.get(
            "target_representation",
            {
                "version": LOG_C3_TARGET_VERSION,
                "data_channels": DATA_CHANNELS,
            },
        )
    )
    results = []
    aggregates = {}
    modes = {}
    names = set()
    for experiment in experiments:
        experiment = dict(experiment)
        name = str(experiment.pop("name"))
        if name in names:
            raise ValueError(f"duplicate experiment name: {name}")
        names.add(name)
        metric_rows = []
        for ordinal, patch_index in enumerate(patch_indices, start=1):
            if quality_filter is not None and not quality_filter.accept(patch_index):
                continue
            run = {**common, **experiment, "patch_index": patch_index}
            run["output"] = str(
                run_paths.directory / name / f"patch_{patch_index:04d}"
            )
            output = reconstruct(run)
            metrics = json.loads(
                (output / "metrics.json").read_text(encoding="utf-8")
            )
            base._require_primary_metrics(metrics)
            mode = str(run.get("mode", "custom"))
            metric_rows.append(metrics)
            results.append(
                {
                    "name": f"{name}_patch_{patch_index:04d}",
                    "experiment": name,
                    "patch_index": patch_index,
                    "mode": mode,
                    "output": str(output),
                    "metrics": metrics,
                }
            )
            base._print_patch_metrics(
                dataset_label, mode, ordinal, len(patch_indices), metrics
            )
        modes[name] = str(experiment.get("mode", "custom"))
        if quality_filter is not None and not metric_rows:
            raise ValueError("quality filter excluded all candidate patches; see quality_filter.json")
        aggregates[name] = base._aggregate_metric_rows(metric_rows)
        base._print_mode_summary(modes[name], aggregates[name])
    summary = run_paths.archived_summary
    payload = {
        "dataset": dataset_label,
        "model_family": _model_family(target_representation),
        "prediction_type": PREDICTION_TYPE,
        "target_representation": target_representation,
        "run_id": run_paths.run_id,
        "started_at": run_paths.started_at.isoformat(),
        "run_directory": str(run_paths.directory),
        "experiments": results,
        "aggregates": aggregates,
    }
    if quality_filter is not None:
        payload["quality_filter"] = quality_filter.report()
    summary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    base._write_csv_report(summary.with_suffix(".csv"), aggregates, modes)
    base._write_markdown_report(
        summary.with_suffix(".md"), dataset_label, aggregates, modes
    )
    publish_latest_experiment(run_paths)
    return stable_summary

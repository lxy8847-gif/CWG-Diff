"""Data access, training statistics and evaluation reports."""

from __future__ import annotations

import csv
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, TextIO

import torch

from cwg_diff.data.airsar_stokes import AIRSARCompressedStokesScene
from cwg_diff.data.c3_dataset import load_c3
from cwg_diff.data.real_patch_dataset import C3WindowScene, RealC3PatchDataset
from cwg_diff.data.scene_manifest import read_manifest
from cwg_diff.data.spatial_split import PatchRegion, split_row_regions
from cwg_diff.data.uavsar_mlc import UAVSARMLCScene
from cwg_diff.geometry.hermitian import hermitian_to_channels
from cwg_diff.geometry.hpd import ensure_hpd, matrix_log_hpd
from cwg_diff.geometry.normalization import ChannelStandardizer
from cwg_diff.metrics.polsar_metrics import log_amplitude_images
from cwg_diff.physics.observation import preset_operator


PRIMARY_METRICS = (
    "NMSE",
    "PSNR",
    "SSIM",
    "Phase-MAE",
    "AIRM-MD",
    "Mean-Wd",
    "CW-NLL",
)


@contextmanager
def _temporary_torch_threads(max_threads: int):
    """Temporarily cap CPU threads for batches of tiny 3x3 eigendecompositions."""
    if (
        isinstance(max_threads, bool)
        or not isinstance(max_threads, int)
        or max_threads < 1
    ):
        raise ValueError("preprocessing_threads must be a positive integer")
    previous = torch.get_num_threads()
    active = min(previous, max_threads)
    if active != previous:
        torch.set_num_threads(active)
    try:
        yield active
    finally:
        if active != previous:
            torch.set_num_threads(previous)


def _format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "--:--:--"
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class _ProgressReporter:
    def __init__(
        self,
        label: str,
        total: int,
        unit: str,
        stream: TextIO | None = None,
        clock: Callable[[], float] = time.monotonic,
        persistent: bool = False,
    ):
        if total < 1:
            raise ValueError("progress total must be positive")
        self.label = label
        self.total = total
        self.unit = unit
        self.stream = sys.stdout if stream is None else stream
        self.clock = clock
        self.started_at = clock()
        self._interactive = bool(self.stream.isatty())
        self._persistent = persistent
        self._line_active = False

    def update(self, current: int, details: str = "") -> None:
        current = min(max(int(current), 0), self.total)
        elapsed = max(0.0, self.clock() - self.started_at)
        rate = current / elapsed if current > 0 and elapsed > 0 else None
        eta = (self.total - current) / rate if rate is not None and rate > 0 else None
        percentage = 100.0 * current / self.total
        line = f"[{self.label}] {current}/{self.total} ({percentage:.2f}%)"
        if details:
            line += f" | {details}"
        rate_text = (
            f"{rate:.2f} {self.unit}/s" if rate is not None else f"-- {self.unit}/s"
        )
        line += (
            f" | {rate_text}"
            f" | 已用时={_format_duration(elapsed)}"
            f" | ETA={_format_duration(eta)}"
        )
        if self._interactive and not self._persistent:
            print(f"\r{line}", end="", file=self.stream, flush=True)
            self._line_active = True
        else:
            print(line, file=self.stream, flush=True)

    def message(self, message: str) -> None:
        if self._interactive and self._line_active:
            print(file=self.stream, flush=True)
            self._line_active = False
        print(message, file=self.stream, flush=True)

    def finish(self, details: str = "") -> None:
        self.update(self.total, details=details)
        if self._interactive and self._line_active:
            print(file=self.stream, flush=True)
            self._line_active = False


def _complex_matrix(value: Any, name: str) -> torch.Tensor:
    if not isinstance(value, dict) or "real" not in value:
        raise ValueError(f"{name} must contain real and optional imag arrays")
    real = torch.as_tensor(value["real"], dtype=torch.float32)
    imag = torch.as_tensor(value.get("imag", torch.zeros_like(real)), dtype=torch.float32)
    if real.shape != imag.shape or real.ndim != 2:
        raise ValueError(f"{name}.real and {name}.imag must be equal-sized matrices")
    return torch.complex(real, imag)


def operator_from_config(config: dict[str, Any]) -> torch.Tensor:
    """Resolve either a named mode preset or an explicit complex B matrix."""
    if "B" not in config:
        return preset_operator(str(config["mode"]))
    operator = _complex_matrix(config["B"], "B")
    if operator.ndim != 2 or operator.shape[1] != 3:
        raise ValueError("B must have shape [m,3]")
    return operator


def _manifest_scene_paths(data_config: dict[str, Any]) -> list[Path]:
    manifest = Path(data_config["manifest"])
    root = Path(data_config.get("root", manifest.parent.parent))
    paths = [
        Path(entry) if Path(entry).is_absolute() else root / entry
        for entry in read_manifest(manifest)
    ]
    if not paths:
        raise ValueError(f"real-data manifest is empty: {manifest}")
    return paths


def _real_scenes(data_config: dict[str, Any]) -> list[C3WindowScene]:
    data_format = str(data_config["format"]).lower()
    paths = _manifest_scene_paths(data_config)
    if data_format == "uavsar_mlc":
        return [UAVSARMLCScene(path) for path in paths]
    if data_format == "airsar_stokes":
        band = str(data_config.get("band", "l")).lower()
        scenes: list[C3WindowScene] = []
        for path in paths:
            if path.is_dir():
                matches = sorted(path.glob(f"*_{band}.dat"))
                if len(matches) != 1:
                    raise ValueError(
                        f"expected one AIRSAR {band.upper()}-band .dat in {path}, "
                        f"found {len(matches)}"
                    )
                path = matches[0]
            scenes.append(AIRSARCompressedStokesScene(path))
        return scenes
    raise ValueError(f"unsupported real-data format: {data_format}")


def _optional_patch_cap(config: dict[str, Any]) -> int | None:
    value = config.get("max_patches_per_scene")
    return int(value) if value is not None else None


def _explicit_patch_regions(
    data_config: dict[str, Any], scenes: list[C3WindowScene]
) -> list[PatchRegion] | None:
    region_config = data_config.get("region")
    if region_config is None:
        return None
    if len(scenes) != 1:
        raise ValueError("input.region requires a manifest with exactly one scene")
    if not isinstance(region_config, dict):
        raise ValueError("input.region must be a mapping")

    coordinate_keys = ("row_start", "row_end", "col_start", "col_end")
    missing = [key for key in coordinate_keys if key not in region_config]
    if missing:
        raise ValueError(f"input.region is missing coordinates: {', '.join(missing)}")
    unexpected = set(region_config) - {*coordinate_keys, "role"}
    if unexpected:
        raise ValueError(
            "input.region has unsupported fields: " + ", ".join(sorted(unexpected))
        )
    coordinates = []
    for key in coordinate_keys:
        value = region_config[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"input.region.{key} must be an integer")
        coordinates.append(value)
    role = region_config.get("role", "validation")
    if not isinstance(role, str) or not role:
        raise ValueError("input.region.role must be a nonempty string")
    return [PatchRegion(*coordinates, role)]


def _independent_validation_datasets(
    data_config: dict[str, Any],
    validation_config: dict[str, Any],
    seed: int,
) -> tuple[RealC3PatchDataset, RealC3PatchDataset, dict[str, Any]]:
    """Train on one manifest and validate on a disjoint held-out manifest.

    Used by the 10/2/3 scene split: the training scenes are taken whole (no
    in-scene 80/20 carve-out) and the validation scenes come from
    ``validation.manifest``.  Normalization statistics are still fitted from the
    training dataset only, because they are computed from ``dataset`` and
    ``conditioning.statistics_manifest`` downstream.
    """
    if not validation_config.get("manifest"):
        raise ValueError("validation.manifest is required for independent validation")
    validation_manifest = str(validation_config["manifest"])
    if validation_manifest == str(data_config["manifest"]):
        raise ValueError(
            "validation.manifest must differ from data.manifest, otherwise the "
            "validation scenes leak into training"
        )
    for key in ("format", "root", "hpd_epsilon"):
        if key in validation_config and validation_config[key] != data_config.get(key):
            raise ValueError(
                f"validation.{key} may not override data.{key} for independent "
                "validation"
            )

    train_dataset = _real_patch_dataset(data_config, seed)

    validation_seed = validation_config.get("seed")
    if isinstance(validation_seed, bool) or not isinstance(validation_seed, int):
        raise ValueError("validation.seed must be an integer")
    validation_data_config = {
        key: value
        for key, value in data_config.items()
        if key not in {"spatial_split", "max_patches_per_scene"}
    }
    validation_data_config.update(
        {
            "manifest": validation_manifest,
            "patch_size": int(
                validation_config.get("patch_size", data_config["patch_size"])
            ),
            "stride": int(
                validation_config.get(
                    "stride",
                    data_config.get("stride", data_config["patch_size"]),
                )
            ),
        }
    )
    if validation_config.get("max_patches_per_scene") is not None:
        validation_data_config["max_patches_per_scene"] = int(
            validation_config["max_patches_per_scene"]
        )
    if validation_config.get("patch_list"):
        # Use the same fixed coordinates as the evaluation suites so the
        # in-training validation set is exactly 32 + 32 patches, not a random
        # sample that may drop invalid windows.
        validation_data_config["patch_list"] = str(validation_config["patch_list"])
    validation_dataset = _real_patch_dataset(validation_data_config, validation_seed)

    train_scenes = set(train_dataset.candidate_counts_by_scene)
    validation_scenes = set(validation_dataset.candidate_counts_by_scene)
    overlap = train_scenes & validation_scenes
    if overlap:
        raise ValueError(
            "training and validation manifests share scenes: "
            + ", ".join(sorted(overlap))
        )

    metadata = {
        "scheme": "independent_scenes",
        "train_manifest": str(data_config["manifest"]),
        "validation_manifest": validation_manifest,
        "train_scenes": sorted(train_scenes),
        "validation_scenes": sorted(validation_scenes),
        "train_candidates": len(train_dataset),
        "validation_candidates": len(validation_dataset),
    }
    return train_dataset, validation_dataset, metadata


def _real_patch_dataset(data_config: dict[str, Any], seed: int) -> RealC3PatchDataset:
    data_format = str(data_config.get("format", "")).lower()
    scenes = _real_scenes(data_config)
    patch_list = data_config.get("patch_list")
    if patch_list:
        from cwg_diff.data.eval_patches import load_patch_set

        patch_set = load_patch_set(patch_list)
        patch_size = int(data_config["patch_size"])
        if int(patch_set.get("patch_size", patch_size)) != patch_size:
            raise ValueError(
                f"patch_list {patch_list} was built for patch_size "
                f"{patch_set['patch_size']}, config asks for {patch_size}"
            )
        index_by_scene = {scene.scene_id: i for i, scene in enumerate(scenes)}
        positions: list[tuple[int, int, int]] = []
        for entry in patch_set["scenes"]:
            scene_id = str(entry["scene_id"])
            if scene_id not in index_by_scene:
                raise ValueError(
                    f"patch_list {patch_list} references scene {scene_id!r} "
                    "which is not in the configured manifest"
                )
            for row, col in entry["patches"]:
                positions.append((index_by_scene[scene_id], int(row), int(col)))
        return RealC3PatchDataset(
            scenes,
            patch_size=patch_size,
            positions=positions,
            selection_seed=seed,
        )
    return RealC3PatchDataset(
        scenes,
        patch_size=int(data_config["patch_size"]),
        stride=int(data_config.get("stride", data_config["patch_size"])),
        max_patches_per_scene=_optional_patch_cap(data_config),
        selection_seed=seed,
        regions=_explicit_patch_regions(data_config, scenes),
    )


def _region_bounds(region: PatchRegion) -> list[int]:
    return [region.row_start, region.row_end, region.col_start, region.col_end]


def _spatial_train_validation_datasets(
    data_config: dict[str, Any],
    validation_config: dict[str, Any],
    seed: int,
) -> tuple[RealC3PatchDataset, RealC3PatchDataset, dict[str, Any]]:
    data_format = str(data_config["format"]).lower()
    if data_format != "uavsar_mlc":
        raise ValueError("spatial train/validation requires data.format uavsar_mlc")

    spatial_split = data_config.get("spatial_split")
    if not isinstance(spatial_split, dict):
        raise ValueError("data.spatial_split is required")
    if spatial_split.get("axis") != "row":
        raise ValueError("data.spatial_split.axis must be row")

    for key in ("format", "manifest", "root", "hpd_epsilon", "spatial_split"):
        if key in validation_config:
            raise ValueError(f"validation.{key} may not override data.{key}")
    validation_seed = validation_config.get("seed")
    if isinstance(validation_seed, bool) or not isinstance(validation_seed, int):
        raise ValueError("validation.seed must be an integer")

    train_fraction = spatial_split["train_fraction"]
    guard_pixels = spatial_split["guard_pixels"]
    train_patch_size = int(data_config["patch_size"])
    validation_patch_size = int(validation_config.get("patch_size", train_patch_size))
    validation_stride = int(
        validation_config.get("stride", data_config.get("stride", train_patch_size))
    )
    validation_data_config = {**data_config, **validation_config}
    scenes = _real_scenes(data_config)
    region_pairs = [
        split_row_regions(scene.shape, train_fraction, guard_pixels, train_patch_size)
        for scene in scenes
    ]
    train_regions = [pair[0] for pair in region_pairs]
    validation_regions = [pair[1] for pair in region_pairs]

    train_dataset = RealC3PatchDataset(
        scenes,
        patch_size=train_patch_size,
        stride=int(data_config.get("stride", train_patch_size)),
        max_patches_per_scene=_optional_patch_cap(data_config),
        selection_seed=seed,
        regions=train_regions,
    )
    validation_dataset = RealC3PatchDataset(
        scenes,
        patch_size=validation_patch_size,
        stride=validation_stride,
        max_patches_per_scene=_optional_patch_cap(validation_data_config),
        selection_seed=validation_seed,
        regions=validation_regions,
    )
    metadata = {
        "axis": "row",
        "train_fraction": train_fraction,
        "guard_pixels": guard_pixels,
        "manifest": str(data_config["manifest"]),
        "scenes": {
            scene.scene_id: {
                "source_path": train_dataset.scene_source_paths_by_id[scene.scene_id],
                "shape": list(scene.shape),
                "train_region": _region_bounds(train_region),
                "validation_region": _region_bounds(validation_region),
                "train_candidates": train_dataset.candidate_counts_by_scene[scene.scene_id],
                "validation_candidates": validation_dataset.candidate_counts_by_scene[
                    scene.scene_id
                ],
            }
            for scene, train_region, validation_region in zip(
                scenes, train_regions, validation_regions
            )
        },
    }
    return train_dataset, validation_dataset, metadata


def _hpd_channels(c3: torch.Tensor, epsilon: float) -> torch.Tensor:
    c3, _ = ensure_hpd(c3, epsilon=epsilon)
    return hermitian_to_channels(matrix_log_hpd(c3, epsilon=epsilon))


class _MetricProtocolAccumulator:
    """Collect evaluation constants from training C3 pixels only."""

    def __init__(
        self,
        source_split: str,
        hpd_epsilon: float,
        expected_updates: int,
        phase_sample_budget: int = 262_144,
    ):
        if expected_updates < 1:
            raise ValueError("metric protocol requires at least one expected update")
        self.source_split = source_split
        self.hpd_epsilon = float(hpd_epsilon)
        self.log_amplitude_epsilon = 1e-8
        self.samples_per_update = max(1, phase_sample_budget // expected_updates)
        self.minimum = torch.full((6,), float("inf"), dtype=torch.float64)
        self.maximum = torch.full((6,), -float("inf"), dtype=torch.float64)
        self.phase_samples: list[torch.Tensor] = []

    def update(self, c3: torch.Tensor) -> None:
        images = log_amplitude_images(
            c3, epsilon=self.log_amplitude_epsilon
        ).to(torch.float64)
        self.minimum = torch.minimum(
            self.minimum, images.amin(dim=(0, 2, 3)).cpu()
        )
        self.maximum = torch.maximum(
            self.maximum, images.amax(dim=(0, 2, 3)).cpu()
        )
        magnitudes = torch.stack(
            (c3[..., 0, 1].abs(), c3[..., 0, 2].abs(), c3[..., 1, 2].abs()),
            dim=-1,
        ).reshape(-1, 3)
        if magnitudes.shape[0] > self.samples_per_update:
            indices = torch.linspace(
                0,
                magnitudes.shape[0] - 1,
                self.samples_per_update,
                device=magnitudes.device,
            ).round().long()
            magnitudes = magnitudes[indices]
        self.phase_samples.append(magnitudes.detach().to(torch.float64).cpu())

    def finalize(self) -> dict[str, Any]:
        if not self.phase_samples or not torch.isfinite(self.minimum).all():
            raise ValueError("metric protocol received no valid training pixels")
        ranges = (self.maximum - self.minimum).clamp_min(1e-6)
        phase_values = torch.cat(self.phase_samples, dim=0)
        thresholds = torch.quantile(phase_values, 0.05, dim=0)
        return {
            "source_split": self.source_split,
            "hpd_epsilon": self.hpd_epsilon,
            "log_amplitude_epsilon": self.log_amplitude_epsilon,
            "log_amplitude_ranges_db": ranges.tolist(),
            "phase_amplitude_thresholds": thresholds.tolist(),
            "phase_threshold_quantile": 0.05,
        }


def _fit_real_standardizer_impl(
    dataset: RealC3PatchDataset, source_split: str, epsilon: float
) -> tuple[ChannelStandardizer, list[int], dict[str, Any]]:
    if source_split != "uavsar_train":
        raise ValueError("real-data normalization must be fitted from uavsar_train")
    total = torch.zeros(9, dtype=torch.float64)
    squared = torch.zeros(9, dtype=torch.float64)
    pixel_count = 0
    valid_indices = []
    metric_protocol = _MetricProtocolAccumulator(
        source_split, epsilon, expected_updates=len(dataset)
    )
    progress = _ProgressReporter("预处理", len(dataset), unit="patch")
    progress_interval = max(1, len(dataset) // 40)
    for index in range(len(dataset)):
        sample = dataset[index]
        if bool(torch.as_tensor(sample["valid_mask"]).all()):
            c3, _ = ensure_hpd(
                torch.as_tensor(sample["c3"]).unsqueeze(0), epsilon=epsilon
            )
            channels = hermitian_to_channels(matrix_log_hpd(c3, epsilon=epsilon))
            metric_protocol.update(c3)
            channels = channels.to(torch.float64)
            total += channels.sum(dim=(0, 2, 3))
            squared += channels.square().sum(dim=(0, 2, 3))
            pixel_count += channels.shape[0] * channels.shape[2] * channels.shape[3]
            valid_indices.append(index)
        processed = index + 1
        if (
            processed == 1
            or processed % progress_interval == 0
            or processed == len(dataset)
        ):
            progress.update(processed, details=f"有效patch={len(valid_indices)}")
    if pixel_count == 0:
        raise ValueError("no fully valid HPD patches were found in the training manifest")
    elapsed = progress.clock() - progress.started_at
    progress.message(
        f"[预处理完成] 有效patch={len(valid_indices)}/{len(dataset)}"
        f" | 已用时={_format_duration(elapsed)}"
    )
    mean = total / pixel_count
    variance = (squared / pixel_count - mean.square()).clamp_min(0.0)
    return (
        ChannelStandardizer(
            mean=mean.float().view(1, 9, 1, 1),
            std=variance.sqrt().float().clamp_min(1e-6).view(1, 9, 1, 1),
            source_split=source_split,
        ),
        valid_indices,
        metric_protocol.finalize(),
    )


def _fit_real_standardizer(
    dataset: RealC3PatchDataset,
    source_split: str,
    epsilon: float,
    preprocessing_threads: int = 1,
) -> tuple[ChannelStandardizer, list[int], dict[str, Any]]:
    with _temporary_torch_threads(preprocessing_threads):
        return _fit_real_standardizer_impl(dataset, source_split, epsilon)


def _select_reference(c3: torch.Tensor, index: int, crop_size: int | None) -> torch.Tensor:
    if not 0 <= index < c3.shape[0]:
        raise IndexError(f"sample_index {index} is outside dataset of size {c3.shape[0]}")
    reference = c3[index : index + 1]
    if crop_size is not None:
        if crop_size < 1 or crop_size > min(reference.shape[1:3]):
            raise ValueError("crop_size must fit inside the selected C3 image")
        reference = reference[:, :crop_size, :crop_size]
    return reference


def _reference_from_config(
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, Any]]:
    if "input" not in config:
        reference = _select_reference(
            load_c3(config["input_c3"], layout=config.get("layout")),
            int(config.get("sample_index", 0)),
            int(config["crop_size"]) if config.get("crop_size") is not None else None,
        )
        return reference, {"reference_c3": str(config["input_c3"])}
    input_config = dict(config["input"])
    dataset = _real_patch_dataset(
        input_config, int(config.get("patch_selection_seed", 0))
    )
    index = int(config.get("patch_index", 0))
    if not 0 <= index < len(dataset):
        raise IndexError(f"patch_index {index} is outside dataset of size {len(dataset)}")
    sample = dataset[index]
    valid = torch.as_tensor(sample["valid_mask"])
    if not bool(valid.all()):
        raise ValueError("selected real-data reference patch contains invalid pixels")
    reference, _ = ensure_hpd(
        torch.as_tensor(sample["c3"]).unsqueeze(0),
        epsilon=float(input_config.get("hpd_epsilon", 1e-6)),
    )
    # ``manifest`` is used by scene lists (UAVSAR/AIRSAR) while the NISAR patch
    # store is addressed by ``path``; accept either for provenance recording.
    source = input_config.get("manifest", input_config.get("path"))
    return reference, {
        "reference_format": input_config["format"],
        "reference_manifest": str(source),
        "reference_scene": sample["scene_id"],
        "reference_row": int(sample["row"]),
        "reference_col": int(sample["col"]),
        "patch_index": index,
    }


def _validated_metric_protocol(
    config: dict[str, Any], checkpoint: dict[str, Any]
) -> dict[str, Any]:
    raw = config.get("metric_protocol", checkpoint.get("metric_protocol"))
    if not isinstance(raw, dict):
        raise ValueError(
            "metric_protocol is missing; train a new checkpoint or provide fixed "
            "training-derived metric constants in the experiment config"
        )
    protocol = dict(raw)
    ranges = protocol.get("log_amplitude_ranges_db")
    thresholds = protocol.get("phase_amplitude_thresholds")
    if (
        not isinstance(ranges, (list, tuple))
        or len(ranges) != 6
        or any(not math.isfinite(float(value)) or float(value) <= 0 for value in ranges)
    ):
        raise ValueError("metric_protocol.log_amplitude_ranges_db must have six positive values")
    if (
        not isinstance(thresholds, (list, tuple))
        or len(thresholds) != 3
        or any(not math.isfinite(float(value)) or float(value) < 0 for value in thresholds)
    ):
        raise ValueError(
            "metric_protocol.phase_amplitude_thresholds must have three nonnegative values"
        )
    for key in ("hpd_epsilon", "log_amplitude_epsilon"):
        value = float(protocol.get(key, 0.0))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"metric_protocol.{key} must be finite and positive")
        protocol[key] = value
    protocol["log_amplitude_ranges_db"] = [float(value) for value in ranges]
    protocol["phase_amplitude_thresholds"] = [float(value) for value in thresholds]
    return protocol



def _aggregate_metric_rows(
    metric_rows: list[dict[str, float]],
) -> dict[str, dict[str, float | int]]:
    if not metric_rows:
        raise ValueError("cannot aggregate an empty metric group")
    expected = set(metric_rows[0])
    if any(set(row) != expected for row in metric_rows[1:]):
        raise ValueError("all patches in a mode must report the same metric keys")
    aggregate: dict[str, dict[str, float | int]] = {}
    for metric in metric_rows[0]:
        values = [float(row[metric]) for row in metric_rows]
        if metric == "Phase-MAE":
            # Only the phase metric may be legitimately undefined (fully dark
            # patches with no pixel above the amplitude gate).
            finite = [value for value in values if math.isfinite(value)]
            if not finite:
                aggregate[metric] = {
                    "mean": float("nan"),
                    "std": float("nan"),
                    "count": 0,
                }
                continue
            mean = sum(finite) / len(finite)
            variance = sum((value - mean) ** 2 for value in finite) / len(finite)
            aggregate[metric] = {
                "mean": mean,
                "std": variance**0.5,
                "count": len(finite),
            }
            continue
        bad = [index for index, value in enumerate(values) if not math.isfinite(value)]
        if bad:
            raise ValueError(
                f"metric {metric!r} has non-finite values at rows {bad[:5]}; "
                "only Phase-MAE may be undefined"
            )
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        aggregate[metric] = {
            "mean": mean,
            "std": variance**0.5,
            "count": len(values),
        }
    return aggregate


def _dataset_label(config: dict[str, Any], common: dict[str, Any]) -> str:
    if config.get("dataset_name"):
        return str(config["dataset_name"])
    input_config = common.get("input", {})
    data_format = str(input_config.get("format", "")).lower()
    if data_format == "uavsar_mlc":
        return "UAVSAR"
    if data_format == "airsar_stokes":
        return "AIRSAR"
    if data_format == "nisar_gcov":
        return "NISAR"
    if data_format == "nisar_gcov_patches":
        return "NISAR"
    return "PolSAR"


def _require_primary_metrics(metrics: dict[str, float]) -> None:
    missing = [metric for metric in PRIMARY_METRICS if metric not in metrics]
    if missing:
        raise ValueError(f"patch metrics are missing required values: {missing}")


def _print_patch_metrics(
    dataset_label: str,
    mode: str,
    ordinal: int,
    total: int,
    metrics: dict[str, float],
) -> None:
    _require_primary_metrics(metrics)
    print(f"[{dataset_label}实验] mode={mode} | patch={ordinal}/{total}", flush=True)
    print(
        f"NMSE={metrics['NMSE']:.4f}"
        f" | PSNR={metrics['PSNR']:.2f}"
        f" | SSIM={metrics['SSIM']:.4f}",
        flush=True,
    )
    phase_text = (
        f"{metrics['Phase-MAE']:.2f}"
        if math.isfinite(float(metrics["Phase-MAE"]))
        else "N/A"
    )
    print(
        f"Phase-MAE={phase_text}°"
        f" | AIRM-MD={metrics['AIRM-MD']:.4f}",
        flush=True,
    )
    print(
        f"Mean-Wd={metrics['Mean-Wd']:.4f}"
        f" | CW-NLL={metrics['CW-NLL']:.4f}",
        flush=True,
    )


def _print_mode_summary(
    mode: str, aggregate: dict[str, dict[str, float | int]]
) -> None:
    count = int(aggregate["NMSE"]["count"])
    print(f"[{mode}汇总] count={count}", flush=True)
    formats = (
        ("NMSE", "NMSE      ", 4, ""),
        ("PSNR", "PSNR      ", 2, ""),
        ("SSIM", "SSIM      ", 4, ""),
        ("Phase-MAE", "Phase-MAE ", 2, " deg"),
        ("AIRM-MD", "AIRM-MD   ", 4, ""),
        ("Mean-Wd", "Mean-Wd   ", 4, ""),
        ("CW-NLL", "CW-NLL    ", 4, ""),
    )
    for metric, label, precision, suffix in formats:
        mean = float(aggregate[metric]["mean"])
        std = float(aggregate[metric]["std"])
        if aggregate[metric]["count"] == 0 or not math.isfinite(mean):
            print(f"{label}= N/A (0 valid patches)", flush=True)
            continue
        print(
            f"{label}= {mean:.{precision}f} ± {std:.{precision}f}{suffix}"
            f" (n={int(aggregate[metric]['count'])})",
            flush=True,
        )


def _report_metric_order(
    aggregates: dict[str, dict[str, dict[str, float | int]]]
) -> list[str]:
    first = next(iter(aggregates.values()))
    extras = sorted(set(first) - set(PRIMARY_METRICS))
    return [*PRIMARY_METRICS, *extras]


def _write_csv_report(
    path: Path,
    aggregates: dict[str, dict[str, dict[str, float | int]]],
    modes: dict[str, str],
) -> None:
    metrics = _report_metric_order(aggregates)
    fieldnames = ["experiment", "mode", "count"]
    for metric in metrics:
        fieldnames.extend((f"{metric}_mean", f"{metric}_std"))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for name, aggregate in aggregates.items():
            row: dict[str, Any] = {
                "experiment": name,
                "mode": modes[name],
                "count": aggregate["NMSE"]["count"],
            }
            for metric in metrics:
                row[f"{metric}_mean"] = aggregate[metric]["mean"]
                row[f"{metric}_std"] = aggregate[metric]["std"]
            writer.writerow(row)


def _write_markdown_report(
    path: Path,
    dataset_label: str,
    aggregates: dict[str, dict[str, dict[str, float | int]]],
    modes: dict[str, str],
) -> None:
    headers = ["Mode", "Count", *PRIMARY_METRICS]
    lines = [
        f"# {dataset_label} experiment summary",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    precision = {
        "NMSE": 4,
        "PSNR": 2,
        "SSIM": 4,
        "Phase-MAE": 2,
        "AIRM-MD": 4,
        "Mean-Wd": 4,
        "CW-NLL": 4,
    }
    for name, aggregate in aggregates.items():
        cells = [modes[name], str(aggregate["NMSE"]["count"])]
        for metric in PRIMARY_METRICS:
            digits = precision[metric]
            stats = aggregate[metric]
            if int(stats["count"]) == 0 or not math.isfinite(float(stats["mean"])):
                cells.append(f"N/A (0/{aggregate['NMSE']['count']})")
                continue
            cells.append(
                f"{float(stats['mean']):.{digits}f} ± "
                f"{float(stats['std']):.{digits}f} "
                f"(n={int(stats['count'])})"
            )
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

"""Pauli RGB rendering for lexicographic full-polarimetric C3 patches."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from cwg_diff.data.basis_conversion import c3_to_t3


@dataclass(frozen=True)
class PauliStretch:
    """Per-channel reference-derived display limits in decibels."""

    lower_db: np.ndarray
    upper_db: np.ndarray


def _validated_c3_patch(c3: Tensor, name: str) -> Tensor:
    value = torch.as_tensor(c3).detach().cpu()
    if value.ndim != 5 or value.shape[0] != 1 or value.shape[-2:] != (3, 3):
        raise ValueError(f"{name} must have shape [1,H,W,3,3]")
    if not value.is_complex():
        raise ValueError(f"{name} must be complex")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")
    return value


def pauli_rgb_intensity(c3: Tensor) -> np.ndarray:
    """Return nonnegative Pauli intensities ordered as R=T22, G=T33, B=T11."""
    t3 = c3_to_t3(_validated_c3_patch(c3, "c3"))[0]
    diagonal = t3.diagonal(dim1=-2, dim2=-1).real
    rgb = torch.stack(
        (diagonal[..., 1], diagonal[..., 2], diagonal[..., 0]), dim=-1
    )
    return rgb.clamp_min(0).numpy().astype(np.float64, copy=False)


def _intensity_db(intensity: np.ndarray) -> np.ndarray:
    value = np.asarray(intensity, dtype=np.float64)
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError("Pauli intensity must have shape [H,W,3]")
    if not np.isfinite(value).all():
        raise ValueError("Pauli intensity must contain only finite values")
    if np.any(value < 0):
        raise ValueError("Pauli intensity must be nonnegative")
    return 10.0 * np.log10(np.maximum(value, 1e-12))


def fit_reference_stretch(reference_intensity: np.ndarray) -> PauliStretch:
    """Fit per-channel 1st/99th percentile limits from the reference only."""
    db = _intensity_db(reference_intensity)
    lower = np.percentile(db, 1.0, axis=(0, 1))
    upper = np.percentile(db, 99.0, axis=(0, 1))
    upper = np.where(upper > lower, upper, lower + 1.0)
    return PauliStretch(lower.astype(np.float64), upper.astype(np.float64))


def render_pauli_rgb(intensity: np.ndarray, stretch: PauliStretch) -> np.ndarray:
    """Render Pauli intensities to RGB8 using supplied shared dB limits."""
    db = _intensity_db(intensity)
    scaled = (db - stretch.lower_db) / (stretch.upper_db - stretch.lower_db)
    return np.rint(np.clip(scaled, 0.0, 1.0) * 255.0).astype(np.uint8)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    checksum = zlib.crc32(kind + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)


def _encode_rgb_png(image: np.ndarray) -> bytes:
    value = np.asarray(image)
    if value.ndim != 3 or value.shape[-1] != 3 or value.dtype != np.uint8:
        raise ValueError("PNG image must be a uint8 array with shape [H,W,3]")
    height, width, _ = value.shape
    if height < 1 or width < 1:
        raise ValueError("PNG image dimensions must be positive")
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    scanlines = b"".join(b"\x00" + row.tobytes() for row in value)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(scanlines))
        + _png_chunk(b"IEND", b"")
    )


def write_rgb_png(path: str | Path, image: np.ndarray) -> None:
    """Atomically write an RGB8 NumPy image as a standards-compliant PNG."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(_encode_rgb_png(image))
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_pauli_visualizations(
    output_directory: str | Path,
    reference_c3: Tensor,
    mean_c3: Tensor,
) -> Path:
    """Save reference, reconstruction-mean, and comparison Pauli RGB products."""
    reference = pauli_rgb_intensity(reference_c3)
    mean = pauli_rgb_intensity(mean_c3)
    if reference.shape != mean.shape:
        raise ValueError("reference and mean must have matching spatial dimensions")

    stretch = fit_reference_stretch(reference)
    reference_rgb = render_pauli_rgb(reference, stretch)
    mean_rgb = render_pauli_rgb(mean, stretch)
    divider = np.full((reference_rgb.shape[0], 2, 3), 255, dtype=np.uint8)
    comparison = np.concatenate((reference_rgb, divider, mean_rgb), axis=1)

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    write_rgb_png(output / "reference_pauli_rgb.png", reference_rgb)
    write_rgb_png(output / "mean_pauli_rgb.png", mean_rgb)
    write_rgb_png(output / "pauli_comparison.png", comparison)

    channel_names = ("R", "G", "B")
    manifest = {
        "representation": "Pauli RGB",
        "channel_mapping": {"R": "T22", "G": "T33", "B": "T11"},
        "log_compression": {
            "formula": "10*log10(max(I, epsilon))",
            "epsilon": 1e-12,
        },
        "stretch": {
            "source": "reference",
            "percentiles": [1.0, 99.0],
            "lower_db": dict(zip(channel_names, stretch.lower_db.tolist())),
            "upper_db": dict(zip(channel_names, stretch.upper_db.tolist())),
        },
        "single_image": {
            "width": reference_rgb.shape[1],
            "height": reference_rgb.shape[0],
        },
        "comparison": {
            "layout": "reference | mean",
            "divider_pixels": 2,
            "width": comparison.shape[1],
            "height": comparison.shape[0],
        },
    }
    (output / "pauli_render.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return output

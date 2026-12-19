"""AIRSAR 10-byte compressed Stokes decoding and C3 conversion."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


def decode_compressed_stokes(
    encoded: np.ndarray, general_scale_factor: float
) -> np.ndarray:
    """Decode the official AIRSAR 10-byte representation into 4x4 Stokes matrices."""
    raw = np.asarray(encoded)
    if raw.dtype != np.uint8 or raw.shape[-1] != 10:
        raise ValueError("encoded AIRSAR pixels must be uint8 [...,10]")
    if not math.isfinite(general_scale_factor) or general_scale_factor <= 0:
        raise ValueError("general_scale_factor must be finite and positive")
    signed = raw.view(np.int8).astype(np.float64)
    exponent = signed[..., 0]
    mantissa = raw[..., 1].astype(np.float64)
    m11 = (mantissa / 254.0 + 1.5) * np.exp2(exponent) * general_scale_factor
    normalized = signed[..., 2:] / 127.0

    values = np.empty(raw.shape[:-1] + (9,), dtype=np.float64)
    values[..., 0] = m11
    values[..., 1] = normalized[..., 0] * m11
    for output_index, input_index in enumerate(range(1, 5), start=2):
        value = normalized[..., input_index]
        values[..., output_index] = np.sign(value) * np.square(value) * m11
    values[..., 6] = normalized[..., 5] * m11
    values[..., 7] = normalized[..., 6] * m11
    values[..., 8] = normalized[..., 7] * m11

    stokes = np.zeros(raw.shape[:-1] + (4, 4), dtype=np.float64)
    m11, m12, m13, m14, m23, m24, m33, m34, m44 = np.moveaxis(
        values, -1, 0
    )
    stokes[..., 0, 0] = m11
    stokes[..., 0, 1] = stokes[..., 1, 0] = m12
    stokes[..., 0, 2] = stokes[..., 2, 0] = m13
    stokes[..., 0, 3] = stokes[..., 3, 0] = m14
    stokes[..., 1, 1] = m11 - m33 - m44
    stokes[..., 1, 2] = stokes[..., 2, 1] = m23
    stokes[..., 1, 3] = stokes[..., 3, 1] = m24
    stokes[..., 2, 2] = m33
    stokes[..., 2, 3] = stokes[..., 3, 2] = m34
    stokes[..., 3, 3] = m44
    return stokes


def stokes_to_c3(stokes: Tensor | np.ndarray) -> Tensor | np.ndarray:
    """Invert the AIRSAR reciprocal-Stokes equations into lexicographic C3."""
    is_tensor = isinstance(stokes, Tensor)
    value = stokes if is_tensor else np.asarray(stokes)
    if value.shape[-2:] != (4, 4):
        raise ValueError("Stokes matrices must have shape [...,4,4]")
    sqrt2 = math.sqrt(2.0)
    m11 = value[..., 0, 0]
    m12 = value[..., 0, 1]
    m13 = value[..., 0, 2]
    m14 = value[..., 0, 3]
    m22 = value[..., 1, 1]
    m23 = value[..., 1, 2]
    m24 = value[..., 1, 3]
    m33 = value[..., 2, 2]
    m34 = value[..., 2, 3]
    m44 = value[..., 3, 3]
    if is_tensor:
        c3 = torch.zeros(
            value.shape[:-2] + (3, 3),
            dtype=torch.complex128 if value.dtype == torch.float64 else torch.complex64,
            device=value.device,
        )
        c3[..., 0, 1] = torch.complex(
            sqrt2 * (m13 + m23), -sqrt2 * (m14 + m24)
        )
        c3[..., 0, 2] = torch.complex(m33 - m44, -2.0 * m34)
        c3[..., 1, 2] = torch.complex(
            sqrt2 * (m13 - m23), sqrt2 * (m24 - m14)
        )
    else:
        c3 = np.zeros(value.shape[:-2] + (3, 3), dtype=np.complex128)
        c3[..., 0, 1] = sqrt2 * (m13 + m23) - 1j * sqrt2 * (m14 + m24)
        c3[..., 0, 2] = (m33 - m44) - 2j * m34
        c3[..., 1, 2] = sqrt2 * (m13 - m23) + 1j * sqrt2 * (m24 - m14)
    c3[..., 0, 0] = m11 + m22 + 2.0 * m12
    c3[..., 1, 1] = 2.0 * (m11 - m22)
    c3[..., 2, 2] = m11 + m22 - 2.0 * m12
    c3[..., 1, 0] = c3[..., 0, 1].conj()
    c3[..., 2, 0] = c3[..., 0, 2].conj()
    c3[..., 2, 1] = c3[..., 1, 2].conj()
    return c3


def compressed_stokes_to_c3(
    encoded: np.ndarray, general_scale_factor: float
) -> np.ndarray:
    return stokes_to_c3(decode_compressed_stokes(encoded, general_scale_factor))


class AIRSARCompressedStokesScene:
    """Expose random C3 windows from an AIRSAR compressed-Stokes file."""

    sensor = "AIRSAR"

    def __init__(
        self,
        path: str | Path,
        general_scale_factor: float | None = None,
    ):
        self.path = Path(path)
        initial = self.path.read_bytes()[:65536]
        header = initial.decode("ascii", errors="ignore").replace("\x00", " ")
        self.record_length = self._integer_field(header, "RECORD LENGTH IN BYTES")
        header_records = self._integer_field(header, "NUMBER OF HEADER RECORDS")
        self.width = self._integer_field(header, "NUMBER OF SAMPLES PER RECORD")
        self.height = self._integer_field(header, "NUMBER OF LINES IN IMAGE")
        bytes_per_sample = self._integer_field(header, "NUMBER OF BYTES PER SAMPLE")
        if bytes_per_sample != 10:
            raise ValueError(
                f"AIRSAR compressed Stokes requires 10 bytes/sample, got {bytes_per_sample}"
            )
        offset_match = re.search(
            r"BYTE OFFSET OF FIRST DATA RECORD\s*=\s*(\d+)", header
        )
        self.data_offset = (
            int(offset_match.group(1))
            if offset_match is not None
            else header_records * self.record_length
        )
        if self.record_length < self.width * bytes_per_sample:
            raise ValueError("AIRSAR record is shorter than its declared samples")
        expected_size = self.data_offset + self.height * self.record_length
        if self.path.stat().st_size < expected_size:
            raise ValueError(
                f"truncated AIRSAR file: {self.path.stat().st_size} bytes, "
                f"expected at least {expected_size}"
            )
        if general_scale_factor is None:
            scale_match = re.search(
                r"COMP SCALE FACTOR:\s*"
                r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)",
                header,
            )
            if scale_match is None:
                raise ValueError(
                    "AIRSAR header lacks COMP SCALE FACTOR; pass "
                    "general_scale_factor explicitly"
                )
            general_scale_factor = float(scale_match.group(1))
        if not math.isfinite(general_scale_factor) or general_scale_factor <= 0:
            raise ValueError("general_scale_factor must be finite and positive")
        self.general_scale_factor = float(general_scale_factor)
        self.scene_id = self.path.stem
        self._records = np.memmap(
            self.path,
            mode="r",
            dtype=np.uint8,
            offset=self.data_offset,
            shape=(self.height, self.record_length),
        )

    @staticmethod
    def _integer_field(header: str, name: str) -> int:
        match = re.search(rf"{re.escape(name)}\s*=\s*(\d+)", header)
        if match is None:
            raise ValueError(f"AIRSAR header is missing {name!r}")
        return int(match.group(1))

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    def read_c3(
        self, row: int, col: int, height: int, width: int
    ) -> tuple[Tensor, Tensor]:
        if row < 0 or col < 0 or height < 1 or width < 1:
            raise ValueError("window origin must be nonnegative and size must be positive")
        if row + height > self.height or col + width > self.width:
            raise IndexError("requested AIRSAR window is outside the scene")
        start = col * 10
        stop = (col + width) * 10
        encoded = np.asarray(self._records[row : row + height, start:stop]).reshape(
            height, width, 10
        )
        c3 = compressed_stokes_to_c3(
            encoded, self.general_scale_factor
        ).astype(np.complex64)
        valid = np.isfinite(c3).all(axis=(-2, -1))
        valid &= np.real(np.diagonal(c3, axis1=-2, axis2=-1)).min(axis=-1) > 0
        return torch.from_numpy(c3), torch.from_numpy(valid)

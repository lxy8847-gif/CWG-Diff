"""Windowed reader for UAVSAR polarimetric MLC covariance products."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


_COMPONENTS = ("HHHH", "HVHV", "VVVV", "HHHV", "HHVV", "HVVV")
_DIAGONALS = {"HHHH", "HVHV", "VVVV"}


def _annotation_value(text: str, key: str) -> str:
    match = re.search(
        rf"(?m)^\s*{re.escape(key)}(?:\s+\([^)]*\))?\s*=\s*([^;\r\n]+)", text
    )
    if match is None:
        raise ValueError(f"UAVSAR annotation is missing {key!r}")
    return match.group(1).strip()


class UAVSARMLCScene:
    """Expose C3 windows without loading a complete UAVSAR scene into RAM."""

    sensor = "UAVSAR"

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        annotations = sorted(self.directory.glob("*.ann"))
        if len(annotations) != 1:
            raise ValueError(
                f"expected one UAVSAR .ann file in {self.directory}, found {len(annotations)}"
            )
        self.annotation_path = annotations[0]
        text = self.annotation_path.read_text(encoding="utf-8", errors="replace")
        self.height = int(_annotation_value(text, "mlc_pwr.set_rows"))
        self.width = int(_annotation_value(text, "mlc_pwr.set_cols"))
        range_looks = int(_annotation_value(text, "Number of Range Looks in MLC"))
        azimuth_looks = int(_annotation_value(text, "Number of Azimuth Looks in MLC"))
        self.nominal_looks = range_looks * azimuth_looks
        self.scene_id = self.directory.name
        self._arrays: dict[str, np.memmap] = {}
        for component in _COMPONENTS:
            filename = _annotation_value(text, f"mlc{component}")
            path = self.directory / filename
            dtype = np.dtype("<f4" if component in _DIAGONALS else "<c8")
            expected_bytes = self.height * self.width * dtype.itemsize
            if not path.is_file():
                raise FileNotFoundError(f"missing UAVSAR MLC component: {path}")
            if path.stat().st_size != expected_bytes:
                raise ValueError(
                    f"unexpected size for {path.name}: {path.stat().st_size}, "
                    f"expected {expected_bytes}"
                )
            self._arrays[component] = np.memmap(
                path, mode="r", dtype=dtype, shape=(self.height, self.width)
            )

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    def read_c3(
        self, row: int, col: int, height: int, width: int
    ) -> tuple[Tensor, Tensor]:
        if row < 0 or col < 0 or height < 1 or width < 1:
            raise ValueError("window origin must be nonnegative and size must be positive")
        if row + height > self.height or col + width > self.width:
            raise IndexError("requested UAVSAR window is outside the scene")
        window = np.s_[row : row + height, col : col + width]
        parts = {key: np.asarray(value[window]) for key, value in self._arrays.items()}
        c3 = np.zeros((height, width, 3, 3), dtype=np.complex64)
        c3[..., 0, 0] = parts["HHHH"]
        c3[..., 1, 1] = 2.0 * parts["HVHV"]
        c3[..., 2, 2] = parts["VVVV"]
        c3[..., 0, 1] = math.sqrt(2.0) * parts["HHHV"]
        c3[..., 0, 2] = parts["HHVV"]
        c3[..., 1, 2] = math.sqrt(2.0) * parts["HVVV"]
        c3[..., 1, 0] = c3[..., 0, 1].conj()
        c3[..., 2, 0] = c3[..., 0, 2].conj()
        c3[..., 2, 1] = c3[..., 1, 2].conj()
        valid = np.isfinite(c3).all(axis=(-2, -1))
        valid &= np.real(np.diagonal(c3, axis1=-2, axis2=-1)).min(axis=-1) > 0
        return torch.from_numpy(c3), torch.from_numpy(valid)

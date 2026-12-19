"""Spatially correlated synthetic HPD C3 fields for software tests."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _smooth(field: Tensor, passes: int = 3) -> Tensor:
    for _ in range(passes):
        field = F.avg_pool2d(
            F.pad(field, (1, 1, 1, 1), mode="reflect"),
            kernel_size=3,
            stride=1,
        )
    return field


def generate_spatial_c3(
    count: int,
    height: int,
    width: int,
    seed: int = 0,
    diagonal_loading: float = 0.2,
    dtype: torch.dtype = torch.complex64,
) -> Tensor:
    if min(count, height, width) <= 0 or min(height, width) < 3:
        raise ValueError("count must be positive and spatial dimensions must be at least 3")
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    generator = torch.Generator().manual_seed(seed)
    real = torch.randn(count, 9, height, width, generator=generator, dtype=real_dtype)
    imag = torch.randn(count, 9, height, width, generator=generator, dtype=real_dtype)
    real = _smooth(real).permute(0, 2, 3, 1).reshape(count, height, width, 3, 3)
    imag = _smooth(imag).permute(0, 2, 3, 1).reshape(count, height, width, 3, 3)
    factor = (real + 1j * imag).to(dtype)
    eye = torch.eye(3, dtype=dtype)
    return factor @ factor.mH + diagonal_loading * eye

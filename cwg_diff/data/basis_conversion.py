"""Unitary conversion between lexicographic covariance C3 and Pauli coherency T3."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def lexicographic_to_pauli_matrix(dtype: torch.dtype, device: torch.device | str) -> Tensor:
    scale = 1.0 / math.sqrt(2.0)
    return torch.tensor(
        [[scale, 0, scale], [scale, 0, -scale], [0, 1, 0]],
        dtype=dtype,
        device=device,
    )


def c3_to_t3(c3: Tensor) -> Tensor:
    transform = lexicographic_to_pauli_matrix(c3.dtype, c3.device)
    return transform @ c3 @ transform.mH


def t3_to_c3(t3: Tensor) -> Tensor:
    transform = lexicographic_to_pauli_matrix(t3.dtype, t3.device)
    return transform.mH @ t3 @ transform

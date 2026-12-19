"""Lossless real-channel representation of 3x3 complex Hermitian fields."""

from __future__ import annotations

import torch
from torch import Tensor


def hermitianize(matrix: Tensor) -> Tensor:
    if matrix.ndim < 2 or matrix.shape[-2] != matrix.shape[-1]:
        raise ValueError(f"expected a square matrix batch, got {tuple(matrix.shape)}")
    return 0.5 * (matrix + matrix.mH)


def hermitian_to_channels(matrix: Tensor) -> Tensor:
    """Encode [B,H,W,3,3] Hermitian matrices as [B,9,H,W] real channels."""
    if matrix.ndim != 5 or matrix.shape[-2:] != (3, 3):
        raise ValueError(f"expected [B,H,W,3,3], got {tuple(matrix.shape)}")
    matrix = hermitianize(matrix)
    return torch.stack(
        (
            matrix[..., 0, 0].real,
            matrix[..., 1, 1].real,
            matrix[..., 2, 2].real,
            matrix[..., 0, 1].real,
            matrix[..., 0, 1].imag,
            matrix[..., 0, 2].real,
            matrix[..., 0, 2].imag,
            matrix[..., 1, 2].real,
            matrix[..., 1, 2].imag,
        ),
        dim=1,
    )


def channels_to_hermitian(channels: Tensor) -> Tensor:
    """Decode [B,9,H,W] channels into [B,H,W,3,3] complex Hermitian matrices."""
    if channels.ndim != 4 or channels.shape[1] != 9:
        raise ValueError(f"expected [B,9,H,W], got {tuple(channels.shape)}")
    complex_dtype = torch.complex128 if channels.dtype == torch.float64 else torch.complex64
    batch, _, height, width = channels.shape
    matrix = torch.zeros(
        batch, height, width, 3, 3, dtype=complex_dtype, device=channels.device
    )
    matrix[..., 0, 0] = channels[:, 0]
    matrix[..., 1, 1] = channels[:, 1]
    matrix[..., 2, 2] = channels[:, 2]
    matrix[..., 0, 1] = channels[:, 3] + 1j * channels[:, 4]
    matrix[..., 0, 2] = channels[:, 5] + 1j * channels[:, 6]
    matrix[..., 1, 2] = channels[:, 7] + 1j * channels[:, 8]
    matrix[..., 1, 0] = matrix[..., 0, 1].conj()
    matrix[..., 2, 0] = matrix[..., 0, 2].conj()
    matrix[..., 2, 1] = matrix[..., 1, 2].conj()
    return matrix

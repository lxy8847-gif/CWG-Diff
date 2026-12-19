"""Affine-invariant geometry for batches of 3x3 complex HPD matrices."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from .hermitian import hermitianize


_NUMERICAL_EIGENVALUE_SAFETY = 8.0
_EIGEN_DECOMPOSITION_CHUNK = 4096


def _eye_like(matrix: Tensor) -> Tensor:
    return torch.eye(3, dtype=matrix.dtype, device=matrix.device)


def chunked_eigvalsh(matrix: Tensor) -> Tensor:
    """Compute Hermitian eigenvalues without a huge batched CUDA workspace."""
    matrix = hermitianize(matrix)
    original_shape = matrix.shape
    flat = matrix.reshape(-1, original_shape[-2], original_shape[-1])
    chunks = [
        torch.linalg.eigvalsh(chunk)
        for chunk in flat.split(_EIGEN_DECOMPOSITION_CHUNK, dim=0)
    ]
    return torch.cat(chunks, dim=0).reshape(*original_shape[:-1])


def _chunked_eigh(matrix: Tensor) -> tuple[Tensor, Tensor]:
    """Compute Hermitian eigenpairs with a bounded pixel batch size."""
    matrix = hermitianize(matrix)
    original_shape = matrix.shape
    flat = matrix.reshape(-1, original_shape[-2], original_shape[-1])
    value_chunks: list[Tensor] = []
    vector_chunks: list[Tensor] = []
    for chunk in flat.split(_EIGEN_DECOMPOSITION_CHUNK, dim=0):
        values, vectors = torch.linalg.eigh(chunk)
        value_chunks.append(values)
        vector_chunks.append(vectors)
    values = torch.cat(value_chunks, dim=0).reshape(*original_shape[:-1])
    vectors = torch.cat(vector_chunks, dim=0).reshape(*original_shape)
    return values, vectors


def ensure_hpd(matrix: Tensor, epsilon: float = 1e-8) -> tuple[Tensor, Tensor]:
    """Hermitianize and apply the minimum scale-aware diagonal loading."""
    matrix = hermitianize(matrix)
    eigenvalues = chunked_eigvalsh(matrix)
    min_eigenvalue = eigenvalues.amin(dim=-1)
    scale = eigenvalues.abs().amax(dim=-1)
    absolute_floor = torch.as_tensor(
        epsilon, dtype=min_eigenvalue.dtype, device=matrix.device
    )
    numerical_floor = (
        scale * torch.finfo(matrix.real.dtype).eps * _NUMERICAL_EIGENVALUE_SAFETY
    )
    eigenvalue_floor = torch.maximum(absolute_floor, numerical_floor)
    loading = torch.clamp(
        eigenvalue_floor - min_eigenvalue,
        min=0,
    )
    return matrix + loading[..., None, None] * _eye_like(matrix), loading


def _spectral_apply(matrix: Tensor, function: Callable[[Tensor], Tensor]) -> Tensor:
    eigenvalues, eigenvectors = _chunked_eigh(matrix)
    transformed = function(eigenvalues).to(eigenvectors.dtype)
    return hermitianize(
        eigenvectors @ torch.diag_embed(transformed) @ eigenvectors.mH
    )


def matrix_log_hpd(matrix: Tensor, epsilon: float = 1e-8) -> Tensor:
    matrix, _ = ensure_hpd(matrix, epsilon=epsilon)
    return _spectral_apply(matrix, torch.log)


def matrix_exp_hermitian(matrix: Tensor) -> Tensor:
    result = _spectral_apply(matrix, torch.exp)
    return ensure_hpd(result)[0]


def matrix_sqrt_hpd(matrix: Tensor, epsilon: float = 1e-8) -> Tensor:
    matrix, _ = ensure_hpd(matrix, epsilon=epsilon)
    return _spectral_apply(matrix, torch.sqrt)


def matrix_invsqrt_hpd(matrix: Tensor, epsilon: float = 1e-8) -> Tensor:
    matrix, _ = ensure_hpd(matrix, epsilon=epsilon)
    return _spectral_apply(matrix, torch.rsqrt)


def airm_distance_sq(first: Tensor, second: Tensor, epsilon: float = 1e-8) -> Tensor:
    invsqrt = matrix_invsqrt_hpd(first, epsilon=epsilon)
    relative = hermitianize(invsqrt @ second @ invsqrt)
    log_relative = matrix_log_hpd(relative, epsilon=epsilon)
    return (log_relative.conj() * log_relative).real.sum(dim=(-2, -1))


def riemannian_log(base: Tensor, target: Tensor, epsilon: float = 1e-8) -> Tensor:
    sqrt = matrix_sqrt_hpd(base, epsilon=epsilon)
    invsqrt = matrix_invsqrt_hpd(base, epsilon=epsilon)
    relative = hermitianize(invsqrt @ target @ invsqrt)
    return hermitianize(sqrt @ matrix_log_hpd(relative, epsilon=epsilon) @ sqrt)


def riemannian_exp(base: Tensor, tangent: Tensor, epsilon: float = 1e-8) -> Tensor:
    sqrt = matrix_sqrt_hpd(base, epsilon=epsilon)
    invsqrt = matrix_invsqrt_hpd(base, epsilon=epsilon)
    normalized = hermitianize(invsqrt @ tangent @ invsqrt)
    result = hermitianize(sqrt @ matrix_exp_hermitian(normalized) @ sqrt)
    return ensure_hpd(result, epsilon=epsilon)[0]

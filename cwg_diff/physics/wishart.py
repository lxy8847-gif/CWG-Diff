"""Scaled complex-Wishart observation simulation, likelihood, and gradient."""

from __future__ import annotations

import numbers

import torch
from torch import Tensor

from cwg_diff.geometry.hermitian import hermitianize

from .observation import project_covariance


def _validate_enl(enl: float, dimension: int) -> float:
    value = float(enl)
    if not torch.isfinite(torch.tensor(value)) or value <= dimension - 1:
        raise ValueError(f"enl must be finite and greater than m-1={dimension - 1}")
    return value


def simulate_wishart_observation(
    sigma: Tensor,
    b: Tensor,
    rn: Tensor,
    num_looks: int,
    generator: torch.Generator | None = None,
) -> Tensor:
    m = b.shape[0] if b.ndim == 2 else 0
    if isinstance(num_looks, bool) or not isinstance(num_looks, numbers.Integral):
        raise ValueError("num_looks must be an integer")
    if num_looks < m:
        raise ValueError("num_looks must be at least the observation dimension m")
    omega = project_covariance(sigma, b, rn)
    cholesky = torch.linalg.cholesky(omega)
    real_dtype = torch.float64 if omega.dtype == torch.complex128 else torch.float32
    shape = (*omega.shape[:-2], int(num_looks), m, 1)
    real = torch.randn(shape, dtype=real_dtype, device=omega.device, generator=generator)
    imag = torch.randn(shape, dtype=real_dtype, device=omega.device, generator=generator)
    standard = ((real + 1j * imag) / (2.0**0.5)).to(omega.dtype)
    samples = (cholesky[..., None, :, :] @ standard).squeeze(-1)
    y = samples[..., :, :, None] @ samples[..., :, None, :].conj()
    return hermitianize(y.mean(dim=-3))


def _omega_and_cholesky(
    sigma: Tensor, b: Tensor, rn: Tensor
) -> tuple[Tensor, Tensor]:
    omega = project_covariance(sigma, b, rn)
    return omega, torch.linalg.cholesky(omega)


def wishart_nll(
    sigma: Tensor,
    y: Tensor,
    b: Tensor,
    rn: Tensor,
    enl: float,
) -> Tensor:
    m = b.shape[0] if b.ndim == 2 else 0
    enl = _validate_enl(enl, m)
    omega, cholesky = _omega_and_cholesky(sigma, b, rn)
    if y.shape[-2:] != (m, m) or not y.is_complex():
        raise ValueError(f"Y must be a complex [...,{m},{m}] tensor")
    y = y.to(device=omega.device, dtype=omega.dtype)
    if not torch.allclose(y, y.mH, atol=1e-7, rtol=1e-6):
        raise ValueError("Y must be Hermitian")
    y = hermitianize(y)
    logdet = 2.0 * torch.log(torch.diagonal(cholesky, dim1=-2, dim2=-1).real).sum(-1)
    solved = torch.cholesky_solve(y, cholesky)
    trace = torch.diagonal(solved, dim1=-2, dim2=-1).sum(-1).real
    return enl * (logdet + trace)


def wishart_euclidean_gradient(
    sigma: Tensor,
    y: Tensor,
    b: Tensor,
    rn: Tensor,
    enl: float,
) -> Tensor:
    m = b.shape[0] if b.ndim == 2 else 0
    enl = _validate_enl(enl, m)
    omega, cholesky = _omega_and_cholesky(sigma, b, rn)
    y = y.to(device=omega.device, dtype=omega.dtype)
    identity = torch.eye(m, dtype=omega.dtype, device=omega.device)
    omega_inverse = torch.cholesky_solve(identity, cholesky)
    middle = omega_inverse - omega_inverse @ y @ omega_inverse
    b = b.to(device=sigma.device, dtype=sigma.dtype)
    return hermitianize(enl * (b.mH @ middle @ b))

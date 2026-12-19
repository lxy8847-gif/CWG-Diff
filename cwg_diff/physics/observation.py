"""General complex polarimetric observation operators.

The preset table below is the single source of truth for every observation
mode supported by the project.  Training/evaluation configs refer to these
names through ``conditioning.modes`` and the ``mode`` field of each eval
experiment, so a mode becomes usable simply by being listed here.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from cwg_diff.geometry.hermitian import hermitianize

_ROOT_TWO = math.sqrt(2.0)

# Scattering vector convention: k = [HH, sqrt(2) HV, VV].
# Each row of an operator selects (or linearly combines) one transmit/receive
# channel; ``m`` rows produce an m x m covariance observation.
_PRESET_DEFINITIONS: dict[str, tuple[tuple[complex, ...], ...]] = {
    # Single polarization (m = 1)
    "SP-HH": ((1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j),),
    "SP-HV": ((0.0 + 0.0j, 1.0 / _ROOT_TWO + 0.0j, 0.0 + 0.0j),),
    "SP-VV": ((0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j),),
    # Dual polarization (m = 2): the three unordered co/cross channel pairs.
    "DP-HH/HV": (
        (1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j),
        (0.0 + 0.0j, 1.0 / _ROOT_TWO + 0.0j, 0.0 + 0.0j),
    ),
    "DP-HH/VV": (
        (1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j),
        (0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j),
    ),
    "DP-HV/VV": (
        (0.0 + 0.0j, 1.0 / _ROOT_TWO + 0.0j, 0.0 + 0.0j),
        (0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j),
    ),
    # Compact polarization (m = 2): circular transmit, linear receive.
    "CP-RH": (
        (1.0 / _ROOT_TWO + 0.0j, 0.0 - 0.5j, 0.0 + 0.0j),
        (0.0 + 0.0j, 0.5 + 0.0j, 0.0 - 1.0j / _ROOT_TWO),
    ),
    "CP-LH": (
        (1.0 / _ROOT_TWO + 0.0j, 0.0 + 0.5j, 0.0 + 0.0j),
        (0.0 + 0.0j, 0.5 + 0.0j, 0.0 + 1.0j / _ROOT_TWO),
    ),
}

#: Canonical mode order used by configs, tests and reporting.
PRESET_MODES: tuple[str, ...] = tuple(_PRESET_DEFINITIONS)


def available_modes() -> tuple[str, ...]:
    """Return every observation mode this module can build an operator for."""
    return PRESET_MODES


def preset_operator(
    name: str,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str = "cpu",
) -> Tensor:
    name = name.upper()
    if name not in _PRESET_DEFINITIONS:
        raise ValueError(
            f"unknown polarimetric operator preset: {name}; "
            f"available: {', '.join(PRESET_MODES)}"
        )
    return torch.tensor(
        [list(row) for row in _PRESET_DEFINITIONS[name]],
        dtype=dtype,
        device=device,
    )


def validate_observation_parameters(sigma: Tensor, b: Tensor, rn: Tensor) -> None:
    if sigma.shape[-2:] != (3, 3) or not sigma.is_complex():
        raise ValueError("Sigma must be complex [...,3,3]")
    if b.ndim != 2 or b.shape[1] != 3 or not b.is_complex():
        raise ValueError("B must be a complex [m,3] matrix")
    m = b.shape[0]
    if rn.shape != (m, m) or not rn.is_complex():
        raise ValueError(f"Rn must be a complex [{m},{m}] matrix")
    if not torch.isfinite(sigma).all() or not torch.isfinite(b).all() or not torch.isfinite(rn).all():
        raise ValueError("observation parameters contain NaN or Inf")
    if not torch.allclose(rn, rn.mH, atol=1e-7, rtol=1e-6):
        raise ValueError("Rn must be Hermitian")
    if torch.linalg.eigvalsh(hermitianize(rn)).amin() < -1e-7:
        raise ValueError("Rn must be positive semidefinite")


def project_covariance(sigma: Tensor, b: Tensor, rn: Tensor) -> Tensor:
    validate_observation_parameters(sigma, b, rn)
    b = b.to(device=sigma.device, dtype=sigma.dtype)
    rn = rn.to(device=sigma.device, dtype=sigma.dtype)
    omega = b @ sigma @ b.mH + rn
    omega = 0.5 * (omega + omega.mH)
    _, cholesky_info = torch.linalg.cholesky_ex(omega, check_errors=False)
    if torch.any(cholesky_info != 0):
        raise ValueError("Omega must be positive definite")
    return omega

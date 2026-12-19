"""AIRM proximal solver for complex-Wishart data consistency."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from cwg_diff.geometry.hermitian import hermitianize
from cwg_diff.geometry.hpd import (
    airm_distance_sq,
    matrix_invsqrt_hpd,
    riemannian_exp,
    riemannian_log,
)
from cwg_diff.physics.wishart import (
    wishart_euclidean_gradient,
    wishart_nll,
)


@dataclass(frozen=True)
class RiemannianProxOptions:
    max_iterations: int = 5
    initial_step: float = 0.05
    backtrack_factor: float = 0.5
    max_backtracks: int = 15
    armijo: float = 1e-4
    gradient_tolerance: float = 1e-7
    relative_tolerance: float = 1e-8


@dataclass
class RiemannianProxResult:
    sigma: Tensor
    objective_history: list[float] = field(default_factory=list)
    accepted_steps: int = 0
    converged: bool = False


class RiemannianOptimizationError(RuntimeError):
    pass


def _objective(
    sigma: Tensor,
    prior: Tensor,
    y: Tensor,
    b: Tensor,
    rn: Tensor,
    enl: float,
    eta: float,
) -> Tensor:
    likelihood = wishart_nll(sigma, y, b, rn, enl).sum()
    proximity = airm_distance_sq(sigma, prior).sum() / (2.0 * eta)
    return likelihood + proximity


def _gradient_norm_sq(sigma: Tensor, gradient: Tensor) -> Tensor:
    invsqrt = matrix_invsqrt_hpd(sigma)
    normalized = invsqrt @ gradient @ invsqrt
    return (normalized.conj() * normalized).real.sum()


def riemannian_prox(
    prior: Tensor,
    y: Tensor,
    b: Tensor,
    rn: Tensor,
    enl: float,
    eta: float,
    options: RiemannianProxOptions | None = None,
) -> RiemannianProxResult:
    if eta <= 0:
        raise ValueError("eta must be positive")
    options = options or RiemannianProxOptions()
    sigma = prior.clone()
    objective = _objective(sigma, prior, y, b, rn, enl, eta)
    if not torch.isfinite(objective):
        raise RiemannianOptimizationError("initial proximal objective is not finite")
    result = RiemannianProxResult(
        sigma=sigma, objective_history=[float(objective.detach().cpu())]
    )

    for iteration in range(options.max_iterations):
        euclidean = wishart_euclidean_gradient(sigma, y, b, rn, enl)
        wishart_gradient = sigma @ euclidean @ sigma
        proximal_gradient = -riemannian_log(sigma, prior) / eta
        gradient = hermitianize(wishart_gradient + proximal_gradient)
        norm_sq = _gradient_norm_sq(sigma, gradient)
        if torch.sqrt(norm_sq) <= options.gradient_tolerance:
            result.converged = True
            break

        step = options.initial_step
        accepted = False
        candidate = sigma
        candidate_objective = objective
        for _ in range(options.max_backtracks):
            try:
                candidate = riemannian_exp(sigma, -step * gradient)
                candidate_objective = _objective(
                    candidate, prior, y, b, rn, enl, eta
                )
            except (RuntimeError, ValueError):
                candidate_objective = torch.tensor(
                    float("inf"), device=sigma.device, dtype=objective.dtype
                )
            sufficient_decrease = objective - options.armijo * step * norm_sq
            if torch.isfinite(candidate_objective) and candidate_objective <= sufficient_decrease:
                accepted = True
                break
            step *= options.backtrack_factor

        if not accepted:
            eigenvalues = torch.linalg.eigvalsh(sigma)
            raise RiemannianOptimizationError(
                "AIRM backtracking failed "
                f"(inner_iteration={iteration}, objective={float(objective):.8g}, "
                f"gradient_norm={float(torch.sqrt(norm_sq)):.8g}, "
                f"eigen_min={float(eigenvalues.min()):.8g}, "
                f"eigen_max={float(eigenvalues.max()):.8g})"
            )

        previous = objective
        sigma = candidate
        objective = candidate_objective
        result.accepted_steps += 1
        result.objective_history.append(float(objective.detach().cpu()))
        relative_change = torch.abs(previous - objective) / torch.abs(previous).clamp_min(1.0)
        if relative_change <= options.relative_tolerance:
            result.converged = True
            break

    result.sigma = sigma
    return result

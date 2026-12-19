"""Metrics used by the paper for C3 reconstructions and empirical ensembles."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from cwg_diff.geometry.hermitian import hermitian_to_channels
from cwg_diff.geometry.hpd import (
    airm_distance_sq,
    ensure_hpd,
    matrix_log_hpd,
)
from cwg_diff.physics.wishart import wishart_nll


def nmse(estimate: Tensor, reference: Tensor) -> Tensor:
    numerator = ((estimate - reference).abs() ** 2).sum()
    denominator = (reference.abs() ** 2).sum().clamp_min(torch.finfo(reference.real.dtype).eps)
    return numerator / denominator


def _validate_c3_pair(estimate: Tensor, reference: Tensor) -> None:
    if estimate.shape != reference.shape:
        raise ValueError("estimate and reference must have identical shapes")
    if estimate.ndim != 5 or estimate.shape[-2:] != (3, 3):
        raise ValueError("C3 tensors must have shape [B,H,W,3,3]")
    if not estimate.is_complex() or not reference.is_complex():
        raise ValueError("C3 tensors must be complex-valued")


def _six_values(values: Tensor | list[float], name: str, device: torch.device, dtype: torch.dtype) -> Tensor:
    result = torch.as_tensor(values, device=device, dtype=dtype)
    if result.shape != (6,) or not torch.isfinite(result).all() or (result <= 0).any():
        raise ValueError(f"{name} must contain six finite positive values")
    return result


def log_amplitude_images(matrix: Tensor, epsilon: float = 1e-8) -> Tensor:
    """Return six independent C3 log-amplitudes as [B,6,H,W] decibel images."""
    if matrix.ndim != 5 or matrix.shape[-2:] != (3, 3) or not matrix.is_complex():
        raise ValueError("matrix must be a complex [B,H,W,3,3] tensor")
    if not torch.isfinite(torch.tensor(epsilon)) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    elements = (
        matrix[..., 0, 0],
        matrix[..., 1, 1],
        matrix[..., 2, 2],
        matrix[..., 0, 1],
        matrix[..., 0, 2],
        matrix[..., 1, 2],
    )
    return torch.stack(
        [10.0 * torch.log10(value.abs().clamp_min(epsilon)) for value in elements],
        dim=1,
    )


def log_amplitude_psnr(
    estimate: Tensor,
    reference: Tensor,
    data_ranges: Tensor | list[float],
    epsilon: float = 1e-8,
) -> Tensor:
    """Mean component PSNR in the six-element C3 log-amplitude domain."""
    _validate_c3_pair(estimate, reference)
    estimate_images = log_amplitude_images(estimate, epsilon)
    reference_images = log_amplitude_images(reference, epsilon)
    ranges = _six_values(
        data_ranges, "data_ranges", reference.device, reference.real.dtype
    )
    mse = (estimate_images - reference_images).square().mean(dim=(0, 2, 3))
    component_psnr = 10.0 * torch.log10(ranges.square() / mse)
    return component_psnr.mean()


def _ssim_window(size: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    if size == 1:
        return torch.ones(1, dtype=dtype, device=device)
    coordinates = torch.arange(size, dtype=dtype, device=device) - (size - 1) / 2
    window = torch.exp(-(coordinates.square()) / (2.0 * 1.5**2))
    return window / window.sum()


def log_amplitude_ssim(
    estimate: Tensor,
    reference: Tensor,
    data_ranges: Tensor | list[float],
    epsilon: float = 1e-8,
) -> Tensor:
    """Mean SSIM over six independent C3 log-amplitude images."""
    _validate_c3_pair(estimate, reference)
    x = log_amplitude_images(estimate, epsilon)
    y = log_amplitude_images(reference, epsilon)
    ranges = _six_values(data_ranges, "data_ranges", y.device, y.dtype)
    window_size = min(11, x.shape[-2], x.shape[-1])
    if window_size % 2 == 0:
        window_size -= 1
    window_size = max(window_size, 1)
    one_dimensional = _ssim_window(window_size, x.dtype, x.device)
    kernel = torch.outer(one_dimensional, one_dimensional).view(
        1, 1, window_size, window_size
    )
    kernel = kernel.expand(6, 1, window_size, window_size)
    padding = window_size // 2

    def local_mean(value: Tensor) -> Tensor:
        if padding:
            value = F.pad(value, (padding, padding, padding, padding), mode="reflect")
        return F.conv2d(value, kernel, groups=6)

    mu_x = local_mean(x)
    mu_y = local_mean(y)
    sigma_x = local_mean(x.square()) - mu_x.square()
    sigma_y = local_mean(y.square()) - mu_y.square()
    sigma_xy = local_mean(x * y) - mu_x * mu_y
    c1 = (0.01 * ranges).square().view(1, 6, 1, 1)
    c2 = (0.03 * ranges).square().view(1, 6, 1, 1)
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (
        (mu_x.square() + mu_y.square() + c1)
        * (sigma_x + sigma_y + c2)
    )
    return (numerator / denominator.clamp_min(torch.finfo(x.dtype).eps)).mean()


def phase_mae(
    estimate: Tensor,
    reference: Tensor,
    amplitude_thresholds: Tensor | list[float],
) -> Tensor:
    """Pooled circular MAE of C12, C13, and C23, reported in degrees."""
    _validate_c3_pair(estimate, reference)
    thresholds = torch.as_tensor(
        amplitude_thresholds, device=reference.device, dtype=reference.real.dtype
    )
    if (
        thresholds.shape != (3,)
        or not torch.isfinite(thresholds).all()
        or (thresholds < 0).any()
    ):
        raise ValueError("amplitude_thresholds must contain three finite nonnegative values")
    estimate_values = torch.stack(
        (estimate[..., 0, 1], estimate[..., 0, 2], estimate[..., 1, 2]), dim=-1
    )
    reference_values = torch.stack(
        (reference[..., 0, 1], reference[..., 0, 2], reference[..., 1, 2]), dim=-1
    )
    phase_difference = torch.angle(estimate_values) - torch.angle(reference_values)
    circular = torch.atan2(torch.sin(phase_difference), torch.cos(phase_difference))
    valid = reference_values.abs() >= thresholds
    if not bool(valid.any()):
        # Fully dark patches carry no pixel above the amplitude gate; the phase
        # metric is undefined rather than an error.
        return torch.tensor(float("nan"), device=reference.device, dtype=reference.real.dtype)
    return torch.rad2deg(circular.abs()[valid].mean())


def airm_mean_distance(
    estimate: Tensor, reference: Tensor, epsilon: float = 1e-8
) -> Tensor:
    """Mean pixelwise affine-invariant Riemannian distance."""
    _validate_c3_pair(estimate, reference)
    return airm_distance_sq(estimate, reference, epsilon=epsilon).clamp_min(0).sqrt().mean()


def mean_wishart_distance(
    estimate: Tensor, reference: Tensor, epsilon: float = 1e-8
) -> Tensor:
    """SAR-C2QM Wd: mean Tr(C^-1 Chat + Chat^-1 C) - 6."""
    _validate_c3_pair(estimate, reference)
    estimate_hpd, _ = ensure_hpd(estimate, epsilon=epsilon)
    reference_hpd, _ = ensure_hpd(reference, epsilon=epsilon)
    estimate_cholesky = torch.linalg.cholesky(estimate_hpd)
    reference_cholesky = torch.linalg.cholesky(reference_hpd)
    reference_inverse_estimate = torch.cholesky_solve(
        estimate_hpd, reference_cholesky
    )
    estimate_inverse_reference = torch.cholesky_solve(
        reference_hpd, estimate_cholesky
    )
    first_trace = torch.diagonal(
        reference_inverse_estimate, dim1=-2, dim2=-1
    ).sum(-1)
    second_trace = torch.diagonal(
        estimate_inverse_reference, dim1=-2, dim2=-1
    ).sum(-1)
    distance = (first_trace + second_trace).real - 6.0
    return distance.clamp_min(0).mean()


def log_euclidean_distance(estimate: Tensor, reference: Tensor) -> Tensor:
    difference = matrix_log_hpd(estimate) - matrix_log_hpd(reference)
    return torch.sqrt((difference.conj() * difference).real.sum(dim=(-2, -1))).mean()


def invalid_matrix_ratio(estimate: Tensor) -> Tensor:
    invalid = torch.linalg.eigvalsh(0.5 * (estimate + estimate.mH)).amin(dim=-1) <= 0
    return invalid.to(torch.float32).mean()


def cw_nll(
    estimate: Tensor,
    y: Tensor,
    b: Tensor,
    rn: Tensor,
    enl: float,
) -> Tensor:
    return wishart_nll(estimate, y, b, rn, enl).mean()


def empirical_interval_metrics(
    samples: Tensor,
    reference: Tensor,
    level: float = 0.95,
) -> tuple[Tensor, Tensor]:
    if not 0 < level < 1:
        raise ValueError("level must lie strictly between 0 and 1")
    sample_channels = torch.stack(
        [hermitian_to_channels(matrix_log_hpd(sample)) for sample in samples],
        dim=0,
    )
    reference_channels = hermitian_to_channels(matrix_log_hpd(reference))
    tail = (1.0 - level) / 2.0
    lower = torch.quantile(sample_channels, tail, dim=0)
    upper = torch.quantile(sample_channels, 1.0 - tail, dim=0)
    coverage = ((reference_channels >= lower) & (reference_channels <= upper)).float().mean()
    width = (upper - lower).mean()
    return coverage, width

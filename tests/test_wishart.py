import pytest
import torch

from cwg_diff.physics.observation import preset_operator, project_covariance
from cwg_diff.physics.wishart import (
    simulate_wishart_observation,
    wishart_euclidean_gradient,
    wishart_nll,
)


def fixture(dtype=torch.complex128):
    sigma = torch.tensor(
        [[2.0, 0.2 + 0.1j, 0.1], [0.2 - 0.1j, 1.5, 0.05j], [0.1, -0.05j, 1.0]],
        dtype=dtype,
    )
    b = preset_operator("DP-HH/HV", dtype=dtype)
    rn = 0.05 * torch.eye(2, dtype=dtype)
    return sigma, b, rn


def test_wishart_simulation_mean_approaches_omega() -> None:
    sigma, b, rn = fixture()
    generator = torch.Generator().manual_seed(21)
    y = simulate_wishart_observation(
        sigma, b, rn, num_looks=5000, generator=generator
    )
    omega = project_covariance(sigma, b, rn)
    torch.testing.assert_close(y, omega, atol=0.07, rtol=0.07)


def test_wishart_nll_accepts_real_enl() -> None:
    sigma, b, rn = fixture()
    y = project_covariance(sigma, b, rn)
    value = wishart_nll(sigma, y, b, rn, enl=3.5)
    assert torch.isfinite(value)
    assert not value.is_complex()


def test_wishart_nll_keeps_numerically_hermitian_trace_real_in_complex64() -> None:
    sigma = torch.tensor(
        [
            [
                0.0587267056,
                -0.1399885565 + 0.1066145524j,
                0.0038364590 + 0.0218639094j,
            ],
            [
                -0.1399885565 - 0.1066145524j,
                0.5352271199,
                0.0310893878 - 0.0586310886j,
            ],
            [
                0.0038364590 - 0.0218639094j,
                0.0310893878 + 0.0586310886j,
                0.0085065048,
            ],
        ],
        dtype=torch.complex64,
    )
    y = torch.tensor(
        [
            [1.5797989368, -0.0057244431 + 0.2566363215j],
            [-0.0057244431 - 0.2566363215j, 0.0790812373],
        ],
        dtype=torch.complex64,
    )
    y[0, 0] += 2e-7j
    b = preset_operator("DP-HH/HV", dtype=torch.complex64)
    rn = 0.01 * torch.eye(2, dtype=torch.complex64)

    value = wishart_nll(sigma, y, b, rn, enl=4.0)

    assert not value.is_complex()
    torch.testing.assert_close(
        value, torch.tensor(426.862551474993), atol=1e-3, rtol=1e-5
    )


def test_num_looks_and_enl_have_separate_domains() -> None:
    sigma, b, rn = fixture()
    with pytest.raises(ValueError, match="integer"):
        simulate_wishart_observation(sigma, b, rn, num_looks=1.5)
    y = project_covariance(sigma, b, rn)
    with pytest.raises(ValueError, match="enl"):
        wishart_nll(sigma, y, b, rn, enl=1.0)


def test_analytic_gradient_matches_directional_difference() -> None:
    sigma, b, rn = fixture()
    y = 1.2 * project_covariance(sigma, b, rn)
    direction = torch.tensor(
        [[0.3, 0.1j, 0.0], [-0.1j, -0.2, 0.05], [0.0, 0.05, 0.1]],
        dtype=torch.complex128,
    )
    enl = 4.5
    epsilon = 1e-6
    finite_difference = (
        wishart_nll(sigma + epsilon * direction, y, b, rn, enl)
        - wishart_nll(sigma - epsilon * direction, y, b, rn, enl)
    ) / (2 * epsilon)
    gradient = wishart_euclidean_gradient(sigma, y, b, rn, enl)
    analytic = torch.sum(gradient.conj() * direction).real
    torch.testing.assert_close(
        analytic, finite_difference, atol=1e-6, rtol=1e-6
    )

import math

import pytest
import torch

from cwg_diff.physics.observation import (
    preset_operator,
    project_covariance,
)


def test_hv_operator_respects_sqrt_two_basis() -> None:
    b = preset_operator("SP-HV", dtype=torch.complex128)
    expected = torch.tensor([[0, 1 / math.sqrt(2), 0]], dtype=torch.complex128)
    torch.testing.assert_close(b, expected)


def test_dp_and_cp_operator_shapes() -> None:
    assert preset_operator("DP-HH/HV").shape == (2, 3)
    cp = preset_operator("CP-RH", dtype=torch.complex128)
    expected = torch.tensor(
        [
            [1 / math.sqrt(2), -0.5j, 0],
            [0, 0.5, -1j / math.sqrt(2)],
        ],
        dtype=torch.complex128,
    )
    torch.testing.assert_close(cp, expected)


def test_projection_matches_manual_matrix_product() -> None:
    sigma = torch.diag(torch.tensor([2, 3, 4], dtype=torch.complex128))
    b = preset_operator("DP-HH/VV", dtype=torch.complex128)
    rn = 0.1 * torch.eye(2, dtype=torch.complex128)
    projected = project_covariance(sigma, b, rn)
    expected = torch.diag(torch.tensor([2.1, 4.1], dtype=torch.complex128))
    torch.testing.assert_close(projected, expected)


def test_projection_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="m,3"):
        project_covariance(
            torch.eye(3, dtype=torch.complex64),
            torch.ones(2, 2, dtype=torch.complex64),
            torch.eye(2, dtype=torch.complex64),
        )

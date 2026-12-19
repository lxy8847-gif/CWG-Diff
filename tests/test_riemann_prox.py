from itertools import pairwise

import torch

from cwg_diff.data.synthetic_c3 import generate_spatial_c3
from cwg_diff.inference.riemann_prox import (
    RiemannianProxOptions,
    riemannian_prox,
)
from cwg_diff.physics.observation import preset_operator
from cwg_diff.physics.wishart import simulate_wishart_observation


def test_accepted_prox_steps_are_hpd_and_nonincreasing() -> None:
    truth = generate_spatial_c3(1, 3, 3, seed=11, dtype=torch.complex128)
    prior = generate_spatial_c3(1, 3, 3, seed=12, dtype=torch.complex128)
    b = preset_operator("DP-HH/HV", dtype=torch.complex128)
    rn = 0.05 * torch.eye(2, dtype=torch.complex128)
    y = simulate_wishart_observation(
        truth, b, rn, num_looks=5, generator=torch.Generator().manual_seed(3)
    )
    result = riemannian_prox(
        prior,
        y,
        b,
        rn,
        enl=5.0,
        eta=0.2,
        options=RiemannianProxOptions(max_iterations=4, initial_step=0.05),
    )
    assert all(after <= before + 1e-9 for before, after in pairwise(result.objective_history))
    assert torch.linalg.eigvalsh(result.sigma).min() > 0
    assert result.accepted_steps > 0

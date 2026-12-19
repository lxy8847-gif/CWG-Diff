"""Batched reconstruction results."""

from dataclasses import dataclass

from torch import Tensor


@dataclass
class ReconstructionEnsemble:
    samples: Tensor
    mean: Tensor
    variance: Tensor
    distribution_label: str = "q_alg"

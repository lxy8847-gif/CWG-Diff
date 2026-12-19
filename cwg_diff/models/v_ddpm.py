"""Operator-conditioned Gaussian DDPM with v-prediction."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from cwg_diff.models.ddpm import GaussianDDPM


class OperatorConditionedVPredictionGaussianDDPM(GaussianDDPM):
    """Predict velocity instead of noise to avoid high-noise x0 amplification."""

    prediction_type = "v"

    def velocity_target(
        self, x0: Tensor, timesteps: Tensor, noise: Tensor
    ) -> Tensor:
        alpha_bar = self._extract(self.alpha_bars, timesteps, x0)
        return torch.sqrt(alpha_bar) * noise - torch.sqrt(1.0 - alpha_bar) * x0

    def predict_x0(
        self, xt: Tensor, timesteps: Tensor, predicted_velocity: Tensor
    ) -> Tensor:
        alpha_bar = self._extract(self.alpha_bars, timesteps, xt)
        return (
            torch.sqrt(alpha_bar) * xt
            - torch.sqrt(1.0 - alpha_bar) * predicted_velocity
        )

    def predict_noise(
        self, xt: Tensor, timesteps: Tensor, predicted_velocity: Tensor
    ) -> Tensor:
        alpha_bar = self._extract(self.alpha_bars, timesteps, xt)
        return (
            torch.sqrt(1.0 - alpha_bar) * xt
            + torch.sqrt(alpha_bar) * predicted_velocity
        )

    def training_loss(
        self,
        x0: Tensor,
        condition: Tensor,
        timesteps: Tensor | None = None,
        noise: Tensor | None = None,
    ) -> Tensor:
        if timesteps is None:
            timesteps = torch.randint(
                0, self.timesteps, (x0.shape[0],), device=x0.device
            )
        noise = torch.randn_like(x0) if noise is None else noise
        xt = self.q_sample(x0, timesteps, noise)
        target = self.velocity_target(x0, timesteps, noise)
        return F.mse_loss(self.model(xt, timesteps, condition), target)

    def p_mean_variance(
        self,
        xt: Tensor,
        timesteps: Tensor,
        condition: Tensor,
        corrected_x0: Tensor | None = None,
        predicted_velocity: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if predicted_velocity is None and corrected_x0 is None:
            predicted_velocity = self.model(xt, timesteps, condition)
        x0 = (
            corrected_x0
            if corrected_x0 is not None
            else self.predict_x0(xt, timesteps, predicted_velocity)
        )
        coefficient_x0 = self._extract(
            self.posterior_mean_coefficient_x0, timesteps, xt
        )
        coefficient_xt = self._extract(
            self.posterior_mean_coefficient_xt, timesteps, xt
        )
        mean = coefficient_x0 * x0 + coefficient_xt * xt
        variance = self._extract(self.posterior_variance, timesteps, xt)
        return mean, variance, x0

"""Noise schedule and forward process shared by the velocity predictor."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class GaussianDDPM(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
    ):
        super().__init__()
        if timesteps < 2:
            raise ValueError("timesteps must be at least 2")
        self.model = model
        self.timesteps = int(timesteps)
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        previous = torch.cat((torch.ones(1), alpha_bars[:-1]))
        posterior_variance = betas * (1.0 - previous) / (1.0 - alpha_bars)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("alpha_bars_previous", previous)
        self.register_buffer("posterior_variance", posterior_variance.clamp_min(0.0))
        self.register_buffer(
            "posterior_mean_coefficient_x0",
            betas * torch.sqrt(previous) / (1.0 - alpha_bars),
        )
        self.register_buffer(
            "posterior_mean_coefficient_xt",
            (1.0 - previous) * torch.sqrt(alphas) / (1.0 - alpha_bars),
        )

    @staticmethod
    def _extract(values: Tensor, timesteps: Tensor, reference: Tensor) -> Tensor:
        selected = values.gather(0, timesteps.to(values.device))
        return selected.reshape(reference.shape[0], *((1,) * (reference.ndim - 1)))

    def q_sample(
        self,
        x0: Tensor,
        timesteps: Tensor,
        noise: Tensor | None = None,
    ) -> Tensor:
        noise = torch.randn_like(x0) if noise is None else noise
        alpha_bar = self._extract(self.alpha_bars, timesteps, x0)
        return torch.sqrt(alpha_bar) * x0 + torch.sqrt(1.0 - alpha_bar) * noise

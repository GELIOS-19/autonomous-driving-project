################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from planning.models.config import TrajectoryHeadConfig


@dataclass(frozen=True)
class TrajectoryDistribution:
    mean: torch.Tensor
    log_std: torch.Tensor
    sample: torch.Tensor


class TrajectoryDistributionHead(nn.Module):
    """Predicts a Gaussian distribution over future trajectory points."""

    def __init__(self, config: TrajectoryHeadConfig, input_dim: int) -> None:
        super().__init__()
        self.config = config
        hidden = config.hidden_dim
        output_dim = config.output_dim
        self.mean_head = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.GELU(), nn.Linear(hidden, output_dim)
        )
        self.log_std_head = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.GELU(), nn.Linear(hidden, output_dim)
        )

    def forward(self, query: torch.Tensor) -> TrajectoryDistribution:
        mean = self.mean_head(query)
        log_std = self.log_std_head(query)
        log_std = torch.clamp(
            log_std, min=self.config.min_log_sigma, max=self.config.max_log_sigma
        )
        log_std = torch.nan_to_num(log_std, nan=0.0, posinf=self.config.max_log_sigma, neginf=self.config.min_log_sigma)
        sample = self.sample(mean, log_std)
        return TrajectoryDistribution(mean=mean, log_std=log_std, sample=sample)

    @staticmethod
    def sample(mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(mean)
        return mean + torch.exp(log_std) * noise


__all__ = ['TrajectoryDistribution', 'TrajectoryDistributionHead']

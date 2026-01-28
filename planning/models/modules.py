################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import torch
from torch import nn


class EgoStateEncoder(nn.Module):
    """Encodes the current ego state s0 into a latent query."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, ego_state: torch.Tensor) -> torch.Tensor:
        return self.net(ego_state)


class TimeEmbedding(nn.Module):
    """Learned embedding for planning time steps."""

    def __init__(self, max_horizon: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.max_horizon = max_horizon
        self.embedding = nn.Embedding(max_horizon, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, step: int, batch_size: int, device: torch.device) -> torch.Tensor:
        index = min(step, self.max_horizon - 1)
        indices = torch.full(
            (batch_size,), index, device=device, dtype=torch.long, requires_grad=False
        )
        return self.dropout(self.embedding(indices))


class PlanningPositionalEmbedding(nn.Module):
    """Positional embeddings added once to the initialized planning queries."""

    def __init__(self, max_horizon: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.max_horizon = max_horizon
        self.embedding = nn.Embedding(max_horizon, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, horizon: int, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        capped_horizon = min(horizon, self.max_horizon)
        positions = torch.arange(
            capped_horizon, device=device, dtype=torch.long, requires_grad=False
        )
        positional = self.embedding(positions)
        positional = self.dropout(positional)
        return positional.unsqueeze(0).expand(batch_size, -1, -1)


class BevQueryInitializer(nn.Module):
    """
    Seed the planning queries with a BEV-derived embedding plus position encoding
    and a learned trajectory query prior (trainable template independent of BEV).
    """

    def __init__(self, bev_channels: int, query_dim: int, dropout: float = 0.1):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(bev_channels, query_dim),
            nn.LayerNorm(query_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Learned base trajectory query that is added to every position, matching the
        # diagram's explicit query token separate from the BEV projection.
        self.query_prior = nn.Parameter(torch.zeros(1, 1, query_dim))

    def forward(
        self, bev_feature: torch.Tensor, positional: torch.Tensor
    ) -> torch.Tensor:
        bev_query = self.proj(self.pool(bev_feature))  # (batch, query_dim)
        bev_query_expanded = bev_query.unsqueeze(1).expand(-1, positional.size(1), -1)
        return positional + bev_query_expanded + self.query_prior


def build_query_encoder(
    d_model: int, num_heads: int, num_layers: int, dropout: float
) -> nn.TransformerEncoder:
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=num_heads,
        dim_feedforward=d_model * 4,
        dropout=dropout,
        activation='gelu',
        batch_first=False,
    )
    return nn.TransformerEncoder(
        encoder_layer,
        num_layers=num_layers,
        enable_nested_tensor=False,  # silence nested tensor warning for non-batch_first
    )


__all__ = [
    'BevQueryInitializer',
    'EgoStateEncoder',
    'PlanningPositionalEmbedding',
    'TimeEmbedding',
    'build_query_encoder',
]

################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from planning.models.config import ArtemisConfig
from planning.models.heads import TrajectoryDistributionHead
from planning.models.modules import (
    BevQueryInitializer,
    EgoStateEncoder,
    PlanningPositionalEmbedding,
    TimeEmbedding,
    build_query_encoder,
)
from planning.models.moe import BatchReallocationMoE


@dataclass(frozen=True)
class ArtemisOutput:
    means: torch.Tensor  # (batch, horizon, 3)
    log_stds: torch.Tensor  # (batch, horizon, 3)
    samples: torch.Tensor  # (batch, horizon, 3)
    gate_indices: torch.Tensor  # (batch, horizon, top_k)
    gate_scores: torch.Tensor  # (batch, horizon, top_k)
    planning_queries: torch.Tensor  # (batch, horizon, hidden_dim)


class ArtemisPlanner(nn.Module):
    """Autoregressive planner with mixture-of-experts routing."""

    def __init__(self, config: Optional[ArtemisConfig] = None) -> None:
        super().__init__()
        self.config = config or ArtemisConfig()
        self.query_dim = self.config.hidden_size
        self.context_dim = self.config.context_dim

        self._init_query_stack()
        self._init_embeddings()
        self._init_moe_stack()
        self._init_heads()
        self._init_causal_mask()

    def forward(
        self,
        bev_feature: torch.Tensor,
        ego_state: torch.Tensor,
        *,
        target_trajectory: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
    ) -> ArtemisOutput:
        # Guard against NaNs/Infs in inputs to prevent contaminating the network state.
        bev_feature = torch.nan_to_num(bev_feature, nan=0.0, posinf=0.0, neginf=0.0)
        ego_state = torch.nan_to_num(ego_state, nan=0.0, posinf=0.0, neginf=0.0)
        batch_size = bev_feature.size(0)
        horizon = self._resolve_horizon(target_trajectory, num_steps)
        device = bev_feature.device

        planning_queries = self._init_queries(bev_feature, batch_size, horizon, device)
        means: list[torch.Tensor] = []
        log_stds: list[torch.Tensor] = []
        samples: list[torch.Tensor] = []
        gate_indices: list[torch.Tensor] = []
        gate_scores: list[torch.Tensor] = []

        for step in range(horizon):
            encoded_queries = self._encode_history(planning_queries, step + 1)
            current_query = encoded_queries[:, step, :]
            time_embed = self.time_embedding(step, batch_size, device)
            ego_embed = self.ego_encoder(ego_state)
            history_summary = encoded_queries[:, : step + 1, :].mean(
                dim=1
            )  # aggregate Q(1:t)
            context_fused = torch.cat([time_embed, ego_embed, history_summary], dim=-1)
            routing_fused = torch.cat([time_embed, ego_embed, current_query], dim=-1)
            context = self.context_projection(context_fused)
            routing_query = self.routing_projection(routing_fused)
            moe_out, gating = self.moe(
                bev_feature=bev_feature, context=context, routing_query=routing_query
            )
            updated_query = (
                self.moe_to_query(moe_out) if self.moe_to_query is not None else moe_out
            )
            # Avoid in-place modification on a tensor needed for autograd by cloning before update.
            planning_queries = planning_queries.clone()
            planning_queries[:, step, :] = updated_query

            distribution = self.trajectory_head(updated_query)
            means.append(distribution.mean)
            log_stds.append(distribution.log_std)
            samples.append(distribution.sample)
            gate_indices.append(gating.selected_experts)
            gate_scores.append(gating.selected_scores)

        means_tensor = torch.stack(means, dim=1)
        log_stds_tensor = torch.stack(log_stds, dim=1)
        samples_tensor = torch.stack(samples, dim=1)
        gate_idx_tensor = torch.stack(gate_indices, dim=1)
        gate_scores_tensor = torch.stack(gate_scores, dim=1)

        return ArtemisOutput(
            means=means_tensor,
            log_stds=log_stds_tensor,
            samples=samples_tensor,
            gate_indices=gate_idx_tensor,
            gate_scores=gate_scores_tensor,
            planning_queries=planning_queries,
        )

    def _init_queries(
        self,
        bev_feature: torch.Tensor,
        batch_size: int,
        horizon: int,
        device: torch.device,
    ) -> torch.Tensor:
        positional = self.positional_embedding(horizon, batch_size, device)
        if positional.shape[-1] != self.query_dim:
            raise ValueError('Positional embedding dimension mismatch')
        return self.query_initializer(bev_feature, positional.clone())

    def _init_query_stack(self) -> None:
        self.query_encoder = build_query_encoder(
            self.query_dim,
            self.config.num_attention_heads,
            self.config.num_transformer_layers,
            self.config.dropout,
        )

    def _init_embeddings(self) -> None:
        self.positional_embedding = PlanningPositionalEmbedding(
            self.config.max_horizon, self.query_dim, dropout=self.config.dropout
        )
        self.time_embedding = TimeEmbedding(
            self.config.max_horizon, self.query_dim, dropout=self.config.dropout
        )
        self.ego_encoder = EgoStateEncoder(
            self.config.ego_state_dim, self.query_dim, dropout=self.config.dropout
        )
        self.query_initializer = BevQueryInitializer(
            bev_channels=self.config.bev_channels,
            query_dim=self.query_dim,
            dropout=self.config.dropout,
        )

    def _init_moe_stack(self) -> None:
        fused_dim = self.query_dim * 3
        self.context_projection = nn.Linear(fused_dim, self.context_dim)
        self.routing_projection = nn.Linear(fused_dim, self.config.routing_input_dim)
        self.moe = BatchReallocationMoE(
            self.config.moe,
            bev_channels=self.config.bev_channels,
            context_dim=self.context_dim,
            routing_dim=self.config.routing_input_dim,
        )
        self.moe_to_query = (
            nn.Linear(self.context_dim, self.query_dim)
            if self.context_dim != self.query_dim
            else None
        )

    def _init_heads(self) -> None:
        self.trajectory_head = TrajectoryDistributionHead(
            self.config.trajectory_head, input_dim=self.query_dim
        )
        self.query_norm = nn.LayerNorm(self.query_dim)

    def _init_causal_mask(self) -> None:
        causal_mask = torch.triu(
            torch.ones(
                (self.config.max_horizon, self.config.max_horizon), dtype=torch.bool
            ),
            diagonal=1,
        )
        self.register_buffer('_causal_mask', causal_mask, persistent=False)

    def _get_causal_mask(self, length: int, device: torch.device) -> torch.Tensor:
        """
        Return a causal mask on the correct device, rebuilding if it was dropped
        (e.g., older checkpoints without the buffer).
        """
        mask = getattr(self, '_causal_mask', None)
        if mask is None:
            rebuilt = torch.triu(
                torch.ones(
                    (self.config.max_horizon, self.config.max_horizon),
                    dtype=torch.bool,
                    device=device,
                ),
                diagonal=1,
            )
            self.register_buffer('_causal_mask', rebuilt, persistent=False)
            mask = rebuilt
        elif mask.device != device:
            mask = mask.to(device)
        return mask[:length, :length]

    def _encode_history(
        self, planning_queries: torch.Tensor, length: int
    ) -> torch.Tensor:
        truncated = planning_queries[:, :length, :]
        mask = self._get_causal_mask(length, planning_queries.device)
        encoded = self.query_encoder(
            truncated.transpose(0, 1),
            mask=mask,  # type: ignore[arg-type]
        ).transpose(0, 1)
        return self.query_norm(encoded)

    def _resolve_horizon(
        self, target_trajectory: Optional[torch.Tensor], requested_steps: Optional[int]
    ) -> int:
        if requested_steps is not None:
            horizon = requested_steps
        elif target_trajectory is not None:
            horizon = target_trajectory.shape[1]
        else:
            horizon = self.config.max_horizon
        if horizon > self.config.max_horizon:
            raise ValueError(
                f'Requested horizon {horizon} exceeds max_horizon={self.config.max_horizon}'
            )
        return horizon


__all__ = ['ArtemisOutput', 'ArtemisPlanner']

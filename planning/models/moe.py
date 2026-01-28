################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn

from planning.models.config import MoEConfig


@dataclass(frozen=True)
class MoEGatingInfo:
    selected_experts: torch.Tensor  # (batch, top_k)
    selected_scores: torch.Tensor  # (batch, top_k)
    routing_logits: torch.Tensor  # (batch, num_experts)


class _ExpertMLP(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BatchReallocationMoE(nn.Module):
    """Implements batch reallocation MoE with shared and private experts."""

    def __init__(
        self,
        config: MoEConfig,
        *,
        bev_channels: int,
        context_dim: int,
        routing_dim: int,
    ) -> None:
        super().__init__()
        if config.top_k > config.num_experts:
            raise ValueError('top_k cannot exceed num_experts')
        self.config = config
        self.context_dim = context_dim
        self.routing_dim = routing_dim

        self.router = nn.Sequential(
            nn.Linear(routing_dim, config.router_hidden_dim),
            nn.GELU(),
            nn.Linear(config.router_hidden_dim, config.num_experts),
        )
        self.bev_pool = nn.AdaptiveAvgPool2d(1)
        self.bev_proj = nn.Linear(bev_channels, context_dim)

        expert_input_dim = context_dim * 2
        self.private_experts = nn.ModuleList([
            _ExpertMLP(
                expert_input_dim, config.expert_hidden_dim, context_dim, config.dropout
            )
            for _ in range(config.num_experts)
        ])
        self.shared_experts = nn.ModuleList([
            _ExpertMLP(
                expert_input_dim, config.expert_hidden_dim, context_dim, config.dropout
            )
            for _ in range(config.shared_experts)
        ])
        self.output_norm = nn.LayerNorm(context_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        bev_feature: torch.Tensor,
        context: torch.Tensor,
        routing_query: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, MoEGatingInfo]:
        batch_size = context.size(0)
        device = context.device
        routing_input = context if routing_query is None else routing_query
        routing_logits = self.router(routing_input)
        topk_scores, topk_indices = torch.topk(
            routing_logits, k=self.config.top_k, dim=-1
        )
        topk_weights = torch.softmax(topk_scores, dim=-1)

        bev_tokens = self.bev_pool(bev_feature).flatten(1)
        bev_embeds = self.bev_proj(bev_tokens)
        expert_input = torch.cat([context, bev_embeds], dim=-1)

        # Batch reallocation: group samples by selected expert id to process each block contiguously.
        assignments = topk_indices.reshape(-1)
        batch_assignments = (
            torch.arange(batch_size, device=device)
            .unsqueeze(1)
            .expand(-1, self.config.top_k)
            .reshape(-1)
        )
        sorted_experts, sort_idx = torch.sort(assignments)
        sorted_batches = batch_assignments[sort_idx]
        sorted_input = expert_input[sorted_batches]
        sorted_context = context[sorted_batches]

        expert_outputs_sorted = torch.zeros(
            (sorted_input.size(0), self.context_dim),
            device=device,
            dtype=context.dtype,
        )
        if sorted_experts.numel() > 0:
            unique_experts, counts = torch.unique_consecutive(
                sorted_experts, return_counts=True
            )
            cursor = 0
            for expert_id, block_size in zip(
                unique_experts.tolist(), counts.tolist()
            ):
                block_slice = slice(cursor, cursor + block_size)
                block_input = sorted_input[block_slice]
                block_context = sorted_context[block_slice]
                shared_out = self._apply_shared(block_input)
                private_out = self.private_experts[expert_id](block_input)
                expert_outputs_sorted[block_slice] = (
                    private_out + shared_out + block_context
                )
                cursor += block_size

        unsort_idx = torch.argsort(sort_idx)
        reallocated = expert_outputs_sorted[unsort_idx].reshape(
            batch_size, self.config.top_k, self.context_dim
        )
        fused = (reallocated * topk_weights.unsqueeze(-1)).sum(dim=1)

        fused = self.output_norm(self.dropout(fused))
        gating_info = MoEGatingInfo(
            selected_experts=topk_indices.detach(),
            selected_scores=topk_weights.detach(),
            routing_logits=routing_logits.detach(),
        )
        return fused, gating_info

    def _apply_shared(self, expert_input: torch.Tensor) -> torch.Tensor:
        if len(self.shared_experts) == 0:
            return torch.zeros(
                (expert_input.size(0), self.context_dim),
                device=expert_input.device,
                dtype=expert_input.dtype,
            )
        outputs = [expert(expert_input) for expert in self.shared_experts]
        return torch.stack(outputs, dim=0).mean(dim=0)


__all__ = ['BatchReallocationMoE', 'MoEGatingInfo']

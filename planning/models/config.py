################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class MoEConfig(BaseModel):
    num_experts: int = Field(default=4, gt=0)
    shared_experts: int = Field(default=1, ge=0)
    top_k: int = Field(default=2, gt=0)
    router_hidden_dim: int = Field(default=256, gt=0)
    expert_hidden_dim: int = Field(default=256, gt=0)
    dropout: float = Field(default=0.1, ge=0.0, le=1.0)

    @field_validator('top_k')
    @classmethod
    def _ensure_top_k_not_larger(cls, value: int, info):
        num_experts = info.data.get('num_experts', 0)
        if num_experts and value > num_experts:
            raise ValueError('top_k cannot exceed num_experts')
        return value


class TrajectoryHeadConfig(BaseModel):
    hidden_dim: int = Field(default=128, gt=0)
    output_dim: int = Field(default=3, gt=0)
    min_log_sigma: float = -5.0
    max_log_sigma: float = 1.5

    @field_validator('max_log_sigma')
    @classmethod
    def _validate_log_sigma_range(cls, value: float, info):
        min_val = info.data.get('min_log_sigma', -5.0)
        if value <= min_val:
            raise ValueError('max_log_sigma must be greater than min_log_sigma')
        return value


class ArtemisConfig(BaseModel):
    bev_channels: int = Field(default=2, gt=0)
    hidden_size: int = Field(default=256, gt=0)
    ego_state_dim: int = Field(default=8, gt=0)
    max_horizon: int = Field(default=8, gt=0)
    num_transformer_layers: int = Field(default=2, gt=0)
    num_attention_heads: int = Field(default=4, gt=0)
    dropout: float = Field(default=0.1, ge=0.0, le=1.0)
    routing_dim: Optional[int] = None
    context_projection_dim: Optional[int] = None
    moe: MoEConfig = Field(default_factory=MoEConfig)
    trajectory_head: TrajectoryHeadConfig = Field(default_factory=TrajectoryHeadConfig)

    @field_validator('routing_dim', 'context_projection_dim', mode='before')
    @classmethod
    def _default_to_hidden(cls, value, info):
        if value is None:
            return info.data.get('hidden_size', 256)
        return value

    @property
    def routing_input_dim(self) -> int:
        return int(self.routing_dim or self.hidden_size)

    @property
    def context_dim(self) -> int:
        return int(self.context_projection_dim or self.hidden_size)


__all__ = ['ArtemisConfig', 'MoEConfig', 'TrajectoryHeadConfig']

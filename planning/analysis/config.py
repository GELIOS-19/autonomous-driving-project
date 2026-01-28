################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from pydantic import BaseModel, Field, field_validator

from planning.models.training.config import LossWeightsConfig, PlannerTrainingConfig


class PlanningAnalysisConfig(BaseModel):
    dataset_config_path: str = str(
        Path(__file__).resolve().parents[1] / 'config' / 'default.yml'
    )
    checkpoint_path: Optional[str] = None
    viz_frame: str = 'ego'  # one of ['ego', 'world']
    batch_size: int = 4
    num_workers: int = 2
    num_batches: int = 5
    max_samples: Optional[int] = None
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    output_dir: str = str(Path(__file__).resolve().parent / 'runs')
    loss_weights: LossWeightsConfig = Field(
        default_factory=lambda: PlannerTrainingConfig().loss_weights
    )

    @field_validator('output_dir', mode='before')
    @classmethod
    def _expand_output_dir(cls, value):
        return str(Path(value).expanduser())

    @field_validator('viz_frame')
    @classmethod
    def _validate_viz_frame(cls, value: str) -> str:
        allowed = {'ego', 'world'}
        if value not in allowed:
            raise ValueError(f'viz_frame must be one of {sorted(allowed)}')
        return value


def resolve_checkpoint_path(cfg: PlanningAnalysisConfig) -> Optional[Path]:
    if cfg.checkpoint_path is None:
        return None
    path = Path(cfg.checkpoint_path).expanduser()
    if path.exists():
        return path
    return None


__all__ = ['PlanningAnalysisConfig', 'resolve_checkpoint_path']

################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from pathlib import Path
from datetime import timedelta
from typing import Optional, Tuple

import torch
from pydantic import BaseModel, Field, field_validator

try:
    from perception.models.utils import find_project_root
except Exception:  # pragma: no cover - defensive fallback
    find_project_root = None  # type: ignore[assignment]


def _project_root() -> Path:
    if find_project_root is not None:
        try:
            return find_project_root()
        except Exception:  # pragma: no cover - fallback
            pass
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = _project_root()


class OptimizerConfig(BaseModel):
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)


class LossWeightsConfig(BaseModel):
    traj: float = 1.0
    nll: float = 1.0
    smooth: float = 0.0
    sem: float = 0.0
    cls: float = 0.0
    box: float = 0.0


class CheckpointConfig(BaseModel):
    output_dir: str = str(_project_root() / 'runs' / 'planning' / 'checkpoints')
    save_every_epochs: int = 1
    resume_from: Optional[str] = None
    keep_last_k: int = 3
    save_every: Optional[timedelta] = None

    @field_validator('save_every', mode='before')
    @classmethod
    def _parse_save_every(cls, value):
        if value is None or isinstance(value, timedelta):
            return value
        if isinstance(value, (int, float)):
            return timedelta(seconds=float(value))
        text = str(value).strip()
        if not text:
            return None
        suffix = text[-1].lower()
        if suffix in ('h', 'm', 's'):
            numeric = float(text[:-1])
            if suffix == 'h':
                return timedelta(hours=numeric)
            if suffix == 'm':
                return timedelta(minutes=numeric)
            return timedelta(seconds=numeric)
        return timedelta(seconds=float(text))


class TensorboardConfig(BaseModel):
    enabled: bool = True
    log_dir: str = str(_project_root() / 'runs' / 'planning' / 'tensorboard')
    flush_secs: int = 2


class DistributedTrainingConfig(BaseModel):
    enabled: bool = False
    backend: str = 'nccl'
    init_method: str = 'env://'


class PlannerTrainingConfig(BaseModel):
    dataset_config_path: str = str(PROJECT_ROOT / 'planning' / 'config' / 'default.yml')
    validation_dataset_config_path: Optional[str] = None
    batch_size: int = 4
    num_workers: int = 4
    max_epochs: int = 10
    max_steps_per_epoch: Optional[int] = None
    validate_every_n_epochs: Optional[int] = None
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_mixed_precision: bool = torch.cuda.is_available()
    grad_accumulation_steps: int = Field(default=1, ge=1)
    grad_clip_norm: Optional[float] = Field(default=1.0, ge=0.0)
    log_interval: int = 10
    experiment_id: str = 'planner_training'
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    loss_weights: LossWeightsConfig = Field(default_factory=LossWeightsConfig)
    checkpoints: CheckpointConfig = Field(default_factory=CheckpointConfig)
    tensorboard: TensorboardConfig = Field(default_factory=TensorboardConfig)
    distributed: DistributedTrainingConfig = Field(
        default_factory=DistributedTrainingConfig
    )


__all__ = [
    'CheckpointConfig',
    'DistributedTrainingConfig',
    'LossWeightsConfig',
    'OptimizerConfig',
    'PlannerTrainingConfig',
    'TensorboardConfig',
    'PROJECT_ROOT',
]

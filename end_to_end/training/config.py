################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path
from typing import Optional, Tuple

import torch
from pydantic import BaseModel, Field, field_validator


def find_project_root() -> Path:
    start_dir: Path = Path(__file__).resolve().parent
    current_dir: Path = start_dir
    while True:
        marker_found: bool = (current_dir / 'ROOT').exists()
        if marker_found:
            root_str: str = str(current_dir)
            if root_str not in sys.path:
                return Path(root_str)
            return current_dir
        if current_dir.parent == current_dir:
            raise RuntimeError('Could not find project root')
        current_dir = current_dir.parent


PROJECT_ROOT = find_project_root()
sys.path.insert(0, str(PROJECT_ROOT))


class OptimizerConfig(BaseModel):
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)


class LossWeightsConfig(BaseModel):
    traj: float = 1.0
    nll: float = 1.0
    smooth: float = 0.0
    sem: float = 0.0
    cls: float = 0.0
    box: float = 0.0
    perception: float = 1.0


class BackboneConfig(BaseModel):
    checkpoint_path: str = ''
    freeze_backbone: bool = True
    transfuser_preset: str = 'current'


class CheckpointConfig(BaseModel):
    output_dir: str = str(PROJECT_ROOT / 'runs' / 'end_to_end' / 'checkpoints')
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
    log_dir: str = str(PROJECT_ROOT / 'runs' / 'end_to_end' / 'tensorboard')
    flush_secs: int = 2


class DistributedTrainingConfig(BaseModel):
    enabled: bool = False
    backend: str = 'nccl'
    init_method: str = 'env://'


class EndToEndTrainingConfig(BaseModel):
    dataset_config_path: str = str(PROJECT_ROOT / 'planning' / 'config' / 'default.yml')
    validation_dataset_config_path: Optional[str] = None
    batch_size: int = 2
    num_workers: int = 4
    max_epochs: int = 5
    max_steps_per_epoch: Optional[int] = None
    validate_every_n_epochs: Optional[int] = None
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_mixed_precision: bool = torch.cuda.is_available()
    grad_accumulation_steps: int = Field(default=1, ge=1)
    grad_clip_norm: Optional[float] = None
    log_interval: int = 10
    use_perception_loss: bool = True
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    loss_weights: LossWeightsConfig = Field(default_factory=LossWeightsConfig)
    backbone: BackboneConfig = Field(default_factory=BackboneConfig)
    checkpoints: CheckpointConfig = Field(default_factory=CheckpointConfig)
    tensorboard: TensorboardConfig = Field(default_factory=TensorboardConfig)
    distributed: DistributedTrainingConfig = Field(
        default_factory=DistributedTrainingConfig
    )


__all__ = [
    'BackboneConfig',
    'CheckpointConfig',
    'DistributedTrainingConfig',
    'EndToEndTrainingConfig',
    'LossWeightsConfig',
    'OptimizerConfig',
    'TensorboardConfig',
]

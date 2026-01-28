################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from datetime import timedelta
from typing import Literal, Optional, Tuple

import torch
from pydantic import BaseModel, Field, field_validator

from perception.models.utils import find_project_root

PROJECT_ROOT = find_project_root()


class OptimizerConfig(BaseModel):
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    betas: Tuple[float, float] = (0.9, 0.999)


class LossWeightConfig(BaseModel):
    segmentation: float = 5.0
    segmentation_dice_weight: float = 0.5
    segmentation_label_smoothing: float = 0.05
    depth: float = 5.0
    hd_map: float = 1.0
    vehicle_heatmap: float = 1.0
    vehicle_orientation: float = 1.0
    vehicle_regression: float = 1.0


class DecoderConfig(BaseModel):
    decoder_input_level: Literal['p2', 'p3', 'p4', 'p5'] = 'p2'
    segmentation_num_classes: int = 20
    segmentation_ignore_index: int = 255
    depth_apply_sigmoid: bool = True
    hd_map_num_classes: int = 3
    vehicle_orientation_bins: int = 12
    vehicle_head_channels: int = 64


class TensorboardConfig(BaseModel):
    enabled: bool = True
    log_dir: str = str(PROJECT_ROOT / 'runs' / 'perception' / 'tensorboard')
    flush_secs: int = 2


class DistributedTrainingConfig(BaseModel):
    enabled: bool = False
    backend: Literal['nccl', 'gloo'] = 'nccl'
    init_method: str = 'env://'


class CheckpointConfig(BaseModel):
    output_dir: str = str(PROJECT_ROOT / 'runs' / 'perception' / 'checkpoints')
    save_every_epochs: int = 1
    resume_from: Optional[str] = None
    keep_last_k: int = 3
    save_every: Optional[timedelta] = timedelta(minutes=50)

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


class AuxiliaryTrainingConfig(BaseModel):
    dataset_config_path: str = str(
        PROJECT_ROOT / 'perception' / 'configs' / 'default.yml'
    )
    validation_dataset_config_path: Optional[str] = None
    batch_size: int = 10
    num_workers: int = 8
    max_epochs: int = 30
    max_steps_per_epoch: Optional[int] = None
    validate_every_n_epochs: Optional[int] = None
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    log_interval: int = 10
    use_mixed_precision: bool = False
    grad_accumulation_steps: int = Field(default=1, ge=1)
    grad_clip_norm: Optional[float] = None
    experiment_id: str = 'auxiliary_training'
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    losses: LossWeightConfig = Field(default_factory=LossWeightConfig)
    decoders: DecoderConfig = Field(default_factory=DecoderConfig)
    tensorboard: TensorboardConfig = Field(default_factory=TensorboardConfig)
    distributed: DistributedTrainingConfig = Field(
        default_factory=DistributedTrainingConfig
    )
    checkpoints: CheckpointConfig = Field(default_factory=CheckpointConfig)


__all__ = [
    'AuxiliaryTrainingConfig',
    'CheckpointConfig',
    'DecoderConfig',
    'DistributedTrainingConfig',
    'LossWeightConfig',
    'OptimizerConfig',
    'TensorboardConfig',
]

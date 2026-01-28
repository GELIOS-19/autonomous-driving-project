################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from planning.models import ArtemisConfig, ArtemisPlanner
from planning.models.training.config import PlannerTrainingConfig

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - tensorboard optional
    SummaryWriter = None


def build_model(
    config: PlannerTrainingConfig, planner_config: Optional[ArtemisConfig] = None
) -> nn.Module:
    if planner_config is None:
        planner_config = ArtemisConfig()
    return ArtemisPlanner(planner_config)


def build_optimizer(
    parameters: Sequence[nn.Parameter], config: PlannerTrainingConfig
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        parameters,
        lr=config.optimizer.learning_rate,
        weight_decay=config.optimizer.weight_decay,
        betas=config.optimizer.betas,
    )


def maybe_create_summary_writer(
    config: PlannerTrainingConfig,
) -> Optional['SummaryWriter']:
    if not config.tensorboard.enabled:
        return None
    if SummaryWriter is None:
        raise ImportError(
            'TensorBoard not available. Install tensorboard or disable it in config.'
        )
    return SummaryWriter(
        log_dir=str(config.tensorboard.log_dir),
        flush_secs=config.tensorboard.flush_secs,
    )


__all__ = [
    'build_model',
    'build_optimizer',
    'maybe_create_summary_writer',
    'SummaryWriter',
]

################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from end_to_end.training.config import EndToEndTrainingConfig
from end_to_end.model import EndToEndModel
from perception.backbone import PerceptionBackbone, PerceptionBackboneConfig
from perception.models.training.config import DecoderConfig
from planning.models import ArtemisConfig

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - tensorboard optional
    SummaryWriter = None


def build_model(
    config: EndToEndTrainingConfig, planner_config: Optional[ArtemisConfig] = None
) -> nn.Module:
    planner_cfg = planner_config or ArtemisConfig()
    backbone_cfg = PerceptionBackboneConfig(
        checkpoint_path=config.backbone.checkpoint_path,
        freeze_backbone=config.backbone.freeze_backbone,
        transfuser_preset=config.backbone.transfuser_preset,
    )
    if config.use_perception_loss and backbone_cfg.freeze_backbone:
        backbone_cfg.freeze_backbone = False
    backbone = PerceptionBackbone(backbone_cfg)
    decoder_cfg = DecoderConfig()
    return EndToEndModel(
        backbone=backbone,
        planner_config=planner_cfg,
        enable_perception_loss=config.use_perception_loss,
        perception_decoder_config=decoder_cfg,
    )


def build_optimizer(
    parameters: Sequence[nn.Parameter], config: EndToEndTrainingConfig
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        parameters,
        lr=config.optimizer.learning_rate,
        weight_decay=config.optimizer.weight_decay,
        betas=config.optimizer.betas,
    )


def maybe_create_summary_writer(
    config: EndToEndTrainingConfig,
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

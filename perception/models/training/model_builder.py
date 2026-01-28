################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

from perception.models.decoders import (
    CenterNetDecoder,
    CenterNetDecoderConfig,
    DepthDecoder,
    DepthDecoderConfig,
    HDMapDecoder,
    HDMapDecoderConfig,
    SemanticSegmentationDecoder,
    SemanticSegmentationDecoderConfig,
)
from perception.models.transfuser import TransFuser, TransFuserConfig

from .config import AuxiliaryTrainingConfig

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - tensorboard is optional
    SummaryWriter = None


def build_model_and_heads(
    config: AuxiliaryTrainingConfig, *, model_config: Optional[TransFuserConfig] = None
) -> Tuple[
    TransFuser,
    SemanticSegmentationDecoder,
    DepthDecoder,
    HDMapDecoder,
    CenterNetDecoder,
]:
    model = TransFuser(model_config)
    seg_decoder_config = SemanticSegmentationDecoderConfig(
        num_classes=config.decoders.segmentation_num_classes, apply_softmax=False
    )
    depth_decoder_config = DepthDecoderConfig(
        apply_sigmoid=config.decoders.depth_apply_sigmoid
    )
    hd_map_decoder_config = HDMapDecoderConfig(
        num_classes=config.decoders.hd_map_num_classes
    )
    vehicle_decoder_config = CenterNetDecoderConfig(
        num_orientation_bins=config.decoders.vehicle_orientation_bins,
        head_channels=config.decoders.vehicle_head_channels,
    )
    seg_decoder = SemanticSegmentationDecoder(seg_decoder_config)
    depth_decoder = DepthDecoder(depth_decoder_config)
    hd_map_decoder = HDMapDecoder(hd_map_decoder_config)
    vehicle_decoder = CenterNetDecoder(vehicle_decoder_config)
    return (model, seg_decoder, depth_decoder, hd_map_decoder, vehicle_decoder)


def build_optimizer(
    parameters: Sequence[nn.Parameter], config: AuxiliaryTrainingConfig
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        parameters,
        lr=config.optimizer.learning_rate,
        weight_decay=config.optimizer.weight_decay,
        betas=config.optimizer.betas,
    )


def maybe_create_summary_writer(
    config: AuxiliaryTrainingConfig,
) -> Optional['SummaryWriter']:
    if not config.tensorboard.enabled:
        return None
    if SummaryWriter is None:
        raise ImportError(
            'TensorBoard is not available. Install tensorboard or disable tensorboard logging in the config.'
        )
    log_dir = str(config.tensorboard.log_dir)
    return SummaryWriter(log_dir=log_dir, flush_secs=config.tensorboard.flush_secs)


__all__ = [
    'build_model_and_heads',
    'build_optimizer',
    'maybe_create_summary_writer',
    'SummaryWriter',
]

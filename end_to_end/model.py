################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn

from perception.backbone import PerceptionBackbone, PerceptionBackboneConfig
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
from perception.models.training.config import DecoderConfig
from planning.models import ArtemisConfig, ArtemisOutput, ArtemisPlanner


@dataclass(frozen=True)
class EndToEndOutput:
    planning: ArtemisOutput
    perception: Dict[str, torch.Tensor | tuple[torch.Tensor, ...]]


class EndToEndModel(nn.Module):
    """Wrapper that feeds TransFuser BEV features into Artemis."""

    def __init__(
        self,
        *,
        backbone_config: Optional[PerceptionBackboneConfig] = None,
        planner_config: Optional[ArtemisConfig] = None,
        backbone: Optional[PerceptionBackbone] = None,
        planner: Optional[ArtemisPlanner] = None,
        enable_perception_loss: bool = False,
        perception_decoder_config: Optional[DecoderConfig] = None,
    ) -> None:
        super().__init__()
        if backbone is None and backbone_config is None:
            raise ValueError('Provide either a backbone instance or backbone_config.')

        self.backbone = backbone or PerceptionBackbone(backbone_config)  # type: ignore[arg-type]
        backbone_device = getattr(self.backbone, 'device', None)
        self.device = torch.device(backbone_device or self._infer_device())

        planner_cfg = planner_config or ArtemisConfig()
        planner_cfg = self._align_planner_config(planner_cfg, self.backbone)
        self.planner = planner or ArtemisPlanner(planner_cfg)
        self.planner.to(self.device)

        self.perception_heads: Optional[nn.Module] = None
        if enable_perception_loss:
            self.perception_heads = self._build_perception_heads(
                perception_decoder_config or DecoderConfig()
            )
            self.perception_heads.to(self.device)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        target_trajectory: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
    ) -> EndToEndOutput:
        if 'ego_state' not in batch:
            raise ValueError('Batch must include ego_state for EndToEndModel.')

        perception_outputs = self.backbone(batch)
        bev_feature = perception_outputs.get('bev_features')
        if bev_feature is None:
            raise ValueError('Perception backbone did not produce bev_features.')

        device = bev_feature.device
        if device != self.device:
            # Keep planner and auxiliary heads on the same device as the backbone output.
            self.device = device
            self.planner.to(device)
            if self.perception_heads is not None:
                self.perception_heads.to(device)

        ego_state = batch['ego_state'].to(device, non_blocking=True)
        planning = self.planner(
            bev_feature=bev_feature,
            ego_state=ego_state,
            target_trajectory=target_trajectory,
            num_steps=num_steps,
        )
        return EndToEndOutput(planning=planning, perception=perception_outputs)

    def _infer_device(self) -> torch.device:
        params = list(self.backbone.parameters())
        if params:
            return params[0].device
        return torch.device('cpu')

    @staticmethod
    def _align_planner_config(
        planner_cfg: ArtemisConfig, backbone: PerceptionBackbone
    ) -> ArtemisConfig:
        perception_model = getattr(backbone, 'perception_model', None)
        model_config = (
            getattr(perception_model, 'config', None) if perception_model else None
        )
        backbone_channels = (
            getattr(model_config, 'fpn_channels', None) if model_config else None
        )
        if backbone_channels is None:
            raise ValueError('Backbone is missing perception_model.config.fpn_channels')
        if planner_cfg.bev_channels != int(backbone_channels):
            planner_cfg = planner_cfg.model_copy(
                update={'bev_channels': int(backbone_channels)}
            )
        return planner_cfg

    @staticmethod
    def _build_perception_heads(decoder_cfg: DecoderConfig) -> nn.Module:
        class _PerceptionHeads(nn.Module):
            def __init__(self, cfg: DecoderConfig):
                super().__init__()
                self.segmentation = SemanticSegmentationDecoder(
                    SemanticSegmentationDecoderConfig(
                        num_classes=cfg.segmentation_num_classes, apply_softmax=False
                    )
                )
                self.depth = DepthDecoder(
                    DepthDecoderConfig(apply_sigmoid=cfg.depth_apply_sigmoid)
                )
                self.hd_map = HDMapDecoder(
                    HDMapDecoderConfig(num_classes=cfg.hd_map_num_classes)
                )
                self.vehicle = CenterNetDecoder(
                    CenterNetDecoderConfig(
                        num_orientation_bins=cfg.vehicle_orientation_bins,
                        head_channels=cfg.vehicle_head_channels,
                    )
                )

        return _PerceptionHeads(decoder_cfg)


__all__ = ['EndToEndModel', 'EndToEndOutput']

################################################################################
# Authors: Arjun Sheshadri
################################################################################

import warnings
from typing import List, Literal, Optional, Tuple

import timm
import torch
import torch.nn as nn
from pydantic import BaseModel


class ConvolutionalEncoder(nn.Module):
    def __init__(
        self,
        *,
        architecture: str,
        pretrained: bool,
        in_channels: int,
        out_indices: Tuple[int, int, int, int],
        target_channels_per_scale: Tuple[int, int, int, int],
    ):
        super().__init__()
        self.architecture = architecture
        self.pretrained = pretrained
        self.in_channels = in_channels
        self.out_indices = out_indices
        self.target_channels_per_scale = target_channels_per_scale

        def _instantiate_backbone(pretrained_flag: bool) -> nn.Module:
            return timm.create_model(
                self.architecture,
                pretrained=pretrained_flag,
                in_chans=self.in_channels,
                features_only=True,
                out_indices=self.out_indices,
            )

        try:
            self.backbone: nn.Module = _instantiate_backbone(self.pretrained)
        except Exception as exc:
            if not self.pretrained:
                raise
            warnings.warn(
                f'Falling back to randomly initialized {self.architecture} weights because pretrained weights could not be loaded: {exc}'
            )
            self.backbone = _instantiate_backbone(False)

        backbone_channels_per_stage: List[int] = [
            self.backbone.feature_info[i]['num_chs'] for i in self.out_indices
        ]

        projection_layers: List[nn.Module] = []
        stage_index: int = 0
        while stage_index < len(backbone_channels_per_stage):
            input_channels_for_stage: int = backbone_channels_per_stage[stage_index]
            output_channels_for_stage: int = self.target_channels_per_scale[stage_index]
            projection_layers.append(
                nn.Conv2d(
                    input_channels_for_stage,
                    output_channels_for_stage,
                    kernel_size=1,
                    bias=True,
                )
            )
            stage_index += 1
        self.channel_alignment_projections = nn.ModuleList(projection_layers)

    def forward(self, input_tensor: torch.Tensor) -> List[torch.Tensor]:
        raw_feature_maps_per_scale: List[torch.Tensor] = self.backbone(input_tensor)
        projected_feature_maps_per_scale: List[torch.Tensor] = []
        scale_index: int = 0
        while scale_index < len(raw_feature_maps_per_scale):
            current_feature_map: torch.Tensor = raw_feature_maps_per_scale[scale_index]
            current_projection_layer: nn.Module = self.channel_alignment_projections[
                scale_index
            ]
            projected_feature_map: torch.Tensor = current_projection_layer(
                current_feature_map
            )
            projected_feature_maps_per_scale.append(projected_feature_map)
            scale_index += 1
        return projected_feature_maps_per_scale


class CameraFrontEncoderConfig(BaseModel):
    architecture: Literal['regnety_032'] = 'regnety_032'
    pretrained: bool = True
    out_indices: Tuple[int, int, int, int] = (1, 2, 3, 4)
    target_channels_per_scale: Tuple[int, int, int, int] = (128, 320, 768, 1792)


class CameraFrontEncoder(nn.Module):
    def __init__(self, config: Optional[CameraFrontEncoderConfig] = None):
        super().__init__()
        self.config = config or CameraFrontEncoderConfig()
        self.encoder = ConvolutionalEncoder(
            architecture=self.config.architecture,
            pretrained=self.config.pretrained,
            in_channels=3,
            out_indices=self.config.out_indices,
            target_channels_per_scale=self.config.target_channels_per_scale,
        )

    def forward(self, image_tensor: torch.Tensor) -> List[torch.Tensor]:
        return self.encoder(image_tensor)


class LidarBevEncoderConfig(BaseModel):
    architecture: Literal['regnety_032'] = 'regnety_032'
    pretrained: bool = False
    in_channels: int = 2
    out_indices: Tuple[int, int, int, int] = (1, 2, 3, 4)
    target_channels_per_scale: Tuple[int, int, int, int] = (128, 320, 768, 1792)


class LidarBevEncoder(nn.Module):
    def __init__(self, config: Optional[LidarBevEncoderConfig] = None):
        super().__init__()
        self.config = config or LidarBevEncoderConfig()
        self.encoder = ConvolutionalEncoder(
            architecture=self.config.architecture,
            pretrained=self.config.pretrained,
            in_channels=self.config.in_channels,
            out_indices=self.config.out_indices,
            target_channels_per_scale=self.config.target_channels_per_scale,
        )

    def forward(self, bev_tensor: torch.Tensor) -> List[torch.Tensor]:
        return self.encoder(bev_tensor)

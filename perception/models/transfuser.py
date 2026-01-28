################################################################################
# Authors: Jack Warren, Arjun Sheshadri
################################################################################

from typing import List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel

from .encoders import (
    CameraFrontEncoder,
    CameraFrontEncoderConfig,
    LidarBevEncoder,
    LidarBevEncoderConfig,
)
from .transformers import FusionTransformer, FusionTransformerConfig


def build_transfuser_config(
    preset: Literal['current', 'legacy_small'] = 'current',
) -> 'TransFuserConfig':
    if preset == 'legacy_small':
        legacy_channels = (72, 216, 576, 1512)
        camera = CameraFrontEncoderConfig(target_channels_per_scale=legacy_channels)
        lidar = LidarBevEncoderConfig(target_channels_per_scale=legacy_channels)
        fusion = FusionTransformerConfig(channels_per_scale=legacy_channels)
        return TransFuserConfig(
            camera_encoder=camera,
            lidar_encoder=lidar,
            fusion=fusion,
            embedding_dim=512,
            fpn_channels=256,
        )
    camera = CameraFrontEncoderConfig()
    lidar = LidarBevEncoderConfig()
    fusion = FusionTransformerConfig()
    return TransFuserConfig(camera_encoder=camera, lidar_encoder=lidar, fusion=fusion)


class TransFuserConfig(BaseModel):
    camera_encoder: CameraFrontEncoderConfig
    lidar_encoder: LidarBevEncoderConfig
    fusion: FusionTransformerConfig
    embedding_dim: int = 1024
    fpn_channels: int = 512
    fpn_upsample_factor: int = 2  # 2x per stage (s4->s3->s2->s1)


class TransFuser(nn.Module):
    def __init__(self, config: Optional[TransFuserConfig] = None):
        super().__init__()
        if config is None:
            self.config = build_transfuser_config('current')
        else:
            self.config = config

        self.camera_encoder = CameraFrontEncoder(self.config.camera_encoder)
        self.lidar_encoder = LidarBevEncoder(self.config.lidar_encoder)
        self.fusion_transformer = FusionTransformer(self.config.fusion)

        deepest_channels: int = self.config.fusion.channels_per_scale[-1]
        self.change_channel_conv_image = nn.Conv2d(
            deepest_channels, self.config.embedding_dim, kernel_size=1
        )
        self.change_channel_conv_lidar = nn.Conv2d(
            deepest_channels, self.config.embedding_dim, kernel_size=1
        )

        self.global_pool_image = nn.AdaptiveAvgPool2d(1)
        self.global_pool_lidar = nn.AdaptiveAvgPool2d(1)
        self.relu_activation = nn.ReLU(inplace=True)
        self.upsample = nn.Upsample(
            scale_factor=self.config.fpn_upsample_factor,
            mode='bilinear',
            align_corners=False,
        )

        # existing heads
        self.fpn_reduce_c5 = nn.Conv2d(
            self.config.embedding_dim, self.config.fpn_channels, kernel_size=1
        )
        self.fpn_up_conv5 = nn.Conv2d(
            self.config.fpn_channels, self.config.fpn_channels, kernel_size=1
        )
        self.fpn_up_conv4 = nn.Conv2d(
            self.config.fpn_channels, self.config.fpn_channels, kernel_size=1
        )
        self.fpn_up_conv3 = nn.Conv2d(
            self.config.fpn_channels, self.config.fpn_channels, kernel_size=1
        )

        # NEW: lateral projections from fused C4/C3/C2 into FPN channels
        c2_ch, c3_ch, c4_ch, _ = self.config.fusion.channels_per_scale
        self.fpn_lateral_c4 = nn.Conv2d(c4_ch, self.config.fpn_channels, kernel_size=1)
        self.fpn_lateral_c3 = nn.Conv2d(c3_ch, self.config.fpn_channels, kernel_size=1)
        self.fpn_lateral_c2 = nn.Conv2d(c2_ch, self.config.fpn_channels, kernel_size=1)

    def _top_down_fpn(
        self,
        fused_lidar_feature_maps: List[torch.Tensor],
        fused_lidar_deep_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c2 = fused_lidar_feature_maps[0]
        c3 = fused_lidar_feature_maps[1]
        c4 = fused_lidar_feature_maps[2]

        p5 = self.relu_activation(self.fpn_reduce_c5(fused_lidar_deep_emb))

        p4_input = self.fpn_lateral_c4(c4) + F.interpolate(
            p5, size=c4.shape[-2:], mode='bilinear', align_corners=False
        )
        p4 = self.relu_activation(self.fpn_up_conv5(p4_input))

        p3_input = self.fpn_lateral_c3(c3) + F.interpolate(
            p4, size=c3.shape[-2:], mode='bilinear', align_corners=False
        )
        p3 = self.relu_activation(self.fpn_up_conv4(p3_input))

        p2_input = self.fpn_lateral_c2(c2) + F.interpolate(
            p3, size=c2.shape[-2:], mode='bilinear', align_corners=False
        )
        p2 = self.relu_activation(self.fpn_up_conv3(p2_input))

        return p2, p3, p4, p5

    def forward(
        self,
        image_rgb: torch.Tensor,
        lidar_bev: torch.Tensor,
        velocity: Optional[torch.Tensor] = None,
    ) -> Tuple[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        camera_feature_maps: List[torch.Tensor] = self.camera_encoder(image_rgb)
        lidar_feature_maps: List[torch.Tensor] = self.lidar_encoder(lidar_bev)

        fused_camera_maps, fused_lidar_maps = self.fusion_transformer(
            image_feature_maps_per_scale=camera_feature_maps,
            lidar_feature_maps_per_scale=lidar_feature_maps,
            velocity=velocity if (self.config.fusion.use_velocity) else None,
        )

        fused_camera_deep: torch.Tensor = fused_camera_maps[-1]
        fused_lidar_deep: torch.Tensor = fused_lidar_maps[-1]

        fused_camera_deep_emb: torch.Tensor = self.change_channel_conv_image(
            fused_camera_deep
        )
        fused_lidar_deep_emb: torch.Tensor = self.change_channel_conv_lidar(
            fused_lidar_deep
        )

        image_vector_512: torch.Tensor = self.global_pool_image(
            fused_camera_deep_emb
        ).flatten(1)
        lidar_vector_512: torch.Tensor = self.global_pool_lidar(
            fused_lidar_deep_emb
        ).flatten(1)
        fused_environment_embedding: torch.Tensor = (
            image_vector_512 + lidar_vector_512
        )  # Fig. 2 sum of 512-d vecs
        # (Paper describes 512-d vectors per branch combined via element-wise sum.) :contentReference[oaicite:4]{index=4}

        # NEW: pass all fused lidar scales into FPN
        fpn_p2, fpn_p3, fpn_p4, fpn_p5 = self._top_down_fpn(
            fused_lidar_feature_maps=fused_lidar_maps,
            fused_lidar_deep_emb=fused_lidar_deep_emb,
        )

        return (
            (fpn_p2, fpn_p3, fpn_p4, fpn_p5),
            fused_camera_deep_emb,
            fused_environment_embedding,
        )


__all__ = ['TransFuser', 'TransFuserConfig', 'build_transfuser_config']

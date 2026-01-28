################################################################################
# Authors: Jack Warren, Arjun Sheshadri
################################################################################

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch import nn


class FusionTransformerConfig(BaseModel):
    channels_per_scale: Tuple[int, int, int, int] = (128, 320, 768, 1792)
    image_anchor_hw: Tuple[int, int] = (5, 22)
    lidar_anchor_hw: Tuple[int, int] = (8, 8)
    num_heads: int = 8
    mlp_expansion: int = 4
    num_layers_per_scale: int = 1
    emb_dropout: float = 0.0
    attn_dropout: float = 0.0
    resid_dropout: float = 0.0
    use_velocity: bool = True  # velocity as a single scalar per batch element


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        attn_dropout: float,
        resid_dropout: float,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=True,
            bias=True,
            add_bias_kv=False,
            add_zero_attn=False,
        )
        self.residual_dropout = nn.Dropout(resid_dropout)

    def forward(self, token_sequence: torch.Tensor) -> torch.Tensor:
        attended_tokens, _ = self.attn(
            token_sequence, token_sequence, token_sequence, need_weights=False
        )
        output_tokens = self.residual_dropout(attended_tokens)
        return output_tokens


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        mlp_expansion: int,
        attn_dropout: float,
        resid_dropout: float,
        emb_dropout: float,
    ):
        super().__init__()
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=mlp_expansion * embedding_dim,
            dropout=attn_dropout,
            activation='relu',
            batch_first=True,
            norm_first=True,
        )

    def forward(self, token_sequence: torch.Tensor) -> torch.Tensor:
        return self.transformer_layer(token_sequence)


class FusionTransformer(nn.Module):
    def __init__(self, config: Optional[FusionTransformerConfig] = None):
        super().__init__()
        self.config = config or FusionTransformerConfig()

        self.image_anchor_pool = nn.AdaptiveAvgPool2d(self.config.image_anchor_hw)
        self.lidar_anchor_pool = nn.AdaptiveAvgPool2d(self.config.lidar_anchor_hw)

        total_tokens_per_scale = (
            self.config.image_anchor_hw[0] * self.config.image_anchor_hw[1]
        ) + (self.config.lidar_anchor_hw[0] * self.config.lidar_anchor_hw[1])

        positional_parameters: List[nn.Parameter] = []
        transformer_stacks: List[nn.Module] = []
        velocity_projections: List[nn.Module] = []

        scale_index: int = 0
        while scale_index < 4:
            embedding_dim_for_scale = self.config.channels_per_scale[scale_index]
            positional_parameters.append(
                nn.Parameter(
                    torch.zeros(1, total_tokens_per_scale, embedding_dim_for_scale)
                )
            )
            block_list: List[nn.Module] = []
            layer_index: int = 0
            while layer_index < self.config.num_layers_per_scale:
                block_list.append(
                    TransformerBlock(
                        embedding_dim=embedding_dim_for_scale,
                        num_heads=self.config.num_heads,
                        mlp_expansion=self.config.mlp_expansion,
                        attn_dropout=self.config.attn_dropout,
                        resid_dropout=self.config.resid_dropout,
                        emb_dropout=self.config.emb_dropout,
                    )
                )
                layer_index += 1
            transformer_stacks.append(nn.Sequential(*block_list))
            if self.config.use_velocity:
                velocity_projections.append(nn.Linear(1, embedding_dim_for_scale))
            scale_index += 1

        self.positional_embeddings = nn.ParameterList(positional_parameters)
        self.transformers_per_scale = nn.ModuleList(transformer_stacks)
        self.velocity_projections_per_scale = (
            nn.ModuleList(velocity_projections) if self.config.use_velocity else None
        )

    def _pool_and_tokenize(
        self, feature_map: torch.Tensor, anchor_pool: nn.Module
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        pooled_map = anchor_pool(feature_map)
        pooled_height, pooled_width = (pooled_map.shape[-2], pooled_map.shape[-1])
        token_sequence = pooled_map.flatten(2).transpose(1, 2)
        return token_sequence, (pooled_height, pooled_width)

    def _untokenize(
        self, token_sequence: torch.Tensor, spatial_hw: Tuple[int, int]
    ) -> torch.Tensor:
        batch_size, num_tokens, embedding_dim = token_sequence.shape
        pooled_height, pooled_width = spatial_hw
        feature_map = token_sequence.transpose(1, 2).reshape(
            batch_size, embedding_dim, pooled_height, pooled_width
        )
        return feature_map

    def forward(
        self,
        image_feature_maps_per_scale: List[torch.Tensor],
        lidar_feature_maps_per_scale: List[torch.Tensor],
        velocity: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        fused_image_feature_maps: List[torch.Tensor] = []
        fused_lidar_feature_maps: List[torch.Tensor] = []

        scale_index: int = 0
        while scale_index < 4:
            image_map: torch.Tensor = image_feature_maps_per_scale[scale_index]
            lidar_map: torch.Tensor = lidar_feature_maps_per_scale[scale_index]

            embedding_dim_expected = self.config.channels_per_scale[scale_index]
            assert image_map.shape[1] == embedding_dim_expected
            assert lidar_map.shape[1] == embedding_dim_expected

            original_image_h, original_image_w = (
                image_map.shape[-2],
                image_map.shape[-1],
            )
            original_lidar_h, original_lidar_w = (
                lidar_map.shape[-2],
                lidar_map.shape[-1],
            )

            image_tokens, image_anchor_hw = self._pool_and_tokenize(
                image_map, self.image_anchor_pool
            )
            lidar_tokens, lidar_anchor_hw = self._pool_and_tokenize(
                lidar_map, self.lidar_anchor_pool
            )

            concatenated_tokens = torch.cat([image_tokens, lidar_tokens], dim=1)

            concatenated_tokens = (
                concatenated_tokens + self.positional_embeddings[scale_index]
            )

            if self.config.use_velocity:
                if velocity is None:
                    raise ValueError(
                        'Velocity tensor is required when use_velocity=True.'
                    )
                if velocity.dim() == 1:
                    velocity = velocity.unsqueeze(1)
                velocity_embedding = self.velocity_projections_per_scale[scale_index](
                    velocity
                )
                concatenated_tokens = (
                    concatenated_tokens + velocity_embedding.unsqueeze(1)
                )

            fused_tokens = self.transformers_per_scale[scale_index](concatenated_tokens)

            num_image_tokens = image_anchor_hw[0] * image_anchor_hw[1]
            fused_image_tokens = fused_tokens[:, :num_image_tokens, :]
            fused_lidar_tokens = fused_tokens[:, num_image_tokens:, :]

            fused_image_pooled_map = self._untokenize(
                fused_image_tokens, image_anchor_hw
            )
            fused_lidar_pooled_map = self._untokenize(
                fused_lidar_tokens, lidar_anchor_hw
            )

            fused_image_resized = F.interpolate(
                fused_image_pooled_map,
                size=(original_image_h, original_image_w),
                mode='bilinear',
                align_corners=False,
            )
            fused_lidar_resized = F.interpolate(
                fused_lidar_pooled_map,
                size=(original_lidar_h, original_lidar_w),
                mode='bilinear',
                align_corners=False,
            )

            fused_image_output = image_map + fused_image_resized
            fused_lidar_output = lidar_map + fused_lidar_resized

            fused_image_feature_maps.append(fused_image_output)
            fused_lidar_feature_maps.append(fused_lidar_output)

            scale_index += 1

        return fused_image_feature_maps, fused_lidar_feature_maps

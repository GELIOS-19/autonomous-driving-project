################################################################################
# Authors: Arjun Sheshadri
################################################################################

from typing import Any, Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel


class ConvolutionalDecoderConfig(BaseModel):
    latent_dim: int = 512
    deconv_channel_num_1: int = 256
    deconv_channel_num_2: int = 128
    deconv_channel_num_3: int = 64
    deconv_scale_factor_1: int = 2
    deconv_scale_factor_2: int = 2
    output_channels: int = 1
    final_activation: Literal['none', 'sigmoid', 'softmax', 'tanh'] = 'none'
    softmax_dim: int = 1
    use_batch_norm: bool = True


class ConvolutionalDecoder(nn.Module):
    def __init__(self, config: Optional[ConvolutionalDecoderConfig] = None):
        super().__init__()
        self.config = config or ConvolutionalDecoderConfig()
        self.input_channel_projection: nn.Module = nn.Identity()
        self._expected_in_channels: int = self.config.latent_dim

        self.deconv_block_1 = nn.Sequential(
            *self._conv_block(
                self._expected_in_channels, self.config.deconv_channel_num_1
            ),
            *self._conv_block(
                self.config.deconv_channel_num_1, self.config.deconv_channel_num_2
            ),
        )

        self.deconv_block_2 = nn.Sequential(
            *self._conv_block(
                self.config.deconv_channel_num_2, self.config.deconv_channel_num_3
            ),
            *self._conv_block(
                self.config.deconv_channel_num_3, self.config.deconv_channel_num_3
            ),
        )

        self.deconv_block_3 = nn.Sequential(
            *self._conv_block(
                self.config.deconv_channel_num_3, self.config.deconv_channel_num_3
            ),
            nn.Conv2d(
                self.config.deconv_channel_num_3,
                self.config.output_channels,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
        )

    def _conv_block(self, in_channels: int, out_channels: int) -> List[nn.Module]:
        layers: List[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=not self.config.use_batch_norm,
            )
        ]
        if self.config.use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return layers

    def _maybe_build_projection(
        self, input_channels: int, device: torch.device, dtype: torch.dtype
    ) -> None:
        needs_projection = input_channels != self._expected_in_channels
        is_identity = isinstance(self.input_channel_projection, nn.Identity)
        if needs_projection and is_identity:
            projection = nn.Conv2d(
                input_channels,
                self._expected_in_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            )
            projection = projection.to(device=device, dtype=dtype)
            self.input_channel_projection = projection

    def _apply_final_activation(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.config.final_activation == 'sigmoid':
            return torch.sigmoid(tensor)
        if self.config.final_activation == 'softmax':
            return F.softmax(tensor, dim=self.config.softmax_dim)
        if self.config.final_activation == 'tanh':
            return torch.tanh(tensor)
        return tensor

    def forward(self, latent_feature_map: torch.Tensor) -> torch.Tensor:
        batch_size, input_channels, height, width = latent_feature_map.shape
        self._maybe_build_projection(
            input_channels, latent_feature_map.device, latent_feature_map.dtype
        )

        projected_features = self.input_channel_projection(latent_feature_map)
        decoded_stage_1 = self.deconv_block_1(projected_features)
        upsampled_stage_1 = F.interpolate(
            decoded_stage_1,
            scale_factor=self.config.deconv_scale_factor_1,
            mode='bilinear',
            align_corners=False,
        )

        decoded_stage_2 = self.deconv_block_2(upsampled_stage_1)
        upsampled_stage_2 = F.interpolate(
            decoded_stage_2,
            scale_factor=self.config.deconv_scale_factor_2,
            mode='bilinear',
            align_corners=False,
        )

        decoder_logits = self.deconv_block_3(upsampled_stage_2)
        output_tensor = self._apply_final_activation(decoder_logits)
        return output_tensor

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, torch.Tensor],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        weight_key = f'{prefix}input_channel_projection.weight'
        bias_key = f'{prefix}input_channel_projection.bias'
        if (
            isinstance(self.input_channel_projection, nn.Identity)
            and weight_key in state_dict
            and bias_key in state_dict
        ):
            weight = state_dict[weight_key]
            out_channels, in_channels = weight.shape[:2]
            projection = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True
            )
            projection = projection.to(device=weight.device, dtype=weight.dtype)
            self.input_channel_projection = projection
        super(ConvolutionalDecoder, self)._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


class DepthDecoderConfig(BaseModel):
    deconv_channel_num_1: int = 256
    deconv_channel_num_2: int = 128
    deconv_channel_num_3: int = 64
    deconv_scale_factor_1: int = 2
    deconv_scale_factor_2: int = 2
    latent_dim: int = 512
    apply_sigmoid: bool = True


class DepthDecoder(nn.Module):
    def __init__(self, config: Optional[DepthDecoderConfig] = None):
        super().__init__()
        self.config = config or DepthDecoderConfig()
        base_config = ConvolutionalDecoderConfig(
            latent_dim=self.config.latent_dim,
            deconv_channel_num_1=self.config.deconv_channel_num_1,
            deconv_channel_num_2=self.config.deconv_channel_num_2,
            deconv_channel_num_3=self.config.deconv_channel_num_3,
            deconv_scale_factor_1=self.config.deconv_scale_factor_1,
            deconv_scale_factor_2=self.config.deconv_scale_factor_2,
            output_channels=1,
            final_activation='sigmoid' if self.config.apply_sigmoid else 'none',
        )
        self.decoder_core = ConvolutionalDecoder(base_config)

    def forward(self, latent_feature_map: torch.Tensor) -> torch.Tensor:
        return self.decoder_core(latent_feature_map)


class SemanticSegmentationDecoderConfig(BaseModel):
    num_classes: int = 20
    deconv_channel_num_1: int = 256
    deconv_channel_num_2: int = 128
    deconv_channel_num_3: int = 64
    deconv_scale_factor_1: int = 2
    deconv_scale_factor_2: int = 2
    latent_dim: int = 512
    apply_softmax: bool = False
    softmax_dim: int = 1


class SemanticSegmentationDecoder(nn.Module):
    def __init__(self, config: Optional[SemanticSegmentationDecoderConfig] = None):
        super().__init__()
        self.config = config or SemanticSegmentationDecoderConfig()
        base_config = ConvolutionalDecoderConfig(
            latent_dim=self.config.latent_dim,
            deconv_channel_num_1=self.config.deconv_channel_num_1,
            deconv_channel_num_2=self.config.deconv_channel_num_2,
            deconv_channel_num_3=self.config.deconv_channel_num_3,
            deconv_scale_factor_1=self.config.deconv_scale_factor_1,
            deconv_scale_factor_2=self.config.deconv_scale_factor_2,
            output_channels=self.config.num_classes,
            final_activation='softmax' if self.config.apply_softmax else 'none',
            softmax_dim=self.config.softmax_dim,
        )
        self.decoder_core = ConvolutionalDecoder(base_config)

    def forward(self, latent_feature_map: torch.Tensor) -> torch.Tensor:
        return self.decoder_core(latent_feature_map)


class HDMapDecoderConfig(BaseModel):
    num_classes: int = 3
    deconv_channel_num_1: int = 256
    deconv_channel_num_2: int = 128
    deconv_channel_num_3: int = 64
    deconv_scale_factor_1: int = 2
    deconv_scale_factor_2: int = 2
    latent_dim: int = 512


class HDMapDecoder(nn.Module):
    def __init__(self, config: Optional[HDMapDecoderConfig] = None):
        super().__init__()
        self.config = config or HDMapDecoderConfig()
        base_config = ConvolutionalDecoderConfig(
            latent_dim=self.config.latent_dim,
            deconv_channel_num_1=self.config.deconv_channel_num_1,
            deconv_channel_num_2=self.config.deconv_channel_num_2,
            deconv_channel_num_3=self.config.deconv_channel_num_3,
            deconv_scale_factor_1=self.config.deconv_scale_factor_1,
            deconv_scale_factor_2=self.config.deconv_scale_factor_2,
            output_channels=self.config.num_classes,
            final_activation='none',
        )
        self.decoder_core = ConvolutionalDecoder(base_config)

    def forward(self, latent_feature_map: torch.Tensor) -> torch.Tensor:
        return self.decoder_core(latent_feature_map)


class CenterNetDecoderConfig(BaseModel):
    latent_dim: int = 512
    deconv_channel_num_1: int = 256
    deconv_channel_num_2: int = 128
    deconv_channel_num_3: int = 64
    deconv_scale_factor_1: int = 2
    deconv_scale_factor_2: int = 2
    head_channels: int = 64
    num_orientation_bins: int = 12
    regression_channels: int = 5
    use_batch_norm: bool = True


class CenterNetDecoder(nn.Module):
    def __init__(self, config: Optional[CenterNetDecoderConfig] = None):
        super().__init__()
        self.config = config or CenterNetDecoderConfig()
        base_config = ConvolutionalDecoderConfig(
            latent_dim=self.config.latent_dim,
            deconv_channel_num_1=self.config.deconv_channel_num_1,
            deconv_channel_num_2=self.config.deconv_channel_num_2,
            deconv_channel_num_3=self.config.deconv_channel_num_3,
            deconv_scale_factor_1=self.config.deconv_scale_factor_1,
            deconv_scale_factor_2=self.config.deconv_scale_factor_2,
            output_channels=self.config.head_channels,
            final_activation='none',
            use_batch_norm=self.config.use_batch_norm,
        )
        self.shared_decoder = ConvolutionalDecoder(base_config)
        self.heatmap_head = nn.Sequential(
            *self._head_hidden_block(),
            nn.Conv2d(self.config.head_channels, 1, kernel_size=1),
        )
        self.orientation_head = nn.Sequential(
            *self._head_hidden_block(),
            nn.Conv2d(
                self.config.head_channels,
                self.config.num_orientation_bins,
                kernel_size=1,
            ),
        )
        self.regression_head = nn.Sequential(
            *self._head_hidden_block(),
            nn.Conv2d(
                self.config.head_channels,
                self.config.regression_channels,
                kernel_size=1,
            ),
        )
        self._initialize_heads()

    def forward(
        self, latent_feature_map: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shared_features = self.shared_decoder(latent_feature_map)
        heatmap_logits = self.heatmap_head(shared_features)
        orientation_logits = self.orientation_head(shared_features)
        regression = self.regression_head(shared_features)
        return heatmap_logits, orientation_logits, regression

    def _initialize_heads(self) -> None:
        """Bias the heatmap head toward low confidence to reduce initial focal loss imbalance."""

        final_heatmap_layer = self.heatmap_head[-1]
        if (
            isinstance(final_heatmap_layer, nn.Conv2d)
            and final_heatmap_layer.bias is not None
        ):
            nn.init.constant_(final_heatmap_layer.bias, -2.19)

    def _head_hidden_block(self) -> List[nn.Module]:
        layers: List[nn.Module] = [
            nn.Conv2d(
                self.config.head_channels,
                self.config.head_channels,
                kernel_size=3,
                padding=1,
                bias=not self.config.use_batch_norm,
            )
        ]
        if self.config.use_batch_norm:
            layers.append(nn.BatchNorm2d(self.config.head_channels))
        layers.append(nn.ReLU(inplace=True))
        return layers

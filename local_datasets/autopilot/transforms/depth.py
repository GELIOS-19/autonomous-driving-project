################################################################################
# Authors: Arjun Sheshadri
################################################################################

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from pydantic import BaseModel


class DepthTransformConfig(BaseModel):
    output_size: Tuple[int, int] = (160, 704)
    value_scale: Optional[float] = 0.02  # maps 0-50m range to [0,1]
    clip_min: Optional[float] = 0.0  # meters
    clip_max: Optional[float] = 50.0  # meters


class DepthTransform:
    _CARLA_DEPTH_METERS = 1000.0
    _CARLA_DEPTH_DENOMINATOR = (256.0**3) - 1.0

    def __init__(
        self,
        config: Optional[Union[str, Mapping[str, Any], DepthTransformConfig]] = None,
    ):
        self.config = self._resolve_config(config)

    def __call__(self, depth_image_path: Union[str, Path]) -> torch.Tensor:
        path = (
            Path(depth_image_path)
            if isinstance(depth_image_path, str)
            else depth_image_path
        )
        carla_img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if carla_img is None:
            raise FileNotFoundError(f'Unable to read depth image: {path}')

        if carla_img.ndim == 2:
            carla_img = np.expand_dims(carla_img, axis=-1)
        if carla_img.shape[-1] < 3:
            raise ValueError(f'CARLA depth image must have at least 3 channels: {path}')

        carla_img = carla_img[..., :3].astype(np.float32, copy=False)  # This is correct
        red = carla_img[..., 0]
        green = carla_img[..., 1]
        blue = carla_img[..., 2]
        normalized_depth = (
            red + (green * 256.0) + (blue * 256.0 * 256.0)
        ) / self._CARLA_DEPTH_DENOMINATOR
        depth_float = normalized_depth * self._CARLA_DEPTH_METERS

        if self.config.clip_min is not None:
            depth_float = np.maximum(depth_float, float(self.config.clip_min))
        if self.config.clip_max is not None:
            depth_float = np.minimum(depth_float, float(self.config.clip_max))

        if self.config.value_scale is not None:
            depth_float = depth_float * float(self.config.value_scale)

        depth_tensor = (
            torch.from_numpy(depth_float).to(torch.float32).unsqueeze(0).unsqueeze(0)
        )
        target_size = (
            tuple(self.config.output_size)
            if self.config.output_size is not None
            else depth_tensor.shape[-2:]
        )
        if depth_tensor.shape[-2:] != target_size:
            depth_tensor = F.interpolate(
                depth_tensor, size=target_size, mode='bilinear', align_corners=False
            )
        return depth_tensor.squeeze(0)

    def _resolve_config(
        self, source: Optional[Union[str, Mapping[str, Any], DepthTransformConfig]]
    ) -> DepthTransformConfig:
        if isinstance(source, DepthTransformConfig):
            return source
        if isinstance(source, Mapping):
            return DepthTransformConfig.model_validate(source)
        if isinstance(source, str):
            return self._load_from_yaml(source)
        return DepthTransformConfig()

    def _load_from_yaml(self, path: str) -> DepthTransformConfig:
        try:
            with open(path, 'r') as file:
                raw = yaml.safe_load(file)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f'Could not find config YAML: {path}') from exc
        except yaml.YAMLError as exc:
            raise ValueError(f'Error parsing YAML file: {exc}') from exc

        try:
            payload = raw['data']['transforms']['depth']
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "Config YAML missing required key 'data.transforms.depth'"
            ) from exc
        return DepthTransformConfig.model_validate(payload)


__all__ = ['DepthTransform', 'DepthTransformConfig']

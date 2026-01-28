################################################################################
# Authors: Arjun Sheshadri
################################################################################

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Union

import numpy as np
import torch
import yaml
from pydantic import BaseModel


class LidarBEVTransformConfig(BaseModel):
    pixels_per_meter: int = 8
    hist_max_per_pixel: int = 5
    x_meters_max: int = 16
    y_meters_max: int = 32
    z_meters_cutoff: float = -2.3


class LidarBEVTransform:
    def __init__(
        self,
        config: Optional[Union[str, Mapping[str, Any], LidarBEVTransformConfig]] = None,
    ):
        self.config = self._resolve_config(config)

    def __call__(self, lidar: List[List[int]]) -> torch.Tensor:
        lidar = np.asarray(lidar, dtype=np.float32)

        def splat_points(point_cloud):
            x_meters_range = int(
                (self.config.x_meters_max - (-self.config.x_meters_max))
            )
            y_meters_range = int((self.config.y_meters_max - 0))
            xbins = np.linspace(
                -self.config.x_meters_max,
                self.config.x_meters_max,
                x_meters_range * self.config.pixels_per_meter + 1,
            )
            ybins = np.linspace(
                -self.config.y_meters_max,
                0,
                y_meters_range * self.config.pixels_per_meter + 1,
            )
            hist = np.histogramdd(point_cloud[..., :2], bins=(xbins, ybins))[0]
            hist[hist > self.config.hist_max_per_pixel] = self.config.hist_max_per_pixel
            overhead_splat = hist / self.config.hist_max_per_pixel
            return overhead_splat

        below = lidar[lidar[..., 2] <= self.config.z_meters_cutoff]
        above = lidar[lidar[..., 2] > self.config.z_meters_cutoff]
        below_features = splat_points(below)
        above_features = splat_points(above)
        features = np.stack([above_features, below_features], axis=-1)
        features = np.transpose(features, (2, 0, 1)).astype(np.float32)
        features = np.rot90(features, -1, axes=(1, 2)).copy()
        return torch.from_numpy(features)

    def _resolve_config(
        self, source: Optional[Union[str, Mapping[str, Any], LidarBEVTransformConfig]]
    ) -> LidarBEVTransformConfig:
        if isinstance(source, LidarBEVTransformConfig):
            return source
        if isinstance(source, Mapping):
            return LidarBEVTransformConfig.model_validate(source)
        if isinstance(source, str):
            return self._load_from_yaml(source)
        return LidarBEVTransformConfig()

    def _load_from_yaml(self, path: str) -> LidarBEVTransformConfig:
        try:
            with open(path, 'r') as file:
                raw = yaml.safe_load(file)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f'Could not find config YAML: {path}') from exc
        except yaml.YAMLError as exc:
            raise ValueError(f'Error parsing YAML file: {exc}') from exc

        try:
            payload = raw['data']['transforms']['lidar_bev']
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "Config YAML missing required key 'data.transforms.lidar_bev'"
            ) from exc
        return LidarBEVTransformConfig.model_validate(payload)


__all__ = ['LidarBEVTransform', 'LidarBEVTransformConfig']

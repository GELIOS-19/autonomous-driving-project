################################################################################
# Authors: Arjun Sheshadri
################################################################################

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple, Union

import numpy as np
import torch
import yaml
from PIL import Image
from pydantic import BaseModel
from torchvision import transforms
from torchvision.transforms import InterpolationMode


class SemanticSegmentationTransformConfig(BaseModel):
    output_size: Tuple[int, int] = (160, 704)
    ignore_index: int = 255


class SemanticSegmentationTransform:
    def __init__(
        self,
        config: Optional[
            Union[str, Mapping[str, Any], SemanticSegmentationTransformConfig]
        ] = None,
    ):
        self.config = self._resolve_config(config)
        self._resize_nearest = transforms.Resize(
            self.config.output_size, interpolation=InterpolationMode.NEAREST
        )

    def __call__(self, label_image: Image.Image) -> torch.Tensor:
        if label_image.mode not in ('P', 'L'):
            label_image = label_image.convert('L')
        resized_label_image = self._resize_nearest(label_image)
        label_array = np.array(resized_label_image, dtype=np.int64)
        return torch.from_numpy(label_array)

    def _resolve_config(
        self,
        source: Optional[
            Union[str, Mapping[str, Any], SemanticSegmentationTransformConfig]
        ],
    ) -> SemanticSegmentationTransformConfig:
        if isinstance(source, SemanticSegmentationTransformConfig):
            return source
        if isinstance(source, Mapping):
            return SemanticSegmentationTransformConfig.model_validate(source)
        if isinstance(source, str):
            return self._load_from_yaml(source)
        return SemanticSegmentationTransformConfig()

    def _load_from_yaml(self, path: str) -> SemanticSegmentationTransformConfig:
        try:
            with open(path, 'r') as file:
                raw = yaml.safe_load(file)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f'Could not find config YAML: {path}') from exc
        except yaml.YAMLError as exc:
            raise ValueError(f'Error parsing YAML file: {exc}') from exc

        try:
            payload = raw['data']['transforms']['semantic']
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "Config YAML missing required key 'data.transforms.semantic'"
            ) from exc
        return SemanticSegmentationTransformConfig.model_validate(payload)


__all__ = ['SemanticSegmentationTransform', 'SemanticSegmentationTransformConfig']

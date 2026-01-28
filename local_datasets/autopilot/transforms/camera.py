################################################################################
# Authors: Arjun Sheshadri
################################################################################

from __future__ import annotations

from typing import Any, Callable, List, Mapping, Optional, Tuple, Union

import torch
import yaml
from PIL import Image
from pydantic import BaseModel
from torchvision import transforms
from torchvision.transforms import InterpolationMode


class CameraFrontAugmentationConfig(BaseModel):
    enabled: bool = False
    horizontal_flip_prob: float = 0.0
    color_jitter: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    random_grayscale_prob: float = 0.0
    gaussian_noise_std: float = 0.0


class CameraFrontTransformConfig(BaseModel):
    output_size: Tuple[int, int] = (160, 704)
    normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    augmentation: Optional[CameraFrontAugmentationConfig] = None


class CameraFrontTransform:
    def __init__(
        self,
        config: Optional[
            Union[str, Mapping[str, Any], CameraFrontTransformConfig]
        ] = None,
    ):
        self.config = self._resolve_config(config)
        ops: List[Any] = [
            transforms.Resize(
                self.config.output_size, interpolation=InterpolationMode.BILINEAR
            )
        ]
        ops.extend(self._build_augmentation_ops())
        ops.append(transforms.ToTensor())
        noise_op = self._build_noise_op()
        if noise_op is not None:
            ops.append(noise_op)
        ops.append(
            transforms.Normalize(
                mean=self.config.normalize_mean, std=self.config.normalize_std
            )
        )
        self._camera_front_transforms = transforms.Compose(ops)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return self._camera_front_transforms(image)

    def _resolve_config(
        self,
        source: Optional[Union[str, Mapping[str, Any], CameraFrontTransformConfig]],
    ) -> CameraFrontTransformConfig:
        if isinstance(source, CameraFrontTransformConfig):
            return source
        if isinstance(source, Mapping):
            return CameraFrontTransformConfig.model_validate(source)
        if isinstance(source, str):
            return self._load_from_yaml(source)
        return CameraFrontTransformConfig()

    def _load_from_yaml(self, path: str) -> CameraFrontTransformConfig:
        try:
            with open(path, 'r') as file:
                raw = yaml.safe_load(file)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f'Could not find config YAML: {path}') from exc
        except yaml.YAMLError as exc:
            raise ValueError(f'Error parsing YAML file: {exc}') from exc

        try:
            payload = raw['data']['transforms']['camera_front']
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "Config YAML missing required key 'data.transforms.camera_front'"
            ) from exc
        return CameraFrontTransformConfig.model_validate(payload)

    def _build_augmentation_ops(self) -> List[Any]:
        config = self.config.augmentation
        if config is None or not config.enabled:
            return []
        ops: List[Any] = []
        if config.horizontal_flip_prob > 0.0:
            ops.append(transforms.RandomHorizontalFlip(p=config.horizontal_flip_prob))
        if any(param > 0.0 for param in config.color_jitter):
            brightness, contrast, saturation, hue = config.color_jitter
            ops.append(
                transforms.ColorJitter(
                    brightness=brightness,
                    contrast=contrast,
                    saturation=saturation,
                    hue=hue,
                )
            )
        if config.random_grayscale_prob > 0.0:
            ops.append(transforms.RandomGrayscale(p=config.random_grayscale_prob))
        return ops

    def _build_noise_op(self) -> Optional[Callable[[torch.Tensor], torch.Tensor]]:
        config = self.config.augmentation
        if config is None or not config.enabled:
            return None
        if config.gaussian_noise_std <= 0:
            return None

        class _GaussianNoise:
            def __init__(self, std: float):
                self.std = std

            def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
                noise = torch.randn_like(tensor) * self.std
                return tensor + noise

        return _GaussianNoise(config.gaussian_noise_std)


__all__ = [
    'CameraFrontTransform',
    'CameraFrontTransformConfig',
    'CameraFrontAugmentationConfig',
]

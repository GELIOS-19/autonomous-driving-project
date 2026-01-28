################################################################################
# Authors: Jack Warren, Arjun Sheshadri, Codex
################################################################################

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel


class HDMapTransformConfig(BaseModel):
    crop_size: int = 256
    crop_bottom_offset: int = 1
    horizontal_flip: bool = True
    output_size: int = 64


class HDMapTransform:
    def __init__(self, config: Optional[HDMapTransformConfig] = None) -> None:
        self.config = config or HDMapTransformConfig()

    def __call__(self, image: Image.Image) -> torch.Tensor:
        arr = np.array(image.convert('RGB'), dtype=np.uint8)
        blue = arr[..., 2]
        road_mask = (blue & 128) != 0
        lane_mask = (blue & 64) != 0
        label_map = np.zeros_like(blue, dtype=np.uint8)
        label_map[road_mask] = 1
        label_map[lane_mask] = 2

        height, width = label_map.shape
        crop_size = min(self.config.crop_size, height, width)
        row_end = max(crop_size, height - self.config.crop_bottom_offset)
        row_start = row_end - crop_size
        col_start = max(0, (width - crop_size) // 2)
        col_end = col_start + crop_size

        cropped = label_map[row_start:row_end, col_start:col_end]
        if cropped.shape != (crop_size, crop_size):
            padded = np.zeros((crop_size, crop_size), dtype=np.uint8)
            h, w = cropped.shape
            padded[:h, :w] = cropped
            cropped = padded

        if self.config.horizontal_flip:
            cropped = np.fliplr(cropped)

        if crop_size != self.config.output_size:
            pil_image = Image.fromarray(cropped, mode='L')
            resized = pil_image.resize(
                (self.config.output_size, self.config.output_size),
                resample=Image.NEAREST,
            )
            output = np.array(resized, dtype=np.int64)
        else:
            output = cropped.astype(np.int64)
        return torch.from_numpy(output)


__all__ = ['HDMapTransform', 'HDMapTransformConfig']

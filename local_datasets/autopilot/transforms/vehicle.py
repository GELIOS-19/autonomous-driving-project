################################################################################
# Authors: Jack Warren, Arjun Sheshadri, Codex
################################################################################

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from pydantic import BaseModel


class VehicleTargetGeneratorConfig(BaseModel):
    heatmap_size: int = 64
    num_orientation_bins: int = 12
    gaussian_overlap: float = 0.7
    min_radius: int = 2
    x_bounds: Tuple[float, float] = (-16.0, 16.0)
    y_bounds: Tuple[float, float] = (-32.0, 0.0)
    orientation_ignore_index: int = -1


@dataclass(frozen=True)
class VehicleTargetTensorBundle:
    heatmap: torch.Tensor
    center_mask: torch.Tensor
    orientation: torch.Tensor
    regression: torch.Tensor


class VehicleTargetGenerator:
    def __init__(self, config: Optional[VehicleTargetGeneratorConfig] = None) -> None:
        self.config = config or VehicleTargetGeneratorConfig()
        self.x_min, self.x_max = self.config.x_bounds
        self.y_min, self.y_max = self.config.y_bounds
        self.width = self.x_max - self.x_min
        self.height = self.y_max - self.y_min
        self.cell_size_x = self.width / self.config.heatmap_size
        self.cell_size_y = self.height / self.config.heatmap_size

    def __call__(self, objects: Sequence[Dict]) -> VehicleTargetTensorBundle:
        size = self.config.heatmap_size
        heatmap = torch.zeros((1, size, size), dtype=torch.float32)
        center_mask = torch.zeros((size, size), dtype=torch.bool)
        orientation = torch.full(
            (size, size),
            fill_value=self.config.orientation_ignore_index,
            dtype=torch.long,
        )
        regression = torch.zeros((5, size, size), dtype=torch.float32)

        for obj in objects:
            position = obj.get('position')
            extent = obj.get('extent')
            if position is None or extent is None:
                continue
            x, y = float(position[0]), float(position[1])
            if not (self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max):
                continue
            col_float, row_float = self._meters_to_grid(x, y, size)
            if not (0.0 <= col_float < size and 0.0 <= row_float < size):
                continue
            col_int = int(math.floor(col_float))
            row_int = int(math.floor(row_float))
            col_int = min(col_int, size - 1)
            row_int = min(row_int, size - 1)
            if center_mask[row_int, col_int]:
                continue

            width_m = float(extent[0]) * 2.0
            length_m = float(extent[1]) * 2.0
            width_cells = max(width_m / self.cell_size_x, 1e-2)
            length_cells = max(length_m / self.cell_size_y, 1e-2)
            radius = self._gaussian_radius(
                (length_cells, width_cells), min_overlap=self.config.gaussian_overlap
            )
            radius = max(self.config.min_radius, int(radius))
            self._draw_gaussian(heatmap[0], (col_int, row_int), radius)

            yaw = float(obj.get('yaw', 0.0))
            bin_index, yaw_offset = self._discretize_orientation(yaw)

            orientation[row_int, col_int] = bin_index
            regression[0, row_int, col_int] = width_cells
            regression[1, row_int, col_int] = length_cells
            regression[2, row_int, col_int] = float(col_float - col_int)
            regression[3, row_int, col_int] = float(row_float - row_int)
            regression[4, row_int, col_int] = yaw_offset
            center_mask[row_int, col_int] = True

        return VehicleTargetTensorBundle(
            heatmap=heatmap,
            center_mask=center_mask,
            orientation=orientation,
            regression=regression,
        )

    def _meters_to_grid(self, x: float, y: float, size: int) -> Tuple[float, float]:
        col = (self.x_max - x) / self.width * (size - 1)
        row = (y - self.y_min) / self.height * (size - 1)
        return float(np.clip(col, 0.0, size - 1.0)), float(
            np.clip(row, 0.0, size - 1.0)
        )

    def _discretize_orientation(self, yaw: float) -> Tuple[int, float]:
        wrapped = ((yaw + math.pi) % (2 * math.pi)) - math.pi
        bin_size = (2 * math.pi) / self.config.num_orientation_bins
        raw_index = (wrapped + math.pi) / bin_size
        bin_index = int(
            min(max(math.floor(raw_index), 0), self.config.num_orientation_bins - 1)
        )
        bin_center = -math.pi + (bin_index + 0.5) * bin_size
        offset = wrapped - bin_center
        half_bin = 0.5 * bin_size
        if offset > half_bin:
            offset -= bin_size
        if offset < -half_bin:
            offset += bin_size
        return bin_index, offset

    @staticmethod
    def _gaussian_radius(
        det_size: Tuple[float, float], min_overlap: float = 0.7
    ) -> float:
        height, width = det_size
        a1 = 1
        b1 = height + width
        c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
        sq1 = math.sqrt(max(0.0, b1**2 - 4 * a1 * c1))
        r1 = (b1 + sq1) / 2

        a2 = 4
        b2 = 2 * (height + width)
        c2 = (1 - min_overlap) * width * height
        sq2 = math.sqrt(max(0.0, b2**2 - 4 * a2 * c2))
        r2 = (b2 + sq2) / 2

        a3 = 4 * min_overlap
        b3 = -2 * min_overlap * (height + width)
        c3 = (min_overlap - 1) * width * height
        sq3 = math.sqrt(max(0.0, b3**2 - 4 * a3 * c3))
        r3 = (b3 + sq3) / 2

        return min(r1, r2, r3)

    @staticmethod
    def _draw_gaussian(
        heatmap: torch.Tensor, center: Tuple[int, int], radius: int
    ) -> None:
        diameter = 2 * radius + 1
        sigma = diameter / 6
        x = torch.arange(0, diameter, dtype=torch.float32)
        y = x.view(-1, 1)
        gaussian = torch.exp(-((x - radius) ** 2 + (y - radius) ** 2) / (2 * sigma**2))

        x0, y0 = center
        height, width = heatmap.shape

        left = min(radius, x0)
        right = min(radius + 1, width - x0)
        top = min(radius, y0)
        bottom = min(radius + 1, height - y0)

        masked_heatmap = heatmap[y0 - top : y0 + bottom, x0 - left : x0 + right]
        masked_gaussian = gaussian[
            radius - top : radius + bottom, radius - left : radius + right
        ]
        if masked_heatmap.shape != masked_gaussian.shape:
            min_h = min(masked_heatmap.shape[0], masked_gaussian.shape[0])
            min_w = min(masked_heatmap.shape[1], masked_gaussian.shape[1])
            masked_heatmap = masked_heatmap[:min_h, :min_w]
            masked_gaussian = masked_gaussian[:min_h, :min_w]
        heatmap[y0 - top : y0 + bottom, x0 - left : x0 + right] = torch.maximum(
            masked_heatmap, masked_gaussian
        )


__all__ = [
    'VehicleTargetGenerator',
    'VehicleTargetGeneratorConfig',
    'VehicleTargetTensorBundle',
]

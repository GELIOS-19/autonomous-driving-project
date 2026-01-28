################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


@dataclass
class LossSummary:
    total: float
    segmentation: float
    depth: float
    hd_map: float
    vehicle_heatmap: float
    vehicle_orientation: float
    vehicle_regression: float


@dataclass
class SegmentationSummary:
    miou: float
    pixel_accuracy: float
    class_iou: np.ndarray


@dataclass
class DepthSummary:
    mae: float
    rmse: float


@dataclass
class VehicleHeatmapSummary:
    mae: float
    rmse: float


@dataclass
class VehicleOrientationSummary:
    accuracy: float
    count: int


@dataclass
class VehicleRegressionSummary:
    mae_width: float
    mae_length: float
    mae_offset_x: float
    mae_offset_y: float
    mae_yaw: float
    overall_mae: float
    count: int


@dataclass
class SampleVisualization:
    camera: np.ndarray
    seg_pred: torch.Tensor
    seg_target: torch.Tensor
    depth_pred: torch.Tensor
    depth_target: torch.Tensor
    hd_map_pred: torch.Tensor
    hd_map_target: torch.Tensor
    vehicle_heatmap_pred: torch.Tensor
    vehicle_heatmap_target: torch.Tensor
    vehicle_center_mask: torch.Tensor
    vehicle_orientation_logits: torch.Tensor
    vehicle_orientation_target: torch.Tensor
    vehicle_regression_pred: torch.Tensor
    vehicle_regression_target: torch.Tensor
    metrics: Dict[str, float]


@dataclass
class ValidationSummary:
    loss: LossSummary
    segmentation: SegmentationSummary
    depth: DepthSummary
    hd_map: SegmentationSummary
    vehicle_heatmap: VehicleHeatmapSummary
    vehicle_orientation: VehicleOrientationSummary
    vehicle_regression: VehicleRegressionSummary
    samples: List[SampleVisualization]
    checkpoint_path: Path
    num_classes: int
    ignore_index: int
    hd_map_num_classes: int
    vehicle_orientation_bins: int


__all__ = [
    'DepthSummary',
    'LossSummary',
    'SampleVisualization',
    'SegmentationSummary',
    'ValidationSummary',
    'VehicleHeatmapSummary',
    'VehicleOrientationSummary',
    'VehicleRegressionSummary',
]

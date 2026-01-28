################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from .config import (
    ValidationVizConfig,
    find_project_root,
    resolve_dataset_config,
    sanitize_checkpoint_payload,
)
from .metrics import (
    VEHICLE_ORIENTATION_IGNORE_INDEX,
    confusion_to_metrics,
    summarize_depth_stats,
    summarize_vehicle_heatmap_stats,
    summarize_vehicle_orientation_stats,
    summarize_vehicle_regression_stats,
    update_confusion,
    update_depth_stats,
    update_vehicle_heatmap_stats,
    update_vehicle_orientation_stats,
    update_vehicle_regression_stats,
)
from .runner import run_validation_analysis
from .summaries import (
    DepthSummary,
    LossSummary,
    SampleVisualization,
    SegmentationSummary,
    ValidationSummary,
    VehicleHeatmapSummary,
    VehicleOrientationSummary,
    VehicleRegressionSummary,
)
from .visuals import compute_sample_metrics, render_sample, tensor_to_rgb

__all__ = [
    'DepthSummary',
    'LossSummary',
    'SampleVisualization',
    'SegmentationSummary',
    'ValidationSummary',
    'ValidationVizConfig',
    'VehicleHeatmapSummary',
    'VehicleOrientationSummary',
    'VehicleRegressionSummary',
    'VEHICLE_ORIENTATION_IGNORE_INDEX',
    'compute_sample_metrics',
    'confusion_to_metrics',
    'find_project_root',
    'render_sample',
    'resolve_dataset_config',
    'run_validation_analysis',
    'sanitize_checkpoint_payload',
    'summarize_depth_stats',
    'summarize_vehicle_heatmap_stats',
    'summarize_vehicle_orientation_stats',
    'summarize_vehicle_regression_stats',
    'tensor_to_rgb',
    'update_confusion',
    'update_depth_stats',
    'update_vehicle_heatmap_stats',
    'update_vehicle_orientation_stats',
    'update_vehicle_regression_stats',
]

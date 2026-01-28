################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import torch

from .summaries import (
    DepthSummary,
    SegmentationSummary,
    VehicleHeatmapSummary,
    VehicleOrientationSummary,
    VehicleRegressionSummary,
)

VEHICLE_ORIENTATION_IGNORE_INDEX = -1


def update_confusion(
    confusion: np.ndarray,
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int,
) -> int:
    pred_np = pred.detach().cpu().numpy().astype(np.int64)
    target_np = target.detach().cpu().numpy().astype(np.int64)
    valid = (target_np != ignore_index) & (target_np >= 0) & (target_np < num_classes)
    valid &= (pred_np >= 0) & (pred_np < num_classes)
    valid_count = int(valid.sum())
    if valid_count == 0:
        return 0
    hist = np.bincount(
        num_classes * target_np[valid].ravel() + pred_np[valid].ravel(),
        minlength=num_classes**2,
    ).reshape(num_classes, num_classes)
    confusion += hist
    return valid_count


def confusion_to_metrics(confusion: np.ndarray) -> SegmentationSummary:
    if confusion.sum() == 0:
        nan_array = np.full(confusion.shape[0], np.nan, dtype=np.float64)
        return SegmentationSummary(
            miou=float('nan'), pixel_accuracy=float('nan'), class_iou=nan_array
        )

    denom = confusion.sum(axis=1) + confusion.sum(axis=0) - np.diag(confusion)
    iou = np.divide(
        np.diag(confusion),
        denom,
        out=np.full(confusion.shape[0], np.nan, dtype=np.float64),
        where=denom > 0,
    )
    miou = float(np.nanmean(iou))
    pixel_accuracy = float(np.diag(confusion).sum() / confusion.sum())
    return SegmentationSummary(miou=miou, pixel_accuracy=pixel_accuracy, class_iou=iou)


def update_depth_stats(
    stats: Dict[str, float], pred: torch.Tensor, target: torch.Tensor
) -> int:
    pred_cpu = pred.detach().cpu()
    target_cpu = target.detach().cpu()
    mask = torch.isfinite(target_cpu)
    valid = int(mask.sum().item())
    if valid == 0:
        return 0
    diff = (pred_cpu - target_cpu)[mask]
    stats['abs'] += float(diff.abs().sum().item())
    stats['sq'] += float((diff**2).sum().item())
    stats['count'] += valid
    return valid


def summarize_depth_stats(stats: Dict[str, float]) -> DepthSummary:
    if stats['count'] == 0:
        return DepthSummary(mae=float('nan'), rmse=float('nan'))
    mae = stats['abs'] / stats['count']
    rmse = math.sqrt(stats['sq'] / stats['count'])
    return DepthSummary(mae=mae, rmse=rmse)


def update_vehicle_heatmap_stats(
    stats: Dict[str, float], logits: torch.Tensor, target: torch.Tensor
) -> int:
    pred = torch.sigmoid(logits.detach().cpu())
    target_cpu = target.detach().cpu()
    if pred.shape != target_cpu.shape:
        raise ValueError('Vehicle heatmap prediction and target must share shape.')
    mask = torch.isfinite(target_cpu)
    count = int(mask.sum().item())
    if count == 0:
        return 0
    diff = torch.abs(pred - target_cpu)
    stats['abs'] += float(diff[mask].sum().item())
    stats['sq'] += float((diff[mask] ** 2).sum().item())
    stats['count'] += count
    return count


def summarize_vehicle_heatmap_stats(stats: Dict[str, float]) -> VehicleHeatmapSummary:
    if stats['count'] == 0:
        return VehicleHeatmapSummary(mae=float('nan'), rmse=float('nan'))
    mae = stats['abs'] / stats['count']
    rmse = math.sqrt(stats['sq'] / stats['count'])
    return VehicleHeatmapSummary(mae=mae, rmse=rmse)


def update_vehicle_orientation_stats(
    stats: Dict[str, int],
    logits: torch.Tensor,
    target: torch.Tensor,
    center_mask: torch.Tensor,
    ignore_index: int,
) -> int:
    logits_cpu = logits.detach().cpu()
    target_cpu = target.detach().cpu()
    mask_cpu = center_mask.detach().cpu().bool()
    valid = mask_cpu & (target_cpu != ignore_index)
    count = int(valid.sum().item())
    if count == 0:
        return 0
    pred_bins = torch.argmax(logits_cpu, dim=0)
    correct = int((pred_bins[valid] == target_cpu[valid]).sum().item())
    stats['correct'] += correct
    stats['count'] += count
    return count


def summarize_vehicle_orientation_stats(
    stats: Dict[str, int],
) -> VehicleOrientationSummary:
    if stats['count'] == 0:
        return VehicleOrientationSummary(accuracy=float('nan'), count=0)
    accuracy = stats['correct'] / stats['count']
    return VehicleOrientationSummary(accuracy=accuracy, count=stats['count'])


def update_vehicle_regression_stats(
    stats: Dict[str, Any],
    prediction: torch.Tensor,
    target: torch.Tensor,
    center_mask: torch.Tensor,
) -> int:
    pred_cpu = prediction.detach().cpu()
    target_cpu = target.detach().cpu()
    mask_cpu = center_mask.detach().cpu().bool()
    count = int(mask_cpu.sum().item())
    if count == 0:
        return 0
    if pred_cpu.shape != target_cpu.shape:
        raise ValueError('Vehicle regression prediction and target must share shape.')
    masked_diff = torch.abs(pred_cpu - target_cpu)[:, mask_cpu]
    channel_sums = masked_diff.sum(dim=1).double().numpy()
    stats['abs'] += channel_sums
    stats['count'] += count
    return count


def summarize_vehicle_regression_stats(
    stats: Dict[str, Any],
) -> VehicleRegressionSummary:
    if stats['count'] == 0:
        return VehicleRegressionSummary(
            mae_width=float('nan'),
            mae_length=float('nan'),
            mae_offset_x=float('nan'),
            mae_offset_y=float('nan'),
            mae_yaw=float('nan'),
            overall_mae=float('nan'),
            count=0,
        )
    channel_mae = stats['abs'] / stats['count']
    overall = float(np.mean(channel_mae))
    return VehicleRegressionSummary(
        mae_width=float(channel_mae[0]),
        mae_length=float(channel_mae[1]),
        mae_offset_x=float(channel_mae[2]),
        mae_offset_y=float(channel_mae[3]),
        mae_yaw=float(channel_mae[4]),
        overall_mae=overall,
        count=stats['count'],
    )


__all__ = [
    'VEHICLE_ORIENTATION_IGNORE_INDEX',
    'confusion_to_metrics',
    'summarize_depth_stats',
    'summarize_vehicle_heatmap_stats',
    'summarize_vehicle_orientation_stats',
    'summarize_vehicle_regression_stats',
    'update_confusion',
    'update_depth_stats',
    'update_vehicle_heatmap_stats',
    'update_vehicle_orientation_stats',
    'update_vehicle_regression_stats',
]

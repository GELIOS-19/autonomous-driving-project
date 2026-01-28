################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import math
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

from .metrics import (
    VEHICLE_ORIENTATION_IGNORE_INDEX,
    confusion_to_metrics,
    update_confusion,
)
from .summaries import SampleVisualization


def tensor_to_rgb(
    tensor: torch.Tensor,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> np.ndarray:
    image = tensor.detach().cpu()
    mean_tensor = torch.tensor(mean).view(-1, 1, 1)
    std_tensor = torch.tensor(std).view(-1, 1, 1)
    image = image * std_tensor + mean_tensor
    image = torch.clamp(image, 0.0, 1.0)
    return image.permute(1, 2, 0).numpy()


def compute_sample_metrics(
    *,
    seg_pred: torch.Tensor,
    seg_target: torch.Tensor,
    depth_pred: torch.Tensor,
    depth_target: torch.Tensor,
    hd_map_pred: torch.Tensor,
    hd_map_target: torch.Tensor,
    vehicle_heatmap_pred: torch.Tensor,
    vehicle_heatmap_target: torch.Tensor,
    vehicle_center_mask: torch.Tensor,
    vehicle_orientation_logits: torch.Tensor,
    vehicle_orientation_target: torch.Tensor,
    vehicle_regression_pred: torch.Tensor,
    vehicle_regression_target: torch.Tensor,
    num_classes: int,
    ignore_index: int,
    hd_map_num_classes: int,
    orientation_ignore_index: int,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    contribution = update_confusion(
        confusion, seg_pred, seg_target, num_classes, ignore_index
    )
    if contribution > 0:
        seg_summary = confusion_to_metrics(confusion)
        metrics['seg_mIoU'] = seg_summary.miou
        metrics['seg_pixel_accuracy'] = seg_summary.pixel_accuracy
    else:
        metrics['seg_mIoU'] = float('nan')
        metrics['seg_pixel_accuracy'] = float('nan')

    hd_confusion = np.zeros((hd_map_num_classes, hd_map_num_classes), dtype=np.int64)
    hd_contribution = update_confusion(
        hd_confusion, hd_map_pred, hd_map_target, hd_map_num_classes, ignore_index=-1
    )
    if hd_contribution > 0:
        hd_summary = confusion_to_metrics(hd_confusion)
        metrics['hd_mIoU'] = hd_summary.miou
        metrics['hd_pixel_accuracy'] = hd_summary.pixel_accuracy
    else:
        metrics['hd_mIoU'] = float('nan')
        metrics['hd_pixel_accuracy'] = float('nan')

    mask = torch.isfinite(depth_target.detach().cpu())
    if mask.any():
        diff = (depth_pred.detach().cpu() - depth_target.detach().cpu())[mask]
        metrics['depth_mae'] = float(diff.abs().mean().item())
        metrics['depth_rmse'] = float(torch.sqrt((diff**2).mean()).item())
    else:
        metrics['depth_mae'] = float('nan')
        metrics['depth_rmse'] = float('nan')

    heat_pred = torch.sigmoid(vehicle_heatmap_pred.detach().cpu())
    heat_target = vehicle_heatmap_target.detach().cpu()
    valid_heat = torch.isfinite(heat_target)
    if valid_heat.any():
        diff = torch.abs(heat_pred - heat_target)
        metrics['vehicle_heatmap_mae'] = float(diff[valid_heat].mean().item())
        metrics['vehicle_heatmap_rmse'] = float(
            torch.sqrt((diff[valid_heat] ** 2).mean()).item()
        )
    else:
        metrics['vehicle_heatmap_mae'] = float('nan')
        metrics['vehicle_heatmap_rmse'] = float('nan')

    center_mask = vehicle_center_mask.detach().cpu().bool()
    orientation_target = vehicle_orientation_target.detach().cpu()
    valid_orientation = center_mask & (orientation_target != orientation_ignore_index)
    if valid_orientation.any():
        orientation_pred = torch.argmax(
            vehicle_orientation_logits.detach().cpu(), dim=0
        )
        metrics['vehicle_orientation_acc'] = float(
            (
                orientation_pred[valid_orientation]
                == orientation_target[valid_orientation]
            )
            .float()
            .mean()
            .item()
        )
    else:
        metrics['vehicle_orientation_acc'] = float('nan')

    regression_pred = vehicle_regression_pred.detach().cpu()
    regression_target = vehicle_regression_target.detach().cpu()
    if center_mask.any():
        masked_diff = torch.abs(regression_pred - regression_target)[:, center_mask]
        mae_channels = masked_diff.mean(dim=1)
        metrics['vehicle_regression_mae_width'] = float(mae_channels[0].item())
        metrics['vehicle_regression_mae_length'] = float(mae_channels[1].item())
        metrics['vehicle_regression_mae_offset_x'] = float(mae_channels[2].item())
        metrics['vehicle_regression_mae_offset_y'] = float(mae_channels[3].item())
        metrics['vehicle_regression_mae_yaw'] = float(mae_channels[4].item())
        metrics['vehicle_regression_mae_overall'] = float(mae_channels.mean().item())
    else:
        metrics['vehicle_regression_mae_width'] = float('nan')
        metrics['vehicle_regression_mae_length'] = float('nan')
        metrics['vehicle_regression_mae_offset_x'] = float('nan')
        metrics['vehicle_regression_mae_offset_y'] = float('nan')
        metrics['vehicle_regression_mae_yaw'] = float('nan')
        metrics['vehicle_regression_mae_overall'] = float('nan')

    return metrics


def render_sample(
    sample: SampleVisualization,
    num_classes: int,
    ignore_index: int,
    hd_map_num_classes: Optional[int] = None,
) -> None:
    """Quick helper to visualize a cached SampleVisualization record."""

    hd_classes = hd_map_num_classes or num_classes

    depth_pred = sample.depth_pred.squeeze().numpy()
    depth_gt = sample.depth_target.squeeze().numpy()
    depth_diff = np.abs(depth_pred - depth_gt)

    cmap = plt.get_cmap('tab20', num_classes)
    pred_img = cmap((sample.seg_pred.numpy() % max(num_classes, 1)))[:, :, :3]
    gt_img = cmap((sample.seg_target.numpy() % max(num_classes, 1)))[:, :, :3]
    pred_img[sample.seg_pred.numpy() == ignore_index] = np.array([0.15, 0.15, 0.15])
    gt_img[sample.seg_target.numpy() == ignore_index] = np.array([0.15, 0.15, 0.15])

    hd_cmap = plt.get_cmap('tab10', max(hd_classes, 1))
    hd_pred_img = hd_cmap((sample.hd_map_pred.numpy() % max(hd_classes, 1)))[:, :, :3]
    hd_gt_img = hd_cmap((sample.hd_map_target.numpy() % max(hd_classes, 1)))[:, :, :3]
    hd_diff = (sample.hd_map_pred.numpy() != sample.hd_map_target.numpy()).astype(
        np.float32
    )

    valid_depth_values = np.concatenate([
        depth_pred[np.isfinite(depth_pred)],
        depth_gt[np.isfinite(depth_gt)],
    ])
    if valid_depth_values.size == 0:
        depth_vmin, depth_vmax = 0.0, 1.0
    else:
        depth_vmin = float(valid_depth_values.min())
        depth_vmax = float(valid_depth_values.max())
        if math.isclose(depth_vmin, depth_vmax):
            depth_vmax = depth_vmin + 1e-3

    depth_pred_display = np.ma.masked_invalid(depth_pred)
    depth_gt_display = np.ma.masked_invalid(depth_gt)
    depth_valid_mask = np.isfinite(depth_pred) & np.isfinite(depth_gt)
    depth_diff_display = np.ma.array(depth_diff, mask=~depth_valid_mask)
    if depth_valid_mask.any():
        diff_vmax = float(np.nanmax(depth_diff[depth_valid_mask]))
    else:
        diff_vmax = 0.0
    diff_vmax = max(diff_vmax, 1e-3)

    heat_pred = torch.sigmoid(sample.vehicle_heatmap_pred).squeeze().numpy()
    heat_target = sample.vehicle_heatmap_target.squeeze().numpy()

    fig, axes = plt.subplots(4, 3, figsize=(18, 18))
    axes[0, 0].imshow(sample.camera)
    axes[0, 0].set_title('Camera RGB')

    seg_miou = sample.metrics.get('seg_mIoU')
    seg_pred_title = (
        'Segmentation Prediction'
        if seg_miou is None or not math.isfinite(seg_miou)
        else f'Segmentation Prediction (mIoU={seg_miou:.3f})'
    )
    axes[0, 1].imshow(pred_img, interpolation='nearest')
    axes[0, 1].set_title(seg_pred_title)
    axes[0, 2].imshow(gt_img, interpolation='nearest')
    axes[0, 2].set_title('Segmentation Ground Truth')

    depth_mae = sample.metrics.get('depth_mae')
    depth_pred_title = (
        'Depth Prediction'
        if depth_mae is None or not math.isfinite(depth_mae)
        else f'Depth Prediction (MAE={depth_mae:.3f})'
    )
    im3 = axes[1, 0].imshow(
        depth_pred_display, cmap='magma', vmin=depth_vmin, vmax=depth_vmax
    )
    axes[1, 0].set_title(depth_pred_title)
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)

    im4 = axes[1, 1].imshow(
        depth_gt_display, cmap='magma', vmin=depth_vmin, vmax=depth_vmax
    )
    axes[1, 1].set_title('Depth Ground Truth')
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)

    im5 = axes[1, 2].imshow(
        depth_diff_display, cmap='inferno', vmin=0.0, vmax=diff_vmax
    )
    axes[1, 2].set_title('Abs Depth Error')
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046, pad=0.04)

    hd_miou = sample.metrics.get('hd_mIoU')
    hd_pred_title = (
        'HD-Map Prediction'
        if hd_miou is None or not math.isfinite(hd_miou)
        else f'HD-Map Prediction (mIoU={hd_miou:.3f})'
    )
    axes[2, 0].imshow(hd_pred_img, interpolation='nearest')
    axes[2, 0].set_title(hd_pred_title)
    axes[2, 1].imshow(hd_gt_img, interpolation='nearest')
    axes[2, 1].set_title('HD-Map Ground Truth')
    im_hd_diff = axes[2, 2].imshow(hd_diff, cmap='magma', vmin=0.0, vmax=1.0)
    axes[2, 2].set_title('HD-Map Disagreement')
    fig.colorbar(im_hd_diff, ax=axes[2, 2], fraction=0.046, pad=0.04)

    heat_mae = sample.metrics.get('vehicle_heatmap_mae')
    heat_pred_title = (
        'Vehicle Heatmap Prediction'
        if heat_mae is None or not math.isfinite(heat_mae)
        else f'Vehicle Heatmap Prediction (MAE={heat_mae:.3f})'
    )
    im_heat_pred = axes[3, 0].imshow(heat_pred, cmap='inferno', vmin=0.0, vmax=1.0)
    axes[3, 0].set_title(heat_pred_title)
    fig.colorbar(im_heat_pred, ax=axes[3, 0], fraction=0.046, pad=0.04)

    im_heat_target = axes[3, 1].imshow(heat_target, cmap='inferno', vmin=0.0, vmax=1.0)
    axes[3, 1].set_title('Vehicle Heatmap Target')
    fig.colorbar(im_heat_target, ax=axes[3, 1], fraction=0.046, pad=0.04)

    im_heat_diff = axes[3, 2].imshow(
        sample.vehicle_center_mask.numpy(), cmap='gray_r', vmin=0.0, vmax=1.0
    )
    axes[3, 2].set_title('Vehicle Centers / Orientation')
    fig.colorbar(im_heat_diff, ax=axes[3, 2], fraction=0.046, pad=0.04)

    pred_bins = torch.argmax(sample.vehicle_orientation_logits, dim=0).numpy()
    target_bins = sample.vehicle_orientation_target.numpy()
    centers = np.argwhere(sample.vehicle_center_mask.numpy())
    for row, col in centers:
        target_val = target_bins[row, col]
        if target_val == VEHICLE_ORIENTATION_IGNORE_INDEX:
            color = 'yellow'
            marker = 'x'
        else:
            color = 'lime' if pred_bins[row, col] == target_val else 'red'
            marker = 'o'
        if marker == 'x':
            axes[3, 2].scatter(col, row, s=25, marker=marker, c=color, linewidths=1.5)
        else:
            axes[3, 2].scatter(
                col,
                row,
                s=25,
                marker=marker,
                edgecolors=color,
                facecolors='none',
                linewidths=1.5,
            )

    orientation_acc = sample.metrics.get('vehicle_orientation_acc')
    regression_mae = sample.metrics.get('vehicle_regression_mae_overall')
    text_lines = []
    if orientation_acc is not None and math.isfinite(orientation_acc):
        text_lines.append(f'Orientation acc: {orientation_acc:.3f}')
    if regression_mae is not None and math.isfinite(regression_mae):
        text_lines.append(f'Regression MAE: {regression_mae:.3f}')
    if text_lines:
        axes[3, 2].text(
            0.02,
            0.05,
            '\n'.join(text_lines),
            transform=axes[3, 2].transAxes,
            fontsize=10,
            color='white',
            bbox=dict(facecolor='black', alpha=0.4, pad=4),
        )

    for ax in axes.ravel():
        ax.axis('off')
    plt.tight_layout()
    plt.show()


__all__ = ['compute_sample_metrics', 'render_sample', 'tensor_to_rgb']

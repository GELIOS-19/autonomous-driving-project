################################################################################
# Authors: Jack Warren, Arjun Sheshadri
################################################################################

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from perception.models.training.auxiliary_tasks import (
    compute_auxiliary_losses,
    forward_auxiliary_predictions,
    resize_predictions_to_targets,
)


@torch.no_grad()
def run_validation_epoch(
    model,
    seg_decoder,
    depth_decoder,
    hd_map_decoder,
    vehicle_decoder,
    dataloader: DataLoader,
    device: torch.device,
    config,
    *,
    world_size: int = 1,
    rank: int = 0,
) -> Optional[Dict[str, float]]:
    if dataloader is None:
        return None

    model.eval()
    seg_decoder.eval()
    depth_decoder.eval()
    hd_map_decoder.eval()
    vehicle_decoder.eval()

    metric_keys = [
        'loss',
        'segmentation',
        'depth',
        'hd_map',
        'vehicle_heatmap',
        'vehicle_orientation',
        'vehicle_regression',
    ]
    running_metrics: Dict[str, float] = {key: 0.0 for key in metric_keys}
    loss_weights: Dict[str, float] = config.losses.model_dump()
    num_steps = 0

    for batch in dataloader:
        batch = {
            k: (v.to(device, non_blocking=True) if v is not None else None)
            for k, v in batch.items()
        }
        predictions = forward_auxiliary_predictions(
            model,
            seg_decoder,
            depth_decoder,
            hd_map_decoder,
            vehicle_decoder,
            batch,
            config,
        )
        predictions = resize_predictions_to_targets(predictions, batch)
        loss, task_losses = compute_auxiliary_losses(predictions, batch, config)
        weighted_task_losses = {
            name: task_losses[name] * loss_weights.get(name, 1.0)
            for name in task_losses
        }

        running_metrics['loss'] += float(loss.detach())
        for name in task_losses:
            running_metrics[name] += float(weighted_task_losses[name].detach())
        num_steps += 1

    if num_steps == 0:
        return None

    averaged_metrics = {
        key: value / num_steps for key, value in running_metrics.items()
    }

    metrics_tensor = torch.tensor(
        [averaged_metrics[key] for key in metric_keys], device=device
    )
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(metrics_tensor, op=dist.ReduceOp.SUM)
        metrics_tensor = metrics_tensor / world_size
    averaged_metrics = {
        key: float(metrics_tensor[idx].item()) for idx, key in enumerate(metric_keys)
    }

    return averaged_metrics if (rank == 0) else None

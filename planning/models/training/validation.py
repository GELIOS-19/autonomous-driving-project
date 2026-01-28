################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from planning.models.artemis import ArtemisPlanner
from planning.models.training.config import LossWeightsConfig
from planning.models.training.losses import planning_total_loss


@torch.no_grad()
def run_validation_epoch(
    model,
    dataloader: Optional[DataLoader],
    device: torch.device,
    weights: LossWeightsConfig,
    *,
    world_size: int = 1,
    rank: int = 0,
) -> Optional[Dict[str, float]]:
    if dataloader is None:
        return None

    model.eval()
    metric_keys = ['loss', 'nll', 'traj', 'smooth']
    running = {key: 0.0 for key in metric_keys}
    steps = 0

    for batch in dataloader:
        batch = {
            k: (v.to(device, non_blocking=True) if v is not None else None)
            for k, v in batch.items()
        }
        target = batch['future_trajectory']
        mask = batch['trajectory_mask']
        num_steps = target.shape[1]
        output = model(
            bev_feature=batch['bev_feature'],
            ego_state=batch['ego_state'],
            target_trajectory=target,
            num_steps=num_steps,
        )
        loss, metrics = planning_total_loss(output, target, mask, weights)
        running['loss'] += float(loss.detach())
        for key in metric_keys[1:]:
            running[key] += float(metrics.get(key, 0.0))
        steps += 1

    if steps == 0:
        return None

    averaged = {k: v / steps for k, v in running.items()}
    metrics_tensor = torch.tensor([averaged[key] for key in metric_keys], device=device)
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(metrics_tensor, op=dist.ReduceOp.SUM)
        metrics_tensor = metrics_tensor / world_size
    averaged = {
        key: float(metrics_tensor[idx].item()) for idx, key in enumerate(metric_keys)
    }
    return averaged if rank == 0 else None


__all__ = ['run_validation_epoch']

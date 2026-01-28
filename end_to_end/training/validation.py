################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from end_to_end.model import EndToEndModel
from end_to_end.training.config import LossWeightsConfig
from end_to_end.training.loop import (
    _compute_perception_loss,
    _extract_perception_losses,
)
from perception.models.training.config import AuxiliaryTrainingConfig
from planning.models.training.losses import planning_total_loss


@torch.no_grad()
def run_validation_epoch(
    model: EndToEndModel,
    dataloader: Optional[DataLoader],
    device: torch.device,
    weights: LossWeightsConfig,
    perception_aux_config: Optional[AuxiliaryTrainingConfig] = None,
    *,
    world_size: int = 1,
    rank: int = 0,
) -> Optional[Dict[str, float]]:
    if dataloader is None:
        return None
    model.eval()
    running: Dict[str, float] = {}
    steps = 0
    for batch in dataloader:
        batch = {k: (v.to(device, non_blocking=True) if v is not None else None) for k, v in batch.items()}
        target = batch['future_trajectory']
        mask = batch['trajectory_mask']
        num_steps = target.shape[1]
        planning_out = model(batch, target_trajectory=target, num_steps=num_steps).planning
        perception_loss, perception_metrics = _compute_perception_loss(
            model, batch, device, perception_aux_config
        )
        perception_losses = _extract_perception_losses(batch, device) or {}
        if perception_loss is not None:
            perception_losses['perception'] = perception_loss
        if not perception_losses:
            perception_losses = None
        loss, metrics = planning_total_loss(
            planning_out,
            target,
            mask,
            weights,
            perception_losses=perception_losses,
        )
        if perception_metrics:
            metrics = {**metrics, **perception_metrics}
        for name, value in metrics.items():
            running[name] = running.get(name, 0.0) + float(value)
        steps += 1
    if steps == 0:
        return None
    metrics = {k: v / steps for k, v in running.items()}
    if world_size > 1 and dist.is_initialized():
        keys = sorted(metrics.keys())
        tensor = torch.tensor([metrics[k] for k in keys], device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor = tensor / world_size
        metrics = {k: float(val.item()) for k, val in zip(keys, tensor)}
    return metrics if rank == 0 else None


__all__ = ['run_validation_epoch']

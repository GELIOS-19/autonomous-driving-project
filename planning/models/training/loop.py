################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple, Union

import torch
import torch.distributed as dist
from torch import nn
from typing_extensions import Protocol

from planning.data.datasets import PlanningBatch
from planning.models.artemis import ArtemisOutput, ArtemisPlanner
from planning.models.training.amp import (
    AmpGradScaler,
    autocast_context,
    create_grad_scaler,
)
from planning.models.training.config import PlannerTrainingConfig
from planning.models.training.data import move_batch_to_device
from planning.models.training.losses import planning_total_loss
from planning.models.training.shutdown import _SHUTDOWN_MANAGER

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional dependency

    class SummaryWriter(Protocol):  # type: ignore[misc]
        def add_scalar(self, *args, **kwargs): ...


def _batch_to_dict(
    batch: Union[PlanningBatch, Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    if isinstance(batch, PlanningBatch):
        payload: Dict[str, torch.Tensor] = {
            'bev_feature': batch.bev_feature,
            'ego_state': batch.ego_state,
            'future_trajectory': batch.future_trajectory,
            'trajectory_mask': batch.trajectory_mask,
        }
        if batch.driving_command is not None:
            payload['driving_command'] = batch.driving_command
        return payload
    return batch


def _forward_planner(
    model: nn.Module,
    batch: Union[PlanningBatch, Dict[str, torch.Tensor]],
    *,
    target_trajectory: torch.Tensor,
    num_steps: int,
) -> 'ArtemisOutput':
    batch_dict = _batch_to_dict(batch)
    if isinstance(model, ArtemisPlanner):
        result = model(
            bev_feature=batch_dict['bev_feature'],
            ego_state=batch_dict['ego_state'],
            target_trajectory=target_trajectory,
            num_steps=num_steps,
        )
    else:  # pragma: no cover - defensive
        raise TypeError('Unsupported model type for planning training loop.')
    return result


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: PlannerTrainingConfig,
    *,
    scaler: Optional[AmpGradScaler] = None,
    start_step: int = 0,
    writer: Optional[SummaryWriter] = None,
    world_size: int = 1,
    rank: int = 0,
    time_checkpoint_callback: Optional[Callable[[int], None]] = None,
    step_callback: Optional[Callable[[int], None]] = None,
) -> Tuple[Dict[str, float], int]:
    model.train()
    scaler = scaler or create_grad_scaler(
        device_type=device.type, enabled=config.use_mixed_precision
    )
    grad_accum = max(1, int(config.grad_accumulation_steps))

    metrics = {'loss': 0.0, 'nll': 0.0, 'traj': 0.0, 'smooth': 0.0}
    steps = 0
    global_step = start_step

    optimizer.zero_grad(set_to_none=True)

    try:
        total_batches = len(dataloader)
    except TypeError:
        total_batches = None

    for step_idx, batch in enumerate(dataloader):
        if _SHUTDOWN_MANAGER.is_requested():
            if rank == 0:
                reason = _SHUTDOWN_MANAGER.reason or 'shutdown requested'
                print(f'Shutdown requested ({reason}); exiting epoch early.')
            break
        if (
            config.max_steps_per_epoch is not None
            and step_idx >= config.max_steps_per_epoch
        ):
            break

        batch = move_batch_to_device(batch, device)
        batch_dict = _batch_to_dict(batch)
        target = batch_dict['future_trajectory']
        mask = batch_dict['trajectory_mask']
        num_steps = target.shape[1]

        with autocast_context(device.type, scaler.is_enabled()):
            planning_output = _forward_planner(
                model,
                batch_dict,
                target_trajectory=target,
                num_steps=num_steps,
            )
            loss, loss_metrics = planning_total_loss(
                planning_output, target, mask, config.loss_weights
            )
            loss_to_backprop = loss / grad_accum

        if not torch.isfinite(loss_to_backprop):
            if rank == 0:
                print(
                    f'[train] step={global_step} encountered non-finite loss '
                    f'({loss.item()}); skipping batch.'
                )
            optimizer.zero_grad(set_to_none=True)
            continue

        if scaler.is_enabled():
            scaler.scale(loss_to_backprop).backward()
        else:
            loss_to_backprop.backward()

        should_step = (
            ((step_idx + 1) % grad_accum == 0)
            or (
                config.max_steps_per_epoch is not None
                and (step_idx + 1) >= config.max_steps_per_epoch
            )
            or (total_batches is not None and (step_idx + 1) >= total_batches)
        )
        if should_step:
            if config.grad_clip_norm is not None:
                scaler.unscale_(optimizer) if scaler.is_enabled() else None
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.grad_clip_norm
                )
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        metrics['loss'] += float(loss.detach())
        metrics['nll'] += float(loss_metrics.get('nll', 0.0))
        metrics['traj'] += float(loss_metrics.get('traj', 0.0))
        metrics['smooth'] += float(loss_metrics.get('smooth', 0.0))
        steps += 1
        global_step += 1

        if writer is not None:
            writer.add_scalar('train/loss', float(loss.detach()), global_step)
            writer.add_scalar('train/nll', float(loss_metrics.get('nll', 0.0)), global_step)
            writer.add_scalar('train/traj', float(loss_metrics.get('traj', 0.0)), global_step)
            writer.add_scalar('train/smooth', float(loss_metrics.get('smooth', 0.0)), global_step)

        if config.log_interval and steps % config.log_interval == 0:
            avg_loss = metrics['loss'] / steps
            avg_nll = metrics['nll'] / steps
            avg_traj = metrics['traj'] / steps
            avg_smooth = metrics['smooth'] / steps
            print(
                f'[train] step={global_step} '
                f'loss={avg_loss:.4f} nll={avg_nll:.4f} '
                f'traj={avg_traj:.4f} smooth={avg_smooth:.4f}'
            )
        if time_checkpoint_callback is not None:
            time_checkpoint_callback(global_step)
        if step_callback is not None:
            step_callback(global_step)

    if steps > 0:
        metrics = {k: v / steps for k, v in metrics.items()}
        if world_size > 1 and dist.is_initialized():
            metrics_tensor = torch.tensor(
                [metrics['loss'], metrics['nll'], metrics['traj'], metrics['smooth']], device=device
            )
            dist.all_reduce(metrics_tensor, op=dist.ReduceOp.SUM)
            metrics_tensor = metrics_tensor / world_size
            metrics = {
                'loss': float(metrics_tensor[0].item()),
                'nll': float(metrics_tensor[1].item()),
                'traj': float(metrics_tensor[2].item()),
                'smooth': float(metrics_tensor[3].item()),
            }
    return metrics, global_step


__all__ = ['train_one_epoch']

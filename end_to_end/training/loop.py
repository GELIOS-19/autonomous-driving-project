################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch
import torch.distributed as dist
from torch import nn
from typing_extensions import Protocol

from end_to_end.model import EndToEndModel, EndToEndOutput
from end_to_end.training.amp import AmpGradScaler, autocast_context, create_grad_scaler
from end_to_end.training.config import EndToEndTrainingConfig
from end_to_end.training.data import move_batch_to_device
from end_to_end.training.shutdown import _SHUTDOWN_MANAGER
from perception.models.training.auxiliary_tasks import (
    compute_auxiliary_losses,
    forward_auxiliary_predictions,
    resize_predictions_to_targets,
)
from perception.models.training.config import AuxiliaryTrainingConfig
from planning.models.training.losses import planning_total_loss

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional dependency

    class SummaryWriter(Protocol):  # type: ignore[misc]
        def add_scalar(self, *args, **kwargs): ...


def _forward_planner(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    *,
    target_trajectory: torch.Tensor,
    num_steps: int,
) -> EndToEndOutput:
    if not isinstance(model, EndToEndModel):
        raise TypeError('End-to-end loop expects EndToEndModel.')
    return model(
        batch, target_trajectory=target_trajectory, num_steps=num_steps
    )


def _extract_perception_losses(
    batch: Dict[str, torch.Tensor], device: Optional[torch.device] = None
) -> Optional[Dict[str, torch.Tensor]]:
    """
    Pull any perception loss terms out of the batch so we can include them in
    the combined loss for end-to-end training. Planning-only training ignores
    these fields.
    """
    container = batch.get('perception_losses')
    losses: Dict[str, torch.Tensor] = {}
    if isinstance(container, dict):
        for key in ('sem', 'cls', 'box'):
            val = container.get(key)
            if isinstance(val, torch.Tensor):
                losses[key] = val.to(device) if device is not None else val
    # Fallback to *_loss fields or a single perception_loss scalar.
    for key in ('sem', 'cls', 'box'):
        alt_name = f'{key}_loss'
        if key not in losses and isinstance(batch.get(alt_name), torch.Tensor):
            losses[key] = batch[alt_name].to(device) if device is not None else batch[alt_name]
    if not losses and isinstance(batch.get('perception_loss'), torch.Tensor):
        losses['sem'] = (
            batch['perception_loss'].to(device)
            if device is not None
            else batch['perception_loss']
        )
    return losses or None


def _perception_targets_available(batch: Dict[str, torch.Tensor]) -> bool:
    required = (
        'semantics',
        'depth',
        'hd_map',
        'vehicle_heatmap',
        'vehicle_center_mask',
        'vehicle_orientation',
        'vehicle_regression',
    )
    return all(key in batch and batch[key] is not None for key in required)


def _compute_perception_loss(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    config: Optional[AuxiliaryTrainingConfig],
) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
    if config is None:
        return None, {}
    if not _perception_targets_available(batch):
        return None, {}
    backbone = getattr(model, 'backbone', None)
    perception_model = getattr(backbone, 'perception_model', None)
    heads = getattr(model, 'perception_heads', None)
    if perception_model is None or heads is None:
        return None, {}

    predictions = forward_auxiliary_predictions(
        perception_model,
        heads.segmentation,
        heads.depth,
        heads.hd_map,
        heads.vehicle,
        batch,
        config,
    )
    predictions = resize_predictions_to_targets(predictions, batch)
    loss, task_losses = compute_auxiliary_losses(predictions, batch, config)
    metrics: Dict[str, float] = {'perception': float(loss.detach())}
    for name, value in task_losses.items():
        metrics[f'perception_{name}'] = float(value.detach())
    return loss, metrics


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: EndToEndTrainingConfig,
    *,
    scaler: Optional[AmpGradScaler] = None,
    start_step: int = 0,
    writer: Optional[SummaryWriter] = None,
    world_size: int = 1,
    rank: int = 0,
    time_checkpoint_callback: Optional[Callable[[int], None]] = None,
    step_callback: Optional[Callable[[int], None]] = None,
    perception_aux_config: Optional[AuxiliaryTrainingConfig] = None,
) -> Tuple[Dict[str, float], int]:
    model.train()
    scaler = scaler or create_grad_scaler(
        device_type=device.type, enabled=config.use_mixed_precision
    )
    grad_accum = max(1, int(config.grad_accumulation_steps))

    metrics: Dict[str, float] = {}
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
        target = batch['future_trajectory']
        mask = batch['trajectory_mask']
        num_steps = target.shape[1]

        perception_metrics: Dict[str, float] = {}
        with autocast_context(device.type, scaler.is_enabled()):
            end_to_end_output = _forward_planner(
                model,
                batch,
                target_trajectory=target,
                num_steps=num_steps,
            )
            perception_loss, perception_metrics = _compute_perception_loss(
                model, batch, device, perception_aux_config
            )
            perception_losses = _extract_perception_losses(batch, device) or {}
            if perception_loss is not None:
                perception_losses['perception'] = perception_loss
            if not perception_losses:
                perception_losses = None
            loss, loss_metrics = planning_total_loss(
                end_to_end_output.planning,
                target,
                mask,
                config.loss_weights,
                perception_losses=perception_losses,
            )
            loss_to_backprop = loss / grad_accum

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

        if perception_metrics:
            loss_metrics = {**loss_metrics, **perception_metrics}
        for name, value in loss_metrics.items():
            metrics[name] = metrics.get(name, 0.0) + float(value)
        steps += 1
        global_step += 1

        if writer is not None:
            scalar_metrics = {k: float(v) for k, v in loss_metrics.items()}
            for name, value in scalar_metrics.items():
                writer.add_scalar(f'train/{name}', value, global_step)
            writer.add_scalars('train/batch_loss_components', scalar_metrics, global_step)

        if config.log_interval and steps % config.log_interval == 0 and rank == 0:
            avg_metrics = {k: v / steps for k, v in metrics.items()}
            base_keys = ['loss', 'nll', 'traj', 'smooth']
            log_parts = [f'[train] step={global_step}']
            for key in base_keys:
                if key in avg_metrics:
                    log_parts.append(f'{key}={avg_metrics[key]:.4f}')
            extra_keys = sorted(k for k in avg_metrics if k not in base_keys)
            for key in extra_keys:
                log_parts.append(f'{key}={avg_metrics[key]:.4f}')
            print(' '.join(log_parts))
        if time_checkpoint_callback is not None:
            time_checkpoint_callback(global_step)
        if step_callback is not None:
            step_callback(global_step)

    if steps > 0:
        metrics = {k: v / steps for k, v in metrics.items()}
        if world_size > 1 and dist.is_initialized():
            keys = sorted(metrics.keys())
            tensor = torch.tensor([metrics[k] for k in keys], device=device)
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            tensor = tensor / world_size
            metrics = {k: float(val.item()) for k, val in zip(keys, tensor)}
    return metrics, global_step


__all__ = ['train_one_epoch']

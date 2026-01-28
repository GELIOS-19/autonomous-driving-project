################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from perception.models.training.auxiliary_tasks import (
    compute_auxiliary_losses,
    forward_auxiliary_predictions,
    resize_predictions_to_targets,
)
from perception.models.training.validation import run_validation_epoch

from .amp import AmpGradScaler, autocast_context, create_grad_scaler
from .checkpointing import (
    find_latest_checkpoint,
    load_checkpoint_if_available,
    save_checkpoint,
)
from .config import AuxiliaryTrainingConfig
from .context import (
    cleanup_distributed_context,
    log_training_config,
    setup_distributed_context,
)
from .data import build_dataloader_from_config, move_batch_to_device
from .model_builder import (
    build_model_and_heads,
    build_optimizer,
    maybe_create_summary_writer,
)
from .shutdown import _SHUTDOWN_MANAGER


def should_run_validation(config: AuxiliaryTrainingConfig, epoch_idx: int) -> bool:
    if config.validation_dataset_config_path is None:
        return False
    interval = config.validate_every_n_epochs
    if interval is None or interval <= 0:
        return True
    return (epoch_idx + 1) % interval == 0


def train_one_epoch(
    model: nn.Module,
    seg_decoder: nn.Module,
    depth_decoder: nn.Module,
    hd_map_decoder: nn.Module,
    vehicle_decoder: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: AmpGradScaler,
    device: torch.device,
    trainable_parameters: Sequence[nn.Parameter],
    config: AuxiliaryTrainingConfig,
    writer: Optional['SummaryWriter'] = None,
    start_step: int = 0,
    *,
    world_size: int = 1,
    rank: int = 0,
    time_checkpoint_callback: Optional[Callable[[int], None]] = None,
    step_callback: Optional[Callable[[int], None]] = None,
) -> Tuple[Dict[str, float], int]:
    model.train()
    seg_decoder.train()
    depth_decoder.train()
    hd_map_decoder.train()
    vehicle_decoder.train()

    grad_accum_steps = max(1, int(getattr(config, 'grad_accumulation_steps', 1)))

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
    running_raw_metrics: Dict[str, float] = {
        key: 0.0 for key in metric_keys if key != 'loss'
    }
    loss_weights: Dict[str, float] = config.losses.model_dump()
    num_steps = 0
    global_step = start_step
    steps_since_last_step = 0

    try:
        total_batches = len(dataloader)
    except TypeError:  # pragma: no cover - dataloader may not define __len__
        total_batches = None

    optimizer.zero_grad(set_to_none=True)

    def _optimizer_step() -> None:
        nonlocal steps_since_last_step
        if steps_since_last_step == 0:
            return
        if scaler.is_enabled():
            if config.grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters, config.grad_clip_norm
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            if config.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters, config.grad_clip_norm
                )
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps_since_last_step = 0

    for step_idx, batch in enumerate(dataloader):
        if _SHUTDOWN_MANAGER.is_requested():
            if rank == 0:
                reason = _SHUTDOWN_MANAGER.reason or 'shutdown requested'
                print(
                    f'Shutdown requested ({reason}); skipping remaining batches in this epoch.'
                )
            break
        if (
            config.max_steps_per_epoch is not None
            and step_idx >= config.max_steps_per_epoch
        ):
            break

        num_steps += 1
        steps_since_last_step += 1
        batch = move_batch_to_device(batch, device)

        with autocast_context(device.type, scaler.is_enabled()):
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

        loss_to_backprop = loss / grad_accum_steps

        if scaler.is_enabled():
            scaler.scale(loss_to_backprop).backward()
        else:
            loss_to_backprop.backward()

        batches_processed = step_idx + 1
        max_steps_reached = (
            config.max_steps_per_epoch is not None
            and batches_processed >= config.max_steps_per_epoch
        )
        is_last_batch = total_batches is not None and batches_processed >= total_batches
        should_step = (
            steps_since_last_step >= grad_accum_steps
            or max_steps_reached
            or is_last_batch
        )
        if should_step:
            _optimizer_step()

        running_metrics['loss'] += float(loss.detach())
        for name, value in task_losses.items():
            raw_val = float(value.detach())
            running_raw_metrics[name] += raw_val
            running_metrics[name] += float(weighted_task_losses[name].detach())

        if writer is not None:
            weighted_scalars: Dict[str, float] = {'loss': float(loss.detach())}
            raw_scalars: Dict[str, float] = {}
            for name, value in task_losses.items():
                raw_val = float(value.detach())
                raw_scalars[name] = raw_val
                weighted_val = float(weighted_task_losses[name].detach())
                weighted_scalars[name] = weighted_val
                writer.add_scalar(f'train/{name}_loss', weighted_val, global_step)
                writer.add_scalar(f'train/{name}_loss_raw', raw_val, global_step)
            writer.add_scalar('train/loss', weighted_scalars['loss'], global_step)
            writer.add_scalars(
                'train/batch_loss_components', weighted_scalars, global_step
            )
            writer.add_scalars(
                'train/batch_loss_components_raw', raw_scalars, global_step
            )

        if rank == 0 and step_idx % config.log_interval == 0:
            log_parts = [f'step={step_idx}', f'loss={float(loss.detach()):.4f}']
            for name, value in task_losses.items():
                raw_val = float(value.detach())
                weight = loss_weights.get(name, 1.0)
                if weight != 1.0:
                    weighted_val = float(weighted_task_losses[name].detach())
                    log_parts.append(
                        f'{name}={raw_val:.4f}(x{weight:.2f}={weighted_val:.4f})'
                    )
                else:
                    log_parts.append(f'{name}={raw_val:.4f}')
            print(' '.join(log_parts))
        global_step += 1
        if step_callback is not None:
            step_callback(global_step)
        if time_checkpoint_callback is not None:
            time_checkpoint_callback(global_step)
        if _SHUTDOWN_MANAGER.is_requested():
            if rank == 0:
                reason = _SHUTDOWN_MANAGER.reason or 'shutdown requested'
                print(
                    f'Shutdown requested ({reason}); stopping epoch early at step {step_idx + 1}.'
                )
            break

    _optimizer_step()

    if num_steps == 0:
        if _SHUTDOWN_MANAGER.is_requested():
            return running_metrics, 0
        raise RuntimeError('No training steps executed; check dataloader and config.')

    averaged_metrics = {
        key: value / num_steps for key, value in running_metrics.items()
    }
    averaged_raw_metrics = {
        key: value / num_steps for key, value in running_raw_metrics.items()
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

    if writer is not None:
        writer.add_scalars('epoch/avg_loss_components', averaged_metrics, global_step)
        if averaged_raw_metrics:
            writer.add_scalars(
                'epoch/avg_loss_components_raw', averaged_raw_metrics, global_step
            )
        for name, value in averaged_metrics.items():
            writer.add_scalar(f'epoch/{name}', value, global_step)

    return averaged_metrics, num_steps


def train_auxiliary(config: AuxiliaryTrainingConfig) -> List[Dict[str, float]]:
    distributed = setup_distributed_context(config)
    log_training_config(config, rank=distributed.rank)

    train_loader, train_sampler = build_dataloader_from_config(
        config.dataset_config_path,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=True,
        distributed=distributed,
    )

    val_loader: Optional[DataLoader] = None
    val_sampler: Optional[DistributedSampler] = None
    if config.validation_dataset_config_path is not None:
        val_loader, val_sampler = build_dataloader_from_config(
            config.validation_dataset_config_path,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            shuffle=False,
            distributed=distributed,
        )

    model, seg_decoder, depth_decoder, hd_map_decoder, vehicle_decoder = (
        build_model_and_heads(config)
    )
    model.to(distributed.device)
    seg_decoder.to(distributed.device)
    depth_decoder.to(distributed.device)
    hd_map_decoder.to(distributed.device)
    vehicle_decoder.to(distributed.device)

    if distributed.is_distributed and distributed.device.type == 'cuda':
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[distributed.local_rank],
            output_device=distributed.local_rank,
        )
        seg_decoder = torch.nn.parallel.DistributedDataParallel(
            seg_decoder,
            device_ids=[distributed.local_rank],
            output_device=distributed.local_rank,
        )
        depth_decoder = torch.nn.parallel.DistributedDataParallel(
            depth_decoder,
            device_ids=[distributed.local_rank],
            output_device=distributed.local_rank,
        )
        hd_map_decoder = torch.nn.parallel.DistributedDataParallel(
            hd_map_decoder,
            device_ids=[distributed.local_rank],
            output_device=distributed.local_rank,
        )
        vehicle_decoder = torch.nn.parallel.DistributedDataParallel(
            vehicle_decoder,
            device_ids=[distributed.local_rank],
            output_device=distributed.local_rank,
        )

    parameters = (
        list(model.parameters())
        + list(seg_decoder.parameters())
        + list(depth_decoder.parameters())
        + list(hd_map_decoder.parameters())
        + list(vehicle_decoder.parameters())
    )
    optimizer = build_optimizer(parameters, config)
    use_amp = config.use_mixed_precision and distributed.device.type == 'cuda'
    scaler = create_grad_scaler(distributed.device.type, use_amp)

    start_epoch = 0
    global_step = 0
    resume_path: Optional[Path]
    if config.checkpoints.resume_from is not None:
        resume_path = Path(config.checkpoints.resume_from)
    else:
        resume_path = find_latest_checkpoint(config)

    if resume_path is not None and resume_path.exists():
        start_epoch, global_step = load_checkpoint_if_available(
            path=str(resume_path),
            model=model,
            seg_decoder=seg_decoder,
            depth_decoder=depth_decoder,
            hd_map_decoder=hd_map_decoder,
            vehicle_decoder=vehicle_decoder,
            optimizer=optimizer,
            scaler=scaler,
            device=distributed.device,
        )
        if distributed.rank == 0:
            print(
                f'Resumed training from checkpoint {resume_path}: epoch={start_epoch}, global_step={global_step}.'
            )

    if start_epoch >= config.max_epochs:
        if distributed.rank == 0:
            print(
                'Checkpoint already completed all configured epochs '
                f'(start_epoch={start_epoch}, max_epochs={config.max_epochs}). '
                'Increase max_epochs or remove the checkpoint to continue training.'
            )
        cleanup_distributed_context(distributed)
        return []

    writer = (
        maybe_create_summary_writer(config) if distributed.is_main_process else None
    )

    training_start_time = time.monotonic()
    last_timed_checkpoint = training_start_time

    def _refresh_last_timed_checkpoint() -> None:
        nonlocal last_timed_checkpoint
        last_timed_checkpoint = time.monotonic()

    history: List[Dict[str, float]] = []
    last_epoch_logged = start_epoch
    try:
        for epoch_idx in range(start_epoch, config.max_epochs):
            if _SHUTDOWN_MANAGER.is_requested():
                if distributed.rank == 0:
                    reason = _SHUTDOWN_MANAGER.reason or 'shutdown requested'
                    print(
                        f'Shutdown requested ({reason}); exiting before epoch {epoch_idx + 1} begins.'
                    )
                break

            if train_sampler is not None:
                train_sampler.set_epoch(epoch_idx)

            interval_delta = config.checkpoints.save_every
            time_checkpoint_callback: Optional[Callable[[int], None]] = None
            if interval_delta is not None and interval_delta.total_seconds() > 0:

                def _time_checkpoint(
                    step: int, epoch_label: int = epoch_idx + 1
                ) -> None:
                    nonlocal last_timed_checkpoint
                    if not distributed.is_main_process:
                        return
                    now = time.monotonic()
                    if now - last_timed_checkpoint < interval_delta.total_seconds():
                        return
                    checkpoint_path = save_checkpoint(
                        config=config,
                        epoch=epoch_label,
                        global_step=step,
                        model=model,
                        seg_decoder=seg_decoder,
                        depth_decoder=depth_decoder,
                        hd_map_decoder=hd_map_decoder,
                        vehicle_decoder=vehicle_decoder,
                        optimizer=optimizer,
                        scaler=scaler,
                        step=step,
                    )
                    _refresh_last_timed_checkpoint()
                    elapsed_minutes = (now - training_start_time) / 60.0
                    print(
                        f'[checkpoint] Saved time-based checkpoint to {checkpoint_path} ({elapsed_minutes:.1f} minutes since start).'
                    )

                time_checkpoint_callback = _time_checkpoint

            start_step_for_epoch = global_step

            def _update_global_step(new_step: int) -> None:
                nonlocal global_step
                global_step = new_step

            metrics, steps = train_one_epoch(
                model=model,
                seg_decoder=seg_decoder,
                depth_decoder=depth_decoder,
                hd_map_decoder=hd_map_decoder,
                vehicle_decoder=vehicle_decoder,
                dataloader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                device=distributed.device,
                trainable_parameters=parameters,
                config=config,
                writer=writer,
                start_step=start_step_for_epoch,
                world_size=distributed.world_size,
                rank=distributed.rank,
                time_checkpoint_callback=time_checkpoint_callback,
                step_callback=_update_global_step,
            )
            if distributed.is_main_process:
                history.append(metrics)
                metric_strings = [f'loss={metrics["loss"]:.4f}']
                for name in (
                    'segmentation',
                    'depth',
                    'hd_map',
                    'vehicle_heatmap',
                    'vehicle_orientation',
                    'vehicle_regression',
                ):
                    metric_strings.append(f'{name}={metrics[name]:.4f}')
                print(
                    f'Epoch {epoch_idx + 1}/{config.max_epochs}: '
                    + ' '.join(metric_strings)
                )
            last_epoch_logged = epoch_idx + 1

            if _SHUTDOWN_MANAGER.is_requested():
                if distributed.rank == 0:
                    reason = _SHUTDOWN_MANAGER.reason or 'shutdown requested'
                    print(
                        f'Shutdown requested ({reason}); skipping validation for epoch {epoch_idx + 1}.'
                    )
                break

            if distributed.is_main_process:
                checkpoint_path = save_checkpoint(
                    config=config,
                    epoch=epoch_idx + 1,
                    global_step=global_step,
                    model=model,
                    seg_decoder=seg_decoder,
                    depth_decoder=depth_decoder,
                    hd_map_decoder=hd_map_decoder,
                    vehicle_decoder=vehicle_decoder,
                    optimizer=optimizer,
                    scaler=scaler,
                )
                print(f'[checkpoint] Saved checkpoint to {checkpoint_path}')

            if should_run_validation(config, epoch_idx):
                if val_sampler is not None:
                    val_sampler.set_epoch(epoch_idx)
                validation_metrics = run_validation_epoch(
                    model=model,
                    seg_decoder=seg_decoder,
                    depth_decoder=depth_decoder,
                    hd_map_decoder=hd_map_decoder,
                    vehicle_decoder=vehicle_decoder,
                    dataloader=val_loader,
                    device=distributed.device,
                    config=config,
                    world_size=distributed.world_size,
                    rank=distributed.rank,
                )
                if distributed.is_main_process and validation_metrics is not None:
                    summary = [f'loss={validation_metrics["loss"]:.4f}']
                    for name in (
                        'segmentation',
                        'depth',
                        'hd_map',
                        'vehicle_heatmap',
                        'vehicle_orientation',
                        'vehicle_regression',
                    ):
                        summary.append(f'{name}={validation_metrics[name]:.4f}')
                    print(f'Validation epoch {epoch_idx + 1}: ' + ' '.join(summary))
                    if writer is not None:
                        for name, value in validation_metrics.items():
                            writer.add_scalar(f'validation/{name}', value, global_step)

    except KeyboardInterrupt:
        _SHUTDOWN_MANAGER.request('KeyboardInterrupt')
        print('Training interrupted by user.')
    finally:
        cleanup_distributed_context(distributed)
        if writer is not None:
            writer.close()
        if (
            distributed.is_main_process
            and global_step > 0
            and _SHUTDOWN_MANAGER.is_requested()
        ):
            checkpoint_path = save_checkpoint(
                config=config,
                epoch=last_epoch_logged,
                global_step=global_step,
                model=model,
                seg_decoder=seg_decoder,
                depth_decoder=depth_decoder,
                hd_map_decoder=hd_map_decoder,
                vehicle_decoder=vehicle_decoder,
                optimizer=optimizer,
                scaler=scaler,
            )
            print(
                f'[checkpoint] Saved checkpoint to {checkpoint_path} after interruption.'
            )

    return history if distributed.is_main_process else []


__all__ = ['should_run_validation', 'train_auxiliary', 'train_one_epoch']

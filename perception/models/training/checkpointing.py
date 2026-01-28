################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ..training.amp import AmpGradScaler
from ..training.config import AuxiliaryTrainingConfig


def _state_dict_to_save(module: nn.Module) -> Dict[str, torch.Tensor]:
    if isinstance(module, DDP):
        return module.module.state_dict()
    return module.state_dict()


def _sanitize_state_dict_for_loading(
    module: nn.Module, checkpoint_state: Dict[str, torch.Tensor]
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """Drop checkpoint tensors whose shapes no longer match the current module."""

    current_state = module.state_dict()
    sanitized: Dict[str, torch.Tensor] = OrderedDict()
    skipped: List[str] = []
    for key, tensor in checkpoint_state.items():
        current_tensor = current_state.get(key)
        if current_tensor is not None and current_tensor.shape != tensor.shape:
            skipped.append(
                f'{key} (checkpoint={tuple(tensor.shape)}, model={tuple(current_tensor.shape)})'
            )
            continue
        sanitized[key] = tensor
    return sanitized, skipped


def _model_config_payload(model: nn.Module) -> Optional[dict]:
    target = model.module if isinstance(model, DDP) else model
    config = getattr(target, 'config', None)
    if config is None:
        return None
    try:
        return config.model_dump()
    except AttributeError:
        return None


def save_checkpoint(
    *,
    config: AuxiliaryTrainingConfig,
    epoch: int,
    global_step: int,
    model: nn.Module,
    seg_decoder: nn.Module,
    depth_decoder: nn.Module,
    hd_map_decoder: nn.Module,
    vehicle_decoder: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: AmpGradScaler,
    step: Optional[int] = None,
) -> Path:
    output_dir = Path(config.checkpoints.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f'{config.experiment_id}_epoch_{epoch:04d}'
    if step is not None:
        filename += f'_step_{step:08d}'
    checkpoint_path = output_dir / f'{filename}.pth'
    torch.save(
        {
            'epoch': epoch,
            'global_step': global_step,
            'model': _state_dict_to_save(model),
            'seg_decoder': _state_dict_to_save(seg_decoder),
            'depth_decoder': _state_dict_to_save(depth_decoder),
            'hd_map_decoder': _state_dict_to_save(hd_map_decoder),
            'vehicle_decoder': _state_dict_to_save(vehicle_decoder),
            'optimizer': optimizer.state_dict(),
            'scaler': scaler.state_dict(),
            'config': config.model_dump(),
            'model_config': _model_config_payload(model),
        },
        checkpoint_path,
    )

    existing = sorted(output_dir.glob(f'{config.experiment_id}_epoch_*.pth'))
    if (
        config.checkpoints.keep_last_k is not None
        and len(existing) > config.checkpoints.keep_last_k
    ):
        for old_path in existing[: -config.checkpoints.keep_last_k]:
            try:
                old_path.unlink()
            except OSError:
                pass
    return checkpoint_path


def load_checkpoint_if_available(
    *,
    path: str,
    model: nn.Module,
    seg_decoder: nn.Module,
    depth_decoder: nn.Module,
    hd_map_decoder: nn.Module,
    vehicle_decoder: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: AmpGradScaler,
    device: torch.device,
) -> Tuple[int, int]:
    checkpoint = torch.load(path, map_location=device)
    target_model = model.module if isinstance(model, DDP) else model
    target_seg = seg_decoder.module if isinstance(seg_decoder, DDP) else seg_decoder
    target_depth = (
        depth_decoder.module if isinstance(depth_decoder, DDP) else depth_decoder
    )
    target_hd_map = (
        hd_map_decoder.module if isinstance(hd_map_decoder, DDP) else hd_map_decoder
    )
    target_vehicle = (
        vehicle_decoder.module if isinstance(vehicle_decoder, DDP) else vehicle_decoder
    )

    target_model.load_state_dict(checkpoint['model'])

    seg_state, skipped_seg = _sanitize_state_dict_for_loading(
        target_seg, checkpoint['seg_decoder']
    )
    missing_seg, unexpected_seg = target_seg.load_state_dict(seg_state, strict=False)

    depth_state, skipped_depth = _sanitize_state_dict_for_loading(
        target_depth, checkpoint['depth_decoder']
    )
    missing_depth, unexpected_depth = target_depth.load_state_dict(
        depth_state, strict=False
    )

    if 'hd_map_decoder' in checkpoint:
        hd_state, skipped_hd = _sanitize_state_dict_for_loading(
            target_hd_map, checkpoint['hd_map_decoder']
        )
        missing_hd, unexpected_hd = target_hd_map.load_state_dict(
            hd_state, strict=False
        )
    else:
        skipped_hd = []
        missing_hd, unexpected_hd = [], []
    if 'vehicle_decoder' in checkpoint:
        vehicle_state, skipped_vehicle = _sanitize_state_dict_for_loading(
            target_vehicle, checkpoint['vehicle_decoder']
        )
        missing_vehicle, unexpected_vehicle = target_vehicle.load_state_dict(
            vehicle_state, strict=False
        )
    else:
        skipped_vehicle = []
        missing_vehicle, unexpected_vehicle = [], []

    def _should_log() -> bool:
        if not target_model.training:
            return False
        if not dist.is_available() or not dist.is_initialized():
            return True
        return dist.get_rank() == 0

    if _should_log():
        if skipped_seg:
            print(
                f'[checkpoint] Skipped segmentation decoder parameters due to shape mismatch: {skipped_seg}.'
            )
        if skipped_depth:
            print(
                f'[checkpoint] Skipped depth decoder parameters due to shape mismatch: {skipped_depth}.'
            )
        if skipped_hd:
            print(
                f'[checkpoint] Skipped HD-map decoder parameters due to shape mismatch: {skipped_hd}.'
            )
        if skipped_vehicle:
            print(
                f'[checkpoint] Skipped vehicle decoder parameters due to shape mismatch: {skipped_vehicle}.'
            )
        if missing_seg or unexpected_seg:
            print(
                f'[checkpoint] Loaded segmentation decoder with missing keys {missing_seg} and unexpected keys {unexpected_seg}.'
            )
        if missing_depth or unexpected_depth:
            print(
                f'[checkpoint] Loaded depth decoder with missing keys {missing_depth} and unexpected keys {unexpected_depth}.'
            )
        if missing_hd or unexpected_hd:
            print(
                f'[checkpoint] Loaded HD-map decoder with missing keys {missing_hd} and unexpected keys {unexpected_hd}.'
            )
        if missing_vehicle or unexpected_vehicle:
            print(
                f'[checkpoint] Loaded vehicle decoder with missing keys {missing_vehicle} and unexpected keys {unexpected_vehicle}.'
            )

    try:
        optimizer.load_state_dict(checkpoint['optimizer'])
    except ValueError as exc:
        if _should_log():
            print(f'[checkpoint] Skipped optimizer state due to mismatch: {exc}')

    try:
        scaler.load_state_dict(checkpoint['scaler'])
    except (KeyError, ValueError, RuntimeError) as exc:
        if _should_log():
            print(f'[checkpoint] Skipped AMP scaler state due to mismatch: {exc}')

    start_epoch = int(checkpoint.get('epoch', 0)) + 1
    global_step = int(checkpoint.get('global_step', 0))
    return start_epoch, global_step


def find_latest_checkpoint(config: AuxiliaryTrainingConfig) -> Optional[Path]:
    output_dir = Path(config.checkpoints.output_dir)
    if not output_dir.exists():
        return None
    pattern = f'{config.experiment_id}_epoch_*.pth'
    checkpoints = sorted(output_dir.glob(pattern))
    return checkpoints[-1] if checkpoints else None


__all__ = ['find_latest_checkpoint', 'load_checkpoint_if_available', 'save_checkpoint']

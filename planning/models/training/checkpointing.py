################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import glob
from pathlib import Path
from typing import Optional, Tuple

import torch

from planning.models.training.amp import AmpGradScaler
from planning.models.training.config import CheckpointConfig


def _checkpoint_name(epoch: int, global_step: int) -> str:
    return f'checkpoint_epoch{epoch:04d}_step{global_step:08d}.pth'


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[AmpGradScaler],
    *,
    epoch: int,
    global_step: int,
    config: CheckpointConfig,
) -> Path:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / _checkpoint_name(epoch, global_step)
    payload = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'epoch': epoch,
        'global_step': global_step,
    }
    torch.save(payload, ckpt_path)
    _prune_checkpoints(output_dir, keep_last=config.keep_last_k)
    return ckpt_path


def _prune_checkpoints(output_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    checkpoints = sorted(
        output_dir.glob('checkpoint_epoch*_step*.pth'),
        key=lambda p: p.stat().st_mtime,
    )
    if len(checkpoints) <= keep_last:
        return
    for path in checkpoints[:-keep_last]:
        try:
            path.unlink()
        except FileNotFoundError:
            continue


def find_latest_checkpoint(directory: Path) -> Optional[Path]:
    pattern = str(directory / 'checkpoint_epoch*_step*.pth')
    candidates = glob.glob(pattern)
    if not candidates:
        return None
    candidates_paths = sorted(candidates, key=lambda p: Path(p).stat().st_mtime)
    return Path(candidates_paths[-1])


def load_checkpoint_if_available(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[AmpGradScaler],
    config: CheckpointConfig,
) -> Tuple[int, int]:
    """Returns (start_epoch, global_step)."""
    checkpoint_path: Optional[Path] = None
    if config.resume_from:
        candidate = Path(config.resume_from).expanduser()
        if candidate.exists():
            checkpoint_path = candidate
    else:
        latest = find_latest_checkpoint(Path(config.output_dir))
        if latest is not None:
            checkpoint_path = latest

    if checkpoint_path is None:
        return 0, 0

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint.get('model_state_dict', {}), strict=False)
    optimizer.load_state_dict(checkpoint.get('optimizer_state_dict', {}))
    if scaler is not None and checkpoint.get('scaler_state_dict') is not None:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    start_epoch = int(checkpoint.get('epoch', 0))
    global_step = int(checkpoint.get('global_step', 0))
    print(
        f'[checkpoint] Resumed from {checkpoint_path} (epoch={start_epoch}, step={global_step})'
    )
    return start_epoch, global_step


__all__ = ['find_latest_checkpoint', 'load_checkpoint_if_available', 'save_checkpoint']

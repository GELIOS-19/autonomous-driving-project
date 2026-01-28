################################################################################
# Authors: Jack Warren, Arjun Sheshadri, Codex
################################################################################

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from datetime import timedelta
from pathlib import Path
from typing import List, Optional

import yaml
from torch.serialization import add_safe_globals


def find_project_root() -> Path:
    start_dir: Path = Path(__file__).resolve().parent
    current_dir: Path = start_dir
    while True:
        marker_found: bool = (current_dir / 'ROOT').exists()
        if marker_found:
            root_str: str = str(current_dir)
            if root_str not in sys.path:
                return Path(root_str)
            return current_dir
        if current_dir.parent == current_dir:
            raise RuntimeError('Could not find project root')
        current_dir = current_dir.parent


sys.path.insert(0, str(find_project_root()))

# ruff: noqa: E402
from perception.models.training import (
    AmpGradScaler,
    AuxiliaryTrainingConfig,
    CheckpointConfig,
    DecoderConfig,
    DistributedContext,
    DistributedTrainingConfig,
    LossWeightConfig,
    OptimizerConfig,
    SummaryWriter,
    TensorboardConfig,
    autocast_context,
    build_dataloader_from_config,
    build_model_and_heads,
    build_optimizer,
    cleanup_distributed_context,
    collate_perception_batch,
    create_grad_scaler,
    find_latest_checkpoint,
    load_checkpoint_if_available,
    log_training_config,
    maybe_create_summary_writer,
    move_batch_to_device,
    save_checkpoint,
    setup_distributed_context,
    should_run_validation,
    train_auxiliary,
    train_one_epoch,
)

try:
    add_safe_globals([Path, pathlib.PosixPath, pathlib.WindowsPath, timedelta])
except Exception:  # pragma: no cover - defensive
    pass

# Ensure the repository root is on sys.path when this module is used as a script.
PROJECT_ROOT = find_project_root()

DEFAULT_TRAINING_CONFIG_PATH = PROJECT_ROOT / 'perception' / 'configs' / 'default.yml'


def _candidate_config_paths(path: Optional[str]) -> List[Path]:
    if path is None:
        return [DEFAULT_TRAINING_CONFIG_PATH]
    raw_path = Path(path).expanduser()
    candidates = [raw_path]
    if not raw_path.is_absolute():
        candidates.append((PROJECT_ROOT / raw_path).expanduser())
    return candidates


def _resolve_training_config_path(path: Optional[str]) -> Path:
    candidates = _candidate_config_paths(path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    attempted = ', '.join(str(c) for c in candidates)
    raise FileNotFoundError(
        f'Could not find training config file. Tried the following paths: {attempted}'
    )


def load_training_config(path: Optional[str]) -> AuxiliaryTrainingConfig:
    config_path = _resolve_training_config_path(path)
    with open(config_path, 'r') as file:
        raw_text = file.read()
    if config_path.suffix.lower() in ('.yml', '.yaml'):
        payload = yaml.safe_load(raw_text)
    else:
        payload = json.loads(raw_text)
    if isinstance(payload, dict) and 'train' in payload:
        payload = payload['train']
    payload = _apply_relative_path_overrides(payload, base_dir=config_path.parent)
    return AuxiliaryTrainingConfig.model_validate(payload)


def _apply_relative_path_overrides(
    payload: Optional[dict], *, base_dir: Path
) -> Optional[dict]:
    if not isinstance(payload, dict):
        return payload

    def normalize(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        path_obj = Path(value).expanduser()
        if path_obj.is_absolute():
            return str(path_obj)
        first_component = path_obj.parts[0] if path_obj.parts else ''
        if first_component in ('.', '..'):
            resolved = (base_dir / path_obj).resolve(strict=False)
        else:
            root_override = PROJECT_ROOT
            resolved = (root_override / path_obj).resolve(strict=False)
        return str(resolved)

    if 'dataset_config_path' in payload:
        payload['dataset_config_path'] = normalize(payload['dataset_config_path'])
    if 'validation_dataset_config_path' in payload:
        payload['validation_dataset_config_path'] = normalize(
            payload['validation_dataset_config_path']
        )
    if 'checkpoints' in payload and isinstance(payload['checkpoints'], dict):
        checkpoints = payload['checkpoints']
        if 'output_dir' in checkpoints:
            checkpoints['output_dir'] = normalize(checkpoints['output_dir'])
        if 'resume_from' in checkpoints:
            checkpoints['resume_from'] = normalize(checkpoints['resume_from'])
    if 'tensorboard' in payload and isinstance(payload['tensorboard'], dict):
        tensorboard = payload['tensorboard']
        if 'log_dir' in tensorboard:
            tensorboard['log_dir'] = normalize(tensorboard['log_dir'])
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Auxiliary-task training loop for TransFuser.'
    )
    parser.add_argument('--config', type=str, default=None)
    args = parser.parse_args()
    config = load_training_config(args.config)
    train_auxiliary(config)


if __name__ == '__main__':
    main()


__all__ = [
    'AmpGradScaler',
    'AuxiliaryTrainingConfig',
    'CheckpointConfig',
    'DecoderConfig',
    'DistributedContext',
    'DistributedTrainingConfig',
    'LossWeightConfig',
    'OptimizerConfig',
    'SummaryWriter',
    'TensorboardConfig',
    'autocast_context',
    'build_dataloader_from_config',
    'build_model_and_heads',
    'build_optimizer',
    'cleanup_distributed_context',
    'collate_perception_batch',
    'create_grad_scaler',
    'find_latest_checkpoint',
    'load_checkpoint_if_available',
    'load_training_config',
    'log_training_config',
    'maybe_create_summary_writer',
    'move_batch_to_device',
    'save_checkpoint',
    'setup_distributed_context',
    'should_run_validation',
    'train_auxiliary',
    'train_one_epoch',
]

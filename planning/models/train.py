################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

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


PROJECT_ROOT = find_project_root()
sys.path.insert(0, str(PROJECT_ROOT))

# ruff: noqa: E402

from planning.models import ArtemisConfig  # type: ignore
from planning.models.training import (  # type: ignore
    AmpGradScaler,
    DataLoaderConfig,
    DistributedContext,
    PlannerTrainingConfig,
    build_model,
    build_optimizer,
    build_planning_dataloader,
    cleanup_distributed_context,
    load_checkpoint_if_available,
    log_training_config,
    maybe_create_summary_writer,
    run_validation_epoch,
    save_checkpoint,
    setup_distributed_context,
    train_one_epoch,
)

try:
    add_safe_globals([Path])
except Exception:  # pragma: no cover - defensive
    pass


def _candidate_config_paths(path: Optional[str]) -> list[Path]:
    if path is None:
        return []
    raw = Path(path).expanduser()
    candidates = [raw]
    if not raw.is_absolute():
        candidates.append((PROJECT_ROOT / raw).expanduser())
    return candidates


def _resolve_training_config_path(path: Optional[str]) -> Path:
    """
    Resolve a user-supplied training config path, falling back to the default YAML.
    """
    if path is None:
        default_cfg = PROJECT_ROOT / 'planning' / 'config' / 'default.yml'
        if default_cfg.exists():
            return default_cfg
        raise FileNotFoundError(
            f'No training config path provided and default not found: {default_cfg}'
        )
    for candidate in _candidate_config_paths(path):
        if candidate.exists():
            return candidate
    attempted = ', '.join(str(p) for p in _candidate_config_paths(path))
    raise FileNotFoundError(
        f'Could not find planning training config. Tried: {attempted}'
    )


def _normalize_relative(
    path_value: str, base_dir: Path, *, prefer_base: bool = False
) -> str:
    if not path_value:
        return path_value
    path_obj = Path(path_value).expanduser()
    if path_obj.is_absolute():
        return str(path_obj)
    first_component = path_obj.parts[0] if path_obj.parts else ''
    if prefer_base or first_component in ('.', '..'):
        resolved = (base_dir / path_obj).resolve(strict=False)
    else:
        resolved = (PROJECT_ROOT / path_obj).resolve(strict=False)
    return str(resolved)


def load_training_config(path: Optional[str]) -> PlannerTrainingConfig:
    config_path = _resolve_training_config_path(path)

    with open(config_path, 'r') as f:
        raw_text = f.read()
    if config_path.suffix.lower() in ('.yml', '.yaml'):
        payload: Any = yaml.safe_load(raw_text)
    else:
        payload = json.loads(raw_text)

    if not isinstance(payload, dict):
        return PlannerTrainingConfig()

    planning_section: Dict[str, Any] = payload.get('planning', payload)
    training_payload: Dict[str, Any] = {}
    if isinstance(planning_section, dict):
        training_payload = (
            planning_section.get('training')
            or planning_section.get('train')
            or planning_section.get('planning_train')
            or planning_section
        )
    if not isinstance(training_payload, dict):
        training_payload = {}
    training_payload.setdefault('dataset_config_path', str(config_path))

    def normalize_path_field(
        container: Dict[str, Any], key: str, *, prefer_base: bool = False
    ) -> None:
        if key in container and isinstance(container[key], str):
            container[key] = _normalize_relative(
                container[key], config_path.parent, prefer_base=prefer_base
            )

    normalize_path_field(
        training_payload,
        'dataset_config_path',
        prefer_base=True,  # dataset cfg relative to config file
    )
    normalize_path_field(
        training_payload, 'validation_dataset_config_path', prefer_base=True
    )
    if 'checkpoints' in training_payload and isinstance(
        training_payload['checkpoints'], dict
    ):
        normalize_path_field(training_payload['checkpoints'], 'output_dir')
        normalize_path_field(training_payload['checkpoints'], 'resume_from')
    if 'tensorboard' in training_payload and isinstance(
        training_payload['tensorboard'], dict
    ):
        normalize_path_field(training_payload['tensorboard'], 'log_dir')

    training_payload.setdefault('dataset_config_path', str(config_path))

    return PlannerTrainingConfig.model_validate(training_payload)


def load_model_config_from_yaml(path: Optional[str]) -> ArtemisConfig:
    """
    Load ArtemisConfig from the planning.model section of a YAML/JSON config.
    Falls back to defaults if unavailable, but prints a warning.
    """
    try:
        config_path = _resolve_training_config_path(path)
    except FileNotFoundError:
        return ArtemisConfig()
    with open(config_path, 'r') as f:
        raw_text = f.read()
    payload: Any
    if config_path.suffix.lower() in ('.yml', '.yaml'):
        payload = yaml.safe_load(raw_text) or {}
    else:
        payload = json.loads(raw_text)
    planning_section = (
        payload.get('planning', payload) if isinstance(payload, dict) else {}
    )
    model_section = (
        planning_section.get('model') if isinstance(planning_section, dict) else None
    )
    if model_section is None:
        return ArtemisConfig()
    return ArtemisConfig.model_validate(model_section)


def train_planner(config: PlannerTrainingConfig) -> None:
    context: DistributedContext = setup_distributed_context(config)
    device = context.device
    if context.is_main_process:
        log_training_config(config, rank=context.rank)

    loader_cfg = DataLoaderConfig(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=True,
        drop_last=False,
        pin_memory=device.type == 'cuda',
    )
    train_data = build_planning_dataloader(
        config.dataset_config_path,
        loader_cfg,
        distributed=context.is_distributed,
        rank=context.rank,
        world_size=context.world_size,
        device=device,
    )
    val_loader = None
    if config.validation_dataset_config_path is not None:
        val_loader_cfg = loader_cfg.model_copy(update={'shuffle': False})
        val_data = build_planning_dataloader(
            config.validation_dataset_config_path,
            val_loader_cfg,
            distributed=context.is_distributed,
            rank=context.rank,
            world_size=context.world_size,
            device=device,
        )
        val_loader = val_data.dataloader

    try:
        planner_cfg = load_model_config_from_yaml(config.dataset_config_path)
    except Exception as exc:  # pragma: no cover - defensive fallback
        if context.is_main_process:
            print(
                f'[warning] Failed to load model config from '
                f'{config.dataset_config_path}: {exc}; using defaults.'
            )
        planner_cfg = ArtemisConfig()

    model = build_model(config, planner_cfg).to(device)
    optimizer = build_optimizer(
        model.parameters() if not hasattr(model, 'parameters') else model.parameters(),
        config,
    )
    scaler = AmpGradScaler(enabled=config.use_mixed_precision and device.type == 'cuda')
    writer = maybe_create_summary_writer(config) if context.is_main_process else None
    if context.is_main_process and config.tensorboard.enabled and writer is None:
        print(
            '[tensorboard] TensorBoard was enabled but writer could not be created. '
            'Ensure tensorboard is installed.'
        )

    start_epoch, global_step = load_checkpoint_if_available(
        model, optimizer, scaler, config.checkpoints
    )

    training_start_time = time.monotonic()
    last_timed_checkpoint = training_start_time

    def _refresh_last_timed_checkpoint() -> None:
        nonlocal last_timed_checkpoint
        last_timed_checkpoint = time.monotonic()

    def _should_run_validation(epoch_idx: int) -> bool:
        if val_loader is None:
            return False
        interval = config.validate_every_n_epochs
        if interval is None or interval <= 0:
            return True
        return (epoch_idx + 1) % interval == 0

    last_epoch = start_epoch
    try:
        for epoch in range(start_epoch, config.max_epochs):
            last_epoch = epoch
            interval_delta = config.checkpoints.save_every
            time_checkpoint_callback: Optional[Callable[[int], None]] = None
            if interval_delta is not None and interval_delta.total_seconds() > 0:

                def _time_checkpoint(step: int, epoch_label: int = epoch + 1) -> None:
                    nonlocal last_timed_checkpoint
                    if not context.is_main_process:
                        return
                    now = time.monotonic()
                    if now - last_timed_checkpoint < interval_delta.total_seconds():
                        return
                    checkpoint_path = save_checkpoint(
                        model,
                        optimizer,
                        scaler,
                        epoch=epoch_label,
                        global_step=step,
                        config=config.checkpoints,
                    )
                    _refresh_last_timed_checkpoint()
                    elapsed_minutes = (now - training_start_time) / 60.0
                    print(
                        f'[checkpoint] Saved time-based checkpoint to {checkpoint_path} '
                        f'({elapsed_minutes:.1f} minutes since start).'
                    )

                time_checkpoint_callback = _time_checkpoint

            def _update_global_step(new_step: int) -> None:
                nonlocal global_step
                global_step = new_step

            metrics, global_step = train_one_epoch(
                model,
                train_data.dataloader,
                optimizer,
                device,
                config,
                scaler=scaler,
                start_step=global_step,
                writer=writer,
                world_size=context.world_size,
                rank=context.rank,
                time_checkpoint_callback=time_checkpoint_callback,
                step_callback=_update_global_step,
            )
            if context.is_main_process:
                print(
                    f'[epoch {epoch + 1}/{config.max_epochs}] '
                    f'loss={metrics["loss"]:.4f} nll={metrics["nll"]:.4f}'
                )

            if _should_run_validation(epoch):
                val_metrics = run_validation_epoch(
                    model,
                    val_loader,
                    device,
                    config.loss_weights,
                    world_size=context.world_size,
                    rank=context.rank,
                )
                if val_metrics is not None and writer is not None:
                    writer.add_scalar('val/loss', val_metrics['loss'], global_step)
                    writer.add_scalar('val/nll', val_metrics['nll'], global_step)

            should_save = (
                context.is_main_process
                and config.checkpoints.save_every_epochs > 0
                and ((epoch + 1) % config.checkpoints.save_every_epochs == 0)
            )
            if should_save:
                ckpt_path = save_checkpoint(
                    model,
                    optimizer,
                    scaler,
                    epoch=epoch + 1,
                    global_step=global_step,
                    config=config.checkpoints,
                )
                print(f'[checkpoint] Saved to {ckpt_path}')
    except KeyboardInterrupt:
        if context.is_main_process:
            ckpt_path = save_checkpoint(
                model,
                optimizer,
                scaler,
                epoch=last_epoch + 1,
                global_step=global_step,
                config=config.checkpoints,
            )
            print(f'[checkpoint] Interrupted; saved to {ckpt_path}')
    finally:
        if writer is not None:
            writer.close()
        cleanup_distributed_context(context)


def main() -> None:
    parser = argparse.ArgumentParser(description='Train Artemis planner.')
    parser.add_argument(
        '--config', type=str, default=None, help='Path to training config YAML/JSON.'
    )
    args = parser.parse_args()
    config = load_training_config(args.config)
    train_planner(config)


if __name__ == '__main__':
    main()


__all__ = ['load_model_config_from_yaml', 'load_training_config', 'train_planner']

################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import atexit
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import yaml
from pydantic import BaseModel, Field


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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class ValidationVizConfig(BaseModel):
    """Holds every assumption used for validation visualization/metrics."""

    dataset_config_path: Path = Field(
        default_factory=lambda: PROJECT_ROOT / 'perception' / 'configs' / 'default.yml'
    )
    dataset_split: Optional[str] = 'val'
    checkpoint_path: Optional[Path] = None
    batch_size: int = 2
    num_workers: int = 2
    max_batches: Optional[int] = 4
    max_samples: Optional[int] = None
    max_visualizations: int = 6
    shuffle_samples: bool = False
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    camera_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    camera_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.device)


_TEMP_CONFIGS: List[Path] = []


def _cleanup_temp_configs() -> None:
    for path in _TEMP_CONFIGS:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


atexit.register(_cleanup_temp_configs)


def _parse_timedelta_like_string(value: str) -> Optional[float]:
    """Parse strings emitted by str(timedelta) (e.g., '0:50:00', '1 day, 0:00:00')."""

    text = value.strip()
    if not text:
        return None
    negative = text.startswith('-')
    if negative:
        text = text[1:].strip()

    days = 0.0
    if 'day' in text:
        day_part, _, remainder = text.partition(',')
        try:
            days = float(day_part.strip().split()[0])
        except (ValueError, IndexError):
            return None
        text = remainder.strip() or '0:00:00'

    parts = text.split(':')
    if len(parts) == 3:
        hours_s, minutes_s, seconds_s = parts
    elif len(parts) == 2:
        hours_s = '0'
        minutes_s, seconds_s = parts
    else:
        return None
    try:
        hours = float(hours_s)
        minutes = float(minutes_s)
        seconds = float(seconds_s)
    except ValueError:
        return None

    total_seconds = (days * 86400.0) + (hours * 3600.0) + (minutes * 60.0) + seconds
    if negative:
        total_seconds *= -1.0
    return total_seconds


def sanitize_checkpoint_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure checkpoint config fields are JSON/pydantic friendly."""

    checkpoints = payload.get('checkpoints')
    if isinstance(checkpoints, dict):
        save_every = checkpoints.get('save_every')
        if isinstance(save_every, str):
            parsed_seconds = _parse_timedelta_like_string(save_every)
            if parsed_seconds is not None:
                checkpoints['save_every'] = parsed_seconds
    return payload


def resolve_dataset_config(config: ValidationVizConfig) -> Path:
    """Optionally override the dataset split without touching the source YAML."""

    base_path = config.dataset_config_path
    if config.dataset_split is None:
        return base_path

    with open(base_path, 'r') as handle:
        payload = yaml.safe_load(handle) or {}
    payload.setdefault('data', {})
    payload['data']['split'] = config.dataset_split

    tmp_path = (
        PROJECT_ROOT
        / 'perception'
        / 'analysis'
        / f'.tmp_split_{config.dataset_split}.yml'
    )
    with open(tmp_path, 'w') as handle:
        yaml.safe_dump(payload, handle)
    _TEMP_CONFIGS.append(tmp_path)
    return tmp_path


__all__ = [
    'PROJECT_ROOT',
    'ValidationVizConfig',
    'find_project_root',
    'resolve_dataset_config',
    'sanitize_checkpoint_payload',
]

from __future__ import annotations

import sys
from pathlib import Path

import torch.nn as nn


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

from perception.models.training.checkpointing import _sanitize_state_dict_for_loading
from perception.models.training.config import AuxiliaryTrainingConfig
from perception.models.training.loop import should_run_validation


def test_should_run_validation_respects_interval() -> None:
    config = AuxiliaryTrainingConfig(
        validation_dataset_config_path='dummy', validate_every_n_epochs=2
    )
    assert should_run_validation(config, 1) is True  # (epoch_idx + 1) % 2 == 0
    assert should_run_validation(config, 0) is False


def test_sanitize_state_dict_skips_mismatched_tensors() -> None:
    module = nn.Conv2d(3, 4, kernel_size=1)
    checkpoint_state = module.state_dict()
    # Introduce mismatched weight shape but keep bias shape identical.
    checkpoint_state['weight'] = checkpoint_state['weight'][:2]
    sanitized, skipped = _sanitize_state_dict_for_loading(module, checkpoint_state)
    assert 'weight (checkpoint=(2, 3, 1, 1), model=(4, 3, 1, 1))' in skipped
    assert 'bias' in sanitized  # unchanged tensors remain present


if __name__ == '__main__':
    import pytest

    raise SystemExit(pytest.main([__file__]))

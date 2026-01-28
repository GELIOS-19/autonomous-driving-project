from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import Dataset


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

from planning.data.datasets import PlanningSample  # noqa: E402
from planning.models import ArtemisConfig, ArtemisPlanner  # noqa: E402
from planning.models.training.config import PlannerTrainingConfig  # noqa: E402
from planning.models.training.data import (  # noqa: E402
    DataLoaderConfig,
    build_planning_dataloader,
)
from planning.models.training.loop import train_one_epoch  # noqa: E402
from planning.models.training.losses import planning_nll_loss, planning_total_loss  # noqa: E402


class DummyPlanningDataset(Dataset):
    def __init__(self, horizon: int = 2):
        self.horizon = horizon

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> PlanningSample:
        bev = torch.zeros(2, 4, 4, dtype=torch.float32)
        ego = torch.zeros(8, dtype=torch.float32)
        future = torch.zeros(self.horizon, 3, dtype=torch.float32)
        mask = torch.ones(self.horizon, dtype=torch.bool)
        return PlanningSample(
            bev_feature=bev,
            ego_state=ego,
            future_trajectory=future,
            trajectory_mask=mask,
            driving_command=None,
            metadata={'index': index},
        )


def test_build_planning_dataloader_from_dataset():
    dataset = DummyPlanningDataset(horizon=2)
    loader_cfg = DataLoaderConfig(batch_size=2, num_workers=0, shuffle=False)
    module = build_planning_dataloader(dataset, loader_cfg, device=torch.device('cpu'))
    batch = next(iter(module.dataloader))
    assert batch.bev_feature.shape == (2, 2, 4, 4)
    assert batch.future_trajectory.shape == (2, 2, 3)
    assert batch.trajectory_mask.dtype == torch.bool


def test_planning_loss_matches_shape():
    model = ArtemisPlanner(
        ArtemisConfig(
            bev_channels=2,
            hidden_size=8,
            ego_state_dim=8,
            max_horizon=2,
            num_transformer_layers=1,
            num_attention_heads=2,
            dropout=0.0,
        )
    )
    bev = torch.zeros(1, 2, 4, 4)
    ego = torch.zeros(1, 8)
    target = torch.zeros(1, 2, 3)
    mask = torch.ones(1, 2, dtype=torch.bool)
    output = model(bev_feature=bev, ego_state=ego, target_trajectory=target)
    loss, metrics = planning_nll_loss(output, target, mask)
    assert loss.shape == ()
    assert metrics['valid_points'] == pytest.approx(2.0)
    total, total_metrics = planning_total_loss(
        output, target, mask, PlannerTrainingConfig().loss_weights
    )
    assert total.shape == ()
    assert 'traj' in total_metrics and 'nll' in total_metrics


def test_train_one_epoch_updates_model():
    dataset = DummyPlanningDataset(horizon=2)
    loader_cfg = DataLoaderConfig(batch_size=2, num_workers=0, shuffle=False)
    module = build_planning_dataloader(dataset, loader_cfg, device=torch.device('cpu'))

    config = PlannerTrainingConfig(
        batch_size=2,
        num_workers=0,
        max_epochs=1,
        max_steps_per_epoch=1,
        device='cpu',
        use_mixed_precision=False,
    )

    model = ArtemisPlanner(
        ArtemisConfig(
            bev_channels=2,
            hidden_size=8,
            ego_state_dim=8,
            max_horizon=2,
            num_transformer_layers=1,
            num_attention_heads=2,
            dropout=0.0,
        )
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.optimizer.learning_rate,
        weight_decay=config.optimizer.weight_decay,
        betas=config.optimizer.betas,
    )

    before = next(model.parameters()).detach().clone()
    metrics, steps = train_one_epoch(
        model, module.dataloader, optimizer, torch.device('cpu'), config, start_step=0
    )
    after = next(model.parameters()).detach()

    assert steps == 1
    assert not torch.equal(before, after)
    assert metrics['loss'] >= 0
    assert 'traj' in metrics and metrics['traj'] >= 0


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))

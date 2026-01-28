from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch


def find_project_root() -> Path:
    current = Path(__file__).resolve().parent
    while True:
        if (current / 'ROOT').exists():
            if str(current) not in sys.path:
                sys.path.insert(0, str(current))
            return current
        if current.parent == current:
            raise RuntimeError('Could not find project root')
        current = current.parent


find_project_root()

from end_to_end.model import EndToEndModel  # noqa: E402
from end_to_end.training.config import LossWeightsConfig  # noqa: E402
from end_to_end.training.data import collate_end_to_end  # noqa: E402
from end_to_end.training import planning_total_loss  # noqa: E402
from planning.models import ArtemisConfig  # noqa: E402


class DummyBackbone(torch.nn.Module):
    def __init__(self, channels: int = 5):
        super().__init__()
        self.channels = channels
        self.device = torch.device('cpu')
        self.perception_model = SimpleNamespace(
            config=SimpleNamespace(fpn_channels=channels)
        )
        self.calls = 0

    def forward(self, batch):
        self.calls += 1
        batch_size = batch['ego_state'].shape[0]
        bev = torch.ones((batch_size, self.channels, 4, 4), device=self.device)
        return {
            'bev_features': bev,
            'fpn_features': (bev,),
            'camera_embedding': torch.zeros((batch_size, 2), device=self.device),
            'environment_embedding': torch.zeros((batch_size, 2), device=self.device),
        }


def _tiny_config(bev_channels: int) -> ArtemisConfig:
    return ArtemisConfig(
        bev_channels=bev_channels,
        hidden_size=16,
        ego_state_dim=8,
        max_horizon=2,
        num_transformer_layers=1,
        num_attention_heads=2,
        dropout=0.0,
    )


def test_end_to_end_aligns_backbone_channels():
    backbone = DummyBackbone(channels=5)
    planner_cfg = _tiny_config(bev_channels=2)
    model = EndToEndModel(backbone=backbone, planner_config=planner_cfg)
    assert model.planner.config.bev_channels == backbone.channels

    batch = {
        'camera_front': torch.randn(2, 3, 4, 4),
        'lidar_bev': torch.randn(2, backbone.channels, 4, 4),
        'ego_state': torch.randn(2, 8),
    }
    target = torch.randn(2, planner_cfg.max_horizon, 3)
    output = model(batch, target_trajectory=target)
    assert output.planning.means.shape == target.shape
    assert backbone.calls == 1


def test_collate_adds_velocity_from_ego_state():
    ego = torch.tensor([[0, 0, 0, 0, 0, 1.5, 0, 0]], dtype=torch.float32)
    samples = [
        {
            'camera_front': torch.randn(3, 2, 2),
            'lidar_bev': torch.randn(2, 2, 2),
            'ego_state': ego.squeeze(0),
            'future_trajectory': torch.randn(2, 3),
            'trajectory_mask': torch.ones(2, dtype=torch.bool),
        }
        for _ in range(2)
    ]
    batch = collate_end_to_end(samples)
    assert 'velocity' in batch
    assert batch['velocity'].shape == (2, 1)
    assert torch.allclose(batch['velocity'], batch['ego_state'][..., 5:6])


def test_end_to_end_loss_wrapper_runs():
    backbone = DummyBackbone(channels=3)
    model = EndToEndModel(
        backbone=backbone, planner_config=_tiny_config(bev_channels=3)
    )
    batch = {
        'camera_front': torch.randn(1, 3, 4, 4),
        'lidar_bev': torch.randn(1, backbone.channels, 4, 4),
        'ego_state': torch.randn(1, 8),
    }
    target = torch.randn(1, model.planner.config.max_horizon, 3)
    output = model(batch, target_trajectory=target)
    mask = torch.ones(target.shape[:2], dtype=torch.bool)
    loss, metrics = planning_total_loss(
        output, target, mask, weights=LossWeightsConfig()
    )
    assert loss.ndim == 0
    assert 'nll' in metrics and 'traj' in metrics


if __name__ == '__main__':
    import pytest

    raise SystemExit(pytest.main([__file__]))

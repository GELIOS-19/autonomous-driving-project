from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import pytest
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

import perception.backbone as backbone_module  # noqa: E402


class DummyTransFuser(torch.nn.Module):
    """Small stand-in for the real TransFuser to keep tests light."""

    def __init__(self, config: Optional[object] = None):
        super().__init__()
        self.config = config
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.forward_calls: list[Dict[str, Optional[torch.Tensor]]] = []

    def forward(
        self,
        image_rgb: torch.Tensor,
        lidar_bev: torch.Tensor,
        velocity: Optional[torch.Tensor] = None,
    ):
        self.forward_calls.append({
            'image_rgb': image_rgb,
            'lidar_bev': lidar_bev,
            'velocity': velocity,
        })
        batch = image_rgb.shape[0]
        device = image_rgb.device
        scale = self.weight.view(1, 1, 1, 1)

        p2 = torch.ones((batch, 4, 8, 8), device=device) * scale
        p3 = torch.ones((batch, 4, 4, 4), device=device) * scale
        p4 = torch.ones((batch, 4, 2, 2), device=device) * scale
        p5 = torch.ones((batch, 4, 1, 1), device=device) * scale

        camera_emb = torch.ones((batch, 6), device=device) * self.weight
        env_emb = torch.ones((batch, 6), device=device) * (self.weight + 1)
        return (p2, p3, p4, p5), camera_emb, env_emb

    def load_state_dict(self, state_dict, strict: bool = False):
        missing = []
        if 'weight' not in state_dict:
            missing.append('weight')
        unexpected = [key for key in state_dict if key != 'weight']
        if 'weight' in state_dict:
            with torch.no_grad():
                self.weight.copy_(state_dict['weight'])
        return missing, unexpected


def make_backbone(monkeypatch, checkpoint_path: Path, freeze: bool):
    monkeypatch.setattr(backbone_module, 'TransFuser', DummyTransFuser)
    config = backbone_module.PerceptionBackboneConfig(
        checkpoint_path=str(checkpoint_path), device='cpu', freeze_backbone=freeze
    )
    return backbone_module.PerceptionBackbone(config)


@pytest.fixture()
def checkpoint_path(tmp_path: Path) -> Path:
    checkpoint = {'model_state_dict': {'weight': torch.tensor([3.0])}}
    ckpt_path = tmp_path / 'dummy_transfuser.pt'
    torch.save(checkpoint, ckpt_path)
    return ckpt_path


def test_perception_backbone_freezes_and_exposes_bev(
    monkeypatch: pytest.MonkeyPatch, checkpoint_path: Path
):
    backbone = make_backbone(monkeypatch, checkpoint_path, freeze=True)

    assert all(
        not parameter.requires_grad
        for parameter in backbone.perception_model.parameters()
    )
    assert not backbone.perception_model.training

    batch = {
        'camera_front': torch.randn(2, 3, 8, 8),
        'lidar_bev': torch.randn(2, 2, 8, 8),
        'velocity': torch.tensor([[0.1], [0.2]]),
    }

    outputs = backbone(batch)

    assert set(outputs.keys()) == {
        'bev_features',
        'fpn_features',
        'camera_embedding',
        'environment_embedding',
    }
    assert outputs['bev_features'].shape == (2, 4, 8, 8)
    assert outputs['bev_features'].is_same_size(outputs['fpn_features'][0])
    assert torch.equal(outputs['bev_features'], outputs['fpn_features'][0])
    assert outputs['camera_embedding'].shape == (2, 6)
    assert outputs['environment_embedding'].shape == (2, 6)
    assert not outputs['bev_features'].requires_grad
    assert backbone.perception_model.weight.item() == pytest.approx(3.0)

    recorded = backbone.perception_model.forward_calls[0]
    assert torch.allclose(recorded['velocity'], batch['velocity'])


def test_perception_backbone_allows_training_and_validates_inputs(
    monkeypatch: pytest.MonkeyPatch, checkpoint_path: Path
):
    backbone = make_backbone(monkeypatch, checkpoint_path, freeze=False)
    assert backbone.perception_model.training

    batch = {'image_rgb': torch.randn(1, 3, 8, 8), 'lidar_bev': torch.randn(1, 2, 8, 8)}
    outputs = backbone(batch)

    assert outputs['bev_features'].requires_grad
    assert backbone.perception_model.forward_calls[-1]['velocity'] is None

    with pytest.raises(ValueError):
        backbone({'lidar_bev': torch.randn(1, 2, 8, 8)})
    with pytest.raises(ValueError):
        backbone({'camera_front': torch.randn(1, 3, 8, 8)})


if __name__ == '__main__':
    import pytest

    raise SystemExit(pytest.main([__file__]))

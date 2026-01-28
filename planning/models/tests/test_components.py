from __future__ import annotations

import sys
from pathlib import Path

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

from planning.models.artemis import ArtemisPlanner  # noqa: E402
from planning.models.config import (  # noqa: E402
    ArtemisConfig,
    MoEConfig,
    TrajectoryHeadConfig,
)
from planning.models.heads import TrajectoryDistributionHead  # noqa: E402
from planning.models.modules import (  # noqa: E402
    EgoStateEncoder,
    PlanningPositionalEmbedding,
    TimeEmbedding,
)
from planning.models.moe import BatchReallocationMoE  # noqa: E402


def test_artemis_config_defaults():
    cfg = ArtemisConfig()
    assert cfg.routing_input_dim == cfg.hidden_size
    assert cfg.context_dim == cfg.hidden_size


def test_embeddings_and_time_encodings():
    encoder = EgoStateEncoder(8, 16, dropout=0.0)
    ego = torch.randn(2, 8)
    encoded = encoder(ego)
    assert encoded.shape == (2, 16)

    positional = PlanningPositionalEmbedding(max_horizon=5, hidden_dim=16, dropout=0.0)
    pos = positional(horizon=4, batch_size=2, device=ego.device)
    assert pos.shape == (2, 4, 16)

    time_enc = TimeEmbedding(max_horizon=5, hidden_dim=16, dropout=0.0)
    t0 = time_enc(0, batch_size=2, device=ego.device)
    assert t0.shape == (2, 16)
    assert not torch.isnan(t0).any()


def test_trajectory_head_clamps_log_std():
    head = TrajectoryDistributionHead(
        TrajectoryHeadConfig(
            hidden_dim=8, output_dim=3, min_log_sigma=-2.0, max_log_sigma=1.0
        ),
        input_dim=4,
    )
    x = torch.randn(2, 4)
    dist = head(x)
    assert dist.mean.shape == (2, 3)
    assert dist.log_std.shape == (2, 3)
    assert torch.all(dist.log_std <= 1.0 + 1e-5)
    assert torch.all(dist.log_std >= -2.0 - 1e-5)


def test_moe_forward_shapes():
    moe_cfg = MoEConfig(
        num_experts=3,
        shared_experts=1,
        top_k=2,
        router_hidden_dim=8,
        expert_hidden_dim=8,
        dropout=0.0,
    )
    moe = BatchReallocationMoE(moe_cfg, bev_channels=2, context_dim=4, routing_dim=4)
    bev = torch.ones((2, 2, 4, 4))
    context = torch.zeros((2, 4))
    routing_query = torch.randn(2, 4)
    out, gating = moe(bev_feature=bev, context=context, routing_query=routing_query)
    assert out.shape == (2, 4)
    assert gating.selected_experts.shape == (2, moe_cfg.top_k)
    assert gating.routing_logits.shape == (2, moe_cfg.num_experts)


def _tiny_artemis_config() -> ArtemisConfig:
    return ArtemisConfig(
        bev_channels=2,
        hidden_size=16,
        ego_state_dim=8,
        max_horizon=3,
        num_transformer_layers=1,
        num_attention_heads=2,
        dropout=0.0,
        moe=MoEConfig(
            num_experts=2,
            shared_experts=1,
            top_k=1,
            router_hidden_dim=8,
            expert_hidden_dim=8,
            dropout=0.0,
        ),
        trajectory_head=TrajectoryHeadConfig(
            hidden_dim=8, output_dim=3, min_log_sigma=-3.0, max_log_sigma=1.0
        ),
    )


def test_artemis_forward_shapes():
    cfg = _tiny_artemis_config()
    model = ArtemisPlanner(cfg)
    bev = torch.randn(2, cfg.bev_channels, 4, 4)
    ego = torch.randn(2, cfg.ego_state_dim)
    target = torch.randn(2, cfg.max_horizon, 3)
    output = model(
        bev_feature=bev, ego_state=ego, target_trajectory=target, num_steps=None
    )

    assert output.means.shape == target.shape
    assert output.log_stds.shape == target.shape
    assert output.samples.shape == target.shape
    assert output.gate_indices.shape == (2, cfg.max_horizon, cfg.moe.top_k)
    assert output.planning_queries.shape == (2, cfg.max_horizon, cfg.hidden_size)


if __name__ == '__main__':
    import pytest

    raise SystemExit(pytest.main([__file__]))

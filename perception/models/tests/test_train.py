import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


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

from perception.data.datasets import PerceptionDataset
from perception.models.train import (
    AuxiliaryTrainingConfig,
    DecoderConfig,
    LossWeightConfig,
    build_optimizer,
    collate_perception_batch,
    train_one_epoch,
)
from perception.models.training.auxiliary_tasks import (
    AuxiliaryPredictions,
    compute_auxiliary_losses,
    select_decoder_input,
)


def _make_sample(*, include_velocity: bool = True) -> PerceptionDataset.Sample:
    semantics = torch.randint(0, 3, (6, 6), dtype=torch.int64)
    depth = torch.rand(1, 6, 6)
    velocity = torch.tensor(1.5, dtype=torch.float32) if include_velocity else None
    hd_map = torch.zeros(8, 8, dtype=torch.int64)
    hd_map[0, 0] = 1
    vehicle_heatmap = torch.zeros(1, 8, 8)
    vehicle_heatmap[0, 0, 0] = 1.0
    vehicle_center_mask = torch.zeros(8, 8, dtype=torch.bool)
    vehicle_center_mask[0, 0] = True
    vehicle_orientation = torch.zeros(8, 8, dtype=torch.long)
    vehicle_regression = torch.zeros(5, 8, 8)
    return PerceptionDataset.Sample(
        camera_front=torch.randn(3, 6, 6),
        lidar_bev=torch.randn(2, 6, 6),
        sematic_segmentation=semantics,
        depth=depth,
        hd_map=hd_map,
        vehicle_heatmap=vehicle_heatmap,
        vehicle_center_mask=vehicle_center_mask,
        vehicle_orientation=vehicle_orientation,
        vehicle_regression=vehicle_regression,
        waypoint_horizon=None,
        velocity=velocity,
        ego_location=None,
        rotation=None,
        goal_location=None,
    )


def test_aux_config_overrides() -> None:
    config = AuxiliaryTrainingConfig(
        batch_size=4,
        optimizer={'learning_rate': 1e-3, 'weight_decay': 0.0},
        losses={'segmentation': 2.0, 'depth': 0.5},
        decoders={
            'decoder_input_level': 'p3',
            'segmentation_num_classes': 10,
            'depth_apply_sigmoid': True,
        },
        tensorboard={'enabled': True, 'log_dir': 'runs/test', 'flush_secs': 5},
    )

    assert config.batch_size == 4
    assert config.optimizer.learning_rate == 1e-3
    assert config.losses.depth == 0.5
    assert config.losses.vehicle_heatmap == 1.0
    assert config.decoders.decoder_input_level == 'p3'
    assert config.decoders.segmentation_num_classes == 10
    assert config.decoders.depth_apply_sigmoid is True
    assert config.decoders.hd_map_num_classes == 3
    assert config.tensorboard.enabled is True
    assert config.tensorboard.log_dir == 'runs/test'
    assert config.tensorboard.flush_secs == 5


def test_collate_perception_batch_shapes() -> None:
    batch = collate_perception_batch([_make_sample(), _make_sample()])
    assert batch['camera_front'].shape == (2, 3, 6, 6)
    assert batch['lidar_bev'].shape == (2, 2, 6, 6)
    assert batch['semantics'].dtype == torch.int64
    assert batch['depth'].shape == (2, 1, 6, 6)
    assert batch['hd_map'].shape == (2, 8, 8)
    assert batch['vehicle_heatmap'].shape == (2, 1, 8, 8)
    assert batch['vehicle_center_mask'].shape == (2, 8, 8)
    assert batch['vehicle_orientation'].shape == (2, 8, 8)
    assert batch['vehicle_regression'].shape == (2, 5, 8, 8)
    assert batch['velocity'].shape == (2, 1)


def test_collate_handles_missing_velocity() -> None:
    batch = collate_perception_batch([
        _make_sample(include_velocity=True),
        _make_sample(include_velocity=False),
    ])
    assert batch['velocity'] is None


def test_collate_requires_supervision() -> None:
    base_sample = _make_sample()
    invalid_sem = replace(base_sample, sematic_segmentation=None)
    with pytest.raises(ValueError):
        _ = collate_perception_batch([invalid_sem])

    invalid_depth = replace(base_sample, depth=None)
    with pytest.raises(ValueError):
        _ = collate_perception_batch([invalid_depth])


def test_compute_aux_losses_respects_weights() -> None:
    config = AuxiliaryTrainingConfig(
        losses=LossWeightConfig(
            segmentation=2.0,
            segmentation_dice_weight=0.0,
            segmentation_label_smoothing=0.0,
            depth=0.25,
            hd_map=0.0,
            vehicle_heatmap=0.0,
            vehicle_orientation=0.0,
            vehicle_regression=0.0,
        )
    )
    batch = {
        'semantics': torch.zeros(2, 4, 4, dtype=torch.long),
        'depth': torch.ones(2, 1, 4, 4, dtype=torch.float32),
        'hd_map': torch.zeros(2, 4, 4, dtype=torch.long),
        'vehicle_heatmap': torch.zeros(2, 1, 4, 4, dtype=torch.float32),
        'vehicle_center_mask': torch.zeros(2, 4, 4, dtype=torch.bool),
        'vehicle_orientation': torch.full((2, 4, 4), -1, dtype=torch.long),
        'vehicle_regression': torch.zeros(2, 5, 4, 4, dtype=torch.float32),
    }
    seg_logits = torch.randn(
        2, config.decoders.segmentation_num_classes, 4, 4, requires_grad=True
    )
    depth_pred = torch.zeros_like(batch['depth'], requires_grad=True)
    hd_map_logits = torch.zeros(
        2, config.decoders.hd_map_num_classes, 4, 4, requires_grad=True
    )
    vehicle_heatmap_logits = torch.zeros(2, 1, 4, 4, requires_grad=True)
    vehicle_orientation_logits = torch.zeros(
        2, config.decoders.vehicle_orientation_bins, 4, 4, requires_grad=True
    )
    vehicle_regression = torch.zeros(2, 5, 4, 4, requires_grad=True)

    preds = AuxiliaryPredictions(
        segmentation=seg_logits,
        depth=depth_pred,
        hd_map=hd_map_logits,
        vehicle_heatmap=vehicle_heatmap_logits,
        vehicle_orientation=vehicle_orientation_logits,
        vehicle_regression=vehicle_regression,
    )

    total_loss, per_task = compute_auxiliary_losses(preds, batch, config)
    expected_seg = F.cross_entropy(
        seg_logits,
        batch['semantics'],
        ignore_index=config.decoders.segmentation_ignore_index,
    )
    expected_depth = F.l1_loss(depth_pred, batch['depth'])

    assert torch.isclose(per_task['segmentation'], expected_seg)
    assert torch.isclose(per_task['depth'], expected_depth)
    expected_total = (config.losses.segmentation * expected_seg) + (
        config.losses.depth * expected_depth
    )
    assert torch.isclose(total_loss, expected_total)


def test_compute_aux_losses_clamps_invalid_classes() -> None:
    config = AuxiliaryTrainingConfig()
    semantics = torch.tensor([[0, 1, 999, -5]])
    batch = {
        'semantics': semantics.view(1, 2, 2),
        'depth': torch.zeros(1, 1, 2, 2),
        'hd_map': torch.zeros(1, 2, 2, dtype=torch.long),
        'vehicle_heatmap': torch.zeros(1, 1, 2, 2),
        'vehicle_center_mask': torch.zeros(1, 2, 2, dtype=torch.bool),
        'vehicle_orientation': torch.full((1, 2, 2), -1, dtype=torch.long),
        'vehicle_regression': torch.zeros(1, 5, 2, 2),
    }
    preds = AuxiliaryPredictions(
        segmentation=torch.randn(
            1, config.decoders.segmentation_num_classes, 2, 2, requires_grad=True
        ),
        depth=torch.zeros_like(batch['depth'], requires_grad=True),
        hd_map=torch.zeros(
            1, config.decoders.hd_map_num_classes, 2, 2, requires_grad=True
        ),
        vehicle_heatmap=torch.zeros(1, 1, 2, 2, requires_grad=True),
        vehicle_orientation=torch.zeros(
            1, config.decoders.vehicle_orientation_bins, 2, 2, requires_grad=True
        ),
        vehicle_regression=torch.zeros(1, 5, 2, 2, requires_grad=True),
    )

    total_loss, per_task = compute_auxiliary_losses(preds, batch, config)
    assert torch.isfinite(total_loss)
    assert torch.isfinite(per_task['segmentation'])


def test_select_decoder_input() -> None:
    pyramid = [torch.full((1, 1, 2, 2), float(idx)) for idx in range(4)]
    assert torch.equal(select_decoder_input(pyramid, 'p2'), pyramid[0])
    assert torch.equal(select_decoder_input(pyramid, 'p5'), pyramid[3])
    with pytest.raises(ValueError):
        select_decoder_input(pyramid, 'p6')


def test_new_auxiliary_losses_have_reasonable_scale() -> None:
    config = AuxiliaryTrainingConfig()
    batch = {
        'semantics': torch.zeros(1, 2, 2, dtype=torch.long),
        'depth': torch.ones(1, 1, 2, 2),
        'hd_map': torch.zeros(1, 2, 2, dtype=torch.long),
        'vehicle_heatmap': torch.zeros(1, 1, 2, 2),
        'vehicle_center_mask': torch.zeros(1, 2, 2, dtype=torch.bool),
        'vehicle_orientation': torch.full((1, 2, 2), -1, dtype=torch.long),
        'vehicle_regression': torch.zeros(1, 5, 2, 2),
    }
    batch['vehicle_heatmap'][0, 0, 0, 0] = 1.0
    batch['vehicle_center_mask'][0, 0, 0] = True
    batch['vehicle_orientation'][0, 0, 0] = 1
    batch['vehicle_regression'][0, :, 0, 0] = 1.0

    preds = AuxiliaryPredictions(
        segmentation=torch.zeros(
            1, config.decoders.segmentation_num_classes, 2, 2, requires_grad=True
        ),
        depth=torch.zeros_like(batch['depth'], requires_grad=True),
        hd_map=torch.zeros(
            1, config.decoders.hd_map_num_classes, 2, 2, requires_grad=True
        ),
        vehicle_heatmap=torch.zeros(1, 1, 2, 2, requires_grad=True),
        vehicle_orientation=torch.zeros(
            1, config.decoders.vehicle_orientation_bins, 2, 2, requires_grad=True
        ),
        vehicle_regression=torch.zeros(1, 5, 2, 2, requires_grad=True),
    )

    _, per_task = compute_auxiliary_losses(preds, batch, config)
    for name, value in per_task.items():
        assert value.item() >= 0.0
        assert value.item() < 10.0, f'{name} loss too large: {value.item()}'


class _TinyDataset(Dataset):
    def __init__(self, length: int = 4):
        self._samples = [_make_sample() for _ in range(length)]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> PerceptionDataset.Sample:
        return self._samples[index]


class _TinyTransfuser(nn.Module):
    def __init__(self, channels: int = 8):
        super().__init__()
        self.image_conv = nn.Conv2d(3, channels, kernel_size=1)
        self.lidar_conv = nn.Conv2d(2, channels, kernel_size=1)
        self.velocity_proj = nn.Linear(1, channels)

    def forward(
        self, image_rgb: torch.Tensor, lidar_bev: torch.Tensor, velocity: torch.Tensor
    ):
        image_features = self.image_conv(image_rgb)
        lidar_features = self.lidar_conv(lidar_bev)
        if lidar_features.shape[-2:] != image_features.shape[-2:]:
            lidar_features = F.interpolate(
                lidar_features,
                size=image_features.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
        fused = image_features + lidar_features
        if velocity.dim() == 1:
            velocity = velocity.unsqueeze(1)
        velocity_embedding = self.velocity_proj(velocity).unsqueeze(-1).unsqueeze(-1)
        fused = fused + velocity_embedding
        pyramid = (fused, fused * 0.5, fused * 0.25, fused * 0.125)
        fused_embedding = fused.mean(dim=(2, 3))
        return pyramid, fused, fused_embedding


class _TinySegDecoder(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.head = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)


class _TinyDepthDecoder(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.head = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)


class _TinyHDMapDecoder(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.head = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)


class _TinyVehicleDecoder(nn.Module):
    def __init__(self, in_channels: int, num_bins: int):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=1), nn.ReLU(inplace=True)
        )
        self.heatmap = nn.Conv2d(16, 1, kernel_size=1)
        self.orientation = nn.Conv2d(16, num_bins, kernel_size=1)
        self.regression = nn.Conv2d(16, 5, kernel_size=1)

    def forward(self, features: torch.Tensor):
        shared = self.shared(features)
        return (self.heatmap(shared), self.orientation(shared), self.regression(shared))


class _DisabledScaler:
    def is_enabled(self) -> bool:
        return False


class _CountingOptimizer(torch.optim.SGD):
    def __init__(self, params):
        super().__init__(params, lr=1e-3)
        self.step_calls = 0

    def step(self, closure=None):  # type: ignore[override]
        self.step_calls += 1
        return super().step(closure)


def test_train_one_epoch_cpu_executes() -> None:
    torch.manual_seed(0)
    dataset = _TinyDataset(length=4)
    dataloader = DataLoader(
        dataset, batch_size=2, collate_fn=collate_perception_batch, shuffle=False
    )

    model = _TinyTransfuser()
    seg_decoder = _TinySegDecoder(in_channels=8, num_classes=3)
    depth_decoder = _TinyDepthDecoder(in_channels=8)
    hd_map_decoder = _TinyHDMapDecoder(in_channels=8, num_classes=3)
    vehicle_decoder = _TinyVehicleDecoder(in_channels=8, num_bins=12)
    parameters = (
        list(model.parameters())
        + list(seg_decoder.parameters())
        + list(depth_decoder.parameters())
        + list(hd_map_decoder.parameters())
        + list(vehicle_decoder.parameters())
    )

    config = AuxiliaryTrainingConfig(
        batch_size=2,
        max_steps_per_epoch=2,
        device='cpu',
        use_mixed_precision=False,
        log_interval=1,
        decoders=DecoderConfig(
            segmentation_num_classes=3,
            decoder_input_level='p2',
            depth_apply_sigmoid=False,
        ),
        tensorboard={'enabled': False},
    )

    optimizer = build_optimizer(parameters, config)
    param_snapshots = [param.detach().clone() for param in parameters]

    metrics, steps = train_one_epoch(
        model=model,
        seg_decoder=seg_decoder,
        depth_decoder=depth_decoder,
        hd_map_decoder=hd_map_decoder,
        vehicle_decoder=vehicle_decoder,
        dataloader=dataloader,
        optimizer=optimizer,
        scaler=_DisabledScaler(),
        device=torch.device('cpu'),
        trainable_parameters=parameters,
        config=config,
        writer=None,
        start_step=0,
        world_size=1,
        rank=0,
        time_checkpoint_callback=None,
        step_callback=None,
    )

    assert steps == 2
    assert torch.tensor(list(metrics.values())).isfinite().all()
    assert metrics['loss'] > 0.0
    assert any(
        not torch.equal(before, after.detach())
        for before, after in zip(param_snapshots, parameters)
    )


def test_grad_accumulation_steps_trigger_optimizer_step_after_partial_batch() -> None:
    torch.manual_seed(1)
    dataset = _TinyDataset(length=3)
    dataloader = DataLoader(
        dataset, batch_size=1, collate_fn=collate_perception_batch, shuffle=False
    )

    model = _TinyTransfuser()
    seg_decoder = _TinySegDecoder(in_channels=8, num_classes=3)
    depth_decoder = _TinyDepthDecoder(in_channels=8)
    hd_map_decoder = _TinyHDMapDecoder(in_channels=8, num_classes=3)
    vehicle_decoder = _TinyVehicleDecoder(in_channels=8, num_bins=12)
    parameters = (
        list(model.parameters())
        + list(seg_decoder.parameters())
        + list(depth_decoder.parameters())
        + list(hd_map_decoder.parameters())
        + list(vehicle_decoder.parameters())
    )

    config = AuxiliaryTrainingConfig(
        batch_size=1,
        device='cpu',
        use_mixed_precision=False,
        log_interval=1,
        grad_accumulation_steps=2,
        decoders=DecoderConfig(
            segmentation_num_classes=3,
            decoder_input_level='p2',
            depth_apply_sigmoid=False,
        ),
        tensorboard={'enabled': False},
    )

    optimizer = _CountingOptimizer(parameters)

    metrics, steps = train_one_epoch(
        model=model,
        seg_decoder=seg_decoder,
        depth_decoder=depth_decoder,
        hd_map_decoder=hd_map_decoder,
        vehicle_decoder=vehicle_decoder,
        dataloader=dataloader,
        optimizer=optimizer,
        scaler=_DisabledScaler(),
        device=torch.device('cpu'),
        trainable_parameters=parameters,
        config=config,
        writer=None,
        start_step=0,
        world_size=1,
        rank=0,
        time_checkpoint_callback=None,
        step_callback=None,
    )

    assert steps == 3
    assert optimizer.step_calls == 2  # ceil(3 / grad_accumulation_steps)
    assert torch.tensor(list(metrics.values())).isfinite().all()


def test_segmentation_decoder_restores_projection_weights() -> None:
    torch.manual_seed(0)
    from perception.models.decoders import (
        SemanticSegmentationDecoder,
        SemanticSegmentationDecoderConfig,
    )

    decoder = SemanticSegmentationDecoder(
        SemanticSegmentationDecoderConfig(num_classes=3)
    )
    dummy_input = torch.randn(1, 128, 4, 4)
    _ = decoder(dummy_input)
    trained_state = decoder.state_dict()

    reloaded = SemanticSegmentationDecoder(
        SemanticSegmentationDecoderConfig(num_classes=3)
    )
    missing, unexpected = reloaded.load_state_dict(trained_state, strict=False)
    assert missing == []
    assert unexpected == []
    assert any(
        'input_channel_projection' in key for key in reloaded.state_dict().keys()
    )
    decoder.eval()
    reloaded.eval()
    with torch.no_grad():
        ref_output = decoder(dummy_input)
        new_output = reloaded(dummy_input)
    assert torch.allclose(ref_output, new_output)


if __name__ == '__main__':
    import pytest

    raise SystemExit(pytest.main([__file__]))

import sys
from pathlib import Path
from typing import Tuple

import pytest
import torch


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

from perception.models.transfuser import (
    CameraFrontEncoderConfig,
    FusionTransformerConfig,
    LidarBevEncoderConfig,
    TransFuser,
    TransFuserConfig,
)


def _make_default_model() -> TransFuser:
    default_camera_config = CameraFrontEncoderConfig()
    default_lidar_config = LidarBevEncoderConfig()
    default_fusion_config = FusionTransformerConfig(use_velocity=True)
    model_config = TransFuserConfig(
        camera_encoder=default_camera_config,
        lidar_encoder=default_lidar_config,
        fusion=default_fusion_config,
    )
    model_instance = TransFuser(model_config)
    return model_instance


def _make_dummy_inputs(
    batch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image_rgb = torch.randn(batch_size, 3, 160, 704)
    lidar_bev = torch.randn(batch_size, 2, 256, 256)
    velocity = torch.randn(batch_size)
    return image_rgb, lidar_bev, velocity


def test_forward_shapes_cpu() -> None:
    torch.manual_seed(0)
    model_instance = _make_default_model()

    batch_size = 2
    image_rgb, lidar_bev, velocity = _make_dummy_inputs(batch_size)
    fpn_pyramid, fused_camera_grid_512, fused_environment_embedding = model_instance(
        image_rgb=image_rgb, lidar_bev=lidar_bev, velocity=velocity
    )

    assert isinstance(fpn_pyramid, tuple) and len(fpn_pyramid) == 4
    fpn_p2, fpn_p3, fpn_p4, fpn_p5 = fpn_pyramid

    assert fpn_p2.shape == (batch_size, model_instance.config.fpn_channels, 64, 64)
    assert fpn_p3.shape == (batch_size, model_instance.config.fpn_channels, 32, 32)
    assert fpn_p4.shape == (batch_size, model_instance.config.fpn_channels, 16, 16)
    assert fpn_p5.shape == (batch_size, model_instance.config.fpn_channels, 8, 8)

    assert fused_camera_grid_512.shape == (
        batch_size,
        model_instance.config.embedding_dim,
        5,
        22,
    )
    assert fused_environment_embedding.shape == (
        batch_size,
        model_instance.config.embedding_dim,
    )


def test_velocity_required_raises() -> None:
    model_instance = _make_default_model()
    image_rgb, lidar_bev, velocity = _make_dummy_inputs(batch_size=1)

    with pytest.raises(ValueError):
        _ = model_instance(image_rgb=image_rgb, lidar_bev=lidar_bev, velocity=None)

    _ = model_instance(image_rgb=image_rgb, lidar_bev=lidar_bev, velocity=velocity)
    _ = model_instance(
        image_rgb=image_rgb, lidar_bev=lidar_bev, velocity=velocity.unsqueeze(1)
    )


def test_grad_flow() -> None:
    torch.manual_seed(0)
    model_instance = _make_default_model()
    image_rgb, lidar_bev, velocity = _make_dummy_inputs(batch_size=2)

    fpn_pyramid, fused_camera_grid_512, fused_environment_embedding = model_instance(
        image_rgb=image_rgb, lidar_bev=lidar_bev, velocity=velocity
    )

    loss_value = fused_environment_embedding.mean()
    for feature_map in fpn_pyramid:
        loss_value = loss_value + feature_map.mean()
    loss_value = loss_value + fused_camera_grid_512.mean()
    loss_value.backward()

    num_parameters_with_grad = sum(
        int(p.grad is not None and torch.isfinite(p.grad).all())
        for p in model_instance.parameters()
    )
    assert num_parameters_with_grad > 0


@pytest.mark.parametrize('batch_size', [1, 3])
def test_batch_sizes(batch_size: int) -> None:
    model_instance = _make_default_model()
    image_rgb, lidar_bev, velocity = _make_dummy_inputs(batch_size=batch_size)

    fpn_pyramid, fused_camera_grid_512, fused_environment_embedding = model_instance(
        image_rgb=image_rgb, lidar_bev=lidar_bev, velocity=velocity
    )

    assert fused_environment_embedding.shape[0] == batch_size
    assert fused_camera_grid_512.shape[0] == batch_size
    for feature_map in fpn_pyramid:
        assert feature_map.shape[0] == batch_size


@pytest.mark.parametrize(
    'device_name', ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
)
def test_device_placement(device_name: str) -> None:
    model_instance = _make_default_model().to(device_name)
    image_rgb, lidar_bev, velocity = _make_dummy_inputs(batch_size=1)
    image_rgb = image_rgb.to(device_name)
    lidar_bev = lidar_bev.to(device_name)
    velocity = velocity.to(device_name)

    fpn_pyramid, fused_camera_grid_512, fused_environment_embedding = model_instance(
        image_rgb=image_rgb, lidar_bev=lidar_bev, velocity=velocity
    )

    assert fused_environment_embedding.device.type == device_name
    assert fused_camera_grid_512.device.type == device_name
    for feature_map in fpn_pyramid:
        assert feature_map.device.type == device_name


if __name__ == '__main__':
    import pytest

    raise SystemExit(pytest.main([__file__]))

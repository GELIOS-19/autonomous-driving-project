import sys
from pathlib import Path
from typing import List, Tuple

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

from perception.models.encoders import (
    CameraFrontEncoder,
    CameraFrontEncoderConfig,
    LidarBevEncoder,
    LidarBevEncoderConfig,
)


def _expect_shapes(
    feature_maps: List[torch.Tensor],
    expected_channels_per_scale: Tuple[int, int, int, int],
    expected_hw_per_scale: List[Tuple[int, int]],
) -> None:
    assert len(feature_maps) == 4
    for scale_index in range(4):
        tensor = feature_maps[scale_index]
        expected_c = expected_channels_per_scale[scale_index]
        expected_h, expected_w = expected_hw_per_scale[scale_index]
        assert tensor.dim() == 4
        assert tensor.shape[1] == expected_c, (
            f'scale {scale_index}: C={tensor.shape[1]} != {expected_c}'
        )
        assert tensor.shape[2] == expected_h and tensor.shape[3] == expected_w, (
            f'scale {scale_index}: HW={(tensor.shape[2], tensor.shape[3])} != {(expected_h, expected_w)}'
        )
        assert tensor.is_floating_point()
        assert tensor.dtype == torch.float32


@torch.no_grad()
def _print_shapes(prefix: str, maps: List[torch.Tensor]) -> None:
    shapes = [tuple(t.shape) for t in maps]
    print(prefix, shapes)


def test_camera_and_bev_shapes_and_channels() -> None:
    batch_size: int = 2

    image_h, image_w = 160, 704
    bev_h, bev_w = 256, 256

    camera_config = CameraFrontEncoderConfig(
        architecture='regnety_032',
        pretrained=True,
        out_indices=(1, 2, 3, 4),
        target_channels_per_scale=(72, 216, 576, 1512),
    )
    lidar_config = LidarBevEncoderConfig(
        architecture='regnety_032',
        pretrained=False,
        in_channels=2,
        out_indices=(1, 2, 3, 4),
        target_channels_per_scale=(72, 216, 576, 1512),
    )

    camera_encoder = CameraFrontEncoder(camera_config).eval()
    bev_encoder = LidarBevEncoder(lidar_config).eval()

    camera_input = torch.rand(batch_size, 3, image_h, image_w)
    bev_input = torch.rand(batch_size, 2, bev_h, bev_w)

    camera_maps = camera_encoder(camera_input)
    bev_maps = bev_encoder(bev_input)

    _print_shapes('camera maps:', camera_maps)
    _print_shapes('bev maps   :', bev_maps)

    expected_camera_hw = [
        (image_h // 4, image_w // 4),
        (image_h // 8, image_w // 8),
        (image_h // 16, image_w // 16),
        (image_h // 32, image_w // 32),
    ]
    expected_bev_hw = [
        (bev_h // 4, bev_w // 4),
        (bev_h // 8, bev_w // 8),
        (bev_h // 16, bev_w // 16),
        (bev_h // 32, bev_w // 32),
    ]

    _expect_shapes(
        camera_maps, camera_config.target_channels_per_scale, expected_camera_hw
    )
    _expect_shapes(bev_maps, lidar_config.target_channels_per_scale, expected_bev_hw)


def test_grad_flow() -> None:
    batch_size: int = 1
    image_h, image_w = 160, 704
    bev_h, bev_w = 256, 256

    camera_encoder = CameraFrontEncoder()
    bev_encoder = LidarBevEncoder()

    camera_input = torch.randn(batch_size, 3, image_h, image_w, requires_grad=True)
    bev_input = torch.randn(batch_size, 2, bev_h, bev_w, requires_grad=True)

    camera_maps = camera_encoder(camera_input)
    bev_maps = bev_encoder(bev_input)

    loss: torch.Tensor = sum(t.mean() for t in camera_maps + bev_maps)
    loss.backward()

    num_params_with_grad_camera = sum(
        int(p.grad is not None) for p in camera_encoder.parameters()
    )
    num_params_with_grad_bev = sum(
        int(p.grad is not None) for p in bev_encoder.parameters()
    )
    assert num_params_with_grad_camera > 0
    assert num_params_with_grad_bev > 0


if __name__ == '__main__':
    import pytest

    raise SystemExit(pytest.main([__file__]))

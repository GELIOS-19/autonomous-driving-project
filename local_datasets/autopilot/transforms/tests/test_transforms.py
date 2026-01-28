import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest
import torch
import yaml
from PIL import Image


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

# ruff: noqa: E402
from local_datasets.autopilot.transforms import (
    CameraFrontTransform,
    DepthTransform,
    DepthTransformConfig,
    HDMapTransform,
    HDMapTransformConfig,
    LidarBEVTransform,
    MeasurementsTransform,
    SemanticSegmentationTransform,
    VehicleTargetGenerator,
    VehicleTargetGeneratorConfig,
    WaypointEgoTransform,
)


@pytest.fixture
def synthetic_camera_image() -> Image.Image:
    width, height = 320, 160
    gradient = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
    red = gradient
    green = np.flipud(gradient)
    blue = np.full_like(gradient, 128)
    rgb = np.stack([red, green, blue], axis=-1)
    return Image.fromarray(rgb, mode='RGB')


@pytest.fixture
def synthetic_lidar_point_cloud() -> List[List[float]]:
    return [
        [0.0, -5.0, 0.5],
        [1.0, -10.0, -3.0],
        [-2.5, -15.0, 1.2],
        [3.5, -8.0, -2.5],
        [0.0, -1.0, 0.0],
    ]


@pytest.fixture
def semantic_label_image() -> Image.Image:
    data = np.array([[0, 1], [2, 255]], dtype=np.uint8)
    return Image.fromarray(data, mode='P')


@pytest.fixture
def sample_measurements() -> dict:
    return {
        'waypoints': [[0.0, -1.0, 0.0], [1.0, -2.0, 0.1]],
        'speed': 3.5,
        'x': 10.0,
        'y': -5.0,
        'theta': 1.57,
        'x_command': 25.0,
        'y_command': -10.0,
    }


def test_camera_front_transform_shapes(synthetic_camera_image: Image.Image) -> None:
    transform = CameraFrontTransform()
    tensor = transform(synthetic_camera_image)

    assert tensor.shape == (3, 160, 704)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()


def test_lidar_bev_transform_channels(
    synthetic_lidar_point_cloud: List[List[float]],
) -> None:
    transform = LidarBEVTransform()
    bev_tensor = transform(synthetic_lidar_point_cloud)

    assert bev_tensor.shape == (2, 256, 256)
    assert bev_tensor.dtype == torch.float32
    assert torch.count_nonzero(bev_tensor) > 0
    assert torch.all((bev_tensor >= 0.0) & (bev_tensor <= 1.0))


def test_semantic_segmentation_transform_preserves_label_set(
    semantic_label_image: Image.Image,
) -> None:
    transform = SemanticSegmentationTransform()
    labels = transform(semantic_label_image)

    assert labels.shape == transform.config.output_size
    assert labels.dtype == torch.int64
    unique_values = set(torch.unique(labels).tolist())
    assert unique_values.issubset({0, 1, 2, 255})


def test_measurements_transform_returns_expected_tensors(
    sample_measurements: dict,
) -> None:
    transform = MeasurementsTransform()
    bundle = transform(sample_measurements)

    assert bundle.waypoint_horizon is not None
    assert bundle.waypoint_horizon.shape == (2, 3)
    assert bundle.velocity is not None and bundle.velocity.ndim == 0
    assert float(bundle.velocity) == pytest.approx(3.5)
    assert bundle.ego_location is not None and tuple(bundle.ego_location.tolist()) == (
        pytest.approx(10.0),
        pytest.approx(-5.0),
    )
    assert bundle.rotation is not None and bundle.rotation.shape == (1,)
    assert bundle.goal_location is not None and bundle.goal_location.shape == (2,)


def test_waypoint_ego_transform_rotates_and_translates() -> None:
    ego_location = torch.tensor([10.0, -5.0])
    ego_theta = torch.tensor([math.pi / 2])  # facing +y in world
    ego_waypoints = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.1], [2.0, -1.0, -0.2]])
    c, s = math.cos(float(ego_theta)), math.sin(float(ego_theta))
    world_xy = ego_waypoints[:, :2].clone()
    rot_x = c * world_xy[:, 0] - s * world_xy[:, 1]
    rot_y = s * world_xy[:, 0] + c * world_xy[:, 1]
    world_xy[:, 0] = rot_x + ego_location[0]
    world_xy[:, 1] = rot_y + ego_location[1]
    world_waypoints = torch.cat([world_xy, ego_waypoints[:, 2:] + ego_theta], dim=1)

    transform = WaypointEgoTransform()
    ego_transformed = transform(world_waypoints, ego_location, ego_theta)

    assert ego_transformed is not None
    assert torch.allclose(ego_transformed, ego_waypoints, atol=1e-4)


def test_hd_map_transform_decodes_classes() -> None:
    canvas = np.zeros((500, 500, 3), dtype=np.uint8)
    canvas[350:480, 150:350, 2] = 128
    canvas[360:365, 200:220, 2] = 192
    image = Image.fromarray(canvas, mode='RGB')

    transform = HDMapTransform(
        HDMapTransformConfig(crop_size=256, output_size=64, horizontal_flip=False)
    )
    hd_map = transform(image)

    assert hd_map.shape == (64, 64)
    unique_values = torch.unique(hd_map)
    assert 1 in unique_values
    assert 2 in unique_values


def test_vehicle_target_generator_outputs_expected_shapes() -> None:
    generator = VehicleTargetGenerator(
        VehicleTargetGeneratorConfig(heatmap_size=64, num_orientation_bins=12)
    )
    objects = [
        {'position': [0.0, -10.0, 0.0], 'extent': [1.0, 2.0, 1.0], 'yaw': 0.0},
        {'position': [-5.0, -20.0, 0.0], 'extent': [0.8, 1.5, 1.0], 'yaw': math.pi / 2},
    ]

    targets = generator(objects)

    assert targets.heatmap.shape == (1, 64, 64)
    assert targets.center_mask.shape == (64, 64)
    assert targets.orientation.shape == (64, 64)
    assert targets.regression.shape == (5, 64, 64)
    assert float(targets.heatmap.max()) <= 1.0
    assert targets.center_mask.sum() == 2

    mask_indices = torch.nonzero(targets.center_mask, as_tuple=False)
    for row, col in mask_indices:
        assert targets.orientation[row, col] >= 0
        assert torch.all(targets.regression[:4, row, col] > 0.0)


def _encode_depth_rgb(normalized_depth: np.ndarray) -> np.ndarray:
    """Encode normalized depth into CARLA RGB little-endian format."""
    max_val = (256**3) - 1
    depth_int = np.clip(np.round(normalized_depth * max_val), 0, max_val).astype(
        np.int64
    )
    red = depth_int % 256
    green = (depth_int // 256) % 256
    blue = (depth_int // (256**2)) % 256
    # Images are saved via PIL (RGB) but read with OpenCV (BGR). Arrange bytes so
    # the loaded BGR tensor decodes the same little-endian depth ordering.
    return np.stack([blue, green, red], axis=-1).astype(np.uint8)


def _write_depth_png(path: Path, normalized: np.ndarray) -> None:
    depth_image = Image.fromarray(_encode_depth_rgb(normalized), mode='RGB')
    depth_image.save(path)


def _write_transform_yaml(
    tmp_path: Path, transform_key: str, overrides: Dict[str, object]
) -> Path:
    payload = {'data': {'transforms': {transform_key: overrides}}}
    config_path = tmp_path / f'{transform_key}_config.yml'
    with open(config_path, 'w') as handle:
        yaml.safe_dump(payload, handle)
    return config_path


def test_depth_transform_decodes_carla_rgb_depth_to_meters(tmp_path: Path) -> None:
    config = DepthTransformConfig(value_scale=None, clip_min=None, clip_max=None)
    transform = DepthTransform(config=config)

    height, width = config.output_size
    normalized = np.linspace(0.0, 1.0, num=height * width, dtype=np.float32).reshape(
        height, width
    )
    depth_path = tmp_path / 'depth.png'
    _write_depth_png(depth_path, normalized)

    depth_tensor = transform(depth_path)

    assert depth_tensor.shape == (1, height, width)
    assert depth_tensor.dtype == torch.float32
    decoded = depth_tensor.squeeze(0).numpy()

    expected_meters = normalized * 1000.0
    max_abs_error = np.max(np.abs(decoded - expected_meters))
    assert max_abs_error < 1e-3


def test_depth_transform_applies_clipping_and_scaling(tmp_path: Path) -> None:
    config = DepthTransformConfig(
        output_size=(2, 2), clip_min=10.0, clip_max=50.0, value_scale=0.02
    )
    transform = DepthTransform(config=config)

    normalized = np.array([[0.0, 0.01], [0.05, 0.10]], dtype=np.float32)
    depth_path = tmp_path / 'depth_clip.png'
    _write_depth_png(depth_path, normalized)

    depth_tensor = transform(depth_path)
    decoded = depth_tensor.squeeze(0).numpy()

    meters = normalized * 1000.0
    expected = np.clip(meters, config.clip_min, config.clip_max) * config.value_scale
    assert np.allclose(decoded, expected, atol=1e-4)


def test_camera_front_transform_reads_yaml_override(
    synthetic_camera_image: Image.Image, tmp_path: Path
) -> None:
    overrides = {
        'output_size': [32, 48],
        'normalize_mean': [0.5, 0.5, 0.5],
        'normalize_std': [0.25, 0.25, 0.25],
    }
    config_path = _write_transform_yaml(tmp_path, 'camera_front', overrides)
    transform = CameraFrontTransform(str(config_path))
    tensor = transform(synthetic_camera_image)

    assert transform.config.output_size == (32, 48)
    assert transform.config.normalize_mean == (0.5, 0.5, 0.5)
    assert tensor.shape == (3, 32, 48)


def test_depth_transform_reads_yaml_override(tmp_path: Path) -> None:
    overrides = {
        'output_size': [4, 4],
        'clip_min': 5.0,
        'clip_max': 25.0,
        'value_scale': 0.05,
    }
    config_path = _write_transform_yaml(tmp_path, 'depth', overrides)
    transform = DepthTransform(str(config_path))

    normalized = np.linspace(0.0, 0.05, num=16, dtype=np.float32).reshape(4, 4)
    depth_path = tmp_path / 'depth_mapping.png'
    _write_depth_png(depth_path, normalized)

    depth_tensor = transform(depth_path)
    assert depth_tensor.shape == (1, 4, 4)
    meters = np.clip(normalized * 1000.0, 5.0, 25.0) * 0.05
    assert np.allclose(depth_tensor.squeeze(0).numpy(), meters, atol=1e-4)


if __name__ == '__main__':
    import pytest

    raise SystemExit(pytest.main([__file__]))

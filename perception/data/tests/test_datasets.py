import sys
import tempfile
from pathlib import Path
from typing import Dict

import pytest
import torch
import yaml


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

from perception.data.datasets import PerceptionDataset, PerceptionDatasetConfig


def create_config_yaml(config_dict: Dict, temp_dir: Path) -> Path:
    config_path = temp_dir / 'config.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(config_dict, f)
    return config_path


def _finite_min_max(t: torch.Tensor) -> Dict[str, float]:
    finite_mask = torch.isfinite(t)
    if not torch.any(finite_mask):
        return {'min': float('nan'), 'max': float('nan')}
    finite_vals = t[finite_mask]
    return {
        'min': float(finite_vals.min().item()),
        'max': float(finite_vals.max().item()),
    }


def test_perception_dataset_config_validation():
    config = PerceptionDatasetConfig(dataset='autopilot', split='train', subset=0.1)
    assert config.dataset == 'autopilot'
    assert config.split == 'train'
    assert config.subset == 0.1

    config = PerceptionDatasetConfig()
    assert config.dataset == 'autopilot'
    assert config.split == 'train'
    assert config.subset is None


def test_perception_dataset_init_autopilot():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        config_dict = {
            'data': {'dataset': 'autopilot', 'split': 'train', 'subset': 0.01}
        }
        config_path = create_config_yaml(config_dict, temp_path)

        dataset = PerceptionDataset(str(config_path))
        assert dataset.config.dataset == 'autopilot'
        assert dataset.config.split == 'train'
        assert dataset.config.subset == 0.01
        assert dataset._autopilot_dataset is not None
        assert len(dataset) > 0


def test_perception_dataset_missing_config():
    with pytest.raises(FileNotFoundError, match='Could not find config YAML'):
        PerceptionDataset('nonexistent_config.yaml')


def test_perception_dataset_missing_data_key():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        config_dict = {'wrong_key': {'dataset': 'autopilot'}}
        config_path = create_config_yaml(config_dict, temp_path)

        with pytest.raises(
            KeyError, match="Config missing required top level key 'data'"
        ):
            PerceptionDataset(str(config_path))


def test_perception_dataset_invalid_yaml():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        config_path = temp_path / 'config.yaml'
        with open(config_path, 'w') as f:
            f.write('invalid: yaml: syntax: [')

        with pytest.raises(ValueError, match='Error parsing YAML file'):
            PerceptionDataset(str(config_path))


def test_perception_dataset_getitem_autopilot():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        config_dict = {
            'data': {'dataset': 'autopilot', 'split': 'train', 'subset': 0.001}
        }
        config_path = create_config_yaml(config_dict, temp_path)

        dataset = PerceptionDataset(str(config_path))
        sample = dataset[0]

        assert isinstance(sample, PerceptionDataset.Sample)
        assert isinstance(sample.camera_front, torch.Tensor)
        assert isinstance(sample.lidar_bev, torch.Tensor)
        assert sample.camera_front.dim() == 3
        assert sample.lidar_bev.dim() == 3

        # New checks
        # semantic segmentation should be a label map aligned with camera spatial size
        assert sample.sematic_segmentation is None or isinstance(
            sample.sematic_segmentation, torch.Tensor
        )
        if isinstance(sample.sematic_segmentation, torch.Tensor):
            assert sample.sematic_segmentation.dim() == 2
            assert sample.sematic_segmentation.shape == sample.camera_front.shape[-2:]
            assert sample.sematic_segmentation.dtype in (torch.int64, torch.long)
            unique_labels = torch.unique(sample.sematic_segmentation)
            assert unique_labels.numel() >= 1

        # depth should be float tensor, single channel or HxW, aligned to camera spatial size
        assert sample.depth is None or isinstance(sample.depth, torch.Tensor)
        if isinstance(sample.depth, torch.Tensor):
            if sample.depth.dim() == 2:
                assert sample.depth.shape == sample.camera_front.shape[-2:]
            elif sample.depth.dim() == 3:
                assert sample.depth.shape[0] in (1, sample.camera_front.shape[0])
                assert sample.depth.shape[-2:] == sample.camera_front.shape[-2:]
            else:
                raise AssertionError('Depth tensor must be 2D or 3D.')
            assert sample.depth.dtype in (torch.float32, torch.float64)
            stats = _finite_min_max(sample.depth)
            assert not (stats['min'] != stats['min'])  # not NaN
            assert stats['min'] >= 0.0
        assert sample.hd_map is not None
        assert sample.hd_map.dim() == 2
        assert sample.hd_map.shape[0] == sample.hd_map.shape[1] == 64
        assert sample.hd_map.dtype in (torch.int32, torch.int64)
        assert torch.isin(
            sample.hd_map, torch.tensor([0, 1, 2], dtype=sample.hd_map.dtype)
        ).all()

        assert sample.vehicle_heatmap is not None
        assert sample.vehicle_heatmap.shape == (1, 64, 64)
        assert sample.vehicle_heatmap.dtype == torch.float32

        assert sample.vehicle_center_mask is not None
        assert sample.vehicle_center_mask.shape == (64, 64)
        assert sample.vehicle_center_mask.dtype == torch.bool

        assert sample.vehicle_orientation is not None
        assert sample.vehicle_orientation.shape == (64, 64)
        assert sample.vehicle_orientation.dtype in (torch.int32, torch.int64)

        assert sample.vehicle_regression is not None
        assert sample.vehicle_regression.shape == (5, 64, 64)
        assert sample.vehicle_regression.dtype == torch.float32

        # waypoints: Nx3 float
        assert sample.waypoint_horizon is None or isinstance(
            sample.waypoint_horizon, torch.Tensor
        )
        if isinstance(sample.waypoint_horizon, torch.Tensor):
            assert sample.waypoint_horizon.dim() == 2
            assert sample.waypoint_horizon.shape[1] == 3
            assert sample.waypoint_horizon.dtype == torch.float32

        # velocity: scalar float tensor
        assert sample.velocity is None or isinstance(sample.velocity, torch.Tensor)
        if isinstance(sample.velocity, torch.Tensor):
            assert sample.velocity.dtype == torch.float32
            assert sample.velocity.numel() == 1
            assert torch.isfinite(sample.velocity).all()

        # ego_location: 2D float tensor
        assert sample.ego_location is None or isinstance(
            sample.ego_location, torch.Tensor
        )
        if isinstance(sample.ego_location, torch.Tensor):
            assert sample.ego_location.dim() == 1
            assert sample.ego_location.shape[0] == 2
            assert sample.ego_location.dtype == torch.float32
            assert torch.isfinite(sample.ego_location).all()

        # rotation: scalar float tensor
        assert sample.rotation is None or isinstance(sample.rotation, torch.Tensor)
        if isinstance(sample.rotation, torch.Tensor):
            assert sample.rotation.dim() == 1
            assert sample.rotation.shape[0] == 1
            assert sample.rotation.dtype == torch.float32
            assert torch.isfinite(sample.rotation).all()

        # goal_location: 2D float tensor
        assert sample.goal_location is None or isinstance(
            sample.goal_location, torch.Tensor
        )
        if isinstance(sample.goal_location, torch.Tensor):
            assert sample.goal_location.dim() == 1
            assert sample.goal_location.shape[0] == 2
            assert sample.goal_location.dtype == torch.float32
            assert torch.isfinite(sample.goal_location).all()


def test_perception_dataset_subset():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        config_dict = {
            'data': {'dataset': 'autopilot', 'split': 'train', 'subset': 0.001}
        }
        config_path = create_config_yaml(config_dict, temp_path)
        dataset_subset = PerceptionDataset(str(config_path))

        config_dict['data']['subset'] = 0.01
        config_path = create_config_yaml(config_dict, temp_path)
        dataset_full = PerceptionDataset(str(config_path))

        assert len(dataset_subset) < len(dataset_full)


def test_perception_dataset_len():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        config_dict = {
            'data': {'dataset': 'autopilot', 'split': 'train', 'subset': 0.01}
        }
        config_path = create_config_yaml(config_dict, temp_path)

        dataset = PerceptionDataset(str(config_path))
        length = len(dataset)

        assert length > 0
        assert isinstance(length, int)


def test_perception_dataset_multiple_samples():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        config_dict = {
            'data': {'dataset': 'autopilot', 'split': 'train', 'subset': 0.001}
        }
        config_path = create_config_yaml(config_dict, temp_path)

        dataset = PerceptionDataset(str(config_path))

        num_samples = min(3, len(dataset))
        for i in range(num_samples):
            sample = dataset[i]
            assert isinstance(sample, PerceptionDataset.Sample)
            assert sample.camera_front.shape[0] == 3
            assert sample.lidar_bev.shape[0] == 2

            if isinstance(sample.sematic_segmentation, torch.Tensor):
                assert (
                    sample.sematic_segmentation.shape == sample.camera_front.shape[-2:]
                )

        if isinstance(sample.depth, torch.Tensor):
            if sample.depth.dim() == 2:
                assert sample.depth.shape == sample.camera_front.shape[-2:]
            else:
                assert sample.depth.shape[-2:] == sample.camera_front.shape[-2:]


def test_perception_dataset_uses_transform_overrides():
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        config_dict = {
            'data': {
                'dataset': 'autopilot',
                'split': 'train',
                'subset': 0.001,
                'transforms': {
                    'camera_front': {
                        'output_size': [32, 32],
                        'normalize_mean': [0.1, 0.2, 0.3],
                        'normalize_std': [0.9, 0.8, 0.7],
                    },
                    'lidar_bev': {
                        'pixels_per_meter': 4,
                        'hist_max_per_pixel': 3,
                        'x_meters_max': 8,
                        'y_meters_max': 16,
                        'z_meters_cutoff': -1.0,
                    },
                    'semantic': {'output_size': [24, 24], 'ignore_index': 42},
                    'depth': {
                        'output_size': [12, 48],
                        'clip_min': 1.0,
                        'clip_max': 25.0,
                        'value_scale': 0.01,
                    },
                },
            }
        }
        config_path = create_config_yaml(config_dict, temp_path)

        dataset = PerceptionDataset(str(config_path))

        assert dataset._camera_front_transform.config.output_size == (32, 32)
        assert dataset._camera_front_transform.config.normalize_mean == (0.1, 0.2, 0.3)
        assert dataset._lidar_bev_transform.config.pixels_per_meter == 4
        assert dataset._lidar_bev_transform.config.hist_max_per_pixel == 3
        assert dataset._semantic_transform.config.output_size == (24, 24)
        assert dataset._semantic_transform.config.ignore_index == 42
        assert dataset._depth_transform.config.output_size == (12, 48)
        assert dataset._depth_transform.config.clip_min == 1.0
        assert dataset._depth_transform.config.clip_max == 25.0
        assert dataset._depth_transform.config.value_scale == 0.01


if __name__ == '__main__':
    import pytest

    raise SystemExit(pytest.main([__file__]))

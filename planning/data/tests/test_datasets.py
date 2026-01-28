import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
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


from planning.data import PlanningDataset, PlanningDatasetConfig, collate_planning_batch


@pytest.fixture()
def synthetic_autopilot(tmp_path: Path):
    """Create minimal Autopilot-like files and a stub indexer."""

    root = tmp_path
    lidar_points = np.array(
        [0, [[0.0, -1.0, 0.0], [1.0, -2.0, 1.0], [-1.5, -3.0, -1.0]]], dtype=object
    )
    lidar_path = root / 'lidar_sample.npy'
    np.save(lidar_path, lidar_points)

    measurements = {
        'waypoints': [[0.0, -1.0, 0.0], [1.0, -2.0, 0.1]],
        'speed': 3.5,
        'acceleration_x': 0.2,
        'acceleration_y': -0.1,
        'command': 'left',
        'control': {
            'steer': 0.1,
            'throttle': 0.2,
            'brake': 0.0,
            'reverse': 0.0,
            'hand_brake': 0.0,
        },
    }
    measurements_path = root / 'measurements.json'
    with open(measurements_path, 'w') as f:
        json.dump(measurements, f)

    # simple 3x3 RGB image
    camera_path = root / 'rgb_sample.png'
    Image.new('RGB', (3, 3), color=(255, 0, 0)).save(camera_path)

    df = pl.DataFrame({
        'lidar': [str(lidar_path.relative_to(root))],
        'measurements': [str(measurements_path.relative_to(root))],
        'rgb': [str(camera_path.relative_to(root))],
        'frame_id': ['0001'],
        'route_name': ['routeA'],
        'town': ['Town01'],
        'scenario': ['Scenario01'],
    })

    def make_indexer(dataset_df: pl.DataFrame):
        class FakeIndexer:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.root = root
                self.df = dataset_df

            def build(self, split=None):
                return self.df

            def resolve_path(self, relative_path):
                return Path(self.root) / relative_path

        return FakeIndexer

    return root, df, make_indexer(df)


def test_planning_dataset_reads_autopilot(
    monkeypatch: pytest.MonkeyPatch, synthetic_autopilot
):
    root, _, fake_indexer = synthetic_autopilot
    monkeypatch.setattr(
        'local_datasets.autopilot.AutopilotDatasetIndexer', fake_indexer
    )

    config = {'planning': {'data': {'dataset': 'autopilot', 'horizon': 3}}}
    dataset = PlanningDataset(config)

    sample = dataset[0]
    assert sample.bev_feature.shape[0] == 2  # lidar BEV channels
    assert sample.ego_state.shape == (8,)
    assert sample.future_trajectory.shape == (3, 3)
    assert torch.equal(sample.trajectory_mask, torch.tensor([True, True, False]))
    assert sample.driving_command == 0  # mapped from "left"
    assert sample.camera_front is not None
    assert sample.metadata['frame_id'] == '0001'


def test_collate_planning_batch(monkeypatch: pytest.MonkeyPatch, synthetic_autopilot):
    root, _, fake_indexer = synthetic_autopilot
    monkeypatch.setattr(
        'local_datasets.autopilot.AutopilotDatasetIndexer', fake_indexer
    )

    cfg = PlanningDatasetConfig(dataset='autopilot', horizon=2)
    dataset = PlanningDataset(cfg)
    sample = dataset[0]
    batch = collate_planning_batch([sample, sample])

    assert batch.bev_feature.shape[0] == 2
    assert batch.ego_state.shape == (2, 8)
    assert batch.future_trajectory.shape == (2, 2, 3)
    assert batch.driving_command is not None
    assert batch.driving_command.tolist() == [0, 0]
    assert batch.camera_front is not None
    assert batch.camera_front.shape[0] == 2


if __name__ == '__main__':
    import pytest

    raise SystemExit(pytest.main([__file__]))

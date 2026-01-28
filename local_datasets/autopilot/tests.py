import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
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

from local_datasets.autopilot.indexer import AutopilotDatasetIndexer


@pytest.fixture
def temp_dataset_dir():
    """Create a temporary dataset structure for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)

        # Create dataset structure:
        # dataset_group_1/
        #   routes_bundle_Town01/
        #     Town01_Scenario1_Seed100_route0/
        #       rgb/
        #       lidar/
        #     Town01_Scenario1_Seed100_route1/
        #       rgb/
        #       lidar/

        group1 = root / 'dataset_group_1'
        bundle1 = group1 / 'routes_bundle_Town01_Scenario1'

        # Route 0
        route0 = bundle1 / 'Town01_Scenario1_Seed100_route0'
        route0_rgb = route0 / 'rgb'
        route0_lidar = route0 / 'lidar'
        route0_rgb.mkdir(parents=True)
        route0_lidar.mkdir(parents=True)

        # Create some dummy files
        for i in range(5):
            # RGB images
            img = Image.new('RGB', (100, 100), color='red')
            img.save(route0_rgb / f'{i:04d}.png')

            # LiDAR data
            lidar_data = np.random.rand(1000, 3)
            np.save(route0_lidar / f'{i:04d}.npy', lidar_data)

        # Route 1
        route1 = bundle1 / 'Town01_Scenario1_Seed100_route1'
        route1_rgb = route1 / 'rgb'
        route1_lidar = route1 / 'lidar'
        route1_rgb.mkdir(parents=True)
        route1_lidar.mkdir(parents=True)

        for i in range(3):
            img = Image.new('RGB', (100, 100), color='blue')
            img.save(route1_rgb / f'{i:04d}.png')

            lidar_data = np.random.rand(1000, 3)
            np.save(route1_lidar / f'{i:04d}.npy', lidar_data)

        # Route 2 - missing lidar (for testing require_all)
        route2 = bundle1 / 'Town01_Scenario1_Seed100_route2'
        route2_rgb = route2 / 'rgb'
        route2_rgb.mkdir(parents=True)

        for i in range(2):
            img = Image.new('RGB', (100, 100), color='green')
            img.save(route2_rgb / f'{i:04d}.png')

        # Second town for filtering tests
        bundle2 = group1 / 'routes_bundle_Town02_Scenario2'
        route3 = bundle2 / 'Town02_Scenario2_Seed200_route3'
        route3_rgb = route3 / 'rgb'
        route3_lidar = route3 / 'lidar'
        route3_rgb.mkdir(parents=True)
        route3_lidar.mkdir(parents=True)

        for i in range(4):
            img = Image.new('RGB', (100, 100), color='yellow')
            img.save(route3_rgb / f'{i:04d}.png')

            lidar_data = np.random.rand(1000, 3)
            np.save(route3_lidar / f'{i:04d}.npy', lidar_data)

        yield root


class TestTransfuserAutopilot2022DatasetIndexer:
    def test_basic_indexing(self, temp_dataset_dir):
        """Test basic indexing with all files present."""
        indexer = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir,
            include_modalities=('rgb', 'lidar'),
            use_cache=False,
        )

        df = indexer.build()

        assert isinstance(df, pl.DataFrame)
        assert len(df) > 0
        assert 'rgb' in df.columns
        assert 'lidar' in df.columns
        assert 'dataset_group' in df.columns
        assert 'route_idx' in df.columns

    def test_return_pandas(self, temp_dataset_dir):
        """Test returning pandas DataFrame for compatibility."""
        indexer = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir, return_pandas=True, use_cache=False
        )

        df = indexer.build()

        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_require_all_modalities(self, temp_dataset_dir):
        """Test require_all parameter filters routes without all modalities."""
        # Route 2 only has RGB, no lidar
        indexer = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir,
            include_modalities=('rgb', 'lidar'),
            require_all=True,
            use_cache=False,
        )

        df = indexer.build()

        # Should not include route2 which is missing lidar
        route_names = df['route_name'].unique().to_list()
        assert 'Town01_Scenario1_Seed100_route2' not in route_names

    def test_require_all_false(self, temp_dataset_dir):
        """Test require_all=False includes routes with partial modalities."""
        indexer = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir,
            include_modalities=('rgb', 'lidar'),
            require_all=False,
            use_cache=False,
        )

        df = indexer.build()

        # Should include route2 which only has RGB
        route_names = df['route_name'].unique().to_list()
        assert 'Town01_Scenario1_Seed100_route2' in route_names

        # Check that route2 frames have None for lidar
        route2_frames = df.filter(
            pl.col('route_name') == 'Town01_Scenario1_Seed100_route2'
        )
        assert route2_frames['lidar'].null_count() == len(route2_frames)

    def test_town_filtering(self, temp_dataset_dir):
        """Test filtering by town."""
        indexer = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir, town_contains='Town01', use_cache=False
        )

        df = indexer.build()

        # Should only have Town01 routes
        towns = df['town'].unique().to_list()
        assert 'Town01' in towns
        assert 'Town02' not in towns

    def test_scenario_filtering(self, temp_dataset_dir):
        """Test filtering by scenario."""
        indexer = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir, scenario_contains='Scenario1', use_cache=False
        )

        df = indexer.build()

        # Should only have Scenario1 routes
        scenarios = df['scenario'].unique().to_list()
        assert 'Scenario1' in scenarios
        assert 'Scenario2' not in scenarios

    def test_route_name_filtering(self, temp_dataset_dir):
        """Test filtering by route name."""
        indexer = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir, route_name_contains='route0', use_cache=False
        )

        df = indexer.build()

        # Should only have route0
        route_names = df['route_name'].unique().to_list()
        assert len(route_names) == 1
        assert 'route0' in route_names[0]

    def test_split_train_val_test(self, temp_dataset_dir):
        """Test train/val/test splitting."""
        indexer = AutopilotDatasetIndexer(root_dir=temp_dataset_dir, use_cache=False)

        df_train = indexer.build(split='train')
        df_val = indexer.build(split='val')
        df_test = indexer.build(split='test')

        # Check no overlap in route indices
        train_routes = set(df_train['route_idx'].unique().to_list())
        val_routes = set(df_val['route_idx'].unique().to_list())
        test_routes = set(df_test['route_idx'].unique().to_list())

        assert len(train_routes & val_routes) == 0
        assert len(train_routes & test_routes) == 0
        assert len(val_routes & test_routes) == 0

        # Check total covers all routes
        df_all = indexer.build()
        all_routes = set(df_all['route_idx'].unique().to_list())
        assert train_routes | val_routes | test_routes == all_routes

    def test_caching(self, temp_dataset_dir):
        """Test caching mechanism."""
        cache_dir = temp_dataset_dir / '.test_cache'

        indexer = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir, use_cache=True, cache_dir=cache_dir
        )

        # First build - should create cache
        df1 = indexer.build(split='train')

        # Check cache file exists
        cache_files = list(cache_dir.glob('*.parquet'))
        assert len(cache_files) > 0

        # Second build - should load from cache (much faster)
        df2 = indexer.build(split='train')

        # DataFrames should be identical
        assert df1.equals(df2)

    def test_clear_cache(self, temp_dataset_dir):
        """Test cache clearing."""
        cache_dir = temp_dataset_dir / '.test_cache'

        indexer = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir, use_cache=True, cache_dir=cache_dir
        )

        # Build and cache
        indexer.build(split='train')
        assert len(list(cache_dir.glob('*.parquet'))) > 0

        # Clear cache
        indexer.clear_cache(split='train')

        # Cache should be empty or file should be gone
        train_cache_exists = any('train' in f.name for f in cache_dir.glob('*.parquet'))
        assert not train_cache_exists

    def test_resolve_path(self, temp_dataset_dir):
        """Test path resolution."""
        indexer = AutopilotDatasetIndexer(root_dir=temp_dataset_dir, use_cache=False)

        df = indexer.build()

        # Get first row
        first_row = df.row(0, named=True)
        rgb_path = first_row['rgb']

        # Resolve path
        full_path = indexer.resolve_path(rgb_path)

        assert full_path.exists()
        assert full_path.is_file()

    def test_absolute_paths(self, temp_dataset_dir):
        """Test absolute path option."""
        indexer = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir, absolute_paths=True, use_cache=False
        )

        df = indexer.build()

        # Check paths are absolute
        first_row = df.row(0, named=True)
        rgb_path = Path(first_row['rgb'])

        assert rgb_path.is_absolute()

    def test_relative_paths(self, temp_dataset_dir):
        """Test relative path option (default)."""
        indexer = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir, absolute_paths=False, use_cache=False
        )

        df = indexer.build()

        # Check paths are relative
        first_row = df.row(0, named=True)
        rgb_path = Path(first_row['rgb'])

        assert not rgb_path.is_absolute()

    def test_frame_count_per_route(self, temp_dataset_dir):
        """Test that correct number of frames are indexed per route."""
        indexer = AutopilotDatasetIndexer(root_dir=temp_dataset_dir, use_cache=False)

        df = indexer.build()

        # Route 0 should have 5 frames
        route0_frames = df.filter(
            pl.col('route_name') == 'Town01_Scenario1_Seed100_route0'
        )
        assert len(route0_frames) == 5

        # Route 1 should have 3 frames
        route1_frames = df.filter(
            pl.col('route_name') == 'Town01_Scenario1_Seed100_route1'
        )
        assert len(route1_frames) == 3

    def test_metadata_extraction(self, temp_dataset_dir):
        """Test that metadata is correctly extracted from directory names."""
        indexer = AutopilotDatasetIndexer(root_dir=temp_dataset_dir, use_cache=False)

        df = indexer.build()

        # Check route 0 metadata
        route0 = df.filter(
            pl.col('route_name') == 'Town01_Scenario1_Seed100_route0'
        ).row(0, named=True)

        assert route0['town'] == 'Town01'
        assert route0['scenario'] == 'Scenario1'
        assert route0['seed'] == 100
        assert route0['route_idx'] == 0

    def test_empty_directory(self):
        """Test behavior with empty/non-existent directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            indexer = AutopilotDatasetIndexer(root_dir=tmpdir, use_cache=False)

            df = indexer.build()

            assert isinstance(df, pl.DataFrame)
            assert len(df) == 0

    def test_parallel_vs_sequential(self, temp_dataset_dir):
        """Test that parallel and sequential produce same results."""
        indexer_parallel = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir, parallel=True, max_workers=2, use_cache=False
        )

        indexer_sequential = AutopilotDatasetIndexer(
            root_dir=temp_dataset_dir, parallel=False, use_cache=False
        )

        df_parallel = indexer_parallel.build()
        df_sequential = indexer_sequential.build()

        # Sort both to ensure same order
        df_parallel = df_parallel.sort([
            'dataset_group',
            'town',
            'scenario',
            'seed',
            'route_idx',
            'frame_int',
            'frame_id',
        ])
        df_sequential = df_sequential.sort([
            'dataset_group',
            'town',
            'scenario',
            'seed',
            'route_idx',
            'frame_int',
            'frame_id',
        ])

        assert df_parallel.equals(df_sequential)

    def test_frame_ordering(self, temp_dataset_dir):
        """Test that frames are ordered correctly."""
        indexer = AutopilotDatasetIndexer(root_dir=temp_dataset_dir, use_cache=False)

        df = indexer.build()

        # Check that frame_int is in ascending order within each route
        route0_frames = df.filter(
            pl.col('route_name') == 'Town01_Scenario1_Seed100_route0'
        )
        frame_ints = route0_frames['frame_int'].to_list()

        assert frame_ints == sorted(frame_ints)
        assert frame_ints == [0, 1, 2, 3, 4]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

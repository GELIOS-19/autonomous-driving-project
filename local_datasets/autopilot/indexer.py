################################################################################
# Authors: Arjun Sheshadri
################################################################################

from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import polars as pl

EXTENSIONS_BY_MODALITY: Dict[str, Tuple[str, ...]] = {
    'rgb': ('.png', '.jpg', '.jpeg'),
    'depth': ('.png', '.npy'),
    'semantics': ('.png',),
    'lidar': ('.npy',),
    'topdown': ('.png',),
    'label_raw': ('.json', '.json.gz'),
    'measurements': ('.json', '.json.gz'),
}
KNOWN_MODALITY_DIRS = tuple(EXTENSIONS_BY_MODALITY.keys())

REGEX_TOWN = re.compile(r'Town(\d+)', re.IGNORECASE)
REGEX_SCENARIO = re.compile(r'Scenario(\d+)', re.IGNORECASE)
REGEX_SEED = re.compile(r'Seed(\d+)', re.IGNORECASE)
REGEX_ROUTE_INDEX = re.compile(r'route(\d+)', re.IGNORECASE)


def _stem(path_obj: Path) -> str:
    filename = path_obj.name
    return (
        filename[: -len('.json.gz')] if filename.endswith('.json.gz') else path_obj.stem
    )


def _try_int(string_value: str) -> Optional[int]:
    try:
        return int(string_value)
    except Exception:
        return None


def _matches_ext(modality: str, path_obj: Path) -> bool:
    filename = path_obj.name.lower()
    if modality in ('label_raw', 'measurements'):
        return filename.endswith('.json') or filename.endswith('.json.gz')
    return path_obj.suffix.lower() in EXTENSIONS_BY_MODALITY[modality]


def _parse_meta(bundle_dirname: str, route_dirname: str):
    town_match = REGEX_TOWN.search(route_dirname) or REGEX_TOWN.search(bundle_dirname)
    scenario_match = REGEX_SCENARIO.search(route_dirname) or REGEX_SCENARIO.search(
        bundle_dirname
    )
    seed_match = REGEX_SEED.search(route_dirname) or REGEX_SEED.search(bundle_dirname)
    route_index_match = REGEX_ROUTE_INDEX.search(route_dirname)
    return {
        'town': f'Town{town_match.group(1)}' if town_match else None,
        'scenario': f'Scenario{scenario_match.group(1)}' if scenario_match else None,
        'seed': int(seed_match.group(1)) if seed_match else None,
        'route_idx': int(route_index_match.group(1)) if route_index_match else None,
    }


def _process_route_directory(
    route_dir: Path,
    bundle_dirname: str,
    dataset_group_name: str,
    modalities_to_include: Tuple[str, ...],
    require_all_modalities: bool,
    use_absolute_paths: bool,
    dataset_root_dir: Path,
    town_filter_contains: Optional[str],
    scenario_filter_contains: Optional[str],
    route_name_filter_contains: Optional[str],
) -> List[dict]:
    frame_rows: List[dict] = []
    present_modalities: List[str] = []
    for dir_entry in os.scandir(route_dir):
        if dir_entry.is_dir() and dir_entry.name in KNOWN_MODALITY_DIRS:
            present_modalities.append(dir_entry.name)
    if not present_modalities:
        return frame_rows
    if require_all_modalities and any(
        m not in present_modalities for m in modalities_to_include
    ):
        return frame_rows
    metadata = _parse_meta(bundle_dirname, route_dir.name)
    if town_filter_contains and (
        not metadata['town'] or town_filter_contains not in metadata['town']
    ):
        return frame_rows
    if scenario_filter_contains and (
        not metadata['scenario'] or scenario_filter_contains not in metadata['scenario']
    ):
        return frame_rows
    if route_name_filter_contains and route_name_filter_contains not in route_dir.name:
        return frame_rows
    files_by_modality: Dict[str, List[Path]] = {}
    route_is_valid = True
    for modality in modalities_to_include:
        modality_dir = route_dir / modality
        if not modality_dir.is_dir():
            if require_all_modalities:
                route_is_valid = False
                break
            files_by_modality[modality] = []
            continue
        file_paths: List[Path] = []
        for dir_entry in os.scandir(modality_dir):
            if dir_entry.is_file():
                candidate_path = Path(dir_entry.path)
                if _matches_ext(modality, candidate_path):
                    file_paths.append(candidate_path)
        if require_all_modalities and not file_paths:
            route_is_valid = False
            break
        files_by_modality[modality] = sorted(file_paths)
    if not route_is_valid:
        return frame_rows
    path_map_by_modality: Dict[str, Dict[str, Path]] = {}
    for modality, file_list in files_by_modality.items():
        frame_to_path: Dict[str, Path] = {}
        for file_path in file_list:
            frame_to_path[_stem(file_path)] = file_path
        path_map_by_modality[modality] = frame_to_path
    if require_all_modalities:
        common_frame_ids = set.intersection(*[
            set(d.keys()) for d in path_map_by_modality.values()
        ])
    else:
        common_frame_ids = set.union(*[
            set(d.keys()) for d in path_map_by_modality.values()
        ])
    if not common_frame_ids:
        return frame_rows
    for frame_id in sorted(
        common_frame_ids,
        key=lambda s: (
            _try_int(s) is None,
            _try_int(s) if _try_int(s) is not None else s,
        ),
    ):
        row = {
            'dataset_group': dataset_group_name,
            'routes_bundle': bundle_dirname,
            'town': metadata['town'],
            'scenario': metadata['scenario'],
            'seed': metadata['seed'],
            'route_name': route_dir.name,
            'route_idx': metadata['route_idx'],
            'frame_id': frame_id,
            'frame_int': _try_int(frame_id),
        }
        for modality in modalities_to_include:
            path_obj = path_map_by_modality.get(modality, {}).get(frame_id)
            row[modality] = (
                (
                    str(
                        path_obj
                        if use_absolute_paths
                        else path_obj.relative_to(dataset_root_dir)
                    )
                )
                if path_obj
                else None
            )
        frame_rows.append(row)
    return frame_rows


class AutopilotDatasetIndexer:
    def __init__(
        self,
        root_dir: Union[str, Path, None] = None,
        include_modalities: Sequence[str] = (
            'rgb',
            'lidar',
            'semantics',
            'depth',
            'measurements',
        ),
        dataset_groups: Optional[Sequence[str]] = None,
        absolute_paths: bool = False,
        require_all: bool = True,
        town_contains: Optional[str] = None,
        scenario_contains: Optional[str] = None,
        route_name_contains: Optional[str] = None,
        use_cache: bool = True,
        cache_dir: Optional[Union[str, Path]] = None,
        parallel: bool = True,
        max_workers: int = 8,
    ):
        if root_dir is None:
            root_dir = Path(__file__).parent / 'data'
        self.root = Path(root_dir).expanduser().resolve()
        self.include = tuple(include_modalities)
        self.groups = set(dataset_groups) if dataset_groups else None
        self.absolute = absolute_paths
        self.require_all = require_all
        self.town_contains = town_contains
        self.scenario_contains = scenario_contains
        self.route_name_contains = route_name_contains
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir) if cache_dir else self.root / '.index_cache'
        self.parallel = parallel
        self.max_workers = max_workers
        invalid_modalities = [
            m for m in self.include if m not in EXTENSIONS_BY_MODALITY
        ]
        if invalid_modalities:
            raise ValueError(
                f'Unknown modalities: {invalid_modalities}. Valid: {list(EXTENSIONS_BY_MODALITY)}'
            )

    def _get_cache_path(self, split: Optional[str]) -> Path:
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        modalities_token = '_'.join(sorted(self.include))
        groups_token = '_'.join(sorted(self.groups)) if self.groups else 'all'
        filter_tokens: List[str] = []
        if self.town_contains:
            filter_tokens.append(f'town_{self.town_contains}')
        if self.scenario_contains:
            filter_tokens.append(f'scenario_{self.scenario_contains}')
        if self.route_name_contains:
            filter_tokens.append(f'route_{self.route_name_contains}')
        filters_token = '_'.join(filter_tokens) if filter_tokens else 'nofilter'
        split_token = split if split else 'all'
        filename = f'index_{split_token}_{modalities_token}_{groups_token}_{filters_token}.parquet'
        return self.cache_dir / filename

    def _load_from_cache(self, cache_path: Path) -> Optional[pl.DataFrame]:
        if cache_path.exists():
            try:
                print(f'Loading cached index from {cache_path}')
                return pl.read_parquet(cache_path)
            except Exception as e:
                print(f'Warning: Failed to load cache: {e}')
                return None
        return None

    def _save_to_cache(self, dataframe: pl.DataFrame, cache_path: Path) -> None:
        try:
            cache_path.parent.mkdir(exist_ok=True, parents=True)
            dataframe.write_parquet(cache_path)
            print(f'Saved index cache to {cache_path}')
        except Exception as e:
            print(f'Warning: Failed to save cache: {e}')

    def build(
        self, split: Optional[Literal['train', 'val', 'test']] = None
    ) -> pl.DataFrame:
        if self.use_cache:
            cache_path = self._get_cache_path(split)
            cached_df = self._load_from_cache(cache_path)
            if cached_df is not None:
                return cached_df
        print('Building index from filesystem...')
        data_root = self.root
        schema: Dict[str, pl.PolarsDataType] = {
            'dataset_group': pl.Utf8,
            'routes_bundle': pl.Utf8,
            'town': pl.Utf8,
            'scenario': pl.Utf8,
            'seed': pl.Int64,
            'route_name': pl.Utf8,
            'route_idx': pl.Int64,
            'frame_id': pl.Utf8,
            'frame_int': pl.Int64,
        }
        for modality in self.include:
            schema[modality] = pl.Utf8
        if not data_root.is_dir():
            return pl.DataFrame(schema=schema)
        route_scan_list: List[Tuple[Path, str, str]] = []
        for group_entry in os.scandir(data_root):
            if not group_entry.is_dir():
                continue
            group_dir = Path(group_entry.path)
            if self.groups and group_dir.name not in self.groups:
                continue
            for bundle_entry in os.scandir(group_dir):
                if not bundle_entry.is_dir():
                    continue
                bundle_dir = Path(bundle_entry.path)
                for route_entry in os.scandir(bundle_dir):
                    if not route_entry.is_dir():
                        continue
                    route_dir = Path(route_entry.path)
                    route_scan_list.append((route_dir, bundle_dir.name, group_dir.name))
        frame_rows: List[dict] = []
        if self.parallel and len(route_scan_list) > 10:
            print(
                f'Processing {len(route_scan_list)} routes in parallel with {self.max_workers} workers...'
            )
            with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
                future_map = {
                    executor.submit(
                        _process_route_directory,
                        route_dir,
                        bundle_name,
                        group_name,
                        self.include,
                        self.require_all,
                        self.absolute,
                        self.root,
                        self.town_contains,
                        self.scenario_contains,
                        self.route_name_contains,
                    ): (route_dir, bundle_name, group_name)
                    for route_dir, bundle_name, group_name in route_scan_list
                }
                completed_count = 0
                for future in as_completed(future_map):
                    try:
                        route_rows = future.result()
                        frame_rows.extend(route_rows)
                        completed_count += 1
                        if completed_count % 100 == 0:
                            print(
                                f'Processed {completed_count}/{len(route_scan_list)} routes...'
                            )
                    except Exception as e:
                        route_info = future_map[future]
                        print(f'Error processing {route_info[0]}: {e}')
        else:
            print(f'Processing {len(route_scan_list)} routes sequentially...')
            for idx, (route_dir, bundle_name, group_name) in enumerate(route_scan_list):
                try:
                    route_rows = _process_route_directory(
                        route_dir,
                        bundle_name,
                        group_name,
                        self.include,
                        self.require_all,
                        self.absolute,
                        self.root,
                        self.town_contains,
                        self.scenario_contains,
                        self.route_name_contains,
                    )
                    frame_rows.extend(route_rows)
                    if (idx + 1) % 100 == 0:
                        print(f'Processed {idx + 1}/{len(route_scan_list)} routes...')
                except Exception as e:
                    print(f'Error processing {route_dir}: {e}')
        print(f'Building Polars DataFrame with {len(frame_rows)} frames...')
        df = pl.DataFrame(frame_rows, schema=schema)
        df = df.sort([
            'dataset_group',
            'town',
            'scenario',
            'seed',
            'route_idx',
            'frame_int',
            'frame_id',
        ])
        if split is not None:
            df = self._apply_split(df, split)
        if self.use_cache:
            self._save_to_cache(df, cache_path)
        return df

    def _apply_split(
        self, dataframe: pl.DataFrame, split: Literal['train', 'val', 'test']
    ) -> pl.DataFrame:
        unique_routes = sorted(
            dataframe.filter(pl.col('route_idx').is_not_null())['route_idx']
            .unique()
            .to_list()
        )
        route_count = len(unique_routes)
        train_end = int(0.7 * route_count)
        val_end = int(0.85 * route_count)
        if split == 'train':
            train_routes = unique_routes[:train_end]
            return dataframe.filter(pl.col('route_idx').is_in(train_routes))
        elif split == 'val':
            val_routes = unique_routes[train_end:val_end]
            return dataframe.filter(pl.col('route_idx').is_in(val_routes))
        elif split == 'test':
            test_routes = unique_routes[val_end:]
            return dataframe.filter(pl.col('route_idx').is_in(test_routes))
        return dataframe

    def resolve_path(self, relative_path: Union[str, Path]) -> Path:
        return self.root / relative_path

    def clear_cache(self, split: Optional[str] = None) -> None:
        if split is None:
            if self.cache_dir.exists():
                for cache_file in self.cache_dir.glob('*.parquet'):
                    cache_file.unlink()
                    print(f'Deleted cache file: {cache_file}')
        else:
            cache_path = self._get_cache_path(split)
            if cache_path.exists():
                cache_path.unlink()
                print(f'Deleted cache file: {cache_path}')

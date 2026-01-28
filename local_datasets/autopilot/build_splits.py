################################################################################
# Authors: Arjun Sheshadri
################################################################################

import sys
from pathlib import Path
from typing import Any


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


project_root = find_project_root()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# ruff: noqa: E402
from local_datasets.autopilot.indexer import AutopilotDatasetIndexer


def _print_split_summary(dataframe: Any, split_name: str) -> None:
    """
    Print basic information about a dataset split.

    Args:
        dataframe: Tabular dataset with at least a 'route_idx' column.
        split_name: Human-readable name of the split.
    """
    print(f'{split_name} dataset: {len(dataframe)} samples')
    print(f'Route indices: {sorted(dataframe["route_idx"].drop_nans().unique())}\n')


def main() -> None:
    """
    Build and summarize the full dataset and its train/val/test splits.
    """
    indexer = AutopilotDatasetIndexer()

    dataframe_full = indexer.build()
    _print_split_summary(dataframe_full, 'Full')

    dataframe_train = indexer.build(split='train')
    _print_split_summary(dataframe_train, 'Train')

    dataframe_val = indexer.build(split='val')
    _print_split_summary(dataframe_val, 'Val')

    dataframe_test = indexer.build(split='test')
    _print_split_summary(dataframe_test, 'Test')

    total_split_samples = (
        len(dataframe_train) + len(dataframe_val) + len(dataframe_test)
    )
    expected_total = len(dataframe_full)

    print(f'Total across splits: {total_split_samples} (should equal {expected_total})')
    if total_split_samples != expected_total:
        print(
            'Warning: split sizes do not sum to the full dataset size.', file=sys.stderr
        )


if __name__ == '__main__':
    main()

#!/usr/bin/env python3

################################################################################
# Authors: Arjun Sheshadri
################################################################################

import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional
from urllib.request import HTTPError, Request, URLError, urlopen

from tqdm import tqdm

BASE_URL = 'https://s3.eu-central-1.amazonaws.com/avg-projects/transfuser/data'
LICENSE_URL = f'{BASE_URL}/LICENSE.txt'
SCENARIO_URL_TEMPLATE = f'{BASE_URL}/2022_data/{{scenario}}.zip'
SCENARIOS: Iterable[str] = (
    'left',
    'll',
    'lr',
    'right',
    'rl',
    'rr',
    's1',
    's3',
    's4',
    's7',
    's8',
    's9',
    's10',
)


def ensure_directory_exists(directory_path: Path) -> None:
    if not directory_path.exists():
        directory_path.mkdir(parents=True, exist_ok=True)


def _content_length_from_headers(headers) -> Optional[int]:
    try:
        length_str = headers.get('Content-Length')
        return int(length_str) if length_str is not None else None
    except Exception:
        return None


def stream_download_to_file(
    url: str, target_path: Path, max_retries: int = 3, backoff_seconds: float = 1.5
) -> None:
    attempt_index = 0
    while True:
        try:
            request = Request(url, headers={'User-Agent': 'python-downloader/1.0'})
            with urlopen(request, timeout=120) as response:
                total_size = _content_length_from_headers(response.headers)
                temp_path = target_path.with_suffix(target_path.suffix + '.partial')
                with (
                    open(temp_path, 'wb') as file_handle,
                    tqdm(
                        total=total_size,
                        unit='B',
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=f'Downloading {target_path.name}',
                    ) as progress_bar,
                ):
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        file_handle.write(chunk)
                        progress_bar.update(len(chunk))
                    file_handle.flush()
                    os.fsync(file_handle.fileno())
                temp_path.replace(target_path)
                return
        except (URLError, HTTPError) as error:
            attempt_index += 1
            if attempt_index >= max_retries:
                raise RuntimeError(f'Failed to download: {url} ({error})')
            time.sleep(backoff_seconds * attempt_index)


def safe_extract_zip(zip_path: Path, destination_dir: Path) -> List[Path]:
    with zipfile.ZipFile(zip_path, 'r') as zip_file:
        members = zip_file.infolist()
        for member in members:
            member_path = destination_dir / member.filename
            if not str(member_path.resolve()).startswith(
                str(destination_dir.resolve())
            ):
                raise RuntimeError(f'Unsafe ZIP entry detected: {member.filename}')
        extracted_roots: set[Path] = set()
        with tqdm(
            total=len(members), desc=f'Extracting {zip_path.name}', unit='file'
        ) as progress_bar:
            for member in members:
                zip_file.extract(member, destination_dir)
                root_name = Path(member.filename.split('/', 1)[0])
                if root_name.name:
                    extracted_roots.add(destination_dir / root_name)
                progress_bar.update(1)
        return [p for p in extracted_roots if p.exists() and p.is_dir()]


def file_has_content(file_path: Path) -> bool:
    return file_path.exists() and file_path.is_file() and file_path.stat().st_size > 0


def directory_has_any_content(directory_path: Path) -> bool:
    return (
        directory_path.exists()
        and directory_path.is_dir()
        and any(directory_path.iterdir())
    )


def scenario_marker_path(data_dir: Path, scenario_name: str) -> Path:
    return data_dir / f'.extracted_{scenario_name}'


def scenario_dirs_present(data_dir: Path, scenario_name: str) -> List[Path]:
    matches: List[Path] = []
    if not data_dir.exists():
        return matches
    scenario_prefixes = (f'{scenario_name}_', f'{scenario_name}-')
    for child in data_dir.iterdir():
        if child.is_dir():
            lower_name = child.name.lower()
            if lower_name == scenario_name or lower_name.startswith(scenario_prefixes):
                matches.append(child)
    return matches


def scenario_already_extracted(data_dir: Path, scenario_name: str) -> bool:
    marker_exists = scenario_marker_path(data_dir, scenario_name).exists()
    if marker_exists:
        return True
    present_dirs = scenario_dirs_present(data_dir, scenario_name)
    if len(present_dirs) > 0:
        # backfill a marker for faster future runs
        try:
            scenario_marker_path(data_dir, scenario_name).touch(exist_ok=True)
        except Exception:
            pass
        return True
    return False


def download_license_if_missing(license_path: Path) -> None:
    if file_has_content(license_path):
        print(f'[skip] License already present: {license_path}')
        return
    print(f'[get ] License → {license_path}')
    stream_download_to_file(LICENSE_URL, license_path)
    print('[done] License downloaded')


def download_and_extract_scenario(scenario_name: str, data_dir: Path) -> None:
    if scenario_already_extracted(data_dir, scenario_name):
        print(f"[skip] Scenario '{scenario_name}' already present in {data_dir}")
        return

    zip_path = data_dir / f'{scenario_name}.zip'
    if file_has_content(zip_path):
        print(f"[use ] ZIP already present for '{scenario_name}': {zip_path}")
    else:
        scenario_url = SCENARIO_URL_TEMPLATE.format(scenario=scenario_name)
        print(f'[get ] {scenario_name} → {zip_path}')
        stream_download_to_file(scenario_url, zip_path)

    extracted_roots = safe_extract_zip(zip_path, data_dir)
    try:
        zip_path.unlink(missing_ok=True)
    except TypeError:
        if zip_path.exists():
            zip_path.unlink()

    try:
        scenario_marker_path(data_dir, scenario_name).touch(exist_ok=True)
    except Exception:
        pass

    extracted_list = (
        ', '.join(p.name for p in extracted_roots) if extracted_roots else '(unknown)'
    )
    print(f"[done] Scenario '{scenario_name}' extracted → {extracted_list}")


def main() -> None:
    script_directory = Path(__file__).resolve().parent
    license_output_path = script_directory / 'LICENSE.txt'
    data_root_directory = script_directory / 'data'

    download_license_if_missing(license_output_path)
    ensure_directory_exists(data_root_directory)

    for scenario in tqdm(SCENARIOS, desc='Scenarios', unit='scenario'):
        try:
            download_and_extract_scenario(scenario, data_root_directory)
        except Exception as exc:
            print(f"[fail] '{scenario}': {exc}", file=sys.stderr)


if __name__ == '__main__':
    main()

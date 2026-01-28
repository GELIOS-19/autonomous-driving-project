################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Union

import torch
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from planning.data.datasets import (
    PlanningBatch,
    PlanningDataset,
    PlanningDatasetConfig,
    PlanningSample,
    collate_planning_batch,
)


class DataLoaderConfig(BaseModel):
    batch_size: int = Field(default=2, gt=0)
    num_workers: int = Field(default=4, ge=0)
    shuffle: bool = True
    drop_last: bool = False
    pin_memory: bool = False


@dataclass(frozen=True)
class EndToEndDataModule:
    dataset: Dataset
    dataloader: DataLoader
    sampler: Optional[DistributedSampler] = None


def _from_dict_samples(samples: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    keys = samples[0].keys()
    batch: Dict[str, torch.Tensor] = {}
    for key in keys:
        tensors = [s[key] for s in samples]
        if not all(isinstance(t, torch.Tensor) for t in tensors):
            continue
        batch[key] = torch.stack(tensors, dim=0)
    return batch


def _require_sensors(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    required = ['ego_state', 'future_trajectory', 'trajectory_mask']
    missing = [k for k in required if k not in batch]
    if missing:
        raise ValueError(f'Batch missing required keys: {missing}')
    # Accept either camera_front or image_rgb
    if 'camera_front' not in batch and 'image_rgb' not in batch:
        raise ValueError(
            'End-to-end training requires camera_front/image_rgb tensors. '
            'Provide a dataset that includes raw camera images.'
        )
    if 'lidar_bev' not in batch:
        raise ValueError(
            'End-to-end training requires lidar_bev tensors. Provide a dataset with lidar_bev.'
        )
    if 'velocity' not in batch and 'ego_state' in batch:
        ego_state = batch['ego_state']
        if ego_state.shape[-1] >= 6:
            # speed is stored at index 5 of ego_state
            batch['velocity'] = ego_state[..., 5:6]
        else:
            raise ValueError('ego_state missing speed component to derive velocity.')
    return batch


def collate_end_to_end(samples: Sequence[Union[PlanningSample, Dict[str, torch.Tensor]]]) -> Dict[str, torch.Tensor]:
    if len(samples) == 0:
        raise ValueError('Cannot collate an empty batch.')
    first = samples[0]
    if isinstance(first, PlanningSample):
        planning_batch = collate_planning_batch(samples)  # type: ignore[arg-type]
        # Convert to dict; PlanningDataset now provides lidar_bev/camera_front when available.
        payload: Dict[str, torch.Tensor] = {
            'bev_feature': planning_batch.bev_feature,
            'lidar_bev': planning_batch.bev_feature,  # alias for backbone
            'ego_state': planning_batch.ego_state,
            'future_trajectory': planning_batch.future_trajectory,
            'trajectory_mask': planning_batch.trajectory_mask,
        }
        if planning_batch.camera_front is not None:
            payload['camera_front'] = planning_batch.camera_front
        if planning_batch.driving_command is not None:
            payload['driving_command'] = planning_batch.driving_command
        if planning_batch.semantics is not None:
            payload['semantics'] = planning_batch.semantics
        if planning_batch.depth is not None:
            payload['depth'] = planning_batch.depth
        if planning_batch.hd_map is not None:
            payload['hd_map'] = planning_batch.hd_map
        if planning_batch.vehicle_heatmap is not None:
            payload['vehicle_heatmap'] = planning_batch.vehicle_heatmap
        if planning_batch.vehicle_center_mask is not None:
            payload['vehicle_center_mask'] = planning_batch.vehicle_center_mask
        if planning_batch.vehicle_orientation is not None:
            payload['vehicle_orientation'] = planning_batch.vehicle_orientation
        if planning_batch.vehicle_regression is not None:
            payload['vehicle_regression'] = planning_batch.vehicle_regression
        return _require_sensors(payload)
    elif isinstance(first, dict):
        payload = _from_dict_samples(samples)  # type: ignore[arg-type]
        return _require_sensors(payload)
    else:
        raise TypeError('Unsupported sample type for end-to-end collate.')


def build_end_to_end_dataloader(
    dataset_config: Union[str, PlanningDatasetConfig, Dataset],
    loader_config: Optional[DataLoaderConfig] = None,
    *,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    device: Optional[torch.device] = None,
) -> EndToEndDataModule:
    if isinstance(dataset_config, Dataset):
        dataset = dataset_config
    else:
        dataset = PlanningDataset(dataset_config)

    loader_cfg = loader_config or DataLoaderConfig(
        pin_memory=torch.cuda.is_available()
    )
    pin_memory = loader_cfg.pin_memory or (
        device is not None and device.type == 'cuda'
    )

    if distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=loader_cfg.shuffle,
        )
        shuffle = False
    else:
        sampler = None
        shuffle = loader_cfg.shuffle

    dataloader = DataLoader(
        dataset,
        batch_size=loader_cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=loader_cfg.num_workers,
        drop_last=loader_cfg.drop_last,
        pin_memory=pin_memory,
        collate_fn=collate_end_to_end,
    )
    return EndToEndDataModule(dataset=dataset, dataloader=dataloader, sampler=sampler)


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    non_blocking = device.type == 'cuda'
    moved: Dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device, non_blocking=non_blocking)
        else:
            moved[key] = value
    return moved


__all__ = [
    'DataLoaderConfig',
    'EndToEndDataModule',
    'build_end_to_end_dataloader',
    'collate_end_to_end',
    'move_batch_to_device',
]

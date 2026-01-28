################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Union

import torch
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from planning.data.datasets import (
    PlanningBatch,
    PlanningDataset,
    PlanningDatasetConfig,
    collate_planning_batch,
)


class DataLoaderConfig(BaseModel):
    batch_size: int = Field(default=4, gt=0)
    num_workers: int = Field(default=4, ge=0)
    shuffle: bool = True
    drop_last: bool = False
    pin_memory: bool = False


@dataclass(frozen=True)
class PlanningDataModule:
    dataset: PlanningDataset
    dataloader: DataLoader[PlanningBatch]
    sampler: Optional[DistributedSampler] = None


def build_planning_dataloader(
    dataset_config: Union[str, PlanningDatasetConfig, PlanningDataset, Dataset],
    loader_config: Optional[DataLoaderConfig] = None,
    *,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    device: Optional[torch.device] = None,
) -> PlanningDataModule:
    if isinstance(dataset_config, (PlanningDataset, Dataset)):
        dataset = dataset_config
    else:
        dataset = PlanningDataset(dataset_config)
    loader_cfg = loader_config or DataLoaderConfig(pin_memory=torch.cuda.is_available())
    pin_memory = loader_cfg.pin_memory or (device is not None and device.type == 'cuda')

    if distributed:
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=loader_cfg.shuffle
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
        collate_fn=collate_planning_batch,
    )
    return PlanningDataModule(dataset=dataset, dataloader=dataloader, sampler=sampler)


def move_batch_to_device(
    batch: Union[PlanningBatch, dict], device: torch.device
) -> Union[PlanningBatch, dict]:
    non_blocking = device.type == 'cuda'

    def _maybe_to_device(value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if value is None:
            return None
        return value.to(device, non_blocking=non_blocking)

    if isinstance(batch, PlanningBatch):
        return replace(
            batch,
            bev_feature=_maybe_to_device(batch.bev_feature),
            ego_state=_maybe_to_device(batch.ego_state),
            future_trajectory=_maybe_to_device(batch.future_trajectory),
            trajectory_mask=_maybe_to_device(batch.trajectory_mask),
            driving_command=_maybe_to_device(batch.driving_command),
            camera_front=_maybe_to_device(batch.camera_front),
            semantics=_maybe_to_device(batch.semantics),
            depth=_maybe_to_device(batch.depth),
            hd_map=_maybe_to_device(batch.hd_map),
            vehicle_heatmap=_maybe_to_device(batch.vehicle_heatmap),
            vehicle_center_mask=_maybe_to_device(batch.vehicle_center_mask),
            vehicle_orientation=_maybe_to_device(batch.vehicle_orientation),
            vehicle_regression=_maybe_to_device(batch.vehicle_regression),
        )

    moved_batch: dict = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved_batch[key] = value.to(device, non_blocking=non_blocking)
        else:
            moved_batch[key] = value
    return moved_batch


__all__ = [
    'DataLoaderConfig',
    'PlanningDataModule',
    'build_planning_dataloader',
    'move_batch_to_device',
]

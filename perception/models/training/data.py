################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from perception.data.datasets import PerceptionDataset

from .context import DistributedContext


def collate_perception_batch(
    samples: Sequence[PerceptionDataset.Sample],
) -> Dict[str, Optional[torch.Tensor]]:
    if not samples:
        raise ValueError('Received an empty batch.')

    if any(sample.sematic_segmentation is None for sample in samples):
        raise ValueError(
            'Semantic segmentation labels are required for auxiliary training.'
        )
    if any(sample.depth is None for sample in samples):
        raise ValueError('Depth labels are required for auxiliary training.')
    if any(sample.hd_map is None for sample in samples):
        raise ValueError('HD map labels are required for auxiliary training.')
    if any(
        sample.vehicle_heatmap is None
        or sample.vehicle_center_mask is None
        or sample.vehicle_orientation is None
        or sample.vehicle_regression is None
        for sample in samples
    ):
        raise ValueError(
            'Vehicle detection labels are required for auxiliary training.'
        )

    camera_batch = torch.stack([sample.camera_front for sample in samples], dim=0)
    lidar_batch = torch.stack([sample.lidar_bev for sample in samples], dim=0)
    semantics_batch = torch.stack(
        [
            sample.sematic_segmentation.to(torch.int64, non_blocking=False)
            for sample in samples
        ],
        dim=0,
    )

    depth_tensors: List[torch.Tensor] = []
    for sample in samples:
        depth_tensor = sample.depth
        if depth_tensor.dim() == 2:
            depth_tensor = depth_tensor.unsqueeze(0)
        depth_tensors.append(depth_tensor.to(torch.float32))
    depth_batch = torch.stack(depth_tensors, dim=0)

    hd_map_batch = torch.stack(
        [sample.hd_map.to(torch.int64) for sample in samples], dim=0
    )
    vehicle_heatmap_batch = torch.stack(
        [sample.vehicle_heatmap.to(torch.float32) for sample in samples], dim=0
    )
    vehicle_center_batch = torch.stack(
        [sample.vehicle_center_mask for sample in samples], dim=0
    )
    vehicle_orientation_batch = torch.stack(
        [sample.vehicle_orientation.to(torch.long) for sample in samples], dim=0
    )
    vehicle_regression_batch = torch.stack(
        [sample.vehicle_regression.to(torch.float32) for sample in samples], dim=0
    )

    velocity_values = [sample.velocity for sample in samples]
    velocity_batch: Optional[torch.Tensor]
    if all(v is not None for v in velocity_values):
        formatted: List[torch.Tensor] = []
        for value in velocity_values:
            formatted.append(value.reshape(1))
        velocity_batch = torch.stack(formatted, dim=0)
    else:
        velocity_batch = None

    return {
        'camera_front': camera_batch,
        'lidar_bev': lidar_batch,
        'semantics': semantics_batch,
        'depth': depth_batch,
        'hd_map': hd_map_batch,
        'vehicle_heatmap': vehicle_heatmap_batch,
        'vehicle_center_mask': vehicle_center_batch,
        'vehicle_orientation': vehicle_orientation_batch,
        'vehicle_regression': vehicle_regression_batch,
        'velocity': velocity_batch,
    }


def build_dataloader_from_config(
    dataset_config_path: str,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    distributed: DistributedContext,
) -> Tuple[DataLoader, Optional[DistributedSampler]]:
    dataset = PerceptionDataset(dataset_config_path)
    pin_memory = distributed.device.type == 'cuda'

    if distributed.is_distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=distributed.world_size,
            rank=distributed.rank,
            shuffle=shuffle,
        )
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_perception_batch,
        )
    else:
        sampler = None
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_perception_batch,
        )
    return dataloader, sampler


def move_batch_to_device(
    batch: Dict[str, Optional[torch.Tensor]], device: torch.device
) -> Dict[str, Optional[torch.Tensor]]:
    moved_batch: Dict[str, Optional[torch.Tensor]] = {}
    non_blocking = device.type == 'cuda'
    for key, tensor in batch.items():
        if tensor is None:
            moved_batch[key] = None
        else:
            moved_batch[key] = tensor.to(device, non_blocking=non_blocking)
    return moved_batch


__all__ = [
    'build_dataloader_from_config',
    'collate_perception_batch',
    'move_batch_to_device',
]

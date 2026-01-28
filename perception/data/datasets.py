################################################################################
# Authors: Arjun Sheshadri
################################################################################

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import torch
import yaml
from PIL import Image
from pydantic import BaseModel
from torch.utils.data import Dataset

from local_datasets.autopilot import AutopilotDatasetIndexer
from local_datasets.autopilot.transforms import (
    CameraFrontTransform,
    DepthTransform,
    HDMapTransform,
    LidarBEVTransform,
    MeasurementsTransform,
    SemanticSegmentationTransform,
    VehicleTargetGenerator,
)


class PerceptionDatasetConfig(BaseModel):
    dataset: Literal['autopilot'] = 'autopilot'
    split: Literal['train', 'test', 'val'] = 'train'
    subset: Optional[float] = None


class PerceptionDataset(Dataset):
    @dataclass(frozen=True)
    class Sample:
        camera_front: torch.Tensor
        lidar_bev: torch.Tensor
        sematic_segmentation: Optional[torch.Tensor]
        depth: Optional[torch.Tensor]
        hd_map: Optional[torch.Tensor]
        vehicle_heatmap: Optional[torch.Tensor]
        vehicle_center_mask: Optional[torch.Tensor]
        vehicle_orientation: Optional[torch.Tensor]
        vehicle_regression: Optional[torch.Tensor]
        waypoint_horizon: Optional[torch.Tensor]
        velocity: Optional[torch.Tensor]
        ego_location: Optional[torch.Tensor]
        rotation: Optional[torch.Tensor]
        goal_location: Optional[torch.Tensor]

    @dataclass(frozen=True)
    class _DataPoint:
        camera_front_image: Image.Image
        lidar_point_cloud: List[List[int]]
        semantic_segmentation_image: Optional[Image.Image] = None
        depth_image_path: Optional[Path] = None
        topdown_image: Optional[Image.Image] = None
        label_objects: Optional[List[Dict]] = None
        frame_id: Optional[str] = None
        measurements: Optional[Dict] = None

    def __init__(self, config: str):
        try:
            with open(config, 'r') as f:
                raw = yaml.safe_load(f)
            data_section = raw['data']
            self.config = PerceptionDatasetConfig.model_validate(data_section)
            transforms_config = self._extract_transforms_config(data_section)
        except FileNotFoundError as e:
            raise FileNotFoundError(f'Could not find config YAML: {config}') from e
        except KeyError as e:
            raise KeyError("Config missing required top level key 'data'") from e
        except yaml.YAMLError as e:
            raise ValueError(f'Error parsing YAML file: {e}') from e

        self._autopilot_dataset_indexer = None
        self._autopilot_dataset = None
        self._camera_front_transform = CameraFrontTransform(
            transforms_config.get('camera_front')
        )
        self._lidar_bev_transform = LidarBEVTransform(
            transforms_config.get('lidar_bev')
        )
        self._semantic_transform = SemanticSegmentationTransform(
            transforms_config.get('semantic')
        )
        self._depth_transform = DepthTransform(transforms_config.get('depth'))
        self._hd_map_transform = HDMapTransform()
        self._vehicle_target_generator = VehicleTargetGenerator()
        self._measurements_transform = MeasurementsTransform()

        if self.config.dataset == 'autopilot':
            self._init_autopilot()
        else:
            raise ValueError(f'Invalid dataset: {self.config.dataset}')

    def _init_autopilot(self) -> None:
        self._autopilot_dataset_indexer = AutopilotDatasetIndexer(
            include_modalities=(
                'rgb',
                'lidar',
                'semantics',
                'depth',
                'measurements',
                'label_raw',
            ),
            require_all=True,
        )
        self._autopilot_dataset = self._autopilot_dataset_indexer.build(
            split=self.config.split
        )

        if len(self._autopilot_dataset) == 0:
            raise RuntimeError('AutopilotDataset index is empty')

        if self.config.subset is not None:
            n = int(len(self._autopilot_dataset) * self.config.subset)
            self._autopilot_dataset = self._autopilot_dataset.slice(0, n)

    def _resolve_topdown_path(self, label_path: Path, frame_id: str) -> Optional[Path]:
        topdown_dir = label_path.parent.parent / 'topdown'
        candidates = [
            topdown_dir / f'encoded_{frame_id}.png',
            topdown_dir / f'{frame_id}.png',
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _transform_sample(
        self, data_point: 'PerceptionDataset._DataPoint'
    ) -> 'PerceptionDataset.Sample':
        camera_front = self._camera_front_transform(data_point.camera_front_image)
        lidar_bev = self._lidar_bev_transform(data_point.lidar_point_cloud)

        sem_tensor = None
        if data_point.semantic_segmentation_image is not None:
            sem_tensor = self._semantic_transform(
                data_point.semantic_segmentation_image
            )

        depth_tensor = None
        if data_point.depth_image_path is not None:
            depth_tensor = self._depth_transform(data_point.depth_image_path)

        hd_map_tensor = None
        if data_point.topdown_image is not None:
            hd_map_tensor = self._hd_map_transform(data_point.topdown_image)

        vehicle_heatmap = None
        vehicle_center_mask = None
        vehicle_orientation = None
        vehicle_regression = None
        if data_point.label_objects is not None:
            vehicle_targets = self._vehicle_target_generator(data_point.label_objects)
            vehicle_heatmap = vehicle_targets.heatmap
            vehicle_center_mask = vehicle_targets.center_mask
            vehicle_orientation = vehicle_targets.orientation
            vehicle_regression = vehicle_targets.regression

        measurement_tensors = self._measurements_transform(data_point.measurements)

        return self.Sample(
            camera_front=camera_front,
            lidar_bev=lidar_bev,
            sematic_segmentation=sem_tensor,
            depth=depth_tensor,
            hd_map=hd_map_tensor,
            vehicle_heatmap=vehicle_heatmap,
            vehicle_center_mask=vehicle_center_mask,
            vehicle_orientation=vehicle_orientation,
            vehicle_regression=vehicle_regression,
            waypoint_horizon=measurement_tensors.waypoint_horizon,
            velocity=measurement_tensors.velocity,
            ego_location=measurement_tensors.ego_location,
            rotation=measurement_tensors.rotation,
            goal_location=measurement_tensors.goal_location,
        )

    def __getitem__(self, index: int):
        if self.config.dataset == 'autopilot':
            return self._getitem_autopilot(index)
        else:
            raise ValueError(f'Invalid dataset: {self.config.dataset}')

    def _getitem_autopilot(self, index: int):
        rgb_pointer = self._autopilot_dataset['rgb'].item(index)
        lidar_pointer = self._autopilot_dataset['lidar'].item(index)
        frame_id_value = self._autopilot_dataset['frame_id'].item(index)
        frame_id = str(frame_id_value).zfill(4)

        camera_front_image_data = Image.open(
            self._autopilot_dataset_indexer.resolve_path(rgb_pointer)
        )
        lidar_point_cloud_data = np.load(
            self._autopilot_dataset_indexer.resolve_path(lidar_pointer),
            allow_pickle=True,
        )

        semantic_image: Optional[Image.Image] = None
        depth_image_path: Optional[Path] = None
        measurements_obj: Optional[Dict] = None
        topdown_image: Optional[Image.Image] = None
        label_objects: Optional[List[Dict]] = None

        if (
            'semantics' in self._autopilot_dataset.columns
            and self._autopilot_dataset['semantics'].item(index) is not None
        ):
            semantic_pointer = self._autopilot_dataset['semantics'].item(index)
            semantic_image = Image.open(
                self._autopilot_dataset_indexer.resolve_path(semantic_pointer)
            )

        if (
            'depth' in self._autopilot_dataset.columns
            and self._autopilot_dataset['depth'].item(index) is not None
        ):
            depth_pointer = self._autopilot_dataset['depth'].item(index)
            path_obj = self._autopilot_dataset_indexer.resolve_path(depth_pointer)
            depth_image_path = Path(path_obj)
        if (
            'measurements' in self._autopilot_dataset.columns
            and self._autopilot_dataset['measurements'].item(index) is not None
        ):
            measurements_pointer = self._autopilot_dataset['measurements'].item(index)
            with open(
                self._autopilot_dataset_indexer.resolve_path(measurements_pointer), 'r'
            ) as f:
                measurements_obj = json.load(f)
        if (
            'label_raw' in self._autopilot_dataset.columns
            and self._autopilot_dataset['label_raw'].item(index) is not None
        ):
            label_pointer = self._autopilot_dataset['label_raw'].item(index)
            label_path = Path(
                self._autopilot_dataset_indexer.resolve_path(label_pointer)
            )
            with open(label_path, 'r') as f:
                label_objects = json.load(f)
            topdown_path = self._resolve_topdown_path(label_path, frame_id)
            if topdown_path is not None:
                topdown_image = Image.open(topdown_path)

        data_point = self._DataPoint(
            camera_front_image=camera_front_image_data,
            lidar_point_cloud=lidar_point_cloud_data[1],
            semantic_segmentation_image=semantic_image,
            depth_image_path=depth_image_path,
            topdown_image=topdown_image,
            label_objects=label_objects,
            frame_id=frame_id,
            measurements=measurements_obj,
        )
        return self._transform_sample(data_point)

    def __len__(self) -> int:
        if self.config.dataset == 'autopilot':
            return len(self._autopilot_dataset)
        else:
            raise ValueError(f'Invalid dataset: {self.config.dataset}')

    @staticmethod
    def _extract_transforms_config(data_section: Dict[str, Any]) -> Dict[str, Any]:
        transforms_section = data_section.get('transforms')
        if isinstance(transforms_section, dict):
            print(transforms_section)
            return transforms_section
        return {}

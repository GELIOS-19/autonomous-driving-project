################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import yaml
from PIL import Image
from pydantic import BaseModel, Field, field_validator
from torch.utils.data import Dataset

import local_datasets.autopilot as autopilot
from local_datasets.autopilot.transforms import (
    CameraFrontTransform,
    DepthTransform,
    HDMapTransform,
    LidarBEVTransform,
    MeasurementsTensorBundle,
    MeasurementsTransform,
    SemanticSegmentationTransform,
    VehicleTargetGenerator,
    WaypointEgoTransform,
)


class PlanningDatasetConfig(BaseModel):
    """Configuration for the planning dataset."""

    dataset: Literal['autopilot'] = 'autopilot'
    split: Literal['train', 'val', 'test'] = 'train'
    subset: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    horizon: int = Field(default=8, gt=0)
    include_perception_labels: bool = False

    @field_validator('subset')
    @classmethod
    def _validate_subset(cls, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        if not (0.0 < value <= 1.0):
            raise ValueError('subset must be in the range (0, 1]')
        return value


@dataclass(frozen=True)
class PlanningSample:
    bev_feature: torch.Tensor
    ego_state: torch.Tensor
    future_trajectory: torch.Tensor
    trajectory_mask: torch.Tensor
    driving_command: Optional[int]
    camera_front: Optional[torch.Tensor]
    metadata: Dict[str, Any] = field(default_factory=dict)
    semantics: Optional[torch.Tensor] = None
    depth: Optional[torch.Tensor] = None
    hd_map: Optional[torch.Tensor] = None
    vehicle_heatmap: Optional[torch.Tensor] = None
    vehicle_center_mask: Optional[torch.Tensor] = None
    vehicle_orientation: Optional[torch.Tensor] = None
    vehicle_regression: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class PlanningBatch:
    bev_feature: torch.Tensor
    ego_state: torch.Tensor
    future_trajectory: torch.Tensor
    trajectory_mask: torch.Tensor
    driving_command: Optional[torch.Tensor]
    camera_front: Optional[torch.Tensor]
    semantics: Optional[torch.Tensor]
    depth: Optional[torch.Tensor]
    hd_map: Optional[torch.Tensor]
    vehicle_heatmap: Optional[torch.Tensor]
    vehicle_center_mask: Optional[torch.Tensor]
    vehicle_orientation: Optional[torch.Tensor]
    vehicle_regression: Optional[torch.Tensor]
    metadata: Sequence[Dict[str, Any]]


class PlanningDataset(Dataset[PlanningSample]):
    """Dataset that prepares inputs for the Artemis planner."""

    @dataclass(frozen=True)
    class _DataPoint:
        lidar_point_cloud: List[List[int]]
        measurements: Optional[Dict[str, Any]]
        camera_front: Optional[Image.Image]
        semantic_segmentation: Optional[Image.Image]
        depth_path: Optional[Path]
        topdown_image: Optional[Image.Image]
        label_objects: Optional[List[Dict[str, Any]]]
        frame_id: Optional[str]
        route_name: Optional[str]
        town: Optional[str]
        scenario: Optional[str]

    def __init__(
        self,
        config: Union[str, Path, Dict[str, Any], PlanningDatasetConfig],
        transforms: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config, transforms_config = self._load_config_and_transforms(
            config, transforms
        )
        self._lidar_bev_transform = LidarBEVTransform(
            transforms_config.get('lidar_bev')
        )
        self._measurements_transform = MeasurementsTransform()
        self._camera_front_transform = CameraFrontTransform(
            transforms_config.get('camera_front')
        )
        self._waypoint_ego_transform = WaypointEgoTransform()
        self._semantic_transform = (
            SemanticSegmentationTransform(transforms_config.get('semantic'))
            if self.config.include_perception_labels
            else None
        )
        self._depth_transform = (
            DepthTransform(transforms_config.get('depth'))
            if self.config.include_perception_labels
            else None
        )
        self._hd_map_transform = (
            HDMapTransform() if self.config.include_perception_labels else None
        )
        self._vehicle_target_generator = (
            VehicleTargetGenerator() if self.config.include_perception_labels else None
        )
        self._autopilot_dataset_indexer: Optional[Any] = None
        self._autopilot_dataset = None

        if self.config.dataset == 'autopilot':
            self._init_autopilot_dataset()
        else:  # pragma: no cover - defensive
            raise ValueError(f'Unsupported dataset type: {self.config.dataset}')

    def _init_autopilot_dataset(self) -> None:
        modalities = ['lidar', 'measurements', 'rgb']
        if self.config.include_perception_labels:
            modalities.extend(['semantics', 'depth', 'label_raw'])
        self._autopilot_dataset_indexer = autopilot.AutopilotDatasetIndexer(
            include_modalities=tuple(modalities),
            require_all=False,
        )
        self._autopilot_dataset = self._autopilot_dataset_indexer.build(
            split=self.config.split
        )
        if len(self._autopilot_dataset) == 0:
            raise RuntimeError('AutopilotDataset index is empty')
        if self.config.subset is not None:
            n = max(1, int(len(self._autopilot_dataset) * self.config.subset))
            self._autopilot_dataset = self._autopilot_dataset.slice(0, n)

    def __len__(self) -> int:
        if self.config.dataset == 'autopilot':
            return len(self._autopilot_dataset)
        raise ValueError(
            f'Unsupported dataset type: {self.config.dataset}'
        )  # pragma: no cover

    def __getitem__(self, index: int) -> PlanningSample:
        if self.config.dataset == 'autopilot':
            data_point = self._getitem_autopilot(index)
            return self._transform_sample(data_point)
        raise ValueError(
            f'Unsupported dataset type: {self.config.dataset}'
        )  # pragma: no cover

    @staticmethod
    def _resolve_topdown_path(label_path: Path, frame_id: str) -> Optional[Path]:
        topdown_dir = label_path.parent.parent / 'topdown'
        for candidate in (
            topdown_dir / f'encoded_{frame_id}.png',
            topdown_dir / f'{frame_id}.png',
        ):
            if candidate.exists():
                return candidate
        return None

    def _getitem_autopilot(self, index: int) -> '_DataPoint':
        assert self._autopilot_dataset_indexer is not None  # for type checkers
        lidar_pointer = self._autopilot_dataset['lidar'].item(index)
        measurements_pointer = self._autopilot_dataset['measurements'].item(index)
        camera_pointer = self._autopilot_dataset['rgb'].item(index)
        semantics_pointer = (
            self._autopilot_dataset['semantics'].item(index)
            if 'semantics' in self._autopilot_dataset.columns
            else None
        )
        depth_pointer = (
            self._autopilot_dataset['depth'].item(index)
            if 'depth' in self._autopilot_dataset.columns
            else None
        )
        label_pointer = (
            self._autopilot_dataset['label_raw'].item(index)
            if 'label_raw' in self._autopilot_dataset.columns
            else None
        )

        lidar_path = self._autopilot_dataset_indexer.resolve_path(lidar_pointer)
        lidar_point_cloud_data = np.load(lidar_path, allow_pickle=True)
        lidar_points: List[List[int]]
        try:
            lidar_points = lidar_point_cloud_data[1]  # type: ignore[index]
        except Exception:
            lidar_points = lidar_point_cloud_data.tolist()

        measurements: Optional[Dict[str, Any]] = None
        if measurements_pointer is not None:
            measurements_path = self._autopilot_dataset_indexer.resolve_path(
                measurements_pointer
            )
            with open(measurements_path, 'r') as f:
                measurements = json.load(f)

        camera_front: Optional[Image.Image] = None
        if camera_pointer is not None:
            camera_path = self._autopilot_dataset_indexer.resolve_path(camera_pointer)
            camera_front = Image.open(camera_path)

        semantic_image: Optional[Image.Image] = None
        if semantics_pointer is not None:
            semantics_path = self._autopilot_dataset_indexer.resolve_path(
                semantics_pointer
            )
            if semantics_path is not None and Path(semantics_path).exists():
                semantic_image = Image.open(semantics_path)

        depth_path: Optional[Path] = None
        if depth_pointer is not None:
            depth_resolved = self._autopilot_dataset_indexer.resolve_path(
                depth_pointer
            )
            if depth_resolved is not None and Path(depth_resolved).exists():
                depth_path = Path(depth_resolved)

        label_objects: Optional[List[Dict[str, Any]]] = None
        label_path_obj: Optional[Path] = None
        if label_pointer is not None:
            resolved = self._autopilot_dataset_indexer.resolve_path(label_pointer)
            if resolved is not None and Path(resolved).exists():
                label_path_obj = Path(resolved)
                with open(label_path_obj, 'r') as f:
                    label_objects = json.load(f)

        topdown_image: Optional[Image.Image] = None
        if label_path_obj is not None:
            frame_id_str = str(self._autopilot_dataset['frame_id'].item(index)).zfill(4)
            resolved_topdown = self._resolve_topdown_path(label_path_obj, frame_id_str)
            if resolved_topdown is not None and resolved_topdown.exists():
                topdown_image = Image.open(resolved_topdown)

        meta = {
            'frame_id': self._autopilot_dataset['frame_id'].item(index),
            'route_name': self._autopilot_dataset['route_name'].item(index),
            'town': self._autopilot_dataset['town'].item(index),
            'scenario': self._autopilot_dataset['scenario'].item(index),
        }
        return self._DataPoint(
            lidar_point_cloud=lidar_points,
            measurements=measurements,
            camera_front=camera_front,
            semantic_segmentation=semantic_image,
            depth_path=depth_path,
            topdown_image=topdown_image,
            label_objects=label_objects,
            frame_id=meta['frame_id'],
            route_name=meta['route_name'],
            town=meta['town'],
            scenario=meta['scenario'],
        )

    def _transform_sample(self, data_point: '_DataPoint') -> PlanningSample:
        measurements_bundle = self._measurements_transform(data_point.measurements)
        bev_feature = self._lidar_bev_transform(data_point.lidar_point_cloud)
        ego_state = self._build_ego_state(data_point.measurements)
        trajectory, trajectory_mask = self._build_future_trajectory(
            data_point.measurements, measurements_bundle
        )
        driving_command = self._parse_driving_command(data_point.measurements)
        camera_front: Optional[torch.Tensor] = None
        if data_point.camera_front is not None:
            camera_front = self._camera_front_transform(data_point.camera_front)
        semantics = None
        depth = None
        hd_map = None
        vehicle_heatmap = None
        vehicle_center_mask = None
        vehicle_orientation = None
        vehicle_regression = None
        if self.config.include_perception_labels:
            if self._semantic_transform is not None and data_point.semantic_segmentation is not None:
                semantics = self._semantic_transform(data_point.semantic_segmentation)
            if self._depth_transform is not None and data_point.depth_path is not None:
                depth = self._depth_transform(data_point.depth_path)
                if depth.dim() == 2:
                    depth = depth.unsqueeze(0)
            if self._hd_map_transform is not None and data_point.topdown_image is not None:
                hd_map = self._hd_map_transform(data_point.topdown_image)
            if (
                self._vehicle_target_generator is not None
                and data_point.label_objects is not None
            ):
                vehicle_targets = self._vehicle_target_generator(data_point.label_objects)
                vehicle_heatmap = vehicle_targets.heatmap
                vehicle_center_mask = vehicle_targets.center_mask
                vehicle_orientation = vehicle_targets.orientation
                vehicle_regression = vehicle_targets.regression
        metadata = {
            'frame_id': data_point.frame_id,
            'route_name': data_point.route_name,
            'town': data_point.town,
            'scenario': data_point.scenario,
        }
        ego_pose = measurements_bundle.ego_location
        if ego_pose is not None:
            metadata['ego_pose'] = {'x': float(ego_pose[0]), 'y': float(ego_pose[1])}
            if measurements_bundle.rotation is not None:
                metadata['ego_pose']['theta'] = float(measurements_bundle.rotation[0])
        if measurements_bundle.goal_location is not None:
            metadata['goal_location'] = [
                float(val) for val in measurements_bundle.goal_location
            ]
        return PlanningSample(
            bev_feature=bev_feature,
            ego_state=ego_state,
            future_trajectory=trajectory,
            trajectory_mask=trajectory_mask,
            driving_command=driving_command,
            camera_front=camera_front,
            semantics=semantics,
            depth=depth,
            hd_map=hd_map,
            vehicle_heatmap=vehicle_heatmap,
            vehicle_center_mask=vehicle_center_mask,
            vehicle_orientation=vehicle_orientation,
            vehicle_regression=vehicle_regression,
            metadata=metadata,
        )

    def _build_future_trajectory(
        self,
        measurements: Optional[Dict[str, Any]],
        bundle: Optional[MeasurementsTensorBundle] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if bundle is None:
            bundle = self._measurements_transform(measurements)
        horizon = self.config.horizon
        waypoints_world = bundle.waypoint_horizon
        if waypoints_world is None or waypoints_world.numel() == 0:
            padded = torch.zeros((horizon, 3), dtype=torch.float32)
            mask = torch.zeros(horizon, dtype=torch.bool)
            return padded, mask

        ego_waypoints = self._waypoint_ego_transform(
            waypoints_world, bundle.ego_location, bundle.rotation
        )
        raw_traj = ego_waypoints if ego_waypoints is not None else waypoints_world
        if raw_traj.shape[0] >= horizon:
            trimmed = raw_traj[:horizon]
            mask = torch.ones(horizon, dtype=torch.bool)
            return trimmed, mask
        pad_length = horizon - raw_traj.shape[0]
        padding = torch.zeros((pad_length, raw_traj.shape[1]), dtype=torch.float32)
        padded = torch.cat([raw_traj, padding], dim=0)
        mask = torch.zeros(horizon, dtype=torch.bool)
        mask[: raw_traj.shape[0]] = True
        return padded, mask

    def _build_ego_state(self, measurements: Optional[Dict[str, Any]]) -> torch.Tensor:
        if measurements is None:
            return torch.zeros(8, dtype=torch.float32)

        def _extract_from_control(key: str, default: float = 0.0) -> float:
            control = measurements.get('control', {})
            if not isinstance(control, dict):
                return float(measurements.get(key, default) or default)
            return float(control.get(key, measurements.get(key, default)) or default)

        steer = _extract_from_control('steer', 0.0)
        throttle = _extract_from_control('throttle', 0.0)
        brake = _extract_from_control('brake', 0.0)
        reverse = _extract_from_control('reverse', 0.0)
        hand_brake = _extract_from_control('hand_brake', 0.0)
        speed = float(measurements.get('speed', 0.0) or 0.0)
        accel_x = float(measurements.get('acceleration_x', 0.0) or 0.0)
        accel_y = float(measurements.get('acceleration_y', 0.0) or 0.0)

        return torch.tensor(
            [steer, throttle, brake, reverse, hand_brake, speed, accel_x, accel_y],
            dtype=torch.float32,
        )

    def _parse_driving_command(
        self, measurements: Optional[Dict[str, Any]]
    ) -> Optional[int]:
        if not measurements:
            return None
        raw_command = (
            measurements.get('command')
            or measurements.get('command_input')
            or measurements.get('high_level_command')
        )
        if raw_command is None:
            return None
        if isinstance(raw_command, (int, float)):
            return int(raw_command)
        text = str(raw_command).strip().lower()
        command_map = {
            'left': 0,
            'right': 1,
            'straight': 2,
            'forward': 2,
            'lane_follow': 3,
            'keep_lane': 3,
        }
        return command_map.get(text)

    @staticmethod
    def _load_config_and_transforms(
        config: Union[str, Path, Dict[str, Any], PlanningDatasetConfig],
        overrides: Optional[Dict[str, Any]],
    ) -> Tuple[PlanningDatasetConfig, Dict[str, Any]]:
        if isinstance(config, PlanningDatasetConfig):
            return config, overrides or {}
        payload: Dict[str, Any]
        if isinstance(config, (str, Path)):
            config_path = Path(config)
            if not config_path.exists():
                raise FileNotFoundError(f'Planning dataset config not found: {config}')
            with open(config_path, 'r') as f:
                payload = yaml.safe_load(f) or {}
        elif isinstance(config, dict):
            payload = config
        else:  # pragma: no cover - defensive
            raise TypeError(
                'config must be a path, dict, or PlanningDatasetConfig instance'
            )

        planning_section = payload.get('planning') or payload
        data_section = planning_section.get('data', planning_section)
        transforms_section = planning_section.get('transforms', {})
        if overrides:
            transforms_section = {**transforms_section, **overrides}
        data_config = PlanningDatasetConfig.model_validate(data_section)
        return data_config, transforms_section


def collate_planning_batch(samples: Sequence[PlanningSample]) -> PlanningBatch:
    if len(samples) == 0:
        raise ValueError('Cannot collate an empty batch')
    bev_feature = torch.stack([s.bev_feature for s in samples], dim=0)
    ego_state = torch.stack([s.ego_state for s in samples], dim=0)
    future_trajectory = torch.stack([s.future_trajectory for s in samples], dim=0)
    trajectory_mask = torch.stack([s.trajectory_mask for s in samples], dim=0)

    commands: List[Optional[int]] = [s.driving_command for s in samples]
    if any(cmd is not None for cmd in commands):
        driving_command = torch.tensor(
            [cmd if cmd is not None else -1 for cmd in commands], dtype=torch.long
        )
    else:
        driving_command = None

    camera_tensors: List[Optional[torch.Tensor]] = [s.camera_front for s in samples]
    camera_front: Optional[torch.Tensor]
    if any(t is not None for t in camera_tensors):
        if not all(t is not None for t in camera_tensors):
            raise ValueError('camera_front missing for some samples in the batch')
        camera_front = torch.stack([t for t in camera_tensors if t is not None], dim=0)
    else:
        camera_front = None

    def _stack_optional(attr: str) -> Optional[torch.Tensor]:
        values = [getattr(s, attr) for s in samples]
        if all(v is None for v in values):
            return None
        if not all(v is not None for v in values):
            return None
        return torch.stack([v for v in values if v is not None], dim=0)

    semantics = _stack_optional('semantics')
    depth = _stack_optional('depth')
    hd_map = _stack_optional('hd_map')
    vehicle_heatmap = _stack_optional('vehicle_heatmap')
    vehicle_center_mask = _stack_optional('vehicle_center_mask')
    vehicle_orientation = _stack_optional('vehicle_orientation')
    vehicle_regression = _stack_optional('vehicle_regression')

    metadata = [s.metadata for s in samples]
    return PlanningBatch(
        bev_feature=bev_feature,
        ego_state=ego_state,
        future_trajectory=future_trajectory,
        trajectory_mask=trajectory_mask,
        driving_command=driving_command,
        camera_front=camera_front,
        semantics=semantics,
        depth=depth,
        hd_map=hd_map,
        vehicle_heatmap=vehicle_heatmap,
        vehicle_center_mask=vehicle_center_mask,
        vehicle_orientation=vehicle_orientation,
        vehicle_regression=vehicle_regression,
        metadata=metadata,
    )


__all__ = [
    'PlanningBatch',
    'PlanningDataset',
    'PlanningDatasetConfig',
    'PlanningSample',
    'collate_planning_batch',
]

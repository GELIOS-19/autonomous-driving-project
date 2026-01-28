################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch


@dataclass(frozen=True)
class MeasurementsTensorBundle:
    waypoint_horizon: Optional[torch.Tensor]
    velocity: Optional[torch.Tensor]
    ego_location: Optional[torch.Tensor]
    rotation: Optional[torch.Tensor]
    goal_location: Optional[torch.Tensor]


class MeasurementsTransform:
    def __call__(
        self, measurements: Optional[Dict[str, Any]]
    ) -> MeasurementsTensorBundle:
        if not measurements:
            return MeasurementsTensorBundle(None, None, None, None, None)
        return MeasurementsTensorBundle(
            waypoint_horizon=self._parse_waypoints(measurements),
            velocity=self._parse_velocity(measurements),
            ego_location=self._parse_ego_location(measurements),
            rotation=self._parse_rotation(measurements),
            goal_location=self._parse_goal_location(measurements),
        )

    def _parse_waypoints(self, measurements: Dict[str, Any]) -> Optional[torch.Tensor]:
        waypoints = measurements.get('waypoints', [])
        if not isinstance(waypoints, list) or len(waypoints) == 0:
            return None
        try:
            # Nx3 tensor: (x, y, theta) in world coordinates
            return torch.tensor(waypoints, dtype=torch.float32)
        except Exception:
            return None

    def _parse_velocity(self, measurements: Dict[str, Any]) -> Optional[torch.Tensor]:
        try:
            speed = measurements.get('speed', 0.0)
            return torch.tensor(float(speed), dtype=torch.float32)
        except Exception:
            return None

    def _parse_ego_location(
        self, measurements: Dict[str, Any]
    ) -> Optional[torch.Tensor]:
        x = measurements.get('x')
        y = measurements.get('y')
        if x is None or y is None:
            return None
        try:
            return torch.tensor([float(x), float(y)], dtype=torch.float32)
        except Exception:
            return None

    def _parse_rotation(self, measurements: Dict[str, Any]) -> Optional[torch.Tensor]:
        rotation_value = measurements.get('theta')
        if rotation_value is None:
            return None
        try:
            return torch.tensor([float(rotation_value)], dtype=torch.float32)
        except Exception:
            return None

    def _parse_goal_location(
        self, measurements: Dict[str, Any]
    ) -> Optional[torch.Tensor]:
        goal_x = measurements.get('x_command')
        goal_y = measurements.get('y_command')
        if goal_x is None or goal_y is None:
            return None
        try:
            return torch.tensor([float(goal_x), float(goal_y)], dtype=torch.float32)
        except Exception:
            return None


__all__ = ['MeasurementsTransform', 'MeasurementsTensorBundle']

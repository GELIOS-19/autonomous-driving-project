################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import math
from typing import Optional

import torch


class WaypointEgoTransform:
    """Convert world-frame waypoints into ego-relative coordinates."""

    def __call__(
        self,
        waypoints_world: Optional[torch.Tensor],
        ego_location: Optional[torch.Tensor],
        rotation: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if waypoints_world is None:
            return None
        if ego_location is None or rotation is None:
            # Without pose, leave as-is.
            return waypoints_world
        if waypoints_world.ndim != 2 or waypoints_world.shape[1] < 2:
            raise ValueError('Waypoints must have shape (N, >=2)')

        ego_x = float(ego_location[0])
        ego_y = float(ego_location[1])
        ego_theta = float(rotation[0])

        # Step 1: Translate waypoints to ego-centered coordinates
        translated = waypoints_world.clone()
        translated[:, 0] = translated[:, 0] - ego_x
        translated[:, 1] = translated[:, 1] - ego_y

        # Step 2: Rotate into ego frame (negative angle for world-to-ego transform)
        c, s = math.cos(-ego_theta), math.sin(-ego_theta)
        rot_x = c * translated[:, 0] - s * translated[:, 1]
        rot_y = s * translated[:, 0] + c * translated[:, 1]

        # Create result tensor instead of cloning again
        rotated = waypoints_world.clone()
        rotated[:, 0] = rot_x
        rotated[:, 1] = rot_y

        # Step 3: If column 2 contains heading angles, transform them too
        if waypoints_world.shape[1] >= 3:
            # Heading angles should also be rotated by -ego_theta
            rotated[:, 2] = waypoints_world[:, 2] - ego_theta

            # Normalize angles to [-pi, pi] range
            rotated[:, 2] = torch.atan2(
                torch.sin(rotated[:, 2]), torch.cos(rotated[:, 2])
            )

        return rotated


__all__ = ['WaypointEgoTransform']

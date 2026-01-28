################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def render_waypoints(
    predicted: np.ndarray,
    target: Optional[np.ndarray] = None,
    *,
    title: str = 'Waypoints',
    save_path: Optional[Path] = None,
    frame: str = 'ego',
    ego_pose: Optional[dict] = None,
    driver_view: bool = True,
) -> plt.Figure:
    """Render waypoints; returns a matplotlib Figure. Save only if save_path is set."""
    if frame not in {'ego', 'world'}:
        raise ValueError('frame must be one of {"ego", "world"}')
    pred = np.asarray(predicted)
    tgt = np.asarray(target) if target is not None else None
    if frame == 'world':
        pred = _to_ego_frame(pred, ego_pose)
        tgt = _to_ego_frame(tgt, ego_pose) if tgt is not None else None
    if driver_view:
        pred = _to_driver_view(pred)
        tgt = _to_driver_view(tgt) if tgt is not None else None

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_title(f'{title} ({frame} frame{" - driver view" if driver_view else ""})')
    ax.set_xlabel('lateral (m)')
    ax.set_ylabel('forward (m)')
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.scatter(0.0, 0.0, marker='x', color='black', label='ego (0,0)')
    ax.plot(pred[:, 0], pred[:, 1], '-o', label='pred', color='tab:blue')
    if tgt is not None:
        ax.plot(tgt[:, 0], tgt[:, 1], '-o', label='target', color='tab:orange')
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig


def _to_ego_frame(points: np.ndarray, ego_pose: Optional[dict]) -> np.ndarray:
    if points is None or ego_pose is None:
        return points
    if points.ndim != 2 or points.shape[1] < 2:
        return points
    x0 = float(ego_pose.get('x', 0.0))
    y0 = float(ego_pose.get('y', 0.0))
    theta = float(ego_pose.get('theta', 0.0))
    translated = points.copy()
    translated[:, 0] = translated[:, 0] - x0
    translated[:, 1] = translated[:, 1] - y0
    c, s = np.cos(-theta), np.sin(-theta)
    rot_x = c * translated[:, 0] - s * translated[:, 1]
    rot_y = s * translated[:, 0] + c * translated[:, 1]
    rotated = translated.copy()
    rotated[:, 0] = rot_x
    rotated[:, 1] = rot_y
    return rotated


def _to_driver_view(points: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Swap axes so x = lateral (left -, right +), y = forward (driver view)."""
    if points is None:
        return None
    if points.ndim != 2 or points.shape[1] < 2:
        return points
    swapped = points.copy()
    swapped[:, 0], swapped[:, 1] = points[:, 1], points[:, 0]
    return swapped


def render_trajectory_horizons(
    predicted: np.ndarray,
    target: Optional[np.ndarray] = None,
    *,
    target_mask: Optional[np.ndarray] = None,
    history: Optional[np.ndarray] = None,
    ego_pose: Optional[dict] = None,
    frame: str = 'ego',
    title: str = 'Pred vs Target',
    save_path: Optional[Path] = None,
    driver_view: bool = True,
) -> plt.Figure:
    """
    Render predicted vs target horizon trajectories.
    Returns a matplotlib Figure; saves only if save_path is provided.
    """
    if frame not in {'ego', 'world'}:
        raise ValueError('frame must be one of {"ego", "world"}')

    pred = np.asarray(predicted)
    tgt = np.asarray(target) if target is not None else None
    hist = np.asarray(history) if history is not None else None

    if frame == 'world':
        tgt = _to_ego_frame(tgt, ego_pose) if tgt is not None else None
        hist = _to_ego_frame(hist, ego_pose) if hist is not None else None
        pred = _to_ego_frame(pred, ego_pose) if pred is not None else None

    if driver_view:
        pred = _to_driver_view(pred)
        tgt = _to_driver_view(tgt) if tgt is not None else None
        hist = _to_driver_view(hist) if hist is not None else None

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_title(f'{title} ({frame} frame{" - driver view" if driver_view else ""})')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.scatter(0.0, 0.0, marker='x', color='black', label='ego (0,0)')
    ax.arrow(
        0.0,
        0.0,
        1.5,
        0.0,
        head_width=0.4,
        head_length=0.3,
        fc='black',
        ec='black',
        length_includes_head=True,
    )

    if hist is not None and hist.size > 0:
        ax.plot(
            hist[:, 0],
            hist[:, 1],
            '-o',
            label=f'history ({hist.shape[0]})',
            color='tab:gray',
        )

    if pred is not None and pred.size > 0:
        ax.plot(
            pred[:, 0],
            pred[:, 1],
            '-o',
            label=f'pred future ({pred.shape[0]})',
            color='tab:blue',
        )

    actual_len = 0
    if tgt is not None and tgt.size > 0:
        if target_mask is not None:
            valid = int(np.clip(target_mask.astype(int).sum(), 0, tgt.shape[0]))
            actual_len = valid
        else:
            actual_len = tgt.shape[0]
        if actual_len > 0:
            ax.plot(
                tgt[:actual_len, 0],
                tgt[:actual_len, 1],
                '-o',
                label=f'target future ({actual_len})',
                color='tab:orange',
            )
        if actual_len < tgt.shape[0]:
            ax.plot(
                tgt[actual_len:, 0],
                tgt[actual_len:, 1],
                '--o',
                label=f'target padded ({tgt.shape[0] - actual_len})',
                color='tab:orange',
                alpha=0.5,
            )

    ax.legend()
    horizon_lines = [
        f'history: {hist.shape[0] if hist is not None else 0}',
        f'pred horizon: {pred.shape[0] if pred is not None else 0}',
        f'actual future horizon: {actual_len}',
    ]
    ax.text(
        0.02,
        0.98,
        '\n'.join(horizon_lines),
        transform=ax.transAxes,
        verticalalignment='top',
        fontsize=8,
        bbox={'facecolor': 'white', 'alpha': 0.8, 'edgecolor': 'none'},
    )
    all_points = [
        arr[:, :2]
        for arr in (pred, tgt, hist)
        if arr is not None and arr.size > 0
    ]
    if all_points:
        stacked = np.concatenate(all_points, axis=0)
        max_radius = float(np.linalg.norm(stacked, axis=1).max())
        limit = max(5.0, max_radius * 1.2)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig


def render_bev(bev_tensor: np.ndarray, title: str = 'Lidar BEV (channel 0)') -> plt.Figure:
    """Render the first BEV channel for quick inspection; returns a Figure."""
    bev_np = np.asarray(bev_tensor)
    if bev_np.ndim == 3:
        bev_np = bev_np[0]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.set_title(title)
    im = ax.imshow(bev_np, cmap='magma')
    ax.axis('off')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def render_camera(camera_tensor: np.ndarray, title: str = 'CameraFront (normalized)') -> plt.Figure:
    """Render a camera tensor (C,H,W) normalized to 0-1; returns a Figure."""
    img_np = np.asarray(camera_tensor)
    if img_np.ndim == 3:
        img_np = np.transpose(img_np, (1, 2, 0))
    img_vis = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.set_title(title)
    ax.imshow(img_vis)
    ax.axis('off')
    fig.tight_layout()
    return fig


__all__ = [
    'render_waypoints',
    'render_trajectory_horizons',
    'render_bev',
    'render_camera',
]

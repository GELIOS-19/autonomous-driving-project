################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from matplotlib.figure import Figure


def find_project_root() -> Path:
    start_dir: Path = Path(__file__).resolve().parent
    current_dir: Path = start_dir
    while True:
        marker_found: bool = (current_dir / 'ROOT').exists()
        if marker_found:
            root_str: str = str(current_dir)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            return current_dir
        if current_dir.parent == current_dir:
            raise RuntimeError('Could not find project root')
        current_dir = current_dir.parent


PROJECT_ROOT = find_project_root()

# ruff: noqa: E402
from planning.analysis.config import PlanningAnalysisConfig, resolve_checkpoint_path
from planning.analysis.visuals import (
    render_bev,
    render_camera,
    render_trajectory_horizons,
)
from planning.models import ArtemisConfig, ArtemisPlanner
from planning.models.training.data import (
    build_planning_dataloader,
    move_batch_to_device,
)
from planning.models.training.losses import planning_total_loss


@dataclass(frozen=True)
class BatchResult:
    loss: float
    nll: float
    traj: float
    image_path: Optional[Path]


@dataclass(frozen=True)
class AnalysisVisuals:
    trajectory_fig: Optional[Figure]
    bev_fig: Optional[Figure]
    camera_fig: Optional[Figure]


def _load_model(cfg: PlanningAnalysisConfig, device: torch.device) -> ArtemisPlanner:
    model = ArtemisPlanner(ArtemisConfig()).to(device)
    ckpt_path = resolve_checkpoint_path(cfg)
    if ckpt_path is not None:
        state = torch.load(ckpt_path, map_location='cpu')
        model.load_state_dict(state.get('model_state_dict', state), strict=False)
        print(f'[analysis] Loaded checkpoint: {ckpt_path}')
    else:
        print('[analysis] No checkpoint provided; using randomly initialized model.')
    model.eval()
    return model


def run_analysis(
    cfg: Optional[PlanningAnalysisConfig] = None,
    *,
    save_visuals: bool = False,
    return_visuals: bool = False,
) -> Union[Dict[str, float], Tuple[Dict[str, float], AnalysisVisuals]]:
    """
    Run analysis over a small slice of the dataset.

    Args:
        cfg: PlanningAnalysisConfig.
        save_visuals: If True, save the first trajectory visualization to disk.
        return_visuals: If True, also return matplotlib Figures (trajectory, bev, rgb).
    """
    cfg = cfg or PlanningAnalysisConfig()
    device = torch.device(cfg.device)

    dataloader = build_planning_dataloader(
        cfg.dataset_config_path,
        loader_config=None,
        distributed=False,
        rank=0,
        world_size=1,
        device=device,
    ).dataloader

    model = _load_model(cfg, device)
    results: List[BatchResult] = []
    total_seen = 0
    visuals = AnalysisVisuals(None, None, None)
    first_visual_path: Optional[Path] = None

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= cfg.num_batches:
                break
            batch = move_batch_to_device(batch, device)
            target = batch.future_trajectory
            mask = batch.trajectory_mask
            num_steps = target.shape[1]
            output = model(
                bev_feature=batch.bev_feature,
                ego_state=batch.ego_state,
                target_trajectory=target,
                num_steps=num_steps,
            )
            loss, metrics = planning_total_loss(output, target, mask, cfg.loss_weights)
            if batch_idx == 0:
                pred_np = output.samples[0].detach().cpu().numpy()
                tgt_np = target[0].detach().cpu().numpy()
                tgt_mask = mask[0].detach().cpu().numpy()
                meta = batch.metadata[0] if hasattr(batch, 'metadata') else {}
                ego_pose = meta.get('ego_pose') if isinstance(meta, dict) else None
                save_path = (
                    Path(cfg.output_dir) / 'visuals' / 'sample0.png'
                    if save_visuals
                    else None
                )
                traj_fig = render_trajectory_horizons(
                    predicted=pred_np,
                    target=tgt_np,
                    target_mask=tgt_mask,
                    history=None,
                    ego_pose=ego_pose,
                    frame=cfg.viz_frame,
                    title='Pred vs Target',
                    save_path=save_path,
                )
                bev_fig = None
                camera_fig = None
                if hasattr(batch, 'bev_feature'):
                    bev_sample = batch.bev_feature[0].detach().cpu().numpy()
                    bev_fig = render_bev(bev_sample)
                camera = getattr(batch, 'camera_front', None)
                if camera is not None:
                    camera_fig = render_camera(camera[0].detach().cpu().numpy())
                visuals = AnalysisVisuals(traj_fig, bev_fig, camera_fig)
                first_visual_path = save_path
            results.append(
                BatchResult(
                    loss=float(loss.detach()),
                    nll=float(metrics.get('nll', 0.0)),
                    traj=float(metrics.get('traj', 0.0)),
                    image_path=first_visual_path,
                )
            )
            total_seen += target.shape[0]
            if cfg.max_samples is not None and total_seen >= cfg.max_samples:
                break

    summary = {
        'mean_loss': float(sum(r.loss for r in results) / max(1, len(results))),
        'mean_nll': float(sum(r.nll for r in results) / max(1, len(results))),
        'mean_traj': float(sum(r.traj for r in results) / max(1, len(results))),
        'num_batches': len(results),
        'num_samples': total_seen,
        'visual_path': str(results[0].image_path)
        if results and results[0].image_path
        else '',
    }

    if save_visuals:
        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return (summary, visuals) if return_visuals else summary


__all__ = ['PlanningAnalysisConfig', 'run_analysis']

################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

from planning.models.artemis import ArtemisOutput
from planning.models.training.config import LossWeightsConfig


def planning_nll_loss(
    output: ArtemisOutput, target: torch.Tensor, mask: torch.Tensor
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Gaussian negative log-likelihood averaged over valid trajectory points."""
    if target.shape != output.means.shape:
        raise ValueError('Target trajectory shape must match predicted means.')
    if mask.shape[:2] != target.shape[:2]:
        raise ValueError('Trajectory mask must align with target trajectory.')

    means = torch.nan_to_num(output.means, nan=0.0, posinf=0.0, neginf=0.0)
    log_stds = torch.nan_to_num(
        output.log_stds, nan=0.0, posinf=5.0, neginf=-5.0
    )
    target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)

    # mask: (batch, horizon) -> (batch, horizon, 1)
    mask_expanded = mask.unsqueeze(-1).to(
        dtype=means.dtype, device=means.device
    )
    var = torch.exp(log_stds * 2.0).clamp(min=1e-6, max=1e6)
    diff_sq = (target - means) ** 2
    nll_per_dim = 0.5 * (diff_sq / var + math.log(2 * math.pi)) + log_stds
    nll_per_dim = torch.nan_to_num(nll_per_dim, nan=0.0, posinf=1e6, neginf=1e6)
    masked_nll = nll_per_dim * mask_expanded

    valid_points = mask_expanded.sum().clamp_min(1.0)
    loss = masked_nll.sum() / valid_points

    metrics = {
        'nll': float(loss.detach()),
        'valid_points': float(valid_points.detach()),
    }
    return loss, metrics


def planning_l1_loss(
    output: ArtemisOutput, target: torch.Tensor, mask: torch.Tensor
) -> Tuple[torch.Tensor, Dict[str, float]]:
    if target.shape != output.means.shape:
        raise ValueError('Target trajectory shape must match predicted means.')
    mask_expanded = mask.unsqueeze(-1).to(
        dtype=output.means.dtype, device=output.means.device
    )
    l1 = torch.abs(
        torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        - torch.nan_to_num(output.means, nan=0.0, posinf=0.0, neginf=0.0)
    )
    l1 = torch.nan_to_num(l1, nan=0.0, posinf=1e6, neginf=1e6) * mask_expanded
    valid_points = mask_expanded.sum().clamp_min(1.0)
    loss = l1.sum() / valid_points
    metrics = {
        'traj': float(loss.detach()),
        'valid_points': float(valid_points.detach()),
    }
    return loss, metrics


def planning_smoothness_loss(
    output: ArtemisOutput, target: torch.Tensor, mask: torch.Tensor
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Encourage smooth, target-consistent deltas between consecutive trajectory points.
    """
    if target.shape != output.means.shape:
        raise ValueError('Target trajectory shape must match predicted means.')
    if output.means.shape[1] < 2:
        zero = torch.tensor(0.0, device=output.means.device, dtype=output.means.dtype)
        return zero, {'smooth': 0.0}

    pred_deltas = output.means[:, 1:, :] - output.means[:, :-1, :]
    target_deltas = target[:, 1:, :] - target[:, :-1, :]
    valid_pairs = (mask[:, 1:] & mask[:, :-1]).unsqueeze(-1).to(
        dtype=output.means.dtype, device=output.means.device
    )
    l1_delta = torch.abs(
        torch.nan_to_num(pred_deltas, nan=0.0, posinf=0.0, neginf=0.0)
        - torch.nan_to_num(target_deltas, nan=0.0, posinf=0.0, neginf=0.0)
    )
    l1_delta = torch.nan_to_num(l1_delta, nan=0.0, posinf=1e6, neginf=1e6)
    masked = l1_delta * valid_pairs
    valid_pairs_count = valid_pairs.sum().clamp_min(1.0)
    loss = masked.sum() / valid_pairs_count
    return loss, {'smooth': float(loss.detach()), 'valid_pairs': float(valid_pairs_count.detach())}


def planning_total_loss(
    output: ArtemisOutput,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: LossWeightsConfig,
    perception_losses: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    nll_loss, nll_metrics = planning_nll_loss(output, target, mask)
    traj_loss, traj_metrics = planning_l1_loss(output, target, mask)
    smooth_loss, smooth_metrics = planning_smoothness_loss(output, target, mask)

    perception_loss_value = torch.tensor(0.0, device=output.means.device)
    perception_metrics: Dict[str, float] = {}
    if perception_losses:
        for name, tensor in perception_losses.items():
            if tensor is None:
                continue
            weight = getattr(weights, name, 1.0)
            perception_loss_value = perception_loss_value + float(weight) * tensor
            perception_metrics[name] = float(tensor.detach())

    total = (
        weights.nll * nll_loss
        + weights.traj * traj_loss
        + weights.smooth * smooth_loss
        + perception_loss_value
    )
    metrics = {
        'loss': float(total.detach()),
        'nll': nll_metrics['nll'],
        'traj': traj_metrics['traj'],
        'smooth': smooth_metrics['smooth'],
    }
    metrics.update(perception_metrics)
    return total, metrics


__all__ = ['planning_nll_loss', 'planning_l1_loss', 'planning_smoothness_loss', 'planning_total_loss']

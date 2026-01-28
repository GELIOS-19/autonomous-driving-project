################################################################################
# Authors: Jack Warren, Arjun Sheshadri
################################################################################

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Sequence, Tuple

import torch
import torch.nn.functional as F

if TYPE_CHECKING:  # pragma: no cover - avoid circular imports
    from perception.models.decoders import (
        CenterNetDecoder,
        DepthDecoder,
        HDMapDecoder,
        SemanticSegmentationDecoder,
    )
    from perception.models.train import AuxiliaryTrainingConfig
    from perception.models.transfuser import TransFuser


FPN_LEVEL_TO_INDEX: Dict[str, int] = {'p2': 0, 'p3': 1, 'p4': 2, 'p5': 3}


@dataclass
class AuxiliaryPredictions:
    segmentation: torch.Tensor
    depth: torch.Tensor
    hd_map: torch.Tensor
    vehicle_heatmap: torch.Tensor
    vehicle_orientation: torch.Tensor
    vehicle_regression: torch.Tensor


def select_decoder_input(
    fpn_pyramid: Sequence[torch.Tensor], level: str
) -> torch.Tensor:
    if level not in FPN_LEVEL_TO_INDEX:
        raise ValueError(f'Invalid decoder input level: {level}')
    return fpn_pyramid[FPN_LEVEL_TO_INDEX[level]]


def resize_predictions_to_targets(
    preds: AuxiliaryPredictions, batch: Dict[str, torch.Tensor]
) -> AuxiliaryPredictions:
    target_hw = batch['semantics'].shape[-2:]
    depth_hw = batch['depth'].shape[-2:]
    hd_map_hw = batch['hd_map'].shape[-2:]
    vehicle_hw = batch['vehicle_heatmap'].shape[-2:]

    seg_logits = F.interpolate(
        preds.segmentation, size=target_hw, mode='bilinear', align_corners=False
    )
    depth_pred = F.interpolate(
        preds.depth, size=depth_hw, mode='bilinear', align_corners=False
    )
    hd_map_logits = F.interpolate(
        preds.hd_map, size=hd_map_hw, mode='bilinear', align_corners=False
    )
    vehicle_heatmap = F.interpolate(
        preds.vehicle_heatmap, size=vehicle_hw, mode='bilinear', align_corners=False
    )
    vehicle_orientation = F.interpolate(
        preds.vehicle_orientation, size=vehicle_hw, mode='bilinear', align_corners=False
    )
    vehicle_regression = F.interpolate(
        preds.vehicle_regression, size=vehicle_hw, mode='bilinear', align_corners=False
    )

    return AuxiliaryPredictions(
        segmentation=seg_logits,
        depth=depth_pred,
        hd_map=hd_map_logits,
        vehicle_heatmap=vehicle_heatmap,
        vehicle_orientation=vehicle_orientation,
        vehicle_regression=vehicle_regression,
    )


def _heatmap_focal_loss(
    logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0
) -> torch.Tensor:
    pred = torch.clamp(torch.sigmoid(logits), min=1e-4, max=1 - 1e-4)
    pos_inds = target.eq(1).float()
    neg_inds = target.lt(1).float()
    neg_weights = torch.pow(1 - target, beta)

    pos_loss = -torch.log(pred) * torch.pow(1 - pred, alpha) * pos_inds
    neg_loss = -torch.log(1 - pred) * torch.pow(pred, alpha) * neg_weights * neg_inds

    num_pos = pos_inds.sum()
    if num_pos == 0:
        return neg_loss.sum()
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def _masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    ignore_index: int = -1,
) -> torch.Tensor:
    valid = mask & (targets != ignore_index)
    if not torch.any(valid):
        return torch.zeros((), device=logits.device)
    logits = logits.permute(0, 2, 3, 1)[valid]
    target_vals = targets[valid]
    return F.cross_entropy(logits, target_vals)


def _masked_l1(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    expanded_mask = mask.unsqueeze(1).expand_as(prediction)
    valid = expanded_mask
    if not torch.any(valid):
        return torch.zeros((), device=prediction.device)
    loss = torch.abs(prediction - target)
    return loss[valid].mean()


def _multiclass_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    num_classes: int,
    ignore_index: int,
    smooth: float,
) -> torch.Tensor:
    with torch.no_grad():
        clipped = targets.clamp(min=0, max=num_classes - 1)
    mask = targets != ignore_index
    if not mask.any():
        return logits.new_zeros(())
    probs = torch.softmax(logits, dim=1)
    mask = mask.unsqueeze(1)
    probs = probs * mask
    one_hot = (
        torch.nn.functional.one_hot(clipped, num_classes=num_classes)
        .permute(0, 3, 1, 2)
        .float()
    )
    one_hot = one_hot * mask
    intersection = (probs * one_hot).sum(dim=(0, 2, 3))
    union = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    dice = 1 - (2 * intersection + smooth) / (union + smooth)
    return dice.mean()


def compute_auxiliary_losses(
    preds: AuxiliaryPredictions,
    batch: Dict[str, torch.Tensor],
    config: 'AuxiliaryTrainingConfig',
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    semantics = batch['semantics'].long()
    ignore_index = config.decoders.segmentation_ignore_index
    num_classes = config.decoders.segmentation_num_classes
    invalid_mask = (semantics < 0) | (semantics >= num_classes)
    if invalid_mask.any():
        semantics = semantics.clone()
        semantics[invalid_mask] = ignore_index
    depth_target = batch['depth']
    hd_map_target = batch['hd_map'].long()
    vehicle_heatmap_target = batch['vehicle_heatmap']
    vehicle_center_mask = batch['vehicle_center_mask'].bool()
    vehicle_orientation_target = batch['vehicle_orientation'].long()
    vehicle_regression_target = batch['vehicle_regression']

    label_smoothing = getattr(config.losses, 'segmentation_label_smoothing', 0.0)
    ce_kwargs = {}
    if label_smoothing > 0:
        ce_kwargs['label_smoothing'] = label_smoothing
    seg_ce_loss = F.cross_entropy(
        preds.segmentation, semantics, ignore_index=ignore_index, **ce_kwargs
    )
    dice_weight = max(getattr(config.losses, 'segmentation_dice_weight', 0.0), 0.0)
    if dice_weight > 0:
        dice_loss = _multiclass_dice_loss(
            preds.segmentation,
            semantics,
            num_classes=num_classes,
            ignore_index=ignore_index,
            smooth=1e-4,
        )
        seg_loss = seg_ce_loss + dice_weight * dice_loss
    else:
        seg_loss = seg_ce_loss
    depth_loss = F.l1_loss(preds.depth, depth_target)
    hd_map_loss = F.cross_entropy(preds.hd_map, hd_map_target)
    heatmap_loss = _heatmap_focal_loss(preds.vehicle_heatmap, vehicle_heatmap_target)
    orientation_loss = _masked_cross_entropy(
        preds.vehicle_orientation, vehicle_orientation_target, vehicle_center_mask
    )
    regression_loss = _masked_l1(
        preds.vehicle_regression, vehicle_regression_target, vehicle_center_mask
    )

    total_loss = (
        (config.losses.segmentation * seg_loss)
        + (config.losses.depth * depth_loss)
        + (config.losses.hd_map * hd_map_loss)
        + (config.losses.vehicle_heatmap * heatmap_loss)
        + (config.losses.vehicle_orientation * orientation_loss)
        + (config.losses.vehicle_regression * regression_loss)
    )
    return total_loss, {
        'segmentation': seg_loss,
        'depth': depth_loss,
        'hd_map': hd_map_loss,
        'vehicle_heatmap': heatmap_loss,
        'vehicle_orientation': orientation_loss,
        'vehicle_regression': regression_loss,
    }


def forward_auxiliary_predictions(
    model: 'TransFuser',
    seg_decoder: 'SemanticSegmentationDecoder',
    depth_decoder: 'DepthDecoder',
    hd_map_decoder: 'HDMapDecoder',
    vehicle_decoder: 'CenterNetDecoder',
    batch: Dict[str, torch.Tensor],
    config: 'AuxiliaryTrainingConfig',
) -> AuxiliaryPredictions:
    velocity = batch.get('velocity')
    if velocity is None:
        velocity = torch.zeros(
            batch['camera_front'].shape[0], device=batch['camera_front'].device
        )
    else:
        velocity = velocity.squeeze(-1)

    fpn_pyramid, _, _ = model(
        image_rgb=batch['camera_front'], lidar_bev=batch['lidar_bev'], velocity=velocity
    )
    decoder_input = select_decoder_input(
        fpn_pyramid, config.decoders.decoder_input_level
    )
    seg_logits = seg_decoder(decoder_input)
    depth_pred = depth_decoder(decoder_input)
    hd_map_logits = hd_map_decoder(decoder_input)
    vehicle_heatmap, vehicle_orientation_logits, vehicle_regression = vehicle_decoder(
        decoder_input
    )
    return AuxiliaryPredictions(
        segmentation=seg_logits,
        depth=depth_pred,
        hd_map=hd_map_logits,
        vehicle_heatmap=vehicle_heatmap,
        vehicle_orientation=vehicle_orientation_logits,
        vehicle_regression=vehicle_regression,
    )

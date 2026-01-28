################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from perception.models.train import (
    AuxiliaryTrainingConfig,
    DistributedContext,
    build_dataloader_from_config,
    build_model_and_heads,
    find_latest_checkpoint,
    move_batch_to_device,
)
from perception.models.training.auxiliary_tasks import (
    compute_auxiliary_losses,
    forward_auxiliary_predictions,
    resize_predictions_to_targets,
)
from perception.models.transfuser import TransFuserConfig, build_transfuser_config

from .config import (
    ValidationVizConfig,
    resolve_dataset_config,
    sanitize_checkpoint_payload,
)
from .metrics import (
    VEHICLE_ORIENTATION_IGNORE_INDEX,
    confusion_to_metrics,
    summarize_depth_stats,
    summarize_vehicle_heatmap_stats,
    summarize_vehicle_orientation_stats,
    summarize_vehicle_regression_stats,
    update_confusion,
    update_depth_stats,
    update_vehicle_heatmap_stats,
    update_vehicle_orientation_stats,
    update_vehicle_regression_stats,
)
from .summaries import LossSummary, SampleVisualization, ValidationSummary
from .visuals import compute_sample_metrics, tensor_to_rgb


def run_validation_analysis(config: ValidationVizConfig) -> ValidationSummary:
    """Runs the validation loop once and returns aggregated metrics plus cached samples."""

    dataset_config = resolve_dataset_config(config)
    base_config = AuxiliaryTrainingConfig()

    checkpoint_path = config.checkpoint_path or find_latest_checkpoint(base_config)
    if checkpoint_path is None:
        raise FileNotFoundError(
            'No checkpoint available in perception/runs/checkpoints.'
        )
    checkpoint_path = Path(checkpoint_path)

    print('checkpoint: ', checkpoint_path)

    device = config.torch_device

    state = torch.load(checkpoint_path, map_location='cpu')
    checkpoint_config_payload = state.get('config')
    if checkpoint_config_payload is not None:
        sanitized_payload = json.loads(
            json.dumps(checkpoint_config_payload, default=str)
        )
        sanitized_payload = sanitize_checkpoint_payload(sanitized_payload)
        base_config = AuxiliaryTrainingConfig.model_validate(sanitized_payload)

    train_config = base_config.model_copy(
        update={
            'dataset_config_path': str(dataset_config),
            'batch_size': config.batch_size,
            'num_workers': config.num_workers,
            'device': config.device,
        }
    )

    def _instantiate_modules(
        override: Optional[TransFuserConfig],
    ) -> Tuple[
        torch.nn.Module,
        torch.nn.Module,
        torch.nn.Module,
        torch.nn.Module,
        torch.nn.Module,
    ]:
        return build_model_and_heads(train_config, model_config=override)

    model_config_payload = state.get('model_config')
    model_config = None
    if model_config_payload is not None:
        model_config = TransFuserConfig.model_validate(model_config_payload)

    model, seg_decoder, depth_decoder, hd_map_decoder, vehicle_decoder = (
        _instantiate_modules(model_config)
    )

    try:
        model.load_state_dict(state['model'])
    except RuntimeError:
        if model_config is not None:
            raise
        print(
            'Checkpoint was trained with the legacy TransFuser width; '
            'falling back to the compatible architecture.'
        )
        legacy_config = build_transfuser_config('legacy_small')
        (model, seg_decoder, depth_decoder, hd_map_decoder, vehicle_decoder) = (
            _instantiate_modules(legacy_config)
        )
        model.load_state_dict(state['model'])
    seg_decoder.load_state_dict(state['seg_decoder'], strict=False)
    depth_decoder.load_state_dict(state['depth_decoder'], strict=False)
    if 'hd_map_decoder' in state:
        hd_map_decoder.load_state_dict(state['hd_map_decoder'], strict=False)
    if 'vehicle_decoder' in state:
        vehicle_decoder.load_state_dict(state['vehicle_decoder'], strict=False)

    def _move_modules(target_device: torch.device) -> None:
        if target_device.type == 'cuda':
            torch.cuda.empty_cache()
        model.to(target_device)
        seg_decoder.to(target_device)
        depth_decoder.to(target_device)
        hd_map_decoder.to(target_device)
        vehicle_decoder.to(target_device)

    try:
        _move_modules(device)
    except RuntimeError as exc:
        message = str(exc).lower()
        if device.type == 'cuda' and 'out of memory' in message:
            print(
                'Encountered CUDA OOM while moving modules; falling back to CPU for validation.'
            )
            device = torch.device('cpu')
            train_config = train_config.model_copy(update={'device': 'cpu'})
            _move_modules(device)
        else:
            raise

    distributed = DistributedContext(world_size=1, rank=0, local_rank=0, device=device)
    dataloader, _ = build_dataloader_from_config(
        train_config.dataset_config_path,
        batch_size=train_config.batch_size,
        num_workers=train_config.num_workers,
        shuffle=config.shuffle_samples,
        distributed=distributed,
    )

    model.eval()
    seg_decoder.eval()
    depth_decoder.eval()
    hd_map_decoder.eval()
    vehicle_decoder.eval()

    num_classes = train_config.decoders.segmentation_num_classes
    ignore_index = train_config.decoders.segmentation_ignore_index
    hd_map_num_classes = train_config.decoders.hd_map_num_classes
    seg_confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    hd_confusion = np.zeros((hd_map_num_classes, hd_map_num_classes), dtype=np.int64)
    depth_stats = {'abs': 0.0, 'sq': 0.0, 'count': 0}
    heatmap_stats = {'abs': 0.0, 'sq': 0.0, 'count': 0}
    orientation_stats = {'correct': 0, 'count': 0}
    regression_stats = {'abs': np.zeros(5, dtype=np.float64), 'count': 0}
    loss_totals = {
        'loss': 0.0,
        'segmentation': 0.0,
        'depth': 0.0,
        'hd_map': 0.0,
        'vehicle_heatmap': 0.0,
        'vehicle_orientation': 0.0,
        'vehicle_regression': 0.0,
        'batches': 0,
    }
    visualizations: List[SampleVisualization] = []
    visualization_cap = config.max_visualizations or 0

    processed_samples = 0
    max_batches = config.max_batches
    max_samples = config.max_samples

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            if max_samples is not None and processed_samples >= max_samples:
                break

            batch_gpu = move_batch_to_device(batch, device)
            predictions = forward_auxiliary_predictions(
                model,
                seg_decoder,
                depth_decoder,
                hd_map_decoder,
                vehicle_decoder,
                batch_gpu,
                config=train_config,
            )
            predictions = resize_predictions_to_targets(predictions, batch_gpu)

            loss, per_task = compute_auxiliary_losses(
                predictions, batch_gpu, config=train_config
            )
            loss_totals['loss'] += float(loss.detach())
            loss_totals['batches'] += 1
            for key in (
                'segmentation',
                'depth',
                'hd_map',
                'vehicle_heatmap',
                'vehicle_orientation',
                'vehicle_regression',
            ):
                loss_totals[key] += float(per_task[key].detach())

            seg_preds = torch.argmax(predictions.segmentation, dim=1)
            hd_map_preds = torch.argmax(predictions.hd_map, dim=1)
            batch_size = seg_preds.shape[0]
            for sample_idx in range(batch_size):
                if max_samples is not None and processed_samples >= max_samples:
                    break

                pred_mask = seg_preds[sample_idx]
                target_mask = batch['semantics'][sample_idx]
                depth_pred_sample = predictions.depth[sample_idx]
                depth_gt_sample = batch['depth'][sample_idx]
                hd_map_pred_sample = hd_map_preds[sample_idx]
                hd_map_target_sample = batch['hd_map'][sample_idx]
                vehicle_heatmap_pred_sample = predictions.vehicle_heatmap[sample_idx]
                vehicle_heatmap_target_sample = batch['vehicle_heatmap'][sample_idx]
                vehicle_center_mask_sample = batch['vehicle_center_mask'][sample_idx]
                vehicle_orientation_pred_sample = predictions.vehicle_orientation[
                    sample_idx
                ]
                vehicle_orientation_target_sample = batch['vehicle_orientation'][
                    sample_idx
                ]
                vehicle_regression_pred_sample = predictions.vehicle_regression[
                    sample_idx
                ]
                vehicle_regression_target_sample = batch['vehicle_regression'][
                    sample_idx
                ]

                update_confusion(
                    seg_confusion, pred_mask, target_mask, num_classes, ignore_index
                )
                update_confusion(
                    hd_confusion,
                    hd_map_pred_sample,
                    hd_map_target_sample,
                    hd_map_num_classes,
                    ignore_index=-1,
                )
                update_depth_stats(depth_stats, depth_pred_sample, depth_gt_sample)
                update_vehicle_heatmap_stats(
                    heatmap_stats,
                    vehicle_heatmap_pred_sample,
                    vehicle_heatmap_target_sample,
                )
                update_vehicle_orientation_stats(
                    orientation_stats,
                    vehicle_orientation_pred_sample,
                    vehicle_orientation_target_sample,
                    vehicle_center_mask_sample,
                    VEHICLE_ORIENTATION_IGNORE_INDEX,
                )
                update_vehicle_regression_stats(
                    regression_stats,
                    vehicle_regression_pred_sample,
                    vehicle_regression_target_sample,
                    vehicle_center_mask_sample,
                )
                processed_samples += 1

                store_sample = False
                replace_index: int | None = None
                if visualization_cap:
                    if len(visualizations) < visualization_cap:
                        store_sample = True
                    else:
                        candidate_index = random.randint(0, processed_samples - 1)
                        if candidate_index < visualization_cap:
                            store_sample = True
                            replace_index = candidate_index

                if store_sample:
                    metrics = compute_sample_metrics(
                        seg_pred=pred_mask,
                        seg_target=target_mask,
                        depth_pred=depth_pred_sample,
                        depth_target=depth_gt_sample,
                        hd_map_pred=hd_map_pred_sample,
                        hd_map_target=hd_map_target_sample,
                        vehicle_heatmap_pred=vehicle_heatmap_pred_sample,
                        vehicle_heatmap_target=vehicle_heatmap_target_sample,
                        vehicle_center_mask=vehicle_center_mask_sample,
                        vehicle_orientation_logits=vehicle_orientation_pred_sample,
                        vehicle_orientation_target=vehicle_orientation_target_sample,
                        vehicle_regression_pred=vehicle_regression_pred_sample,
                        vehicle_regression_target=vehicle_regression_target_sample,
                        num_classes=num_classes,
                        ignore_index=ignore_index,
                        hd_map_num_classes=hd_map_num_classes,
                        orientation_ignore_index=VEHICLE_ORIENTATION_IGNORE_INDEX,
                    )
                    sample_vis = SampleVisualization(
                        camera=tensor_to_rgb(
                            batch['camera_front'][sample_idx],
                            config.camera_mean,
                            config.camera_std,
                        ),
                        seg_pred=pred_mask.detach().cpu(),
                        seg_target=target_mask.detach().cpu(),
                        depth_pred=depth_pred_sample.detach().cpu(),
                        depth_target=depth_gt_sample.detach().cpu(),
                        hd_map_pred=hd_map_pred_sample.detach().cpu(),
                        hd_map_target=hd_map_target_sample.detach().cpu(),
                        vehicle_heatmap_pred=vehicle_heatmap_pred_sample.detach().cpu(),
                        vehicle_heatmap_target=vehicle_heatmap_target_sample.detach().cpu(),
                        vehicle_center_mask=vehicle_center_mask_sample.detach().cpu(),
                        vehicle_orientation_logits=vehicle_orientation_pred_sample.detach().cpu(),
                        vehicle_orientation_target=vehicle_orientation_target_sample.detach().cpu(),
                        vehicle_regression_pred=vehicle_regression_pred_sample.detach().cpu(),
                        vehicle_regression_target=vehicle_regression_target_sample.detach().cpu(),
                        metrics=metrics,
                    )
                    if replace_index is None:
                        visualizations.append(sample_vis)
                    else:
                        visualizations[replace_index] = sample_vis

            if max_samples is not None and processed_samples >= max_samples:
                break

    if loss_totals['batches'] == 0:
        raise RuntimeError(
            'No validation batches were processed. Increase max_batches or check the dataset split.'
        )

    loss_summary = LossSummary(
        total=loss_totals['loss'] / loss_totals['batches'],
        segmentation=loss_totals['segmentation'] / loss_totals['batches'],
        depth=loss_totals['depth'] / loss_totals['batches'],
        hd_map=loss_totals['hd_map'] / loss_totals['batches'],
        vehicle_heatmap=loss_totals['vehicle_heatmap'] / loss_totals['batches'],
        vehicle_orientation=loss_totals['vehicle_orientation'] / loss_totals['batches'],
        vehicle_regression=loss_totals['vehicle_regression'] / loss_totals['batches'],
    )
    segmentation_summary = confusion_to_metrics(seg_confusion)
    hd_map_summary = confusion_to_metrics(hd_confusion)
    depth_summary = summarize_depth_stats(depth_stats)
    vehicle_heatmap_summary = summarize_vehicle_heatmap_stats(heatmap_stats)
    vehicle_orientation_summary = summarize_vehicle_orientation_stats(orientation_stats)
    vehicle_regression_summary = summarize_vehicle_regression_stats(regression_stats)

    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return ValidationSummary(
        loss=loss_summary,
        segmentation=segmentation_summary,
        depth=depth_summary,
        hd_map=hd_map_summary,
        vehicle_heatmap=vehicle_heatmap_summary,
        vehicle_orientation=vehicle_orientation_summary,
        vehicle_regression=vehicle_regression_summary,
        samples=visualizations,
        checkpoint_path=checkpoint_path,
        num_classes=num_classes,
        ignore_index=ignore_index,
        hd_map_num_classes=hd_map_num_classes,
        vehicle_orientation_bins=train_config.decoders.vehicle_orientation_bins,
    )


__all__ = ['run_validation_analysis']

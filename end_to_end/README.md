# End-to-End Module

End-to-end training that wires the TransFuser perception backbone directly into
the Artemis planner. `EndToEndModel` ingests raw camera/lidar tensors and ego
state, produces BEV features with `PerceptionBackbone`, and rolls out waypoint
distributions with Artemis.

## What it implements
- Planner + perception wrapper that aligns BEV channel counts and forwards
  gradients through the backbone when unfrozen.
- Dataloader builder that reuses the planning dataset (camera RGB + lidar BEV +
  ego state + waypoint supervision) and derives velocity if missing.
- Training harness with planning losses (Gaussian NLL + L1), AMP, checkpointing,
  distributed setup, and TensorBoard logging.

## Contents
- `model.py` – `EndToEndModel` glue between `PerceptionBackbone` and `ArtemisPlanner`.
- `config/default.yml` – training defaults (dataset path, backbone checkpoint, optimizer, logging).
- `training/` – config objects, dataloader/collate helpers, model + optimizer builders, training/validation loops, checkpoint + distributed utilities.
- `train.py` – CLI entrypoint: `python -m end_to_end.train --config end_to_end/config/default.yml`.
- `tests/` – smoke tests for the wrapper and training pieces.

## Notes
- Batches must include camera (`camera_front` or `image_rgb`), `lidar_bev`,
  `ego_state`, `future_trajectory`, and `trajectory_mask`; velocity is derived
  from `ego_state` when absent.
- Provide a TransFuser checkpoint via `backbone.checkpoint_path` or place one
  under `perception/runs/checkpoints`.

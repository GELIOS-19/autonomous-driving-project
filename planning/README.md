# Planning Module

Autoregressive trajectory planning built around the **Artemis** mixture-of-experts
architecture. This package turns Autopilot dataset samples into BEV tensors and
ego states, then rolls out waypoint distributions with a causal Transformer that
routes each step through shared and specialized experts.

## What it implements
- Autopilot-to-planner preprocessing (lidar BEV, ego state, waypoint labels, driving command, optional camera RGB).
- Artemis planner: positional/ego embeddings, causal query encoder, Batch Reallocation MoE over BEV context, and a Gaussian trajectory head.
- Full training loop with dataloader builder, checkpointing, AMP, distributed helpers, validation, and a CLI entrypoint.

## Contents
- `config/default.yml` – defaults for dataset transforms, model hyperparameters, and training settings (also used by the CLI).
- `data/datasets.py` – `PlanningDataset`/`PlanningSample` builders for Autopilot plus `collate_planning_batch`; `data/datamodule.py` re-exports the training dataloader helpers.
- `models/` – core Artemis implementation (`artemis.py`, `config.py`, `embeddings.py`, `moe.py`, `heads.py`) and a `training/` subpackage for loss functions, loops, checkpointing, and distributed setup.
- `models/train.py` – CLI to launch planner training: `python -m planning.models.train --config planning/config/default.yml`.
- `analysis/` – notebook, runner, and visualization utilities for inspecting trajectories and logged runs.

```python
from planning.data import PlanningDataset, collate_planning_batch
from planning.models import ArtemisConfig, ArtemisPlanner
from torch.utils.data import DataLoader

dataset = PlanningDataset('planning/config/default.yml')
dataloader = DataLoader(dataset, batch_size=2, collate_fn=collate_planning_batch)
model = ArtemisPlanner(ArtemisConfig())

batch = next(iter(dataloader))
outputs = model(batch.bev_feature, batch.ego_state)
print(outputs.samples.shape)  # (batch, horizon, 3)
```

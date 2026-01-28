# Perception Module

Multi-modal perception backbone built around the TransFuser architecture. It
fuses front camera RGB with lidar BEV to produce rich BEV features for planning,
and can be trained with auxiliary heads for semantics, depth, HD map, and
vehicle detection signals.

## What it implements
- Autopilot dataset ingest + transforms for RGB, lidar BEV, semantic masks,
  depth, HD maps, vehicle targets, and ego measurements.
- TransFuser encoder-fusion stack (camera/lidar encoders, cross-modal
  transformer, FPN upsampling) plus optional auxiliary decoders.
- Auxiliary training loop with multi-task losses, AMP, distributed helpers,
  checkpointing, TensorBoard logging, and a CLI entrypoint.
- `PerceptionBackbone` wrapper to load a pretrained TransFuser checkpoint for
  downstream end-to-end training.

## Contents
- `configs/default.yml` – defaults for data transforms, model channels, and auxiliary training hyperparameters.
- `data/datasets.py` – `PerceptionDataset` that builds camera/lidar tensors and labels for auxiliary tasks from Autopilot.
- `models/transfuser.py` – core TransFuser model; `encoders.py`, `transformers.py`, and `decoders.py` implement the camera/lidar backbones, fusion layers, and task heads.
- `models/training/` – dataloader builder, multi-task loss plumbing, training/validation loops, checkpoint + distributed utilities, and AMP helpers used by `models/train.py`.
- `backbone.py` – thin module that loads a TransFuser checkpoint and exposes BEV/FPN features for other modules.
- `analysis/` – notebook, metrics, and visualization helpers for inspecting perception runs.

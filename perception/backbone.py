################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import torch
from torch import nn

from perception.models.transfuser import TransFuser, build_transfuser_config


@dataclass
class PerceptionBackboneConfig:
    checkpoint_path: str
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    freeze_backbone: bool = True
    transfuser_preset: Literal['current', 'legacy_small'] = 'current'


def _find_project_root() -> Path:
    """Locate repository root by looking for the ROOT marker."""

    current = Path(__file__).resolve().parent
    while True:
        if (current / 'ROOT').exists():
            return current
        if current.parent == current:
            break
        current = current.parent
    # Fallback to module directory if ROOT is missing.
    return Path(__file__).resolve().parent


def _default_checkpoint_path() -> Optional[Path]:
    """Pick the latest perception checkpoint if no path is provided."""

    root = _find_project_root()
    ckpt_dir = root / 'perception' / 'runs' / 'checkpoints'
    if not ckpt_dir.exists():
        return None
    candidates = sorted(
        ckpt_dir.glob('*.pth'), key=lambda p: p.stat().st_mtime
    )
    return candidates[-1] if candidates else None


class PerceptionBackbone(nn.Module):
    """Thin wrapper that loads a pretrained TransFuser and exposes BEV features."""

    def __init__(self, config: PerceptionBackboneConfig) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(config.device)

        tf_config = build_transfuser_config(config.transfuser_preset)
        self.perception_model = TransFuser(tf_config)
        checkpoint_loaded = self._load_checkpoint(config.checkpoint_path)

        if self.config.freeze_backbone:
            if not checkpoint_loaded:
                print(
                    '[PerceptionBackbone] No checkpoint available; keeping backbone '
                    'trainable instead of freezing randomly initialized weights.'
                )
                self.config.freeze_backbone = False
            else:
                for parameter in self.perception_model.parameters():
                    parameter.requires_grad = False
                self.perception_model.eval()

        self.perception_model.to(self.device)

    def _load_checkpoint(self, checkpoint_path: str) -> bool:
        path = checkpoint_path
        if not path:
            default_ckpt = _default_checkpoint_path()
            if default_ckpt is None:
                print(
                    '[PerceptionBackbone] No checkpoint provided or found; using '
                    'randomly initialized perception backbone.'
                )
                return False
            print(f'[PerceptionBackbone] Using default checkpoint at {default_ckpt}')
            path = str(default_ckpt)

        ckpt_path = Path(path).expanduser()
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f'Perception backbone checkpoint not found: {ckpt_path}'
            )

        # Explicitly disable weights_only to load legacy checkpoints that
        # include pickled metadata (e.g., datetime.timedelta).
        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        if isinstance(checkpoint, dict):
            state_dict = (
                checkpoint.get('model')
                or checkpoint.get('model_state_dict')
                or checkpoint
            )
        else:
            raise ValueError('Unsupported checkpoint format for PerceptionBackbone.')
        if not isinstance(state_dict, dict):
            raise ValueError('Checkpoint does not contain a valid state_dict.')
        missing, unexpected = self.perception_model.load_state_dict(
            state_dict, strict=False
        )
        if missing:
            print(f'[PerceptionBackbone] Missing keys when loading: {missing}')
        if unexpected:
            print(f'[PerceptionBackbone] Unexpected keys when loading: {unexpected}')
        return True

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        camera = batch.get('camera_front')
        if camera is None:
            camera = batch.get('image_rgb')

        lidar = batch.get('lidar_bev')
        velocity = batch.get('velocity')
        if velocity is None and 'ego_state' in batch:
            ego_state = batch['ego_state']
            if isinstance(ego_state, torch.Tensor) and ego_state.shape[-1] >= 6:
                velocity = ego_state[..., 5:6]
        if camera is None or lidar is None:
            raise ValueError(
                'PerceptionBackbone expects batch to contain camera_front/image_rgb and lidar_bev tensors.'
            )

        def _run_model() -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
            return self.perception_model(
                image_rgb=camera.to(self.device, non_blocking=True),
                lidar_bev=lidar.to(self.device, non_blocking=True),
                velocity=velocity.to(self.device, non_blocking=True)
                if velocity is not None
                else None,
            )

        if self.config.freeze_backbone:
            with torch.no_grad():
                fpn, camera_emb, env_emb = _run_model()
        else:
            fpn, camera_emb, env_emb = _run_model()

        bev_features = fpn[0]  # highest-resolution BEV (P2)
        return {
            'bev_features': bev_features,
            'fpn_features': fpn,
            'camera_embedding': camera_emb,
            'environment_embedding': env_emb,
        }


__all__ = ['PerceptionBackbone', 'PerceptionBackboneConfig']

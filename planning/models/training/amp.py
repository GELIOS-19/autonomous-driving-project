################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

try:  # Prefer torch.amp API
    from torch.amp import GradScaler as AmpGradScaler  # type: ignore
    from torch.amp import autocast as amp_autocast  # type: ignore
except Exception:  # pragma: no cover - fallback
    from torch.cuda.amp import GradScaler as AmpGradScaler  # type: ignore
    from torch.cuda.amp import autocast as amp_autocast  # type: ignore


def autocast_context(device_type: str, enabled: bool):
    try:
        return amp_autocast(device_type=device_type, enabled=enabled)
    except TypeError:
        return amp_autocast(enabled=enabled)


def create_grad_scaler(device_type: str, enabled: bool) -> AmpGradScaler:
    try:
        return AmpGradScaler(device_type=device_type, enabled=enabled)
    except TypeError:
        return AmpGradScaler(enabled=enabled)


__all__ = ['AmpGradScaler', 'autocast_context', 'create_grad_scaler']

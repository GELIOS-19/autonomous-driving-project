################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

try:  # Prefer the new torch.amp API to avoid deprecation warnings.
    from torch.amp import GradScaler as AmpGradScaler  # type: ignore
    from torch.amp import autocast as amp_autocast  # type: ignore
except Exception:  # pragma: no cover - fallback for older torch versions
    from torch.cuda.amp import GradScaler as AmpGradScaler  # type: ignore
    from torch.cuda.amp import autocast as amp_autocast  # type: ignore


def autocast_context(device_type: str, enabled: bool):
    """Return an autocast context manager with backward compatible kwargs."""

    try:
        return amp_autocast(device_type=device_type, enabled=enabled)
    except TypeError:
        return amp_autocast(enabled=enabled)


def create_grad_scaler(device_type: str, enabled: bool) -> AmpGradScaler:
    """Create a GradScaler regardless of the installed torch version."""

    try:
        return AmpGradScaler(device_type=device_type, enabled=enabled)
    except TypeError:
        return AmpGradScaler(enabled=enabled)


__all__ = ['AmpGradScaler', 'autocast_context', 'create_grad_scaler']

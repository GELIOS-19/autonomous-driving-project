################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import signal
import threading
from typing import Optional


class ShutdownManager:
    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason: Optional[str] = None

    def request(self, reason: str) -> None:
        if self._event.is_set():
            return
        self.reason = reason
        self._event.set()

    def is_requested(self) -> bool:
        return self._event.is_set()


_SHUTDOWN_MANAGER = ShutdownManager()


def _register() -> None:
    def _handle_signal(signum, _frame) -> None:
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = f'signal {signum}'
        _SHUTDOWN_MANAGER.request(name)

    for candidate in ('SIGTERM', 'SIGUSR1'):
        sig = getattr(signal, candidate, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _handle_signal)
        except (AttributeError, OSError, RuntimeError, ValueError):
            continue


_register()


__all__ = ['ShutdownManager', '_SHUTDOWN_MANAGER']

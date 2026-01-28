################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import signal
import threading
from typing import Optional


class ShutdownManager:
    """Tracks asynchronous shutdown requests (CTRL+C, scheduler signals, etc.)."""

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


def _register_shutdown_signal_handlers() -> None:
    """Ensure we exit gracefully when a scheduler sends SIGTERM/SIGUSR1."""

    def _handle_signal(signum, _frame) -> None:
        try:
            signal_name = signal.Signals(signum).name
        except ValueError:
            signal_name = f'signal {signum}'
        _SHUTDOWN_MANAGER.request(signal_name)

    for candidate in ('SIGTERM', 'SIGUSR1'):
        sig = getattr(signal, candidate, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _handle_signal)
        except (AttributeError, OSError, RuntimeError, ValueError):
            # Ignore environments that disallow signal overrides (e.g., threads on Windows).
            continue


_register_shutdown_signal_handlers()


__all__ = ['ShutdownManager', '_SHUTDOWN_MANAGER']

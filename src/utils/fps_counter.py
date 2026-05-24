"""
utils/fps_counter.py — Lightweight, rolling-average FPS counter.
"""

from __future__ import annotations

import time
from collections import deque


class FPSCounter:
    """Compute a smooth frames-per-second estimate using a sliding window.

    Parameters
    ----------
    window:
        Number of frame timestamps kept in memory.  Larger → smoother.
    """

    def __init__(self, window: int = 30) -> None:
        self._window = window
        self._timestamps: deque[float] = deque(maxlen=window)

    # ──────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────

    def tick(self) -> float:
        """Record a new frame and return the current FPS."""
        self._timestamps.append(time.perf_counter())
        return self.fps

    @property
    def fps(self) -> float:
        """Current FPS (0.0 if fewer than 2 samples available)."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        """Clear all recorded timestamps."""
        self._timestamps.clear()

    def __repr__(self) -> str:  # pragma: no cover
        return f"FPSCounter(window={self._window}, fps={self.fps:.1f})"

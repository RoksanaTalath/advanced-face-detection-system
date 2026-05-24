"""
utils/stats.py — Session-level detection statistics.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List


@dataclass
class DetectionEvent:
    """One detection event (a single processed frame)."""

    timestamp: float
    face_count: int
    fps: float
    source: str  # "webcam" | "image" | "video"


class SessionStats:
    """Accumulate and summarise statistics for the current session.

    All timestamps are ``time.monotonic()`` values.
    """

    def __init__(self) -> None:
        self._start: float = time.monotonic()
        self._events: List[DetectionEvent] = []

    # ──────────────────────────────────────────────
    # Mutation
    # ──────────────────────────────────────────────

    def record(self, face_count: int, fps: float, source: str) -> None:
        """Add a detection event to the history."""
        self._events.append(
            DetectionEvent(
                timestamp=time.monotonic(),
                face_count=face_count,
                fps=fps,
                source=source,
            )
        )

    def reset(self) -> None:
        """Wipe history and restart the session timer."""
        self._events.clear()
        self._start = time.monotonic()

    # ──────────────────────────────────────────────
    # Read-only properties
    # ──────────────────────────────────────────────

    @property
    def total_frames(self) -> int:
        return len(self._events)

    @property
    def total_faces_detected(self) -> int:
        return sum(e.face_count for e in self._events)

    @property
    def peak_faces(self) -> int:
        return max((e.face_count for e in self._events), default=0)

    @property
    def avg_fps(self) -> float:
        if not self._events:
            return 0.0
        return sum(e.fps for e in self._events) / len(self._events)

    @property
    def session_duration(self) -> float:
        """Elapsed seconds since the session started (or was last reset)."""
        return time.monotonic() - self._start

    @property
    def frames_with_faces(self) -> int:
        return sum(1 for e in self._events if e.face_count > 0)

    @property
    def detection_rate(self) -> float:
        """Fraction of frames that contained at least one face (0–1)."""
        if not self._events:
            return 0.0
        return self.frames_with_faces / len(self._events)

    def summary_dict(self) -> dict:
        """Return a plain dict suitable for display or serialisation."""
        return {
            "total_frames":        self.total_frames,
            "total_faces":         self.total_faces_detected,
            "peak_faces":          self.peak_faces,
            "avg_fps":             round(self.avg_fps, 1),
            "detection_rate_pct":  round(self.detection_rate * 100, 1),
            "session_duration_s":  round(self.session_duration, 1),
        }

"""
detection/webcam_stream.py — Threaded webcam capture with frame queue.

Separates I/O (reading frames) from processing (detection + GUI update)
to maintain smooth frame rates.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

from src.config.settings import (
    WEBCAM_INDEX,
    WEBCAM_WIDTH,
    WEBCAM_HEIGHT,
    WEBCAM_FPS_TARGET,
    FRAME_QUEUE_SIZE,
)
from src.utils.logger import get_logger

log = get_logger(__name__)


class WebcamStream:
    """Background-thread webcam reader that exposes the latest frame.

    Architecture
    ------------
    Thread A (``_reader_thread``):
        Opens the capture device and pushes raw frames into a bounded queue.

    Thread B (``_processor_thread``):
        Pulls frames from the queue, calls the user-supplied *on_frame*
        callback, and tracks FPS.

    Parameters
    ----------
    camera_index:
        OpenCV camera index (0 = default webcam).
    on_frame:
        Callback invoked with each new ``np.ndarray`` frame.
    on_error:
        Callback invoked with an ``Exception`` if capture fails.
    """

    def __init__(
        self,
        camera_index: int = WEBCAM_INDEX,
        *,
        on_frame: Callable[[np.ndarray], None],
        on_error: Optional[Callable[[Exception], None]] = None,
    ) -> None:
        self._index     = camera_index
        self._on_frame  = on_frame
        self._on_error  = on_error or (lambda e: log.error("Webcam error: %s", e))

        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=FRAME_QUEUE_SIZE)
        self._running   = threading.Event()
        self._cap: Optional[cv2.VideoCapture] = None

        self._reader_thread    = threading.Thread(target=self._reader,    daemon=True, name="WebcamReader")
        self._processor_thread = threading.Thread(target=self._processor, daemon=True, name="WebcamProcessor")

    # ──────────────────────────────────────────────
    # Lifecycle
    # ──────────────────────────────────────────────

    def start(self) -> None:
        """Open the capture device and start both threads."""
        if self._running.is_set():
            log.warning("WebcamStream.start() called while already running.")
            return

        self._cap = cv2.VideoCapture(self._index, cv2.CAP_ANY)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Cannot open webcam at index {self._index}. "
                "Make sure the camera is connected and not in use."
            )

        # Configure capture properties
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WEBCAM_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_HEIGHT)
        self._cap.set(cv2.CAP_PROP_FPS,          WEBCAM_FPS_TARGET)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)  # minimise buffering lag

        self._running.set()
        self._reader_thread.start()
        self._processor_thread.start()
        log.info(
            "WebcamStream started — index=%d  res=%dx%d  target_fps=%d",
            self._index, WEBCAM_WIDTH, WEBCAM_HEIGHT, WEBCAM_FPS_TARGET,
        )

    def stop(self) -> None:
        """Signal threads to stop and release the capture device."""
        self._running.clear()
        # Unblock any queue.put() that might be waiting
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass

        if self._reader_thread.is_alive():
            self._reader_thread.join(timeout=2.0)
        if self._processor_thread.is_alive():
            self._processor_thread.join(timeout=2.0)

        if self._cap and self._cap.isOpened():
            self._cap.release()
            self._cap = None

        log.info("WebcamStream stopped.")

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    # ──────────────────────────────────────────────
    # Background threads
    # ──────────────────────────────────────────────

    def _reader(self) -> None:
        """Continuously read frames from the capture device."""
        while self._running.is_set():
            if self._cap is None or not self._cap.isOpened():
                break
            ok, frame = self._cap.read()
            if not ok:
                log.warning("WebcamReader: frame grab failed — retrying …")
                time.sleep(0.05)
                continue
            # Drop the oldest frame when the queue is full (non-blocking)
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            self._queue.put(frame)

    def _processor(self) -> None:
        """Pull frames from the queue and invoke the user callback."""
        while self._running.is_set():
            try:
                frame = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._on_frame(frame)
            except Exception as exc:  # noqa: BLE001
                log.exception("on_frame callback raised: %s", exc)
                self._on_error(exc)

"""
tests/test_detection.py — Unit tests for the face detection engine.

Run with:
    pytest tests/ -v --cov=src --cov-report=term-missing
"""

from __future__ import annotations

import sys
import os

# Ensure project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
import cv2

from src.detection.face_detector import FaceDetector, FaceRect, DetectionResult
from src.utils.fps_counter import FPSCounter
from src.utils.stats import SessionStats
from src.utils.file_utils import (
    timestamped_name,
    is_valid_image,
    is_valid_video,
    ensure_dir,
)


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def detector() -> FaceDetector:
    """Shared FaceDetector instance for the test session."""
    return FaceDetector()


@pytest.fixture
def blank_frame() -> np.ndarray:
    """640×480 black frame — no faces."""
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def white_frame() -> np.ndarray:
    """640×480 white frame — still no real faces."""
    return np.ones((480, 640, 3), dtype=np.uint8) * 255


# ──────────────────────────────────────────────────────────────────────────────
# FaceDetector
# ──────────────────────────────────────────────────────────────────────────────

class TestFaceDetector:

    def test_instantiation(self, detector: FaceDetector) -> None:
        assert detector is not None

    def test_detection_enabled_default(self, detector: FaceDetector) -> None:
        assert detector.detection_enabled is True

    def test_toggle_detection(self, detector: FaceDetector) -> None:
        detector.detection_enabled = False
        assert detector.detection_enabled is False
        detector.detection_enabled = True
        assert detector.detection_enabled is True

    def test_toggle_blur(self, detector: FaceDetector) -> None:
        detector.blur_faces = True
        assert detector.blur_faces is True
        detector.blur_faces = False
        assert detector.blur_faces is False

    def test_detect_blank_frame_returns_result(
        self, detector: FaceDetector, blank_frame: np.ndarray
    ) -> None:
        result = detector.detect(blank_frame)
        assert isinstance(result, DetectionResult)

    def test_detect_blank_frame_no_faces(
        self, detector: FaceDetector, blank_frame: np.ndarray
    ) -> None:
        result = detector.detect(blank_frame)
        assert result.face_count == 0
        assert result.faces == []

    def test_detect_returns_annotated_copy(
        self, detector: FaceDetector, blank_frame: np.ndarray
    ) -> None:
        result = detector.detect(blank_frame)
        # Should be a different object (copy), not the original
        assert result.annotated_frame is not blank_frame

    def test_detect_output_same_shape(
        self, detector: FaceDetector, blank_frame: np.ndarray
    ) -> None:
        result = detector.detect(blank_frame)
        assert result.annotated_frame.shape == blank_frame.shape

    def test_detect_when_disabled(
        self, detector: FaceDetector, blank_frame: np.ndarray
    ) -> None:
        detector.detection_enabled = False
        result = detector.detect(blank_frame)
        assert result.face_count == 0
        detector.detection_enabled = True

    def test_detect_empty_frame_graceful(self, detector: FaceDetector) -> None:
        empty = np.array([])
        result = detector.detect(empty)
        assert result.face_count == 0

    def test_update_params(self, detector: FaceDetector) -> None:
        detector.update_params(scale_factor=1.2, min_neighbors=7)
        assert detector._scale_factor == pytest.approx(1.2)
        assert detector._min_neighbors == 7
        detector.update_params(scale_factor=1.1, min_neighbors=5)  # restore

    def test_face_rect_is_namedtuple(self) -> None:
        r = FaceRect(10, 20, 100, 80)
        assert r.x == 10
        assert r.y == 20
        assert r.w == 100
        assert r.h == 80

    def test_detection_result_fields(
        self, detector: FaceDetector, blank_frame: np.ndarray
    ) -> None:
        result = detector.detect(blank_frame)
        assert hasattr(result, "annotated_frame")
        assert hasattr(result, "faces")
        assert hasattr(result, "face_count")
        assert result.face_count == len(result.faces)

    def test_detect_white_frame(
        self, detector: FaceDetector, white_frame: np.ndarray
    ) -> None:
        result = detector.detect(white_frame)
        assert isinstance(result, DetectionResult)

    def test_detect_large_frame(self, detector: FaceDetector) -> None:
        large = np.zeros((1080, 1920, 3), dtype=np.uint8)
        result = detector.detect(large)
        assert result.annotated_frame.shape == (1080, 1920, 3)

    def test_detect_small_frame(self, detector: FaceDetector) -> None:
        small = np.zeros((64, 64, 3), dtype=np.uint8)
        result = detector.detect(small)
        assert isinstance(result, DetectionResult)


# ──────────────────────────────────────────────────────────────────────────────
# FPSCounter
# ──────────────────────────────────────────────────────────────────────────────

class TestFPSCounter:

    def test_initial_fps_is_zero(self) -> None:
        c = FPSCounter()
        assert c.fps == 0.0

    def test_single_tick_fps_is_zero(self) -> None:
        c = FPSCounter()
        c.tick()
        assert c.fps == 0.0

    def test_fps_positive_after_two_ticks(self) -> None:
        import time
        c = FPSCounter()
        c.tick()
        time.sleep(0.05)
        c.tick()
        assert c.fps > 0.0

    def test_reset_clears_history(self) -> None:
        import time
        c = FPSCounter()
        for _ in range(5):
            c.tick()
            time.sleep(0.01)
        assert c.fps > 0
        c.reset()
        assert c.fps == 0.0

    def test_tick_returns_fps(self) -> None:
        import time
        c = FPSCounter()
        c.tick()
        time.sleep(0.05)
        fps = c.tick()
        assert isinstance(fps, float)

    def test_window_size_respected(self) -> None:
        import time
        c = FPSCounter(window=5)
        for _ in range(10):
            c.tick()
            time.sleep(0.01)
        assert len(c._timestamps) <= 5


# ──────────────────────────────────────────────────────────────────────────────
# SessionStats
# ──────────────────────────────────────────────────────────────────────────────

class TestSessionStats:

    def test_initial_state(self) -> None:
        s = SessionStats()
        assert s.total_frames == 0
        assert s.total_faces_detected == 0
        assert s.peak_faces == 0

    def test_record_increments_frames(self) -> None:
        s = SessionStats()
        s.record(2, 30.0, "webcam")
        s.record(3, 29.5, "webcam")
        assert s.total_frames == 2

    def test_total_faces(self) -> None:
        s = SessionStats()
        s.record(2, 30.0, "webcam")
        s.record(5, 30.0, "webcam")
        assert s.total_faces_detected == 7

    def test_peak_faces(self) -> None:
        s = SessionStats()
        s.record(1, 30.0, "webcam")
        s.record(9, 30.0, "webcam")
        s.record(3, 30.0, "webcam")
        assert s.peak_faces == 9

    def test_frames_with_faces(self) -> None:
        s = SessionStats()
        s.record(0, 30.0, "webcam")
        s.record(2, 30.0, "webcam")
        s.record(0, 30.0, "webcam")
        assert s.frames_with_faces == 1

    def test_detection_rate(self) -> None:
        s = SessionStats()
        s.record(1, 30.0, "webcam")
        s.record(0, 30.0, "webcam")
        assert s.detection_rate == pytest.approx(0.5)

    def test_reset(self) -> None:
        s = SessionStats()
        s.record(5, 30.0, "webcam")
        s.reset()
        assert s.total_frames == 0

    def test_avg_fps(self) -> None:
        s = SessionStats()
        s.record(0, 30.0, "webcam")
        s.record(0, 20.0, "webcam")
        assert s.avg_fps == pytest.approx(25.0)

    def test_summary_dict_keys(self) -> None:
        s = SessionStats()
        keys = s.summary_dict().keys()
        for k in ("total_frames", "total_faces", "peak_faces", "avg_fps", "detection_rate_pct", "session_duration_s"):
            assert k in keys

    def test_session_duration_positive(self) -> None:
        import time
        s = SessionStats()
        time.sleep(0.05)
        assert s.session_duration >= 0.05


# ──────────────────────────────────────────────────────────────────────────────
# File utilities
# ──────────────────────────────────────────────────────────────────────────────

class TestFileUtils:

    def test_timestamped_name_has_extension(self) -> None:
        name = timestamped_name("snap", "png")
        assert name.endswith(".png")

    def test_timestamped_name_has_prefix(self) -> None:
        name = timestamped_name("myprefix", "jpg")
        assert name.startswith("myprefix_")

    def test_is_valid_image_true(self, tmp_path) -> None:
        f = tmp_path / "test.jpg"
        f.write_bytes(b"")
        assert is_valid_image(f) is True

    def test_is_valid_image_false_for_txt(self, tmp_path) -> None:
        f = tmp_path / "test.txt"
        f.write_bytes(b"hello")
        assert is_valid_image(f) is False

    def test_is_valid_image_missing_file(self) -> None:
        assert is_valid_image("/nonexistent/file.jpg") is False

    def test_is_valid_video_true(self, tmp_path) -> None:
        f = tmp_path / "clip.mp4"
        f.write_bytes(b"")
        assert is_valid_video(f) is True

    def test_is_valid_video_false_for_png(self, tmp_path) -> None:
        f = tmp_path / "img.png"
        f.write_bytes(b"")
        assert is_valid_video(f) is False

    def test_ensure_dir_creates_directory(self, tmp_path) -> None:
        new_dir = tmp_path / "nested" / "dir"
        result = ensure_dir(new_dir)
        assert result.exists()
        assert result.is_dir()

    def test_ensure_dir_idempotent(self, tmp_path) -> None:
        d = tmp_path / "existing"
        ensure_dir(d)
        ensure_dir(d)  # Should not raise
        assert d.exists()

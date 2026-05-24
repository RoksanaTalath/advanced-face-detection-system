"""
detection/face_detector.py — Core face detection engine.

Wraps OpenCV's Haar Cascade classifier with a clean, testable API.
The detector is stateless: pass a frame in, get annotated frame + metadata back.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import List, NamedTuple

import cv2
import numpy as np

from src.config.settings import (
    HAAR_CASCADE_PATH,
    SCALE_FACTOR,
    MIN_NEIGHBORS,
    MIN_FACE_SIZE,
    BBOX_COLOR,
    BBOX_THICKNESS,
    LABEL_COLOR,
    FONT_SCALE,
    FONT_THICKNESS,
    DETECTION_RESIZE_WIDTH,
)
from src.utils.logger import get_logger

log = get_logger(__name__)

# Remote fallback if the model is missing from disk
_CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/"
    "data/haarcascades/haarcascade_frontalface_default.xml"
)


class FaceRect(NamedTuple):
    """Bounding box of one detected face (pixel coordinates)."""

    x: int
    y: int
    w: int
    h: int


class DetectionResult(NamedTuple):
    """Output of a single detection pass."""

    annotated_frame: np.ndarray   # BGR frame with bounding boxes drawn
    faces: List[FaceRect]         # List of detected face rectangles
    face_count: int               # Convenience alias for len(faces)


# ──────────────────────────────────────────────────────────────────────────────


class FaceDetector:
    """Haar Cascade face detector with rendering helpers.

    Parameters
    ----------
    cascade_path:
        Path to the Haar Cascade XML file.  If omitted the value from
        ``settings.py`` is used.  The file is auto-downloaded when absent.
    scale_factor, min_neighbors, min_face_size:
        Directly forwarded to ``cv2.CascadeClassifier.detectMultiScale``.
    """

    def __init__(
        self,
        cascade_path: Path | str | None = None,
        *,
        scale_factor: float = SCALE_FACTOR,
        min_neighbors: int = MIN_NEIGHBORS,
        min_face_size: tuple[int, int] = MIN_FACE_SIZE,
    ) -> None:
        self._cascade_path = Path(cascade_path or HAAR_CASCADE_PATH)
        self._scale_factor = scale_factor
        self._min_neighbors = min_neighbors
        self._min_face_size = min_face_size

        self._detection_enabled: bool = True
        self._blur_faces: bool = False
        self._frame_counter: int = 0
        self._cached_faces: List[FaceRect] = []

        self._classifier = self._load_classifier()
        log.info("FaceDetector initialised (cascade=%s)", self._cascade_path.name)

    # ──────────────────────────────────────────────
    # Setup
    # ──────────────────────────────────────────────

    def _load_classifier(self) -> cv2.CascadeClassifier:
        """Load (or download) the Haar Cascade XML."""
        if not self._cascade_path.exists():
            log.warning(
                "Cascade not found at %s — downloading from GitHub …",
                self._cascade_path,
            )
            self._cascade_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                urllib.request.urlretrieve(_CASCADE_URL, str(self._cascade_path))
                log.info("Cascade downloaded successfully.")
            except Exception as exc:  # noqa: BLE001
                log.error("Download failed: %s", exc)
                # Fall back to OpenCV built-in path
                builtin = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                log.info("Falling back to OpenCV built-in: %s", builtin)
                self._cascade_path = Path(builtin)

        classifier = cv2.CascadeClassifier(str(self._cascade_path))
        if classifier.empty():
            raise RuntimeError(
                f"Failed to load Haar Cascade from: {self._cascade_path}"
            )
        return classifier

    # ──────────────────────────────────────────────
    # Properties / toggles
    # ──────────────────────────────────────────────

    @property
    def detection_enabled(self) -> bool:
        return self._detection_enabled

    @detection_enabled.setter
    def detection_enabled(self, value: bool) -> None:
        self._detection_enabled = value
        log.debug("Detection toggled → %s", "ON" if value else "OFF")

    @property
    def blur_faces(self) -> bool:
        return self._blur_faces

    @blur_faces.setter
    def blur_faces(self, value: bool) -> None:
        self._blur_faces = value
        log.debug("Face blur → %s", "ON" if value else "OFF")

    def update_params(
        self,
        scale_factor: float | None = None,
        min_neighbors: int | None = None,
    ) -> None:
        """Hot-reload detection hyperparameters without restarting."""
        if scale_factor is not None:
            self._scale_factor = scale_factor
        if min_neighbors is not None:
            self._min_neighbors = min_neighbors
        log.debug(
            "Params updated — scale=%.2f, min_neighbors=%d",
            self._scale_factor,
            self._min_neighbors,
        )

    # ──────────────────────────────────────────────
    # Core detection
    # ──────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Run face detection on *frame* and return an annotated copy.

        Parameters
        ----------
        frame:
            Raw BGR image from OpenCV (e.g. ``cap.read()`` output).

        Returns
        -------
        DetectionResult
            Contains the annotated frame, list of ``FaceRect`` objects,
            and the total face count.
        """
        if frame is None or frame.size == 0:
            log.warning("detect() received an empty frame — skipped.")
            return DetectionResult(frame, [], 0)

        output = frame.copy()

        if not self._detection_enabled:
            return DetectionResult(output, [], 0)

        # Down-scale for speed, then map coords back to original resolution
        h, w = frame.shape[:2]
        scale = DETECTION_RESIZE_WIDTH / w if w > DETECTION_RESIZE_WIDTH else 1.0
        small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # contrast-normalise

        raw = self._classifier.detectMultiScale(
            gray,
            scaleFactor=self._scale_factor,
            minNeighbors=self._min_neighbors,
            minSize=self._min_face_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        faces: List[FaceRect] = []
        if len(raw):
            for x, y, fw, fh in raw:
                # Map coords back to original frame size
                if scale < 1.0:
                    x  = int(x  / scale)
                    y  = int(y  / scale)
                    fw = int(fw / scale)
                    fh = int(fh / scale)
                faces.append(FaceRect(x, y, fw, fh))

        self._render(output, faces)
        return DetectionResult(output, faces, len(faces))

    # ──────────────────────────────────────────────
    # Rendering helpers
    # ──────────────────────────────────────────────

    def _render(self, frame: np.ndarray, faces: List[FaceRect]) -> None:
        """Draw bounding boxes (and optional blur) on *frame* in-place."""
        for i, face in enumerate(faces, start=1):
            x, y, w, h = face

            if self._blur_faces:
                roi = frame[y : y + h, x : x + w]
                blurred = cv2.GaussianBlur(roi, (51, 51), 0)
                frame[y : y + h, x : x + w] = blurred

            # Bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                BBOX_COLOR,
                BBOX_THICKNESS,
            )

            # Corner accent lines (aesthetic flair)
            self._draw_corners(frame, x, y, w, h)

            # Label
            label = f"Face #{i}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
            cv2.rectangle(frame, (x, y - lh - 8), (x + lw + 6, y), BBOX_COLOR, -1)
            cv2.putText(
                frame,
                label,
                (x + 3, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE,
                (10, 10, 10),
                FONT_THICKNESS,
                cv2.LINE_AA,
            )

    @staticmethod
    def _draw_corners(
        frame: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        length: int = 18,
        thickness: int = 3,
        colour: tuple = (0, 230, 100),
    ) -> None:
        """Draw L-shaped corner accents inside the bounding box."""
        pts = [
            # top-left
            ((x, y + length), (x, y), (x + length, y)),
            # top-right
            ((x + w - length, y), (x + w, y), (x + w, y + length)),
            # bottom-left
            ((x, y + h - length), (x, y + h), (x + length, y + h)),
            # bottom-right
            ((x + w - length, y + h), (x + w, y + h), (x + w, y + h - length)),
        ]
        for p1, p2, p3 in pts:
            cv2.line(frame, p1, p2, colour, thickness)
            cv2.line(frame, p2, p3, colour, thickness)

    # ──────────────────────────────────────────────
    # Image / video helpers
    # ──────────────────────────────────────────────

    def detect_image(self, image_path: str | Path) -> DetectionResult:
        """Load an image file, detect faces and return the result."""
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Cannot read image: {image_path}")
        return self.detect(frame)

    def process_video(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        progress_cb=None,
    ) -> dict:
        """Process an entire video file.

        Parameters
        ----------
        video_path:
            Source video file.
        output_path:
            If given, write annotated frames to this file.
        progress_cb:
            Optional ``callable(frame_no: int, total: int)`` for progress UI.

        Returns
        -------
        dict
            Summary with ``total_frames``, ``faces_detected``, ``avg_fps``.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total_frames  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        src_fps       = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width         = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, src_fps, (width, height))

        frames_processed = 0
        total_faces = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                result = self.detect(frame)
                total_faces += result.face_count
                frames_processed += 1

                if writer:
                    writer.write(result.annotated_frame)
                if progress_cb:
                    progress_cb(frames_processed, total_frames)
        finally:
            cap.release()
            if writer:
                writer.release()

        log.info(
            "Video processed: %d frames, %d total faces detected",
            frames_processed,
            total_faces,
        )
        return {
            "total_frames": frames_processed,
            "faces_detected": total_faces,
            "avg_faces_per_frame": round(total_faces / max(frames_processed, 1), 2),
        }

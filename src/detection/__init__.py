"""src.detection — Face detection engine package."""

from .face_detector import FaceDetector, DetectionResult, FaceRect
from .webcam_stream import WebcamStream

__all__ = ["FaceDetector", "DetectionResult", "FaceRect", "WebcamStream"]

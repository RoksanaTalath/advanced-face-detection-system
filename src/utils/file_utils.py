"""
utils/file_utils.py — File I/O helpers used across the project.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from src.config.settings import SCREENSHOTS_DIR, SNAPSHOT_FORMAT, SNAPSHOT_QUALITY
from src.utils.logger import get_logger

log = get_logger(__name__)


def ensure_dir(path: Path) -> Path:
    """Create *path* (and any parents) if it does not exist.

    Returns the resolved ``Path`` for chaining.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamped_name(prefix: str = "frame", ext: str = "png") -> str:
    """Return a filename like ``frame_20240501_153012_456.png``."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    ms = int((time.time() % 1) * 1000)
    return f"{prefix}_{ts}_{ms:03d}.{ext}"


def save_frame(
    frame: np.ndarray,
    *,
    directory: Path | None = None,
    prefix: str = "snapshot",
    fmt: str = SNAPSHOT_FORMAT,
    quality: int = SNAPSHOT_QUALITY,
) -> Path:
    """Persist an OpenCV BGR *frame* to disk.

    Parameters
    ----------
    frame:
        Raw BGR image array from OpenCV.
    directory:
        Target folder. Defaults to ``SCREENSHOTS_DIR``.
    prefix:
        Filename prefix (e.g. ``"detection"``).
    fmt:
        Image format extension without the leading dot (``"png"`` or ``"jpg"``).
    quality:
        JPEG quality 0-100 (ignored for PNG).

    Returns
    -------
    Path
        Absolute path of the saved file.
    """
    directory = Path(directory or SCREENSHOTS_DIR)
    ensure_dir(directory)

    filename = timestamped_name(prefix, fmt)
    dest = directory / filename

    params: list[int] = []
    if fmt.lower() in ("jpg", "jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif fmt.lower() == "png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]

    ok = cv2.imwrite(str(dest), frame, params)
    if ok:
        log.info("Frame saved → %s", dest)
    else:
        log.error("Failed to save frame to %s", dest)
        raise IOError(f"cv2.imwrite failed for path: {dest}")

    return dest


def clear_directory(directory: Path, pattern: str = "*") -> int:
    """Delete all files matching *pattern* inside *directory*.

    Returns the number of deleted files.
    """
    directory = Path(directory)
    if not directory.exists():
        return 0
    deleted = 0
    for f in directory.glob(pattern):
        if f.is_file():
            f.unlink()
            deleted += 1
    log.debug("Cleared %d file(s) from %s", deleted, directory)
    return deleted


def is_valid_image(path: str | Path) -> bool:
    """Return *True* if *path* points to a readable image file."""
    path = Path(path)
    if not path.is_file():
        return False
    suffix = path.suffix.lower()
    return suffix in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def is_valid_video(path: str | Path) -> bool:
    """Return *True* if *path* points to a recognised video file."""
    path = Path(path)
    if not path.is_file():
        return False
    suffix = path.suffix.lower()
    return suffix in {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm"}

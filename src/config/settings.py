"""
settings.py — Centralized configuration for the AI Face Detection System.

All tunable constants live here. Change them once; everything picks them up.
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parents[2]
ASSETS_DIR      = BASE_DIR / "assets"
MODELS_DIR      = BASE_DIR / "models"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
LOGS_DIR        = BASE_DIR / "logs"

# Ensure runtime directories exist
for _d in (SCREENSHOTS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Detection
# ──────────────────────────────────────────────
HAAR_CASCADE_PATH = (
    MODELS_DIR / "haarcascade_frontalface_default.xml"
)

# Detection hyperparameters (tweak for speed vs. accuracy)
SCALE_FACTOR        = 1.1      # Image pyramid scale-down ratio
MIN_NEIGHBORS       = 5        # Min overlapping rectangles to keep
MIN_FACE_SIZE       = (30, 30) # Smallest detectable face (px)
MAX_FACE_SIZE       = None     # None = unlimited

# Bounding-box style
BBOX_COLOR          = (0, 255, 128)   # Neon-green  (BGR)
BBOX_THICKNESS      = 2
LABEL_COLOR         = (0, 255, 128)
FONT_SCALE          = 0.55
FONT_THICKNESS      = 1

# ──────────────────────────────────────────────
# Webcam
# ──────────────────────────────────────────────
WEBCAM_INDEX        = 0
WEBCAM_WIDTH        = 1280
WEBCAM_HEIGHT       = 720
WEBCAM_FPS_TARGET   = 30
FRAME_QUEUE_SIZE    = 2        # Small buffer to cut latency

# ──────────────────────────────────────────────
# Auto-snapshot
# ──────────────────────────────────────────────
AUTO_SNAPSHOT_ENABLED  = True
AUTO_SNAPSHOT_COOLDOWN = 5.0   # Seconds between auto-saves
SNAPSHOT_FORMAT        = "png"
SNAPSHOT_QUALITY       = 95    # For JPEG

# ──────────────────────────────────────────────
# GUI
# ──────────────────────────────────────────────
APP_TITLE           = "AI Face Detection System"
APP_VERSION         = "1.0.0"
WINDOW_WIDTH        = 1280
WINDOW_HEIGHT       = 780
SIDEBAR_WIDTH       = 240
THEME               = "dark"

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
LOG_LEVEL           = "DEBUG"
LOG_FILE            = LOGS_DIR / "facedetect.log"
LOG_MAX_BYTES       = 5 * 1024 * 1024   # 5 MB
LOG_BACKUP_COUNT    = 3

# ──────────────────────────────────────────────
# Sound alert
# ──────────────────────────────────────────────
SOUND_ALERT_ENABLED = False  # Requires playsound; disabled by default

# ──────────────────────────────────────────────
# Performance
# ──────────────────────────────────────────────
DETECTION_RESIZE_WIDTH = 640   # Resize frame before detection (speed)
SKIP_FRAMES            = 0     # Detect every N+1 frames (0 = every frame)

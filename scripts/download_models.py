"""
scripts/download_models.py — Download required ML model files.

Run once before first launch:
    python scripts/download_models.py
"""

import urllib.request
import sys
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MODELS = {
    "haarcascade_frontalface_default.xml": (
        "https://raw.githubusercontent.com/opencv/opencv/master/"
        "data/haarcascades/haarcascade_frontalface_default.xml"
    ),
    "haarcascade_eye.xml": (
        "https://raw.githubusercontent.com/opencv/opencv/master/"
        "data/haarcascades/haarcascade_eye.xml"
    ),
    "haarcascade_smile.xml": (
        "https://raw.githubusercontent.com/opencv/opencv/master/"
        "data/haarcascades/haarcascade_smile.xml"
    ),
}


def download_all() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in MODELS.items():
        dest = MODELS_DIR / filename
        if dest.exists():
            print(f"  ✓  {filename} — already present, skipping.")
            continue
        print(f"  ↓  Downloading {filename} …", end="", flush=True)
        try:
            urllib.request.urlretrieve(url, str(dest))
            print(f" done  ({dest.stat().st_size // 1024} KB)")
        except Exception as exc:
            print(f"\n  ✗  Failed: {exc}", file=sys.stderr)


if __name__ == "__main__":
    print("\n=== AI Face Detection System — Model Downloader ===\n")
    download_all()
    print("\nAll models ready.  You can now run:  python run.py\n")

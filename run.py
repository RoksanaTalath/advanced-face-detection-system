"""
run.py — Convenience launcher at the project root.

Usage:
    python run.py
"""

import sys
import os

# Ensure project root is on the path so `src.*` imports work
sys.path.insert(0, os.path.dirname(__file__))

from src.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

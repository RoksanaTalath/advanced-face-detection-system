"""
utils/logger.py — Centralised logging setup.

Usage
-----
    from src.utils.logger import get_logger
    log = get_logger(__name__)
    log.info("Hello!")
"""

import logging
import logging.handlers
from pathlib import Path

from src.config.settings import LOG_LEVEL, LOG_FILE, LOG_MAX_BYTES, LOG_BACKUP_COUNT

# Console colour codes
_RESET  = "\033[0m"
_GREY   = "\033[90m"
_CYAN   = "\033[96m"
_YELLOW = "\033[93m"
_RED    = "\033[91m"
_BOLD   = "\033[1m"

_LEVEL_COLOURS = {
    logging.DEBUG:    _GREY,
    logging.INFO:     _CYAN,
    logging.WARNING:  _YELLOW,
    logging.ERROR:    _RED,
    logging.CRITICAL: _BOLD + _RED,
}


class _ColourFormatter(logging.Formatter):
    """Terminal formatter with ANSI colour per log level."""

    FMT = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s"
    DATE_FMT = "%H:%M:%S"

    def format(self, record: logging.LogRecord) -> str:
        colour = _LEVEL_COLOURS.get(record.levelno, _RESET)
        fmt = f"{colour}{self.FMT}{_RESET}"
        formatter = logging.Formatter(fmt, datefmt=self.DATE_FMT)
        return formatter.format(record)


def _build_root_logger() -> logging.Logger:
    """Configure the root logger once; subsequent calls are no-ops."""
    root = logging.getLogger("facedetect")
    if root.handlers:
        return root  # Already configured

    root.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.DEBUG))

    # ── Console handler ──────────────────────────────
    ch = logging.StreamHandler()
    ch.setFormatter(_ColourFormatter())
    root.addHandler(ch)

    # ── Rotating file handler ────────────────────────
    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    fh = logging.handlers.RotatingFileHandler(
        LOG_FILE,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    fh.setFormatter(
        logging.Formatter(
            "%(asctime)s  %(levelname)-8s  [%(name)s:%(lineno)d] — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root.addHandler(fh)
    return root


_ROOT = _build_root_logger()


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the *facedetect* namespace.

    Parameters
    ----------
    name:
        Typically ``__name__`` of the calling module.
    """
    return _ROOT.getChild(name.replace("src.", ""))

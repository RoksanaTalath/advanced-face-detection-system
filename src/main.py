"""
src/main.py — Application entry point.

Run directly:
    python -m src.main

Or via the project root helper:
    python run.py
"""

import sys

from src.utils.logger import get_logger
from src.gui.app import App

log = get_logger(__name__)


def main() -> int:
    """Initialise and launch the application.

    Returns
    -------
    int
        Exit code (0 = success, 1 = unhandled exception).
    """
    log.info("=" * 60)
    log.info("  AI Face Detection System — starting up")
    log.info("=" * 60)

    try:
        app = App()
        app.run()
        return 0
    except KeyboardInterrupt:
        log.info("Interrupted by user.")
        return 0
    except Exception as exc:  # noqa: BLE001
        log.critical("Unhandled exception: %s", exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""Per-run logging: console plus ``events.log`` in the run directory."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def configure_console(level: int = logging.INFO) -> None:
    root = logging.getLogger("synapse")
    if not any(getattr(h, "_synapse_console", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_FORMAT))
        handler._synapse_console = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(level)


def run_logger(run_id: str, run_dir: Path) -> logging.Logger:
    logger = logging.getLogger(f"synapse.run.{run_id}")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(run_dir / "events.log")
    handler.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(handler)
    return logger


def close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

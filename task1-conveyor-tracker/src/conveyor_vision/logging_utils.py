"""Structured logging helpers for the conveyor vision pipeline."""

from __future__ import annotations

import logging
import sys
from typing import Optional


def configure_logging(level: str = "INFO", logger_name: Optional[str] = None) -> logging.Logger:
    """Configure and return a structured logger for the conveyor vision system.

    Sets up a stream handler writing formatted timestamps, logger names,
    severity levels, and messages to stderr without duplicating handlers if
    called multiple times across modules.

    Args:
        level: Logging threshold name such as 'DEBUG', 'INFO', or 'WARNING'.
        logger_name: Optional logger hierarchy name; defaults to 'conveyor_vision'.

    Returns:
        A configured ``logging.Logger`` instance ready for pipeline use.
    """
    target_name = logger_name or "conveyor_vision"
    logger = logging.getLogger(target_name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s:%(funcName)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

    logger.debug("Entering configure_logging: target_name=%s level=%s", target_name, level)
    logger.debug("Exiting configure_logging: configured handlers=%d", len(logger.handlers))
    return logger


def get_logger(name: str) -> logging.Logger:
    """Retrieve a module-scoped child logger under the conveyor_vision namespace.

    Ensures the root package logger is initialized with default formatting if
    the caller has not explicitly invoked ``configure_logging`` beforehand.

    Args:
        name: Module path or identifier, typically ``__name__``.

    Returns:
        A ``logging.Logger`` inheriting the package-level configuration.
    """
    parent = logging.getLogger("conveyor_vision")
    if not parent.handlers:
        configure_logging("INFO", "conveyor_vision")
    child = logging.getLogger(name)
    child.debug("Entering get_logger: requested=%s", name)
    child.debug("Exiting get_logger: resolved=%s", child.name)
    return child

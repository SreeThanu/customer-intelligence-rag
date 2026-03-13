"""Structured logging configuration for the application."""

import logging
import sys
from src.utils.config import settings


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger with consistent formatting.

    Args:
        name: Typically ``__name__`` of the calling module.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    return logger

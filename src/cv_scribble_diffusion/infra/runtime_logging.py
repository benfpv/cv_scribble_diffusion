"""Log file and terminal output of the application."""

import logging
import os
from logging.handlers import RotatingFileHandler

from cv_scribble_diffusion.config import LoggingConfig

PACKAGE = "cv_scribble_diffusion"


def configure_logging(cfg: LoggingConfig) -> logging.Handler:
    """Send this package's messages to the log file and the terminal.

    Returns what writes the log file, or something that drops every message if
    there is none. Only the application calls this. A program that uses the engine
    decides for itself what happens to the messages.
    """
    if not cfg.enabled:
        return logging.NullHandler()

    to_terminal = logging.StreamHandler()
    to_terminal.setLevel(cfg.console_level)
    to_terminal.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    package = logging.getLogger(PACKAGE)
    package.setLevel(logging.DEBUG)  # the handlers decide
    package.handlers = [to_terminal]
    try:
        to_file = _log_file(cfg)
    except OSError as exc:
        package.warning("There will be no log file, because it cannot be written: %s", exc)
        return logging.NullHandler()
    package.addHandler(to_file)
    return to_file


def _log_file(cfg: LoggingConfig) -> RotatingFileHandler:
    os.makedirs(cfg.dir, exist_ok=True)
    to_file = RotatingFileHandler(
        os.path.join(cfg.dir, cfg.file_name),
        maxBytes=cfg.max_bytes,
        backupCount=cfg.backup_count,
        encoding="utf-8",
    )
    to_file.setLevel(cfg.level)
    to_file.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s"))
    return to_file


def get_logger(name: str) -> logging.Logger:
    """Get a module logger."""
    return logging.getLogger(name)

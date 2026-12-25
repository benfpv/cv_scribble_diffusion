"""Startup helpers and the command-line entry point."""

import logging
import os
import sys
import threading
import time
from contextlib import nullcontext
from typing import Optional

from cv_scribble_diffusion.config import ModelConfig, is_online_model
from cv_scribble_diffusion.config_file import ConfigError, load_config
from cv_scribble_diffusion.generation.interfaces import ModelError
from cv_scribble_diffusion.infra.runtime_logging import PACKAGE, configure_logging, get_logger

logger = get_logger(__name__)


class StartupProgress:
    """Small TTY-only progress indicator for slow model startup.

    It clears its line for every message that is logged in the meantime.
    """

    def __init__(self, label: str, stream=None, interval_s: float = 0.12, width: int = 22):
        self._label = label
        self._stream = stream if stream is not None else sys.stdout
        self._interval_s = interval_s
        self._width = max(8, width)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started_at = 0.0
        self._tick = 0
        self._write_lock = threading.Lock()
        self._last_len = 0

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, _exc, _tb):
        self.stop(success=exc_type is None)
        return False

    @property
    def enabled(self) -> bool:
        isatty = getattr(self._stream, "isatty", None)
        return bool(callable(isatty) and isatty())

    def start(self):
        if not self.enabled:
            return
        self._started_at = time.monotonic()
        self._stop.clear()
        for handler in logging.getLogger(PACKAGE).handlers:
            handler.addFilter(self._clear_line)
        self._draw()
        self._thread = threading.Thread(target=self._run, name="startup-progress", daemon=True)
        self._thread.start()

    def stop(self, success: bool = True):
        if not self.enabled:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval_s * 2)
        for handler in logging.getLogger(PACKAGE).handlers:
            handler.removeFilter(self._clear_line)
        elapsed = time.monotonic() - self._started_at
        self._write(f"{'Ready' if success else 'Startup failed'} after {elapsed:0.1f}s")
        self._stream.write("\n")
        self._stream.flush()

    def _run(self):
        while not self._stop.wait(self._interval_s):
            self._tick += 1
            self._draw()

    def _draw(self):
        elapsed = max(0.0, time.monotonic() - self._started_at)
        self._write(f"{self._label} {self._bar()} {elapsed:0.1f}s")

    def _bar(self) -> str:
        segment = max(3, self._width // 4)
        cycle = self._width + segment
        head = (self._tick % cycle) - segment
        chars = ["=" if head <= i < head + segment else "." for i in range(self._width)]
        return "[" + "".join(chars) + "]"

    def _write(self, text: str):
        """Replace the line."""
        with self._write_lock:
            self._stream.write("\r" + " " * self._last_len + "\r" + text)
            self._stream.flush()
            self._last_len = len(text)

    def _clear_line(self, _record: logging.LogRecord) -> bool:
        """A logging filter that lets every message through."""
        self._write("")
        return True


def _set_up_downloads(model: ModelConfig) -> bool:
    """Keep the Hugging Face libraries in this folder, and offline if nothing needs them online.

    They read these variables when they are imported. What the user has set stays.
    Returns whether something may be downloaded.
    """
    os.environ.setdefault("HF_HOME", os.path.abspath(os.path.join(".runtime", "huggingface")))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    sources = (model.base_model, model.controlnet, model.preview_decoder)
    online = any(is_online_model(source) for source in sources)
    if not online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    return online


def main() -> int:
    """Run the application. Returns the exit code of the program."""
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    log_file = configure_logging(cfg.logging)
    may_download = _set_up_downloads(cfg.model)

    print(f"Starting {cfg.ui.app_title}. Loading the models takes a while.", flush=True)
    try:
        # A download shows its own progress, which would be on the same line.
        with nullcontext() if may_download else StartupProgress("Loading"):
            # Importing PyTorch takes seconds, so do it while the progress is shown.
            from cv_scribble_diffusion.app.app import App
            from cv_scribble_diffusion.generation.pipeline import (
                DiffusionPipeline,
                send_library_messages_to,
            )

            send_library_messages_to(log_file)
            app = App(cfg, DiffusionPipeline(cfg.model, cfg.inference))
        app.run()
    except ModelError as exc:
        logger.error("%s", exc)
        return 1
    except Exception:
        logger.exception("Stopped because of an unexpected error")
        return 1
    return 0

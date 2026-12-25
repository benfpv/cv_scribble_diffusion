"""Keeps the drawing on disk, so that neither closing the app nor a crash loses it."""

import itertools
import os
import threading
from collections import deque
from datetime import datetime
from typing import Callable, Deque, List, Optional, Tuple

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.generation.drawing import Drawing
from cv_scribble_diffusion.generation.storage import load_drawing, save_drawing
from cv_scribble_diffusion.infra.runtime_logging import get_logger

logger = get_logger(__name__)

_LIMIT = 10  # files
_INTERVAL_SECONDS = 1.0
_PREFIX, _SUFFIX = "drawing_", ".npz"


class DrawingKeeper:
    """Writes the current drawing to a file whenever it has changed.

    Every start of the app and every cleared canvas begins another file, so a
    dot drawn by mistake never takes the place of an earlier work. An empty
    canvas is not written at all.
    """

    def __init__(self, folder: str, current: Callable[[], Drawing],
                 on_failure: Callable[[], None]):
        """*current* returns the drawing, and an empty *folder* means to keep none."""
        self._folder = folder
        self._current = current
        self._on_failure = on_failure
        self._name = _new_name()  # of the file for the current canvas
        self._cleared: Deque[Tuple[Drawing, str]] = deque()  # with the names of their files
        self._loaded: List[Drawing] = []
        self._written: Optional[Drawing] = None
        self._failing = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _names(self) -> List[str]:
        """The files in the folder that are the app's own, the oldest first."""
        try:
            return sorted(n for n in os.listdir(self._folder) if n.startswith(_PREFIX))
        except OSError:
            return []

    def load(self, size: Size) -> List[Drawing]:
        """The kept drawings of *size*, the latest last."""
        if self._folder:
            for name in self._names():
                if name.endswith(_SUFFIX):
                    try:
                        path = os.path.join(self._folder, name)
                        self._loaded.append(load_drawing(path, size))
                    except ValueError as exc:
                        logger.info("%s is left out: %s", name, exc)
        return list(self._loaded)

    def start(self):
        """Look for changes from now on, on a thread of its own."""
        if self._folder:
            self._thread = threading.Thread(target=self._run, name="keeper", daemon=True)
            self._thread.start()

    def cleared(self, drawing: Drawing):
        """The canvas was cleared of *drawing*, so what comes next gets another file."""
        if self._folder:
            self._cleared.append((drawing, self._name))
            self._name = _new_name()

    def stop(self):
        """Write what has changed since the last time and end."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()

    def _run(self):
        while not self._stop_event.wait(_INTERVAL_SECONDS):
            self._keep_all()
        self._keep_all()

    def _keep_all(self):
        while self._cleared:
            self._keep(*self._cleared.popleft())
        # The name comes first: a drawing that is cleared right now belongs to the old one.
        name = self._name
        self._keep(self._current(), name)

    def _keep(self, drawing: Drawing, name: str):
        known = [*self._loaded, self._written] if self._written else self._loaded
        if not drawing.has_strokes or any(_same(drawing, kept) for kept in known):
            return
        try:
            os.makedirs(self._folder, exist_ok=True)
            save_drawing(drawing, os.path.join(self._folder, name))
            self._written = drawing
            for old in self._names()[:-_LIMIT]:
                os.remove(os.path.join(self._folder, old))
            self._failing = False
        except OSError as exc:  # the current drawing is tried again the next time
            if not self._failing:
                self._failing = True
                logger.warning("The drawing cannot be kept: %s", exc)
                self._on_failure()


_numbers = itertools.count()


def _new_name() -> str:
    """A name after all the others. The number is there because clocks can stand still a while."""
    return f"{_PREFIX}{datetime.now():%Y%m%d_%H%M%S_%f}_{next(_numbers):06d}{_SUFFIX}"


def _same(drawing: Drawing, other: Drawing) -> bool:
    """Whether both are the same work. An undo or a redo makes a copy of a drawing."""
    return (drawing.strokes is other.strokes and drawing.picture is other.picture
            and drawing.prompt == other.prompt and drawing.quality == other.quality)

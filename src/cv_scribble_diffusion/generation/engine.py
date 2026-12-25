"""The engine: turns strokes into pictures.

It knows nothing about windows, mice, or web pages. A front end adds strokes and
learns about the pictures through an :class:`EngineView`::

    cfg = AppConfig()
    engine = Engine(cfg, DiffusionPipeline(cfg.model, cfg.inference), view)
    engine.start()
    engine.add_strokes(mask)
"""

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

from cv_scribble_diffusion.config import AppConfig
from cv_scribble_diffusion.generation.drawing import Drawing, StrokeColour
from cv_scribble_diffusion.generation.interfaces import EngineView, PicturePipeline
from cv_scribble_diffusion.generation.state import GenerationState, Mode, Phase, new_seed
from cv_scribble_diffusion.generation.worker import GenerationWorker
from cv_scribble_diffusion.infra.debug import DebugWriter
from cv_scribble_diffusion.infra.runtime_logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class EngineStatus:
    """What the engine is doing, as a front end may show it."""
    phase: Phase
    mode: Mode
    steps: Optional[int]  # of the picture being generated, or else of the one there is
    max_steps: int        # the quality rises up to here
    picture_count: int    # since the start
    error: Optional[str]  # of the latest try, until a picture succeeds
    can_undo: bool        # whether there is a step to take back
    can_redo: bool        # and one that was taken back


class Engine:
    """Generates pictures from strokes on its own thread.

    Every method can be called from any thread and returns at once. Whatever
    changes the drawing is a step that :meth:`undo` takes back, with its picture.
    """

    def __init__(self, cfg: AppConfig, pipeline: PicturePipeline,
                 view: Optional[EngineView] = None):
        self._cfg = cfg.inference
        self._view = view or EngineView()
        self._state = GenerationState(cfg.inference)
        self._worker = GenerationWorker(
            cfg.inference, pipeline, self._view, DebugWriter(cfg.debug), self._state)

    # -- lifecycle ------------------------------------------------------------

    def start(self):
        """Start generating. Strokes can be added before that."""
        self._worker.start()

    def request_stop(self):
        """Tell the engine to end, without waiting for it."""
        self._worker.request_stop()

    def stop(self, timeout: float = 2.0):
        """End the engine, waiting for a step that is running for *timeout* seconds."""
        self._worker.stop(timeout)

    @property
    def running(self) -> bool:
        return self._worker.running

    # -- what there is --------------------------------------------------------

    @property
    def drawing(self) -> Drawing:
        """The strokes and the picture as they are now."""
        return self._state.drawing

    @property
    def status(self) -> EngineStatus:
        state = self._state
        with state.lock:
            quality = state.drawing.quality
            if state.phase is Phase.GENERATING:
                quality = state.current_quality
            return EngineStatus(state.phase, state.mode, quality.steps if quality else None,
                                state.max_steps, state.picture_count, state.error,
                                state.history.can_undo, state.history.can_redo)

    def remember(self, drawings: Iterable[Drawing]):
        """Let :meth:`undo` go back to these *drawings*, from an earlier run, the last one first."""
        self._state.remember(drawings)

    # -- edits ----------------------------------------------------------------

    def add_strokes(self, ink: np.ndarray, colour: Optional[StrokeColour] = None,
                    continues: bool = False):
        """Add *ink*, a uint8 mask of the picture's height and width, to the strokes.

        The picture gets the *colour* (red, green, blue) around it, or without one
        whatever the models choose. Ink that *continues* the last stroke is undone
        together with it.
        """
        with self._state.lock:
            drawing = self._state.drawing.with_ink(ink, colour)
            if ink.any():
                self._state.edit(drawing, undoable=not continues)

    def erase(self, mask: np.ndarray, continues: bool = False) -> bool:
        """Remove the strokes under *mask*, which is like the ink of :meth:`add_strokes`.

        Returns whether there were any. What *continues* the last edit is undone
        together with it.
        """
        with self._state.lock:
            before = self._state.drawing
            drawing = before.without(mask)
            if drawing is before:
                return False
            if not drawing.has_strokes:
                self._empty(undoable=not continues)
                return True
            self._state.edit(drawing, undoable=not continues)
            if self._state.drawing.finished:  # only what was not finished yet is gone
                self._state.restart()
                self._view.picture_replaced(self._state.drawing.picture)
            return True

    def set_prompt(self, prompt: str):
        """Use another prompt, also for what is already drawn."""
        with self._state.lock:
            drawing = self._state.drawing
            if prompt != drawing.prompt:
                # On an empty canvas there is nothing yet that an undo could bring back.
                self._state.edit(drawing.with_prompt(prompt), undoable=drawing.has_strokes)

    def paint_anew(self) -> bool:
        """Paint another picture of the same strokes. Returns whether there are any."""
        with self._state.lock:
            drawing = self._state.drawing
            if drawing.has_strokes:
                self._state.edit(drawing.with_seed(new_seed()))
            return drawing.has_strokes

    def clear(self) -> bool:
        """Start again from nothing. Returns whether there was anything."""
        with self._state.lock:
            if not self._state.drawing.has_strokes:
                return False
            self._empty()
            return True

    def _empty(self, undoable: bool = True):
        """Make an empty canvas the current drawing, whatever is being generated."""
        prompt = self._state.drawing.prompt
        self._state.edit(Drawing.blank(self._cfg.image_size, prompt, new_seed()), undoable)
        self._show(self._state.drawing)

    def undo(self) -> bool:
        """Go back to the drawing before the last step. Returns whether there was one.

        In the mode VARY this is the picture before, and to keep it the mode
        changes to REFINE.
        """
        with self._state.lock:
            return self._show(self._state.history.undo(self._state.drawing))

    def redo(self) -> bool:
        """Take back the last undo. Returns whether there was one."""
        with self._state.lock:
            return self._show(self._state.history.redo(self._state.drawing))

    def _show(self, drawing: Optional[Drawing]) -> bool:
        """Make *drawing*, if there is one, the current one with the picture it has."""
        if drawing is None:
            return False
        self._state.go_to(drawing)
        self._view.picture_replaced(drawing.picture)
        return True

    # -- settings ---------------------------------------------------------------

    def set_mode(self, mode: Mode):
        """Change what happens while nothing is drawn. The picture stays as it is."""
        with self._state.lock:
            if mode is not self._state.mode:
                self._state.keep()
                self._state.mode = mode
                self._state.restart()

    def set_max_steps(self, steps: int) -> int:
        """Change the number of steps at which a picture is finished.

        Returns the new one, which is within the limits of the settings.
        """
        with self._state.lock:
            steps = max(self._cfg.min_inference_steps, min(steps, self._cfg.runtime_step_cap))
            if steps != self._state.max_steps:
                self._state.limit_steps(steps)
            return steps

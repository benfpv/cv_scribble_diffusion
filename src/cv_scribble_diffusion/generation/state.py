"""State shared by the front end and the worker thread.

The front end edits the drawing and drops pictures (clear, undo); the worker
takes what is to be painted next and hands in the result. Both change the drawing
together with the rest, so there is one lock for all of it: hold ``state.lock``
around any change that must be seen as a whole.
"""
import enum
import random
import threading
import time
from dataclasses import dataclass, replace
from typing import Iterable, Optional

import numpy as np
from PIL import Image

from cv_scribble_diffusion.config import InferenceConfig
from cv_scribble_diffusion.generation.drawing import Drawing, Quality
from cv_scribble_diffusion.generation.history import History

_RESTS_AFTER = 0.2  # seconds without an edit, after which a stroke is taken to be whole


class Mode(enum.Enum):
    """What happens while nothing is drawn. The values are the ones in config.toml."""
    REFINE = "refine"  # the picture gets better until it is finished
    VARY = "vary"      # another picture follows, again and again


class Phase(enum.Enum):
    """Where the current generation cycle stands."""
    IDLE = "idle"              # Nothing to generate
    READY = "ready"            # A cycle is requested
    GENERATING = "generating"  # The worker is running a cycle
    RESETTING = "resetting"    # That cycle was dropped; the worker has yet to let go


@dataclass(frozen=True)
class Job:
    """What one cycle works from. Edits during the cycle do not change it."""
    drawing: Drawing
    quality: Quality
    is_variation: bool = False  # another picture instead of a better one


def new_seed() -> int:
    """A number for noise that has not been used yet, as good as certainly."""
    return random.randrange(2 ** 32)


class GenerationState:
    """What is drawn, what is being generated from it, and what comes next."""

    def __init__(self, cfg: InferenceConfig):
        # A Condition is re-entrant: the methods below can be called with the
        # lock already held.
        self.lock = threading.Condition()
        self.phase = Phase.IDLE
        self.mode = Mode(cfg.mode)
        self.drawing = Drawing.blank(cfg.image_size, cfg.prompt, new_seed())
        self.history = History()
        self.fastest = Quality(cfg.min_inference_steps, full_size=False)
        self.max_steps = cfg.max_inference_steps
        self.current_quality = self.fastest  # of the latest cycle
        self.picture_count = 0
        self.error: Optional[str] = None
        self._steps_change = cfg.inference_steps_change
        self._edits = 0
        self._edited_at = 0.0
        self._job: Optional[Job] = None  # the latest one
        self._cuts_a_stroke = False  # whether that one has only the beginning of a stroke
        self._wants_better = False  # whether the picture is to be refined further

    # -- front end ------------------------------------------------------------

    def edit(self, drawing: Drawing, undoable: bool = True):
        """Make *drawing*, an edited version of the current one, the current one.

        If it is not *undoable*, it goes on with the stroke of the last edit, and an undo
        takes back both. If nothing in it is left to be painted, it is finished at once,
        with its base as the picture.
        """
        with self.lock:
            if undoable:
                self.keep()
                self.history.add(self.drawing)
            elif self._job is not None and not self.is_outdated(self._job):
                self._cuts_a_stroke = True
            self._edited_at = time.monotonic()
            if drawing.has_strokes and not drawing.needs_painting:
                best = Quality(self.max_steps, full_size=True)
                drawing = drawing.painted(drawing.base, drawing.base_cover, best, finished=True)
            self._edits += 1
            self.drawing = replace(drawing, automatic=False, edit=self._edits)
            self._wants_better = not drawing.finished
            self.request()

    def keep(self):
        """The user goes on from the current picture, so it is not just one of many."""
        with self.lock:
            self.drawing = replace(self.drawing, automatic=False)

    def go_to(self, drawing: Drawing):
        """Return to a *drawing* of the history as it was, whatever is being generated."""
        with self.lock:
            if drawing.has_strokes:
                self.mode = Mode.REFINE  # or it would be replaced again at once
            self.drawing = replace(drawing, automatic=False)
            self._wants_better = not drawing.finished
            self.error = None
            self.restart()

    def remember(self, drawings: Iterable[Drawing]):
        """Put *drawings* into the history, as if they had been made one after the other."""
        with self.lock:
            for drawing in drawings:
                self.history.add(drawing)

    def restart(self):
        """Drop the requested or running cycle and look anew at what is to be done."""
        with self.lock:
            if self.phase is Phase.GENERATING:
                self.phase = Phase.RESETTING
            # A cycle that is still running settles the state when it lets go.
            if self.phase is not Phase.RESETTING:
                self.settle()

    def request(self):
        """Ask for a cycle if there is something to do. One that is running will do."""
        with self.lock:
            if self.phase in (Phase.IDLE, Phase.READY):
                self.settle()

    def limit_steps(self, max_steps: int):
        """Change the number of steps at which a picture is finished."""
        with self.lock:
            self.max_steps = max_steps
            quality = self.drawing.quality
            if quality is not None:
                best = self._is_best(quality)
                self._wants_better = not best and self.drawing.needs_painting
                self.drawing = replace(self.drawing, finished=self.drawing.finished or best)
            self.request()

    def _is_best(self, quality: Quality) -> bool:
        return quality.full_size and quality.steps >= self.max_steps

    # -- worker ---------------------------------------------------------------

    def take_job(self, timeout: float) -> Optional[Job]:
        """Wait for a request and take it. Returns None if there is none in time."""
        with self.lock:
            if not self.lock.wait_for(lambda: self.phase is Phase.READY, timeout):
                return None
            self.phase = Phase.GENERATING
            job = self._next_job()
            self.current_quality = job.quality
            self._job, self._cuts_a_stroke = job, False
            return job

    def _next_job(self) -> Job:
        drawing = self.drawing
        if drawing.quality is None:
            return Job(drawing, self.fastest)
        if self.mode is Mode.VARY:
            best = Quality(self.max_steps, full_size=True)
            if self.varies_next:
                return Job(drawing.with_seed(new_seed()), best, is_variation=True)
            return Job(drawing, best)
        steps = min(drawing.quality.steps + self._steps_change, self.max_steps)
        return Job(drawing, Quality(steps, full_size=True))

    @property
    def varies_next(self) -> bool:
        """Whether the next cycle makes another picture instead of a better one."""
        with self.lock:
            return self.mode is Mode.VARY and self.drawing.finished

    def is_outdated(self, job: Job) -> bool:
        """Whether the user changed something since the cycle started."""
        return job.drawing.edit != self.drawing.edit

    def misses_half_a_stroke(self) -> bool:
        """Whether the latest cycle started in the middle of a stroke that is whole by now."""
        with self.lock:
            rests = time.monotonic() - self._edited_at >= _RESTS_AFTER
            return self._cuts_a_stroke and rests

    def finish(self, job: Job, scene: Image.Image, cover: np.ndarray):
        """Take over what a cycle painted, and how much of it shows."""
        with self.lock:
            best = self._is_best(job.quality)
            painted = job.drawing.painted(scene, cover, job.quality,
                                          finished=job.drawing.finished or best)
            self.picture_count += 1
            self.error = None
            if job.is_variation:
                self.history.add(self.drawing)
                self.drawing = replace(painted, automatic=True)
            elif self.is_outdated(job):
                # The picture belongs to the drawing in the history that it was made
                # from, or an undo would come back to one without. What was edited
                # after that shows it until it has a picture of its own.
                def with_picture(drawing: Drawing) -> Drawing:
                    if drawing.edit > job.drawing.edit:
                        return drawing.showing(painted)
                    is_its_own = drawing.edit == job.drawing.edit and drawing.quality is None
                    return painted if is_its_own else drawing

                self.history.update(with_picture)
                self.drawing = self.drawing.showing(painted)
            else:
                self.drawing = painted
                self._wants_better = not best

    def settle(self):
        """End a cycle, finished or dropped, and go on if there is something to do."""
        with self.lock:
            wanted = self._wants_better or self.mode is Mode.VARY
            self.phase = Phase.READY if wanted and self.drawing.has_strokes else Phase.IDLE
            self.lock.notify_all()

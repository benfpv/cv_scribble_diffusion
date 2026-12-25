"""Background worker: owns the thread that runs the models.

It shares a :class:`~cv_scribble_diffusion.generation.state.GenerationState`
with the front end: the front end requests and drops cycles, the worker runs them.
"""
import math
import threading
import time
from typing import Optional

import cv2
import numpy as np

from cv_scribble_diffusion.config import InferenceConfig, Size
from cv_scribble_diffusion.generation.areas import KINDS
from cv_scribble_diffusion.generation.drawing import Areas
from cv_scribble_diffusion.generation.inputs import (
    build_inpaint_inputs,
    crop_around,
    cut,
    new_strokes,
)
from cv_scribble_diffusion.generation.interfaces import (
    EngineView,
    PicturePipeline,
    PictureTooLargeError,
)
from cv_scribble_diffusion.generation.state import GenerationState, Job, Phase
from cv_scribble_diffusion.infra.debug import DebugWriter
from cv_scribble_diffusion.infra.runtime_logging import get_logger
from cv_scribble_diffusion.utils.geometry import Region

logger = get_logger(__name__)


_STOP_CHECK_SECONDS = 0.1
_SHOWN_CHECK_SECONDS = 0.02  # a new stroke waits this long at most
_FAILURES_BEFORE_WARNING = 5
_FIRST_RETRY_SECONDS = 0.25
_MAX_RETRY_SECONDS = 4.0
_SHARE_AFTER_FAILURE = 0.75  # of the pixels that did not fit into memory


class _CycleDropped(Exception):
    """Ends a cycle whose picture nobody is waiting for any more."""


class GenerationWorker:
    """Runs generation cycles on a background thread."""

    def __init__(self, cfg: InferenceConfig, pipeline: PicturePipeline, view: EngineView,
                 debug: DebugWriter, state: GenerationState):
        self._cfg = cfg
        self._kind = KINDS[cfg.area](cfg.mask_dilate)
        self._pipe = pipeline
        self._view = view
        self._debug = debug
        self._state = state

        self._cycle = 0
        # Only a finished picture clears this: a failing pipeline has nothing to
        # do with what is drawn.
        self._failures_in_a_row = 0
        self._too_large: Optional[int] = None  # pixels that did not fit into memory
        self._made_room = False  # whether a first picture was given up since the last picture

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle ------------------------------------------------------------

    def start(self):
        """Start the thread."""
        self._thread = threading.Thread(target=self._run, name="diffusion", daemon=True)
        self._thread.start()

    def request_stop(self):
        """Tell the thread to end at its next check, without waiting for it."""
        self._stop_event.set()

    def stop(self, timeout: float):
        """Tell the thread to end and wait briefly for it."""
        self.request_stop()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                logger.warning("The models are still running; leaving without them")

    @property
    def running(self) -> bool:
        """Whether the thread has been started and has not ended."""
        return self._thread is not None and self._thread.is_alive()

    # -- loop -----------------------------------------------------------------

    def _run(self):
        """Run a cycle whenever one is requested, until told to stop."""
        while not self._stop_event.is_set():
            job = self._state.take_job(timeout=_STOP_CHECK_SECONDS)
            if job is None:
                continue
            self._cycle += 1
            try:
                self._generate(job)
                self._failures_in_a_row = 0
            except _CycleDropped:
                logger.debug("Cycle %s dropped", self._cycle)
                self._state.settle()
            except Exception as exc:
                logger.exception("Cycle %s failed", self._cycle)
                self._handle_failure(exc)

    def _handle_failure(self, exc: Exception):
        """Report a failed cycle, then wait longer after each one in a row."""
        self._failures_in_a_row += 1
        message = str(exc) or type(exc).__name__
        if self._failures_in_a_row >= _FAILURES_BEFORE_WARNING:
            message = f"Failed {self._failures_in_a_row} times, see the log: {message}"
        with self._state.lock:
            # After a clear or undo the user is done with this cycle, and its
            # error would stay until the next picture, if there is one.
            if self._state.phase is Phase.GENERATING:
                self._state.error = message
            self._state.settle()
        pause = _FIRST_RETRY_SECONDS * 2 ** (self._failures_in_a_row - 1)
        self._stop_event.wait(min(pause, _MAX_RETRY_SECONDS))

    # -- one cycle ------------------------------------------------------------

    def _generate(self, job: Job):
        """Generate one picture, and leave time to show it if another one follows."""
        drawing, steps = job.drawing, job.quality.steps
        areas = shown = self._kind.areas(drawing)
        if not job.quality.full_size:
            shown = self._kind.areas_at_first(drawing, areas)
        region, full_size = self._choose_size(job, areas)
        self._announce_start(job, region, shown)

        inputs = build_inpaint_inputs(drawing, areas, region, full_size, self._cfg.mask_dilate)
        logger.debug("Cycle %s: steps=%s size=%s region=%s seed=%s",
                     self._cycle, steps, inputs.size, region, drawing.seed)
        self._debug.save_cycle(drawing.base, region, inputs, steps)

        def on_step(step, total_steps, preview):
            self._stop_if_dropped()
            self._stop_if_outdated(job)
            self._view.step_finished(step, total_steps, preview)

        started = time.perf_counter()
        try:
            result = self._pipe.generate(inputs, drawing.prompt, steps, on_step)
        except PictureTooLargeError:
            width, height = inputs.size
            self._too_large = min(width * height, self._too_large or width * height)
            raise
        self._debug.save("result", result)
        # Without the lock, for which the front end would have to wait.
        scene = drawing.scene_with(result, region, shown)
        cover = self._kind.cover(drawing, np.asarray(scene), shown)
        seconds = time.perf_counter() - started

        with self._state.lock:
            self._stop_if_dropped()
            # A variation would replace what was edited, and a first picture can be of half a
            # stroke. Any other is kept if something was edited, because it is there now.
            if job.is_variation or job.quality == self._state.fastest:
                self._stop_if_outdated(job)
            self._state.finish(job, scene, cover)
            self._made_room = False
            self._view.picture_ready(self._state.drawing.picture, seconds)
        logger.debug("Cycle %s finished in %.3f s", self._cycle, seconds)

        self._wait_until_shown(job)
        self._state.settle()

    def _choose_size(self, job: Job, areas: Areas) -> tuple[Optional[Region], Size]:
        """The part to generate and the size of a full picture, within the memory there is."""
        cfg = self._cfg
        region = crop_around(job.drawing.strokes, areas.painted, cfg)
        if region is not None:
            x1, y1, x2, y2 = region
            if not self._fits((x2 - x1, y2 - y1)):
                region = None
        size = cfg.image_size if job.quality.full_size else cfg.quickest_size
        if not self._fits(size):
            width, height = cfg.image_size
            size = cfg.scaled_size(
                math.sqrt(_SHARE_AFTER_FAILURE * self._too_large / (width * height)))
        return region, size

    def _fits(self, size: Size) -> bool:
        return self._too_large is None or size[0] * size[1] < self._too_large

    def _announce_start(self, job: Job, region: Optional[Region], shown: Areas):
        """Tell the front end what is generated, and where something new is drawn.

        The picture will only change what is *shown* of it.
        """
        added, news = new_strokes(job.drawing), (None, None)
        if added.any():
            answer = cv2.min(self._kind.answer(job.drawing, added), shown.painted)
            news = cut(added, region), cut(answer, region)
        # Without the lock: the front end may prepare its animation in here, and
        # its display would have to wait for that.
        self._view.generation_started(
            region, *news, varied_strokes=job.drawing.strokes if job.is_variation else None)

    def _wait_until_shown(self, job: Job):
        """Give the front end time to show the picture before another one replaces it.

        A better one of the same strokes need not wait, nor does something new.
        """
        while (self._state.varies_next
               and not self._view.wait_until_shown(_SHOWN_CHECK_SECONDS)):
            self._stop_if_dropped()
            if self._state.is_outdated(job):
                return

    def _stop_if_dropped(self):
        """End the cycle after a clear, an undo, or the like, or because the engine stops."""
        if self._stop_event.is_set() or self._state.phase is Phase.RESETTING:
            raise _CycleDropped

    def _stop_if_outdated(self, job: Job):
        """End the cycle to make room for something newer.

        A cycle at the fastest quality only makes room for the rest of its own stroke, once
        that is drawn, and never twice in a row. Otherwise someone who keeps drawing would
        never see a picture.
        """
        if not self._state.is_outdated(job):
            return
        if job.quality == self._state.fastest:
            if self._made_room or not self._state.misses_half_a_stroke():
                return
            self._made_room = True
        raise _CycleDropped

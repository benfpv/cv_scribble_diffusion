"""Where the paint of new strokes is, since when, and which colour it has there.

The paint sets out from the ink and goes from cell to cell. When it arrives in one is
worked out from its neighbours, so it always hangs together, and only from one frame to
the next, so it can start from any ink at any time.

The closest ink decides how a cell is to look. Where paint has already arrived, it only
gets there little by little, so new ink next to it or an answer to it changes nothing
with a jump.
"""

import math

import cv2
import numpy as np

from cv_scribble_diffusion.ui.reveal.fields import smooth
from cv_scribble_diffusion.ui.reveal.spreads import Spread
from cv_scribble_diffusion.ui.shapes import Colour
from cv_scribble_diffusion.utils.strokes import reach_of

_NEVER = 1e9
_PAUSE = 0.1  # seconds without a step, after which none of them count
_AHEAD = 0.05  # seconds that are worked out in advance
_MAX_SWEEPS = 8  # cells the paint can advance from one frame to the next
_EDGE = 3.0  # cells in which the paint at least fades out at its end
_FILL_SECONDS = 0.4  # in which a cell with a little paint gets all of it
_DRY_SECONDS = 0.6
_MIX_SECONDS = 0.15  # in which most of another colour is taken on

_STRAIGHT = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
_DIAGONAL = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], dtype=np.uint8)


class Front:
    """The paint on the canvas. All times are in seconds of the same clock."""

    def __init__(self, spread: Spread, limit: float):
        """*limit* is how many cells from its ink the paint may go at most."""
        self._straight = 1.0 / spread.speed  # seconds from a cell to the next
        self._diagonal = self._straight * 2 ** 0.5
        self._reach, self._fades = spread.reach, spread.fades
        self._limit = limit
        self.clear()

    def clear(self):
        """Take all paint away at once."""
        shape = self._straight.shape
        # float32 is only exact enough for short times, so they count from the first ink.
        self._zero = 0.0
        self._now = 0.0
        self._last_ink = 0.0
        self._came = np.full(shape, _NEVER, dtype=np.float32)
        self._dries = np.full(shape, _NEVER, dtype=np.float32)
        self._distance = np.full(shape, _NEVER, dtype=np.float32)  # to the closest ink
        self._wanted = np.zeros(shape, dtype=np.float32)  # how much paint it brings
        self._wanted_colours = np.zeros((*shape, 3), dtype=np.float32)
        self.presence = np.zeros(shape, dtype=np.float32)  # and how much is there, from 0 to 1
        self.colours = np.zeros((*shape, 3), dtype=np.float32)  # as blue, green, and red
        self.wet = False  # whether there is any paint
        self._changes_until = 0.0

    def add(self, ink: np.ndarray, colour: Colour, width: float, now: float):
        """Let paint of a *colour* set out from *ink*, a mask of lines *width* cells wide."""
        if not self.wet:
            self.clear()
            self._zero, self.wet = now, True
        now -= self._zero
        if now - self._now > _PAUSE:
            self._now = now
        distance = cv2.distanceTransform(
            np.where(ink > 0, np.uint8(0), np.uint8(255)), cv2.DIST_L2, cv2.DIST_MASK_5)
        reach = reach_of(width, self._limit)
        closer = distance <= self._distance
        ends = np.minimum(reach * self._reach, self._limit)
        np.copyto(self._distance, distance, where=closer)
        fades_in = np.maximum(ends * self._fades, _EDGE)
        np.copyto(self._wanted, smooth((ends - distance) / fades_in), where=closer)
        self._dries[closer] = _NEVER
        cv2.copyTo(np.full_like(self._wanted_colours, colour), closer.view(np.uint8),
                   self._wanted_colours)
        self._came[(ink > 0) & (self._came > now)] = now
        self._last_ink = now
        self._change_until(now + _FILL_SECONDS)

    def answered(self, begun: float, delays: np.ndarray, now: float):
        """Let the paint dry after its *delays*, because a picture is there that began then.

        If ink was added later, all of the paint stays: another picture is on its way, and
        until then the paint fills what this one leaves dark.
        """
        if not self.wet or begun - self._zero < self._last_ink:
            return
        now -= self._zero
        np.minimum(self._dries, np.float32(now) + delays, out=self._dries)
        self._change_until(now + float(delays.max()) + _DRY_SECONDS)

    def step(self, now: float):
        """Bring the paint to where it is *now*."""
        if not self.wet:
            return
        before, self._now = self._now, now - self._zero
        self._advance(before)
        self._ease(before)
        self._forget_dry_paint()

    def still(self, settles: float) -> bool:
        """Whether nothing changes any more for paint that *settles* within some seconds."""
        return not self.wet or self._now > self._changes_until + settles

    @property
    def age(self) -> np.ndarray:
        """For how many seconds the paint has been in each cell; below 0 where it is not."""
        return np.float32(self._now) - self._came

    # -- parts of a step --------------------------------------------------------

    def _change_until(self, then: float):
        self._changes_until = max(self._changes_until, then)

    def _advance(self, before: float):
        """Let the paint go on to the cells that it reaches."""
        for _ in range(_MAX_SWEEPS):
            comes = np.minimum(cv2.erode(self._came, _STRAIGHT) + self._straight,
                               cv2.erode(self._came, _DIAGONAL) + self._diagonal)
            # Not before the last frame, so that it shows up from nothing.
            np.maximum(comes, before, out=comes)
            sooner = ((comes < self._came) & (comes < self._now + _AHEAD) & (self._wanted > 0))
            if not sooner.any():
                break
            np.copyto(self._came, comes, where=sooner)
            self._change_until(self._now)

    def _ease(self, before: float):
        """Go on towards what the closest ink wants."""
        seconds = self._now - before
        unseen = self._came >= before  # so it can be what is wanted at once
        wanted = np.where(self._dries < self._now, np.float32(0.0), self._wanted)
        change = np.clip(wanted - self.presence, -seconds / _DRY_SECONDS, seconds / _FILL_SECONDS)
        self.presence += change
        np.copyto(self.presence, wanted, where=unseen)
        cv2.accumulateWeighted(
            self._wanted_colours, self.colours, 1.0 - math.exp(-seconds / _MIX_SECONDS))
        cv2.copyTo(self._wanted_colours, unseen.view(np.uint8), self.colours)

    def _forget_dry_paint(self):
        """Make the cells that are dry as if there had never been any paint."""
        dry = (self._dries < self._now) & (self.presence <= 0.0)
        if dry.any():
            for field in (self._came, self._distance, self._dries):
                field[dry] = _NEVER
            self._wanted[dry] = 0.0
            self.wet = bool((self._came < _NEVER).any())

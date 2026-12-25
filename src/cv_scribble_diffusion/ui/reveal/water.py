"""Water that carries ink along: the Navier-Stokes equations on a small grid.

Ink sets the water moving in curls, and what flows into a place has to flow out of it
again. The water is worked out in ticks of the same length, so it moves alike at any
frame rate, and it comes to rest some time after the last ink.
"""

import cv2
import numpy as np

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.ui.reveal.fields import clouds, smooth

RESTS = 2.4  # seconds after the last ink

_MOST_CELLS = 128  # for the flow, along the longer side; the ink is on the finer grid
_TICK = 1 / 60  # seconds
_MOST_TICKS = 4  # from one frame to the next; a slow computer sees the water move slower
_CALMS_DOWN = 0.8  # seconds before it rests in which it slows down
_HOLDS = 3.0  # how much ink a line holds, as a multiple of what a cell of water can take
_POURS = 0.05  # the share of it that gets into the water in one tick
_CURL = 0.10  # how strongly ink moves the water
_FRICTION = 0.985
_FASTEST = 0.6  # cells of the flow in one tick, or the ink would skip instead of glide
_THINS = 0.9965


class Water:
    """The water on the canvas, and how much ink is in each of its cells."""

    def __init__(self, size: Size, rng: np.random.Generator):
        """*size* (w, h) is the grid of the ink."""
        self._size = width, height = size
        share = min(_MOST_CELLS / max(size), 1.0)
        self._flow_size = max(1, round(width * share)), max(1, round(height * share))
        self._finer = np.float32([width, height]) / np.float32(self._flow_size)
        self._places, self._flow_places = _places(size), _places(self._flow_size)

        curls = clouds(self._flow_size, (16, 8, 4), rng)
        self._curls = np.stack([_slope(curls, 0), -_slope(curls, 1)], axis=2)
        across, down = self._flow_size
        x, y = np.meshgrid(np.fft.rfftfreq(across), np.fft.fftfreq(down))
        self._waves = np.stack([x, y], axis=2).astype(np.float32)
        self._lengths = np.maximum((self._waves ** 2).sum(axis=2, keepdims=True), 1e-9)
        self.clear()

    def clear(self):
        """Take all ink out, and let the water stand still."""
        width, height = self._size
        across, down = self._flow_size
        self.ink = np.zeros((height, width), dtype=np.float32)  # from 0 to 1
        self._pours = np.zeros_like(self.ink)  # what has yet to get into the water
        self._flow = np.zeros((down, across, 2), dtype=np.float32)  # cells a tick
        self._now = -np.inf
        self._time_left = 0.0
        self._ticks = 0  # since the last ink

    def add(self, ink: np.ndarray, width: float, now: float):
        """Pour in the ink of lines, a mask, that are *width* cells wide."""
        lines = np.where(ink > 0, np.float32(1), np.float32(0))
        # A thin line brings little, or a detailed drawing would drown in it.
        soft = cv2.GaussianBlur(lines, (0, 0), 0.5 + width / 3) * min(2.2, 0.8 + width / 2)
        np.maximum(self._pours, np.minimum(soft, 1.0) * _HOLDS, out=self._pours)
        self._ticks = 0
        if now - self._now > _TICK * _MOST_TICKS:
            self._now, self._time_left = now, 0.0

    def step(self, now: float):
        """Bring the water to where it is *now*."""
        seconds, self._now = now - self._now, now
        self._time_left = min(self._time_left + seconds, _TICK * _MOST_TICKS)
        while self._time_left >= _TICK:
            self._time_left -= _TICK
            left = RESTS - self._ticks * _TICK
            if left > 0:
                self._tick(calm=float(smooth(left / _CALMS_DOWN)))
            self._ticks += 1

    def _tick(self, calm: float):
        """Let one tick pass. *calm* is 1 at first and goes to 0 when the water comes to rest."""
        poured = self._pours * _POURS
        self._pours -= poured
        self.ink = np.minimum(self.ink + poured, 1.0) * (1.0 - (1.0 - _THINS) * calm)

        flow = _carried(self._flow, self._flow_places - self._flow) * _FRICTION
        dense = cv2.GaussianBlur(cv2.resize(self.ink, self._flow_size,
                                            interpolation=cv2.INTER_AREA), (0, 0), 2)
        flow += self._curls * (dense * _CURL)[:, :, None]
        flow = self._without_sources(flow) * calm
        speed = np.sqrt((flow ** 2).sum(axis=2, keepdims=True))
        self._flow = flow / np.sqrt(1.0 + (speed / _FASTEST) ** 2)

        finer = cv2.resize(self._flow, self._size, interpolation=cv2.INTER_LINEAR)
        self.ink = _carried(self.ink, self._places - finer.reshape(self._places.shape)
                            * self._finer)

    def _without_sources(self, flow: np.ndarray) -> np.ndarray:
        """*flow* without what comes from nowhere or ends there."""
        waves = np.fft.rfft2(flow, axes=(0, 1))
        out = (self._waves * waves).sum(axis=2, keepdims=True) / self._lengths
        waves -= self._waves * out
        return np.fft.irfft2(waves, s=flow.shape[:2], axes=(0, 1)).astype(np.float32)


def _places(size: Size) -> np.ndarray:
    """The x and y of every cell of a grid."""
    width, height = size
    y, x = np.mgrid[:height, :width].astype(np.float32)
    return np.stack([x, y], axis=2)


def _slope(field: np.ndarray, axis: int) -> np.ndarray:
    """How much *field* rises from one cell to the next, down (0) or to the right (1)."""
    return cv2.Sobel(field, cv2.CV_32F, axis, 1 - axis, borderType=cv2.BORDER_REPLICATE)


def _carried(field: np.ndarray, places: np.ndarray) -> np.ndarray:
    """The values that *field* has at other *places*."""
    return cv2.remap(field, places, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

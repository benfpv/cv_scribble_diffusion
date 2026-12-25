"""The paints: what the colour of a stroke looks like while it spreads."""

import numpy as np

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.ui.reveal.fields import clouds, smooth
from cv_scribble_diffusion.ui.reveal.water import RESTS, Water


class Paint:
    """One kind of paint. It is made for a grid of a size, with a source of chance.

    Where there is paint, and which colour it has, is not its business. One that only
    depends on how long it has been in a place needs no more than its strength.
    """

    settles: float  # seconds after which it no longer changes

    def strength(self, age: np.ndarray) -> np.ndarray:
        """How much the paint hides what is below it, from 0 to 1.

        *age* says for how many seconds it has been in each cell, up to 0 where it has
        yet to arrive. The strength has to begin at 0 there, or it would jump.
        """
        raise NotImplementedError

    def add(self, ink: np.ndarray, width: float, now: float):
        """There is new *ink*, a mask of lines *width* cells wide."""

    def step(self, now: float):
        """Bring the paint to where it is *now*. Called before every frame that changes."""

    def clear(self):
        """Forget all ink."""


class Watercolour(Paint):
    """Lets the paper through, with a little grain and a darker edge where it advances."""

    settles = 0.6

    def __init__(self, size: Size, rng: np.random.Generator):
        self._grain = np.clip(clouds(size, (11, 5, 3), rng), -2.0, 2.0)

    def strength(self, age: np.ndarray) -> np.ndarray:
        body = smooth(age / 0.14) * (0.70 + 0.05 * self._grain)
        edge = 0.22 * smooth(age / 0.08) * smooth((0.40 - age) / 0.30)
        return np.minimum(body + edge, 1.0)


class Ink(Paint):
    """Curls through water, which keeps moving for a while. Around it is a thin veil."""

    settles = RESTS

    def __init__(self, size: Size, rng: np.random.Generator):
        self._water = Water(size, rng)

    def add(self, ink: np.ndarray, width: float, now: float):
        self._water.add(ink, width, now)

    def step(self, now: float):
        self._water.step(now)

    def clear(self):
        self._water.clear()

    def strength(self, age: np.ndarray) -> np.ndarray:
        return smooth(age / 0.20) * np.minimum(0.20 + 1.5 * self._water.ink, 0.95)


class Light(Paint):
    """Flares up where it arrives, and then glows evenly."""

    settles = 1.2

    def __init__(self, size: Size, rng: np.random.Generator):
        """Light needs neither."""

    def strength(self, age: np.ndarray) -> np.ndarray:
        return smooth(age / 0.22) * (0.86 + 0.14 * smooth(1.0 - age / self.settles))

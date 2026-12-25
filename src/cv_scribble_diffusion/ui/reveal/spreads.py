"""The ways in which paint spreads. Each is a function that makes a :class:`Spread`."""

from dataclasses import dataclass

import numpy as np

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.ui.reveal.fields import clouds


@dataclass(frozen=True, eq=False)
class Spread:
    """What the paint finds in every cell. This gives it its shape."""
    speed: np.ndarray  # cells a second
    reach: np.ndarray  # how far it goes, around 1, as a share of what is usual
    fades: float = 0.0  # over which share of that way it gets less; it always does at its end


def tongues(size: Size, rng: np.random.Generator) -> Spread:
    """Soft lobes that run ahead, as on wet paper."""
    lobes = clouds(size, (21, 11), rng)
    return Spread(speed=np.clip(33 * np.exp(0.7 * lobes), 8, 115),
                  reach=np.clip(np.exp(0.3 * lobes), 0.6, 1.6))


def drift(size: Size, rng: np.random.Generator) -> Spread:
    """Uneven and without an edge, as in water."""
    lobes = clouds(size, (17, 9), rng)
    return Spread(speed=np.clip(30 * np.exp(0.5 * lobes), 10, 90),
                  reach=np.clip(1.15 * np.exp(0.25 * lobes), 0.7, 1.7), fades=0.7)


def glow(size: Size, rng: np.random.Generator) -> Spread:
    """Quickly and alike in all directions, and ever weaker."""
    everywhere = np.ones(size[::-1], dtype=np.float32)
    return Spread(speed=60 * everywhere, reach=1.25 * everywhere, fades=1.0)

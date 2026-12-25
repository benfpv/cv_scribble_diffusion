"""Math on fields, which are float32 arrays with one value for every cell."""

from typing import Sequence

import cv2
import numpy as np

from cv_scribble_diffusion.config import Size


def smooth(values):
    """Go from 0 at 0 to 1 at 1 with a soft start and a soft end. Beyond them it stays there."""
    values = np.clip(values, 0.0, 1.0)
    return values * values * (3.0 - 2.0 * values)


def clouds(size: Size, waves: Sequence[int], rng: np.random.Generator) -> np.ndarray:
    """Soft noise around 0 with a standard deviation of 1, for a grid of *size* (w, h).

    *waves* says how many cells wide its clouds are, from the strongest to the weakest.
    """
    width, height = size
    noise = np.zeros((height, width), dtype=np.float32)
    for number, wave in enumerate(waves):
        points = rng.random((height // wave + 2, width // wave + 2), dtype=np.float32)
        noise += cv2.resize(points, size, interpolation=cv2.INTER_CUBIC) / 2 ** number
    noise -= noise.mean()
    return noise / max(float(noise.std()), 1e-6)

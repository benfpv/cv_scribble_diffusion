"""Smooth shapes, and how they are painted into a picture.

A shape is a mask: how much of each pixel it covers, from 0 to 255. Every frame
needs the same ones again, so they are kept.
"""

import math
from functools import lru_cache
from typing import Sequence, Tuple, Union

import cv2
import numpy as np

Colour = Tuple[int, int, int]  # blue, green, red
Line = Sequence[Tuple[float, float]]  # the points it goes through

_FINER = 4  # how much larger lines are drawn and then shrunk, for smooth edges
_SHIFT = 4  # OpenCV takes positions between pixels as whole numbers with this many extra bits


def paint(image: np.ndarray, mask: np.ndarray, x: int, y: int,
          colour: Union[Colour, np.ndarray], strength: float = 1.0):
    """Paint *colour* into *image* where *mask* is, whose upper left corner goes to (x, y).

    *colour* can also be a picture as large as the mask. With a *strength* below
    1, what was there shines through. What lies outside the image is cut off.
    """
    skip_x, skip_y = max(0, -x), max(0, -y)
    part = image[y + skip_y:max(0, y + mask.shape[0]), x + skip_x:max(0, x + mask.shape[1])]
    if part.size == 0 or strength <= 0:
        return
    height, width = part.shape[:2]
    shown = np.s_[skip_y:skip_y + height, skip_x:skip_x + width]
    weight = mask[shown] * np.float32(min(strength, 1.0) / 255)
    cover = np.empty_like(part)
    cover[:] = colour[shown] if isinstance(colour, np.ndarray) else colour
    part[:] = cv2.blendLinear(cover, part, weight, 1 - weight)


def paint_centred(image: np.ndarray, mask: np.ndarray, x: int, y: int,
                  colour: Union[Colour, np.ndarray], strength: float = 1.0):
    """The same with the middle of *mask* at (x, y)."""
    paint(image, mask, x - mask.shape[1] // 2, y - mask.shape[0] // 2, colour, strength)


# A pixel is covered as far as the edge of a shape is beyond its middle, up to half a
# pixel to both sides. So the distance to the edge, below 0 inside, gives smooth edges.

def _covered(distance: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(0.5 - distance, 0, 1) * 255).astype(np.uint8)


def _distance_to_box(width: int, height: int, radius: float) -> np.ndarray:
    radius = min(radius, width / 2, height / 2)
    x = np.abs(np.arange(width) - (width - 1) / 2) - width / 2 + radius
    y = np.abs(np.arange(height) - (height - 1) / 2)[:, None] - height / 2 + radius
    return (np.minimum(np.maximum(x, y), 0) + np.hypot(np.maximum(x, 0), np.maximum(y, 0))
            - radius)


@lru_cache(maxsize=128)
def box(width: int, height: int, radius: float = 0.0) -> np.ndarray:
    """A rectangle with round corners."""
    return _covered(_distance_to_box(width, height, radius))


@lru_cache(maxsize=32)
def box_edge(width: int, height: int, radius: float, line: float) -> np.ndarray:
    """The edge of a :func:`box`, *line* pixels wide."""
    distance = _distance_to_box(width, height, radius)
    return _covered(np.maximum(distance, -distance - line))


@lru_cache(maxsize=16)
def soft_box(width: int, height: int, blur: float) -> np.ndarray:
    """A rectangle that fades out around its edges, for light. It is larger by 3 * *blur*."""
    margin = math.ceil(3 * blur)
    mask = np.pad(np.full((height, width), 255, dtype=np.uint8), margin)
    return cv2.GaussianBlur(mask, (0, 0), blur)


def _side(length: float) -> int:
    """The side of a square that *length* fits into, with a pixel in its middle."""
    return 2 * math.ceil(length / 2) + 1


def _distance_to_middle(length: float) -> np.ndarray:
    reach = _side(length) // 2
    place = np.arange(-reach, reach + 1)
    return np.hypot(place, place[:, None])


@lru_cache(maxsize=128)
def disc(radius: float) -> np.ndarray:
    return _covered(_distance_to_middle(2 * radius) - radius)


@lru_cache(maxsize=128)
def ring(radius: float, line: float) -> np.ndarray:
    """A circle drawn with a *line* of this width."""
    return _covered(np.abs(_distance_to_middle(2 * radius + line) - radius) - line / 2)


@lru_cache(maxsize=16)
def colour_wheel(radius: float) -> np.ndarray:
    """A picture as large as :func:`disc`, with every hue around a white middle."""
    side = _side(2 * radius)
    ys, xs = np.mgrid[:side, :side] - side // 2
    hue = (np.degrees(np.arctan2(ys, xs)) + 400) % 360 / 2
    saturation = np.clip(1.5 * np.hypot(xs, ys) / radius, 0, 1) * 165
    hsv = np.dstack([hue, saturation, np.full_like(hue, 245)]).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def drawn_lines(lines: Sequence[Line], field: float, size: float, width: float) -> np.ndarray:
    """*lines* on a square *field*, enlarged to *size* and drawn *width* pixels wide."""
    side = _side(size + width)
    fine = np.zeros((side * _FINER, side * _FINER), dtype=np.uint8)
    for line in lines:
        places = (np.array(line, dtype=np.float64) - field / 2) * size / field + side / 2
        points = np.rint((places * _FINER - 0.5) * (1 << _SHIFT)).astype(np.int32)
        cv2.polylines(fine, [points], False, 255, max(1, round(width * _FINER)), shift=_SHIFT)
    return cv2.resize(fine, (side, side), interpolation=cv2.INTER_AREA)

"""The icons of the window, as lines on a field of 24 x 24."""

import math
from functools import lru_cache
from typing import List

import numpy as np

from cv_scribble_diffusion.ui.shapes import Line, drawn_lines

_FIELD = 24


def _arc(x: float, y: float, radius: float, start: float = 0, end: float = 360) -> Line:
    """Part of a circle, between two angles in degrees. 0 is on the right, 90 below."""
    return [(x + radius * math.cos(angle), y + radius * math.sin(angle))
            for angle in np.radians(np.linspace(start, end, 32))]


def _star(x: float, y: float, radius: float) -> Line:
    """A star with four points."""
    points = []
    for corner in range(9):
        reach = radius if corner % 2 == 0 else radius * 0.3
        angle = corner * math.pi / 4
        points.append((x + reach * math.sin(angle), y - reach * math.cos(angle)))
    return points


def _mirrored(lines: List[Line]) -> List[Line]:
    return [[(_FIELD - x, y) for x, y in line] for line in lines]


_BACK = [[(9, 14), (4, 9), (9, 4)],
         [(4, 9), (14.5, 9), *_arc(14.5, 14.5, 5.5, -90, 90), (11, 20)]]

_LYING_EIGHT = [(12 + 9 * math.cos(t) / (1 + math.sin(t) ** 2),
                 12 + 12 * math.sin(t) * math.cos(t) / (1 + math.sin(t) ** 2))
                for t in np.linspace(0, 2 * math.pi, 60)]

_EYE = [[(12 - 9.5 * math.cos(t), 12 - 6.5 * math.sin(t))
         for t in np.linspace(0, 2 * math.pi, 48)],
        _arc(12, 12, 2.8)]

_ICONS = {
    "back": _BACK,
    "forth": _mirrored(_BACK),
    "sparkle": [_star(10.5, 13, 8), _star(19, 5, 3)],
    "endless": [_LYING_EIGHT],
    "sliders": [[(3, 8), (12, 8)], [(18, 8), (21, 8)], _arc(15, 8, 3),
                [(3, 16), (6, 16)], [(12, 16), (21, 16)], _arc(9, 16, 3)],
    "drop": [[(12, 3), *_arc(12, 14.5, 6, -31.4, 211.4), (12, 3)], _arc(12, 14.5, 2.8, 95, 175)],
    "eye": _EYE,
    "closed_eye": [*_EYE, [(4, 20), (20, 4)]],
    "save": [[(12, 3.5), (12, 15)], [(7, 10.5), (12, 15.5), (17, 10.5)],
             [(4, 16), (4, 20), (20, 20), (20, 16)]],
    "bin": [[(4, 6.5), (20, 6.5)], [(9, 6.5), (9, 3.5), (15, 3.5), (15, 6.5)],
            [(6, 6.5), (7, 20.5), (17, 20.5), (18, 6.5)]],
    "eraser": [[(8.5, 19), (3.5, 14), (13.5, 4), (20.5, 11), (12.5, 19), (8.5, 19)],
               [(8.7, 8.8), (15.7, 15.8)], [(8.5, 19.6), (20.5, 19.6)]],
    "scribble": [[(24 * t, 12 - 4.6 * math.sin(9.5 * t) * (1 - 0.45 * t))
                  for t in np.linspace(0, 1, 90)]],
}


@lru_cache(maxsize=128)
def icon(name: str, size: float, line: float) -> np.ndarray:
    """The mask of an icon, *size* pixels large and drawn with a *line* of this width."""
    return drawn_lines(_ICONS[name], _FIELD, size, line)

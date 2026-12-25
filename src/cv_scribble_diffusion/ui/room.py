"""What is behind everything in the window: a room that the picture lights up."""

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.ui.look import Look
from cv_scribble_diffusion.ui.shapes import box
from cv_scribble_diffusion.utils.geometry import Region

_COARSE = 8  # light has no details, so it is worked out this much smaller
_SPREAD = 6.5  # how far it reaches, at that size
_BRIGHTEST = 80  # or white icons would not show beside a white picture
_STRIP_STRENGTH = 0.06

RoundBox = Tuple[Region, float]  # where it is, and the radius of its corners


class Room:
    """Paints the room, and the strips in it that the controls are on.

    While a picture changes, this happens for every frame. So it uses the same
    memory again, prepares what stays the same, and on a screen with a large
    scale the light is only enlarged.
    """

    def __init__(self, size: Size, canvas: Region, strips: Sequence[RoundBox], look: Look,
                 glow: float, scale: float):
        width, height = size
        self._look = look
        self._glow = glow
        coarse = _COARSE * scale
        self._coarse_size = max(1, round(width / coarse)), max(1, round(height / coarse))
        x1, y1, x2, y2 = (round(place / coarse) for place in canvas)
        self._coarse_canvas = x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)

        shrunk = max(1.0, scale)
        width, height = round(width / shrunk), round(height / shrunk)
        self._light = np.empty((height, width, 3), dtype=np.float32)
        self._shrunk = np.empty((height, width, 3), dtype=np.uint8)
        self._painted = np.empty((size[1], size[0], 3), dtype=np.uint8)
        self._strips = [self._prepared(area, radius) for area, radius in strips]
        # Rounding would leave visible steps in light that fades slowly; grain hides them.
        grain = np.random.default_rng(0).random((height, width, 1), dtype=np.float32) - 0.5
        self._grain = np.repeat(grain, 3, axis=2)
        self._picture: Optional[np.ndarray] = None
        self._paint(None)

    def lit_by(self, picture: np.ndarray) -> np.ndarray:
        """The room around this BGR *picture*, until the next call. Not to be drawn into."""
        if self._glow > 0 and picture is not self._picture:
            self._paint(picture)
            self._picture = picture
        return self._painted

    def _paint(self, picture: Optional[np.ndarray]):
        height, width = self._shrunk.shape[:2]
        cv2.resize(self._light_of(picture), (width, height), dst=self._light)
        cv2.add(self._light, self._grain, dst=self._shrunk, dtype=cv2.CV_8U)
        height, width = self._painted.shape[:2]
        cv2.resize(self._shrunk, (width, height), dst=self._painted)
        for place, ink, weight, rest in self._strips:
            cv2.blendLinear(ink, place, weight, rest, dst=place)

    def _prepared(self, area: Region, radius: float) -> Tuple[np.ndarray, ...]:
        """The place of a strip, its colour, and the weights to mix it in with."""
        x1, y1, x2, y2 = area
        place = self._painted[y1:y2, x1:x2]
        ink = np.full_like(place, self._look.ink)
        weight = box(x2 - x1, y2 - y1, radius) * np.float32(_STRIP_STRENGTH / 255)
        return place, ink, weight, 1 - weight

    def _light_of(self, picture: Optional[np.ndarray]) -> np.ndarray:
        """The room's own colour and the light on it, coarse."""
        width, height = self._coarse_size
        light = np.zeros((height, width, 3), dtype=np.float32)
        if picture is not None:
            x1, y1, x2, y2 = self._coarse_canvas
            light[y1:y2, x1:x2] = cv2.resize(picture, (x2 - x1, y2 - y1),
                                             interpolation=cv2.INTER_AREA)
            light = cv2.GaussianBlur(light, (0, 0), _SPREAD)
            light = _BRIGHTEST * (1 - np.exp(light * (-self._glow / _BRIGHTEST)))
        return light + np.float32(self._look.room)

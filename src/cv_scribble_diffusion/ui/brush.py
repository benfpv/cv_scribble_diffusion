"""The brush, and the stroke that is being drawn or erased with it."""

from typing import Optional

import cv2
import numpy as np

from cv_scribble_diffusion.config import AppConfig
from cv_scribble_diffusion.ui.palette import AUTO, Tool
from cv_scribble_diffusion.utils.strokes import resize_strokes

_INK = 150  # brightness of a stroke without a colour on the screen
_ERASER_EXTRA = 20  # how much wider than the brush the eraser is: nobody can follow a thin line


class Brush:
    """Draws one stroke at a time, at display size, with the current tool."""

    def __init__(self, cfg: AppConfig):
        self._cfg = cfg.ui
        self._picture_size = cfg.inference.image_size
        self._display_size = cfg.present_size
        self.tool: Tool = AUTO
        self.size = cfg.ui.brush_thickness
        self.drop()

    # -- size -----------------------------------------------------------------

    @property
    def size(self) -> int:
        """The size as the user sets it."""
        return self._size

    @size.setter
    def size(self, wanted: int):
        cfg = self._cfg
        self._size = max(cfg.min_brush_thickness, min(wanted, cfg.max_brush_thickness))
        self._line_width = max(1, int(self._size * cfg.brush_stroke_multiplier))
        self.dot_radius = self._line_width // 2

    @property
    def _width(self) -> int:
        return self._line_width + (_ERASER_EXTRA if self.tool.erases else 0)

    @property
    def radius(self) -> int:
        """The radius of a dot made with the current tool."""
        return self._width // 2

    @property
    def width_in_picture(self) -> float:
        """How wide a line is in the picture, which can have another size than the canvas."""
        return self._width * self._picture_size[0] / self._display_size[0]

    # -- stroke ---------------------------------------------------------------

    def begin(self, x: int, y: int):
        """Start a stroke with a dot at (x, y)."""
        self.drop()
        self.drawing = True
        self._position = (x, y)
        cv2.circle(self.stroke, self._position, self.radius, _INK, -1)

    def move(self, x: int, y: int):
        """Draw on to (x, y). What lies outside the canvas is cut off."""
        if self.drawing and (x, y) != self._position:
            cv2.line(self.stroke, self._position, (x, y), _INK, self._width)
            self._position = (x, y)

    def take_ink(self) -> Optional[np.ndarray]:
        """What was drawn since the last call, at the picture's size. None if nothing."""
        ink = cv2.subtract(self.stroke, self._taken)
        if not ink.any():
            return None
        self._taken = self.stroke.copy()
        return resize_strokes(ink, self._picture_size)

    def drop(self):
        """Stop drawing. Ink that was not taken is gone."""
        width, height = self._display_size
        self.drawing = False
        self.stroke = np.zeros((height, width), dtype=np.uint8)
        self._taken = self.stroke.copy()

"""A small panel to choose something between two words, such as thin and thick."""

import numpy as np

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.ui.look import Look
from cv_scribble_diffusion.ui.shapes import Colour, box, disc, paint, paint_centred
from cv_scribble_diffusion.ui.text import draw_text, text_size

# All lengths are for a scale of 1.
_HEIGHT = 40
_PADDING = 16
_GAP = 14  # between a word and the track
_TRACK = 130
_LINE = 2
_KNOB = 7
_TEXT_SIZE = 12
_TRACK_STRENGTH = 0.22
_PANEL_STRENGTH = 0.95


class Slider:
    """Positions are relative to the left edge of the panel; values go from 0 to 1."""

    def __init__(self, least: str, most: str, look: Look, scale: float = 1.0):
        def scaled(length: float) -> int:
            return round(length * scale)

        self._words = least, most
        self._look = look
        self._scale = scale
        self._text_size = _TEXT_SIZE * scale
        self._padding = scaled(_PADDING)
        self._start = self._padding + text_size(least, self._text_size)[0] + scaled(_GAP)
        self._end = self._start + scaled(_TRACK)
        width = self._end + scaled(_GAP) + text_size(most, self._text_size)[0] + self._padding
        self.size: Size = (width, scaled(_HEIGHT))

    def value_at(self, x: int) -> float:
        """The value at a position. Beside the track, it is the one at its end."""
        return min(max((x - self._start) / (self._end - self._start), 0.0), 1.0)

    def draw(self, panel: np.ndarray, value: float, accent: Colour):
        """Draw the slider into *panel*, a view of its part of the window."""
        (width, height), look = self.size, self._look
        middle = height // 2
        paint(panel, box(width, height, height / 2), 0, 0, look.panel, _PANEL_STRENGTH)
        least, most = self._words
        draw_text(panel, least, self._padding, middle, self._text_size, look.muted)
        draw_text(panel, most, width - self._padding, middle, self._text_size, look.muted, align=1)

        line = max(1, round(_LINE * self._scale))
        length = self._end - self._start
        reached = round(value * length)
        top = middle - line // 2
        paint(panel, box(length, line), self._start, top, look.ink, _TRACK_STRENGTH)
        paint(panel[:, :self._start + reached], box(length, line), self._start, top, accent)
        paint_centred(panel, disc(_KNOB * self._scale), self._start + reached, middle, accent)

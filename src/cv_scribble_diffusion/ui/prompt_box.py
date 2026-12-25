"""The prompt field at the bottom of the window.

It draws the text and finds the character under the mouse. Editing the text is
up to :class:`~cv_scribble_diffusion.app.prompt_editor.PromptEditor`.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.ui.look import Look
from cv_scribble_diffusion.ui.shapes import (
    Colour,
    box,
    box_edge,
    disc,
    paint,
    paint_centred,
)
from cv_scribble_diffusion.ui.text import ELLIPSIS, draw_text, text_size

_PLACEHOLDER = "Describe the picture"
# All lengths are for a scale of 1.
_TEXT_SIZE = 13
_META_SIZE = 11  # of the text on the right
_META_WIDTH = 64
_PADDING = 22
_GAP = 12
_LINE_PADDING = 13  # above and below the cursor
_DOT = 3
_SELECTION_STRENGTH = 0.24
_WEAKEST = 0.4  # it can still be read while the controls step back


@dataclass(frozen=True)
class PromptInfo:
    """What the prompt field shows."""
    text: str
    editing: bool = False
    cursor: int = 0
    cursor_visible: bool = False
    selection: Optional[Tuple[int, int]] = None  # start, end


class PromptBox:
    """A text field of one line; x positions are relative to its left edge."""

    def __init__(self, size: Size, max_chars: int, look: Look, scale: float = 1.0):
        self._size = size
        self._max_chars = max_chars
        self._look = look
        self._scale = scale
        self._text_size = _TEXT_SIZE * scale
        self._meta_size = _META_SIZE * scale
        self._text_x = round(_PADDING * scale)
        self._meta_right = size[0] - round(_PADDING * scale)
        self._text_right = max(self._text_x + 1, self._meta_right - round(
            (_META_WIDTH + _GAP) * scale))
        self._padding = round(_LINE_PADDING * scale)
        self._line = max(1, round(scale))

    # -- text that is longer than the field ------------------------------------

    @staticmethod
    def _clipped(text: str, start: int, end: int) -> str:
        """Characters ``start..end``, with dots where something is left out."""
        return (ELLIPSIS if start > 0 else "") + text[start:end] + (
            ELLIPSIS if end < len(text) else "")

    def _visible_range(self, text: str, cursor: int) -> Tuple[int, int]:
        """The part of *text* that fits into the field and contains the cursor."""
        def fits(start: int, end: int) -> bool:
            width = text_size(self._clipped(text, start, end), self._text_size)[0]
            return width <= self._text_right - self._text_x - 2

        start, end = 0, len(text)
        if fits(start, end):
            return start, end
        while start < cursor and not fits(start, cursor):
            start += 1
        while end > cursor and not fits(start, end):
            end -= 1
        return start, end

    def _x_of(self, text: str, start: int, index: int) -> int:
        """Position in front of character *index* when *start* is the first visible one."""
        before = (ELLIPSIS if start > 0 else "") + text[start:index]
        return min(self._text_x + text_size(before, self._text_size)[0], self._text_right)

    def cursor_index(self, text: str, cursor: int, x: int) -> int:
        """The place in *text* closest to *x*, while the cursor is at *cursor*."""
        start, end = self._visible_range(text, cursor)
        return min(range(start, end + 1), key=lambda i: abs(self._x_of(text, start, i) - x))

    # -- drawing --------------------------------------------------------------

    def draw(self, field: np.ndarray, prompt: PromptInfo, state: str, accent: Colour,
             strength: float = 1.0):
        """Draw the field into *field*, a view of its part of the window.

        *state* says in a word what the picture is doing. While the prompt is
        edited, its length is shown instead.
        """
        (width, height), look = self._size, self._look
        middle, text = height // 2, prompt.text
        if prompt.editing:
            paint(field, box_edge(width, height, height / 2, self._line), 0, 0, accent)
            draw_text(field, f"{len(text)}/{self._max_chars}", self._meta_right, middle,
                      self._meta_size, look.error if len(text) >= self._max_chars else look.muted,
                      align=1)
        elif state:
            paint_centred(field, disc(_DOT * self._scale), self._meta_right, middle, accent,
                          strength)
            draw_text(field, state, self._meta_right - round(3 * _DOT * self._scale), middle,
                      self._meta_size, look.muted, strength, align=1)

        start, end = self._visible_range(text, prompt.cursor)
        line_height = height - 2 * self._padding
        if prompt.selection is not None:
            first, last = (self._x_of(text, start, min(max(index, start), end))
                           for index in prompt.selection)
            if last > first:
                paint(field, box(last - first, line_height), first, self._padding, accent,
                      _SELECTION_STRENGTH)
        if text:
            draw_text(field, self._clipped(text, start, end), self._text_x, middle,
                      self._text_size, look.ink, max(strength, _WEAKEST))
        else:
            draw_text(field, _PLACEHOLDER, self._text_x, middle, self._text_size, look.muted,
                      strength)
        if prompt.cursor_visible and prompt.selection is None:
            paint(field, box(self._line, line_height), self._x_of(text, start, prompt.cursor),
                  self._padding, accent)

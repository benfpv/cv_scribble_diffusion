"""What steps back so that the user can draw, and how smoothly it comes and goes."""

import time

_WEAKEST = 0.22  # what is left of them
_FADE_SECONDS = 0.25
_PAUSE_SECONDS = 0.9  # between two strokes, in which they do not come back


class Fade:
    """How strongly to show something that comes and goes. It is there at first."""

    def __init__(self):
        self._shown = 1.0
        self._updated = time.monotonic()

    def towards(self, shown: bool) -> float:
        """The strength now, from 0 to 1, on the way to being *shown* or not."""
        now = time.monotonic()
        change = (now - self._updated) / _FADE_SECONDS
        self._updated = now
        self._shown = min(max(self._shown + (change if shown else -change), 0.0), 1.0)
        return self._shown ** 2 * (3 - 2 * self._shown)


class Calm:
    """Says how strongly the controls are shown."""

    def __init__(self, wanted: bool = True):
        self._wanted = wanted
        self._fade = Fade()
        self._drawn = float("-inf")

    def strength(self, drawing: bool, on_canvas: bool) -> float:
        """How strongly to show the controls now, from about a fifth to 1.

        Someone who leaves the canvas may be on the way to a control, so then
        they come back at once.
        """
        now = time.monotonic()
        if drawing:
            self._drawn = now
        away = self._wanted and on_canvas and now - self._drawn < _PAUSE_SECONDS
        return _WEAKEST + (1 - _WEAKEST) * self._fade.towards(not away)

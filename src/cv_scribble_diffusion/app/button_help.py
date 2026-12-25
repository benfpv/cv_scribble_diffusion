"""Which control the mouse points at, and when to explain it."""

import time
from typing import Optional

_DELAY_SECONDS = 0.5  # not for a mouse that only passes by
# OpenCV does not say when the mouse leaves the window, so this ends by itself.
_REST_SECONDS = 5.0


class ButtonHelp:
    """Follows the mouse and says which control to light up and which to explain."""

    def __init__(self):
        self._action: Optional[str] = None
        self._since = 0.0
        self._moved = 0.0

    def point_at(self, action: Optional[str]):
        """The mouse has moved and is on the control for this *action*, or on none."""
        self._moved = time.monotonic()
        if action != self._action:
            self._action = action
            self._since = self._moved

    def pressed(self):
        """Who presses a control knows what it does: no help until another one is pointed at."""
        self._since = float("inf")

    @property
    def pointed_at(self) -> Optional[str]:
        """The action under the mouse, or None."""
        return self._action if time.monotonic() - self._moved < _REST_SECONDS else None

    @property
    def action(self) -> Optional[str]:
        """The action to explain now, or None."""
        rested = time.monotonic() - self._since >= _DELAY_SECONDS
        return self.pointed_at if rested else None

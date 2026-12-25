"""What the two strips of controls beside the canvas have in common."""

from dataclasses import dataclass
from typing import Collection, Dict, Optional, Tuple

import numpy as np

from cv_scribble_diffusion.ui.look import Look
from cv_scribble_diffusion.ui.shapes import Colour, box, disc, paint_centred
from cv_scribble_diffusion.utils.geometry import Region, contains

# All lengths are for a scale of 1.
STRIP_WIDTH = 40
ICON_SIZE = 19
ICON_LINE = 1.5
ICON_STRENGTH = 0.85
HOVER_STRENGTH = 0.14
_DIVIDER_STRENGTH = 0.14
_DIVIDER_WIDTH = 20


@dataclass(frozen=True)
class Controls:
    """How the controls are to be shown."""
    tool: str                      # the action of the current one
    dot_radius: int = 0            # of the brush
    lit: Collection[str] = ()      # actions that are on
    off: Collection[str] = ()      # actions that would do nothing
    hovered: Optional[str] = None  # the action under the mouse
    strength: float = 1.0          # below 1 while they step back


class Strip:
    """A column of controls. All positions are relative to its upper left corner."""

    def __init__(self, areas: Dict[str, Region], look: Look, scale: float):
        self.areas = areas
        self._look = look
        self._scale = scale

    @property
    def labels(self) -> Dict[str, str]:
        """What to call the controls on an empty canvas, by action."""
        raise NotImplementedError

    def help_for(self, action: str) -> Tuple[str, str]:
        """What a control does, and which key does the same."""
        raise NotImplementedError

    def draw(self, strip: np.ndarray, controls: Controls, accent: Colour):
        """Draw the controls into *strip*, a view of their part of the window."""
        raise NotImplementedError

    def action_at(self, x: int, y: int) -> Optional[str]:
        """The action of the control at this position, or None."""
        for action, area in self.areas.items():
            if contains(area, x, y):
                return action
        return None

    def middle_of(self, action: str) -> int:
        """How far down the middle of a control is."""
        _x1, y1, _x2, y2 = self.areas[action]
        return (y1 + y2) // 2

    def _draw_divider(self, strip: np.ndarray, y: int, strength: float):
        line = box(round(_DIVIDER_WIDTH * self._scale), max(1, round(self._scale)))
        paint_centred(strip, line, strip.shape[1] // 2, y, self._look.ink,
                      _DIVIDER_STRENGTH * strength)

    def _draw_hover(self, strip: np.ndarray, y: int, radius: float):
        paint_centred(strip, disc(radius), strip.shape[1] // 2, y, self._look.ink, HOVER_STRENGTH)

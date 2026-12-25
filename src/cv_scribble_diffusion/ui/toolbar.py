"""The strip on the right of the canvas: what to do with the picture."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.ui.icons import icon
from cv_scribble_diffusion.ui.look import Look
from cv_scribble_diffusion.ui.shapes import Colour, disc, paint_centred
from cv_scribble_diffusion.ui.strip import (
    ICON_LINE,
    ICON_SIZE,
    ICON_STRENGTH,
    Controls,
    Strip,
)
from cv_scribble_diffusion.utils.geometry import Region

QUALITY = "quality"  # the action of the button that opens the slider for the steps


@dataclass(frozen=True)
class Button:
    """One button. *label* names it on an empty canvas, *help* says what it does."""
    action: str
    icon: str
    label: str
    help: str
    key: str = ""
    lit_icon: Optional[str] = None  # while it is on; without one, the button lights up


# Buttons that belong together stand next to each other.
_GROUPS = (
    (
        Button("undo", "back", "Undo", "Take back the last step", "Ctrl+Z"),
        Button("redo", "forth", "Redo", "Take back the last undo", "Ctrl+Y"),
    ),
    (
        Button("new", "sparkle", "New picture, same strokes",
               "Paint another picture of the same strokes", "Ctrl+N"),
        Button("vary", "endless", "Vary: one after another",
               "Vary: one picture after another, until you press it again", "Ctrl+R"),
        Button(QUALITY, "sliders", "Faster or finer", "Finish pictures sooner, or finer"),
    ),
    (
        Button("style", "drop", "How strokes spread",
               "Change how strokes spread: one style after another", "Ctrl+T"),
        Button("mask", "closed_eye", "Show strokes", "Show or hide your strokes", "Tab",
               lit_icon="eye"),
        Button("save", "save", "Save", "Save the picture, without the strokes", "Enter"),
    ),
)
# At the other end, far from all others, so that it is not hit by mistake.
_CLEAR = Button("clear", "bin", "Clear", "Empty the canvas", "Ctrl+L")

# All lengths are for a scale of 1.
_END = 5  # above the first button and below the last one
_HEIGHT = 38  # of a button, unless there is too little room for all of them
_GROUP_GAP = 14
_LIGHT_RADIUS = 16  # around the icon of a button that is on, or under the mouse
_OFF_STRENGTH = 0.3  # of a button that would do nothing now


class Toolbar(Strip):
    """Places the buttons and draws them."""

    def __init__(self, size: Size, look: Look, scale: float = 1.0):
        width, height = size
        self._buttons: Dict[str, Button] = {
            button.action: button for group in (*_GROUPS, (_CLEAR,)) for button in group}
        end, gap = round(_END * scale), round(_GROUP_GAP * scale)
        room = height - 2 * end - len(_GROUPS) * gap
        pitch = min(round(_HEIGHT * scale), room // len(self._buttons))

        self._dividers: List[int] = []
        areas: Dict[str, Region] = {}
        y = end
        for group in _GROUPS:
            if areas:
                self._dividers.append(y + gap // 2)
                y += gap
            for button in group:
                areas[button.action] = (0, y, width, y + pitch)
                y += pitch
        areas[_CLEAR.action] = (0, height - end - pitch, width, height - end)
        super().__init__(areas, look, scale)

    @property
    def labels(self) -> Dict[str, str]:
        return {action: button.label for action, button in self._buttons.items()}

    def help_for(self, action: str) -> Tuple[str, str]:
        return self._buttons[action].help, self._buttons[action].key

    def draw(self, strip: np.ndarray, controls: Controls, accent: Colour):
        for y in self._dividers:
            self._draw_divider(strip, y, controls.strength)
        for action, button in self._buttons.items():
            y = self.middle_of(action)
            lit, hovered = action in controls.lit, action == controls.hovered
            colour, strength = self._look.ink, controls.strength
            if lit and button.lit_icon is None:
                paint_centred(strip, disc(_LIGHT_RADIUS * self._scale), strip.shape[1] // 2, y,
                              accent, strength)
                colour = self._look.room
            elif hovered:
                self._draw_hover(strip, y, _LIGHT_RADIUS * self._scale)
            if action in controls.off:
                strength *= _OFF_STRENGTH
            elif not hovered:
                strength *= ICON_STRENGTH
            name = button.lit_icon if lit and button.lit_icon else button.icon
            paint_centred(strip, icon(name, ICON_SIZE * self._scale, ICON_LINE * self._scale),
                          strip.shape[1] // 2, y, colour, strength)

"""The strip on the left of the canvas: what to draw with."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.ui.icons import icon
from cv_scribble_diffusion.ui.look import Look
from cv_scribble_diffusion.ui.shapes import Colour, colour_wheel, disc, paint_centred, ring
from cv_scribble_diffusion.ui.strip import (
    HOVER_STRENGTH,
    ICON_LINE,
    ICON_SIZE,
    ICON_STRENGTH,
    Controls,
    Strip,
)
from cv_scribble_diffusion.ui.text import draw_text
from cv_scribble_diffusion.utils.colorspace import hex_to_rgb
from cv_scribble_diffusion.utils.geometry import Region

BRUSH_SIZE = "size"  # the action that opens the slider for the size of the brush

# All lengths are for a scale of 1.
_END = 6  # above the first tool and below the size of the brush
_HEIGHT = 35  # of a tool, unless there is too little room for all of them
_DOT = 0.27  # radius of a colour, as a share of that height
_RING = 0.40  # and of the ring around the current one
_RING_LINE = 1.6
_EDGE_STRENGTH = 0.18  # of the edge around a colour, or black would not show
_SIZE_HEIGHT = 72
_SIZE_RADIUS = 15  # the largest dot there is room for
_SIZE_TEXT = 10


@dataclass(frozen=True)
class Tool:
    """Something to draw with: a colour, the choice of the models, or the eraser."""
    action: str
    label: str  # names it on an empty canvas
    help: str
    colour: Optional[Tuple[int, int, int]] = None  # RGB; None if the models choose it
    erases: bool = False


AUTO = Tool("auto", "Auto: the models choose", "Draw, and let the models choose the colours")
ERASER = Tool("eraser", "Eraser", "Remove strokes and the picture around them", erases=True)


def tools_with(colours: Sequence[str]) -> List[Tool]:
    """All tools from top to bottom, with *colours* such as ``#d8352b``."""
    return [AUTO, *(
        Tool(f"colour_{number}", "Colours", "Draw in this colour", hex_to_rgb(colour))
        for number, colour in enumerate(colours, start=1)), ERASER]


class Palette(Strip):
    """Places the tools and the size of the brush below each other, and draws them."""

    def __init__(self, tools: Sequence[Tool], size: Size, look: Look, scale: float = 1.0):
        width, height = size
        self._tools: Dict[str, Tool] = {tool.action: tool for tool in tools}
        end = round(_END * scale)
        size_top = height - end - round(_SIZE_HEIGHT * scale)
        self._pitch = min(round(_HEIGHT * scale), (size_top - 2 * end) // len(tools))
        areas: Dict[str, Region] = {
            tool.action: (0, end + number * self._pitch, width, end + (number + 1) * self._pitch)
            for number, tool in enumerate(tools)}
        areas[BRUSH_SIZE] = (0, size_top, width, height - end)
        super().__init__(areas, look, scale)

    @property
    def labels(self) -> Dict[str, str]:
        """All colours share a label, beside the one in the middle."""
        colours = [action for action, tool in self._tools.items() if tool.colour]
        named = [AUTO.action, *colours[len(colours) // 2:][:1], ERASER.action]
        return {**{action: self._tools[action].label for action in named},
                BRUSH_SIZE: "Brush size"}

    def help_for(self, action: str) -> Tuple[str, str]:
        if action == BRUSH_SIZE:
            return "Make the brush thinner or thicker", "Left / Right Arrow"
        return self._tools[action].help, "Up / Down Arrow"

    def draw(self, strip: np.ndarray, controls: Controls, accent: Colour):
        for action, tool in self._tools.items():
            self._draw_tool(strip, tool, self.middle_of(action), controls)
        self._draw_size(strip, controls, accent)

    def _draw_tool(self, strip: np.ndarray, tool: Tool, y: int, controls: Controls):
        scale, ink, x = self._scale, self._look.ink, strip.shape[1] // 2
        radius, ring_radius = _DOT * self._pitch, _RING * self._pitch
        strength = controls.strength
        if tool.action == controls.tool:
            strength = 1.0  # it stays when the others step back
            paint_centred(strip, ring(ring_radius, _RING_LINE * scale), x, y, ink)
        elif tool.action == controls.hovered:
            self._draw_hover(strip, y, ring_radius)
        if tool.erases:
            size = min(ICON_SIZE * scale, 1.3 * ring_radius)
            paint_centred(strip, icon("eraser", size, ICON_LINE * scale), x, y, ink,
                          ICON_STRENGTH * strength)
            return
        colour = tool.colour[::-1] if tool.colour else colour_wheel(radius)
        paint_centred(strip, disc(radius), x, y, colour, strength)
        paint_centred(strip, ring(radius, scale), x, y, ink, _EDGE_STRENGTH * strength)

    def _draw_size(self, strip: np.ndarray, controls: Controls, accent: Colour):
        """Show the size of the brush as the dot it makes."""
        scale, ink, x = self._scale, self._look.ink, strip.shape[1] // 2
        _x1, y1, _x2, y2 = self.areas[BRUSH_SIZE]
        self._draw_divider(strip, y1, controls.strength)

        y = y1 + (y2 - y1) * 2 // 5
        hovered = controls.hovered == BRUSH_SIZE
        paint_centred(strip, disc(_SIZE_RADIUS * scale), x, y, ink,
                      HOVER_STRENGTH * (1.0 if hovered else 0.5) * controls.strength)
        if controls.dot_radius > 0:
            radius = min(controls.dot_radius, _SIZE_RADIUS) * scale
            paint_centred(strip, disc(radius), x, y, accent, controls.strength)
        draw_text(strip, "size", x, y2 - round(_SIZE_TEXT * scale), _SIZE_TEXT * scale, ink,
                  0.6 * controls.strength, align=0.5)

"""The styles: which paint is used and how it spreads."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.ui.reveal.paints import Ink, Light, Paint, Watercolour
from cv_scribble_diffusion.ui.reveal.spreads import Spread, drift, glow, tongues


@dataclass(frozen=True)
class Style:
    """What makes the parts of one style, for a grid of a size, and what to say about it."""
    paint: Callable[[Size, np.random.Generator], Paint]
    spread: Callable[[Size, np.random.Generator], Spread]
    about: str


# The `style` setting names one of these. Another style is one more entry here and in the setting.
STYLES = {
    "watercolour": Style(Watercolour, tongues, "Watercolour: new strokes seep into paper"),
    "ink": Style(Ink, drift, "Ink: new strokes curl through water"),
    "light": Style(Light, glow, "Light: new strokes glow softly"),
}


def style_after(name: str) -> str:
    """The name of the next style, which after the last one is the first."""
    names = list(STYLES)
    return names[(names.index(name) + 1) % len(names)]

"""The looks of the window: every colour it uses, apart from those of the brush."""

from dataclasses import dataclass

from cv_scribble_diffusion.ui.shapes import Colour
from cv_scribble_diffusion.utils.colorspace import hex_to_rgb


def _bgr(colour: str) -> Colour:
    red, green, blue = hex_to_rgb(colour)
    return blue, green, red


@dataclass(frozen=True)
class Look:
    """The colours of one look, as blue, green, and red."""
    room: Colour     # behind everything
    ink: Colour      # text, icons, and, very thin, the strips they are on
    muted: Colour    # text that matters less
    panel: Colour    # behind text that lies on the picture
    accent: Colour   # what a tool without a colour of its own lights up in
    error: Colour


# The `look` setting names one of these. Another look is one more entry here and in the setting.
LOOKS = {
    "afterglow": Look(
        room=_bgr("#0b0b0e"),
        ink=_bgr("#eceef4"),
        muted=_bgr("#a4aab6"),
        panel=_bgr("#17181d"),
        accent=_bgr("#dfe3ea"),
        error=_bgr("#ff5a52"),
    ),
}

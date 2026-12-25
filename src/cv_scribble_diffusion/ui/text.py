"""Text in the one font the window uses, which comes with Pillow."""

import math
from functools import lru_cache
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cv_scribble_diffusion.ui.shapes import Colour, paint

ELLIPSIS = "..."


@lru_cache(maxsize=32)
def _font(size: float):
    return ImageFont.load_default(size)


@lru_cache(maxsize=512)
def _drawn(text: str, size: float) -> Tuple[np.ndarray, int, int]:
    """*text* as a mask, and where that starts from the place the text stands at."""
    left, top, right, bottom = map(int, _font(size).getbbox(text, anchor="ls"))
    image = Image.new("L", (max(1, right - left), max(1, bottom - top)))
    ImageDraw.Draw(image).text((-left, -top), text, font=_font(size), fill=255, anchor="ls")
    return np.asarray(image), left, top


# The prompt field measures many parts of the same text for every frame.
@lru_cache(maxsize=4096)
def text_size(text: str, size: float) -> Tuple[int, int]:
    """Width of *text* and height of a capital letter, in pixels."""
    return math.ceil(_font(size).getlength(text)), -int(_font(size).getbbox("H", anchor="ls")[1])


@lru_cache(maxsize=64)
def shortened(text: str, size: float, width: int) -> str:
    """As much of *text* as fits into *width*, with dots if that is not all of it."""
    if text_size(text, size)[0] <= width:
        return text
    end = len(text)
    while end > 0 and text_size(text[:end] + ELLIPSIS, size)[0] > width:
        end -= 1
    return text[:end] + ELLIPSIS


def draw_text(image: np.ndarray, text: str, x: int, middle: int, size: float, colour: Colour,
              strength: float = 1.0, align: float = 0.0):
    """Write *text* into *image*, with half the height of its capital letters at *middle*.

    *align* says which part of the text is at *x*: 0 its start, 0.5 its middle, 1 its
    end. What lies outside the image is cut off.
    """
    if text:
        width, height = text_size(text, size)
        mask, left, top = _drawn(text, size)
        paint(image, mask, x - round(width * align) + left, middle + (height + 1) // 2 + top,
              colour, strength)

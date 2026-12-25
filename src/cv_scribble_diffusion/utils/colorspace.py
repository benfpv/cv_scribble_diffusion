"""Centralized RGB/BGR color-space conversions.

Every conversion in the codebase should go through these helpers so the
implicit color-layout assumption is visible at every call site.
"""

from typing import Tuple

import cv2
import numpy as np


def hex_to_rgb(colour: str) -> Tuple[int, int, int]:
    """Convert a colour such as ``#d8352b`` to red, green, and blue."""
    red, green, blue = bytes.fromhex(colour.removeprefix("#"))
    return red, green, blue


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 array to BGR (for OpenCV display/write)."""
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def rgba_to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert an RGBA uint8 array to BGR, without its alpha."""
    return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)


def gray_to_rgb(image: np.ndarray) -> np.ndarray:
    """Expand a single-channel grayscale array to 3-channel RGB."""
    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)


def gray_to_bgr(image: np.ndarray) -> np.ndarray:
    """Expand a single-channel grayscale array to 3-channel BGR."""
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

"""Helpers for strokes and their colours, shared by the window and the engine.

Strokes are a uint8 mask (h, w), above 0 where something is drawn. Their colours
are uint8 RGBA (h, w, 4), all 0 where a stroke has none or where nothing is drawn.
"""

from typing import Tuple

import cv2
import numpy as np

_LEAST_REACH = 0.2  # of the thinnest line, as a share of what a wide one has
_REACH_FOR_WIDTH = 4.5  # and how much more for each pixel of its width


def resize_strokes(mask: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize a stroke mask to *size* (w, h) without losing thin lines.

    Nearest-neighbour shrinking skips pixels, so a one-pixel line can vanish.
    Here a shrunken pixel is drawn if any part of a stroke falls on it.
    """
    height, width = mask.shape
    if size == (width, height):
        return mask.copy()
    # One side can shrink while the other grows, so do the two separately.
    shrunk = (min(size[0], width), min(size[1], height))
    if shrunk != (width, height):
        coverage = cv2.resize(
            (mask > 0).astype(np.float32), shrunk, interpolation=cv2.INTER_AREA)
        mask = np.where(coverage > 0, mask.max(), 0).astype(np.uint8)
    return cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)


def resize_colours(colours: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize the colours of strokes to *size* (w, h), so that they fit the resized strokes."""
    height, width = colours.shape[:2]
    if size == (width, height):
        return colours
    shrunk = (min(size[0], width), min(size[1], height))
    if shrunk != (width, height):
        mean = cv2.resize(colours.astype(np.float32), shrunk, interpolation=cv2.INTER_AREA)
        # Only what is coloured counts, or thin lines would become dark.
        coloured = mean[:, :, 3:] > 0
        mean = np.divide(mean * 255, mean[:, :, 3:], out=np.zeros_like(mean), where=coloured)
        colours = np.rint(mean).astype(np.uint8)
    return cv2.resize(colours, size, interpolation=cv2.INTER_NEAREST)


def widen(strokes: np.ndarray, distance: float) -> np.ndarray:
    """White within *distance* pixels of a stroke, black elsewhere."""
    # Many times faster than dilating with a kernel of this size.
    return np.where(distance_from(strokes) <= distance, np.uint8(255), np.uint8(0))


def distance_from(mask: np.ndarray) -> np.ndarray:
    """How many pixels every place is from *mask*: 0 on it, and very many if it is empty."""
    return cv2.distanceTransform(_background(mask), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def reach_of(width: float, most: float) -> float:
    """How far a line *width* pixels wide reaches where others are: a wide one up to *most*.

    A thin one only changes what is close to it, or a detailed drawing would drown in it.
    """
    return min(_LEAST_REACH * most + _REACH_FOR_WIDTH * width, most)


def widen_by_width(strokes: np.ndarray, most: int) -> np.ndarray:
    """White as far around each stroke as :func:`reach_of` says for its own width."""
    inside = cv2.distanceTransform(
        np.where(strokes > 0, np.uint8(1), np.uint8(0)), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    around, depth = np.zeros_like(strokes), 1
    # What is so deep inside of a stroke is only there if the stroke is as wide as that.
    while (core := inside >= depth).any():
        reach = reach_of(2 * depth, most)
        around = cv2.max(around, widen(core, reach + depth - 1))
        if reach == most:
            break
        depth += 1
    return cv2.min(around, widen(strokes, most))


def between_lines(strokes: np.ndarray, gap: int) -> np.ndarray:
    """White where the lines of a stroke go around something, or nearly do; black elsewhere.

    What lies between them counts if they are less than twice the *gap* apart there. Strokes
    that do not touch have nothing between them, for they are separate things. Small ones
    are left out: all of it is within what :func:`widen_by_width` makes of them.
    """
    between = enclosed_by(strokes)
    pad = gap + 1
    lines = np.where(strokes > 0, np.uint8(255), np.uint8(0))
    count, pieces, stats, _middles = cv2.connectedComponentsWithStats(lines, connectivity=8)
    for piece in range(1, count):
        x, y, width, height = stats[piece, :4]
        if min(width, height) <= reach_of(1, gap):
            continue  # hatching has very many of these
        place = slice(y, y + height), slice(x, x + width)
        one = np.pad(np.where(pieces[place] == piece, np.uint8(255), np.uint8(0)), pad)
        filled = distance_from(widen(one, gap) == 0) > gap
        between[place] |= filled[pad:-pad, pad:-pad]
    return np.where(between, np.uint8(255), np.uint8(0))


def enclosed_by(strokes: np.ndarray) -> np.ndarray:
    """The places, as a mask of bools, that closed lines go around."""
    around = np.pad(np.where(strokes > 0, np.uint8(0), np.uint8(1)), 1, constant_values=1)
    cv2.floodFill(around, None, (0, 0), 2)
    return around[1:-1, 1:-1] == 1


def spread_colours(colours: np.ndarray, strokes: np.ndarray) -> np.ndarray:
    """Give every place the colour of the coloured stroke closest to it.

    The alpha of the result is 255 where that is also the closest of all strokes,
    and 0 where one without a colour is closer. At least one has to be coloured.
    """
    coloured = colours[:, :, 3]
    to_coloured, labels = cv2.distanceTransformWithLabels(
        _background(coloured), cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL)
    to_any = cv2.distanceTransform(_background(strokes), cv2.DIST_L2, cv2.DIST_MASK_5)

    # Each coloured pixel has a label of its own, which the places around it share.
    drawn = coloured > 0
    by_label = np.zeros((int(labels.max()) + 1, 4), dtype=np.uint8)
    by_label[labels[drawn]] = colours[drawn]
    spread = by_label[labels]
    spread[:, :, 3] = np.where(to_coloured <= to_any, np.uint8(255), np.uint8(0))
    return spread


def _background(mask: np.ndarray) -> np.ndarray:
    """White where *mask* is empty, black where something is drawn."""
    return np.where(mask > 0, np.uint8(0), np.uint8(255))

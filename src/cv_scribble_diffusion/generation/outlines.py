"""Cuts what was drawn out of a picture, along the outlines that it has there."""

from typing import Tuple

import cv2
import numpy as np

from cv_scribble_diffusion.utils.strokes import distance_from, enclosed_by, resize_strokes

_MOST_CELLS = 160  # along the longer side; more take longer and hardly look better
_PROBABLY = 0.5  # so near to a stroke, as a share of its reach, things belong to it at first glance
_POSSIBLY = 2.0  # and farther away than this, nothing does
_PASSES = 1  # a second one takes twice as long and changes almost nothing
_LEEWAY = 2.0  # cells by which an outline that holds may still move
_LARGEST_GAP = 1 / 130  # of the picture; what is smaller belongs to what is around it
_SOFTNESS = 0.7  # cells


def cut_out(picture: np.ndarray, strokes: np.ndarray, reach: int, before: np.ndarray,
            free: np.ndarray, holds: bool) -> np.ndarray:
    """How much of an RGB *picture* shows in each place, from 0 to 255.

    What belongs to the *strokes* shows: what they touch or go around, up to where
    the picture changes. *reach* says how far that usually is, in pixels. *before*
    is what showed until now; outside of *free*, a mask, it stays exactly. Inside,
    it can only grow, or if it *holds*, only follow the picture by a little.
    """
    height, width = strokes.shape
    share = min(_MOST_CELLS / max(width, height), 1.0)
    size = max(1, round(width * share)), max(1, round(height * share))
    lines = resize_strokes(strokes, size) > 0
    shown = _shrunk(before, size) > 127
    marks = _marks(lines, shown, reach * share, holds)
    fixed = _shrunk(free, size) == 0
    marks[fixed] = np.where(shown[fixed], cv2.GC_FGD, cv2.GC_BGD)
    marks[lines] = cv2.GC_FGD

    if np.isin(marks, (cv2.GC_PR_FGD, cv2.GC_PR_BGD)).any() and not _is_all_one(marks):
        cv2.setRNGSeed(0)  # the same picture has the same outlines
        cv2.grabCut(_shrunk(picture, size), marks, None, np.zeros((1, 65)), np.zeros((1, 65)),
                    _PASSES, cv2.GC_INIT_WITH_MASK)
    cut = _tidied(np.isin(marks, (cv2.GC_FGD, cv2.GC_PR_FGD)), lines)

    soft = cv2.GaussianBlur(cut.astype(np.float32), (0, 0), _SOFTNESS)
    soft = cv2.resize(soft, (width, height), interpolation=cv2.INTER_LINEAR)
    soft = np.clip(soft * 2 - 0.5, 0, 1)
    cover = np.rint(soft * soft * (3 - 2 * soft) * 255).astype(np.uint8)
    cover[strokes > 0] = 255
    if not holds:
        cover = cv2.max(cover, before)
    return np.where(free > 0, cover, before)


def _marks(lines: np.ndarray, shown: np.ndarray, reach: float, holds: bool) -> np.ndarray:
    """What each cell is, surely or probably, before looking at the picture."""
    away = distance_from(lines)
    marks = np.full(lines.shape, cv2.GC_BGD, dtype=np.uint8)
    marks[away < _POSSIBLY * reach] = cv2.GC_PR_BGD
    marks[(away < _PROBABLY * reach) | enclosed_by(lines)] = cv2.GC_PR_FGD
    if holds:
        marks[distance_from(~shown) > _LEEWAY] = cv2.GC_FGD
        marks[distance_from(shown) > _LEEWAY] = cv2.GC_BGD
    else:
        marks[shown] = cv2.GC_FGD
    return marks


def _is_all_one(marks: np.ndarray) -> bool:
    """Whether there is nothing to tell apart."""
    in_front = np.isin(marks, (cv2.GC_FGD, cv2.GC_PR_FGD))
    return bool(in_front.all() or not in_front.any())


def _tidied(cut: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """*cut* without crumbs, small gaps, and pieces that no line is in."""
    cut = cut.astype(np.uint8)
    cut = cv2.morphologyEx(cut, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    cut = cv2.morphologyEx(cut, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cut[lines] = 1
    _count, gaps, stats, _middles = cv2.connectedComponentsWithStats(1 - cut, connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] < _LARGEST_GAP * cut.size
    small[0] = False  # this is not a gap but everything else
    cut[small[gaps]] = 1
    _count, pieces = cv2.connectedComponents(cut)
    drawn = np.unique(pieces[lines])
    return np.isin(pieces, drawn[drawn > 0])


def _shrunk(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

"""The shapes a picture can have around the strokes, by the name they have in the settings.

A kind of area decides where the models paint, how much of that shows, and where it
answers new strokes. Another kind is one more class in here.

On an empty canvas every line gets as much room as the models need to make something of
it, and so does one that fills in an outline with nothing inside yet. Where a picture is
finished, a thin line only changes what is close to it and what its lines go around, so
one can work out details without losing what is next to them. The same holds for erasing
a detail.
"""

import cv2
import numpy as np

from cv_scribble_diffusion.generation.drawing import SOFT_EDGE, Areas, Drawing, soft_edged
from cv_scribble_diffusion.generation.outlines import cut_out
from cv_scribble_diffusion.utils.strokes import (
    between_lines,
    distance_from,
    enclosed_by,
    widen,
    widen_by_width,
)


class Band:
    """An even band around every stroke, on black."""

    def __init__(self, reach: int):
        """*reach* is how far the picture usually goes around a stroke, in pixels."""
        self._reach = reach

    def areas(self, drawing: Drawing) -> Areas:
        """Where the next picture of *drawing* is to change."""
        painted = self._around(drawing, drawing.unfinished)
        if not drawing.erased.any():
            return Areas(painted, emptied=np.zeros_like(painted))
        # The strokes that are left take over where an erased one was near them.
        freed, near = widen(drawing.erased, self._reach), widen(drawing.strokes, self._reach)
        taken_over = self._without_what_stays(drawing, cv2.min(freed, near))
        return Areas(painted=cv2.max(painted, taken_over), emptied=cv2.subtract(freed, near))

    def areas_at_first(self, drawing: Drawing, areas: Areas) -> Areas:
        """What of the *areas* the quickest picture takes over.

        It is too rough to stand in for something finished. That stays until a better picture
        is there, except right at the new strokes, however wide they are, and between their
        lines. What was erased has to go at once.
        """
        if drawing.erased.any():
            return areas
        # Where something finished fades out, the new picture has to be there completely.
        inside = distance_from(cv2.bitwise_not(self._finished(drawing))) > 2 * SOFT_EDGE
        beside = distance_from(drawing.unfinished) > 2 * SOFT_EDGE
        stays = inside & beside & (between_lines(drawing.unfinished, self._reach) == 0)
        return Areas(np.where(stays, np.uint8(0), areas.painted), areas.emptied)

    def cover(self, drawing: Drawing, scene: np.ndarray, areas: Areas) -> np.ndarray:
        """How much of the *scene*, painted in these *areas*, shows in each place, up to 255."""
        return cv2.max(drawing.base_cover, soft_edged(areas.painted))

    def answer(self, drawing: Drawing, added: np.ndarray) -> np.ndarray:
        """Where a picture of *drawing* that is not ready yet can be seen already.

        *added* are the strokes that no picture has answered so far.
        """
        return self._around(drawing, added)

    def _around(self, drawing: Drawing, strokes: np.ndarray) -> np.ndarray:
        """Where a picture changes because of *strokes* of the *drawing* that are new."""
        everything = widen(strokes, self._reach)
        finished = self._finished(drawing)
        kept = cv2.min(finished, everything)
        # An outline with a hole inside is not finished yet, whatever is around the hole.
        kept[_pieces_with(everything, enclosed_by(finished))] = 0
        if not kept.any():
            return everything
        return cv2.subtract(everything, cv2.subtract(kept, self._close_to(strokes)))

    def _close_to(self, strokes: np.ndarray) -> np.ndarray:
        """The least that belongs to *strokes*: what is next to them and between their lines."""
        return cv2.max(widen_by_width(strokes, self._reach), between_lines(strokes, self._reach))

    def _without_what_stays(self, drawing: Drawing, area: np.ndarray) -> np.ndarray:
        """The part of *area*, which is there for erased strokes, that has to change for them.

        A detail among strokes that are left only takes along what is close to it. Of a
        thing of its own nothing may stay.
        """
        around = widen(drawing.erased, self._reach)
        others = (widen(drawing.strokes, self._reach) > 0) | enclosed_by(drawing.strokes)
        everything = cv2.max(area, around)
        details = (_pieces_with(everything, drawing.erased > 0)
                   & ~_pieces_with(everything, (around > 0) & ~others))
        return np.where(details, cv2.min(area, self._close_to(drawing.erased)), area)

    def _finished(self, drawing: Drawing) -> np.ndarray:
        """Where something is that new strokes are not to change without need."""
        return widen(drawing.finished_strokes, self._reach)


class Canvas(Band):
    """The whole canvas. Once that is finished, a new stroke changes a band around it."""

    def areas(self, drawing: Drawing) -> Areas:
        nothing = np.zeros_like(drawing.strokes)
        if drawing.starts_from_nothing:
            return Areas(cv2.bitwise_not(nothing), emptied=nothing)
        painted = self._around(drawing, drawing.unfinished)
        if drawing.erased.any():
            # What was painted for an erased stroke can be larger than the band around it.
            painted_for_it = cut_out(np.asarray(drawing.base), drawing.erased, self._reach,
                                     before=nothing, free=cv2.bitwise_not(nothing), holds=False)
            left = widen(drawing.erased, self._reach)
            left[_closer(drawing.erased, drawing.strokes) & (painted_for_it > 0)] = 255
            painted = cv2.max(painted, self._without_what_stays(drawing, left))
        return Areas(painted, emptied=nothing)

    def answer(self, drawing: Drawing, added: np.ndarray) -> np.ndarray:
        if not drawing.generated_strokes.any():
            return np.full_like(added, 255)  # there is nothing yet that could be better
        return super().answer(drawing, added)

    def _finished(self, drawing: Drawing) -> np.ndarray:
        nothing = np.zeros_like(drawing.strokes)
        return nothing if drawing.starts_from_nothing else cv2.bitwise_not(nothing)


class Outlines(Band):
    """What was drawn, cut out along its own outlines, on black.

    The models paint everything around it as well, which makes better pictures
    and shows where a thing ends. The drawing keeps that, although it is hidden.
    """

    def areas(self, drawing: Drawing) -> Areas:
        nothing = np.zeros_like(drawing.strokes)
        if drawing.starts_from_nothing:
            return Areas(cv2.bitwise_not(nothing), emptied=nothing)
        # What is finished stays, but a new thing needs more room than a band to have
        # a shape of its own. It gets what is hidden and closest to it.
        unfinished = drawing.unfinished
        painted = self._around(drawing, unfinished)
        if unfinished.any():
            hidden = drawing.base_cover == 0
            painted[hidden & _closer(unfinished, drawing.finished_strokes)
                    & (widen(unfinished, 2 * self._reach) > 0)] = 255
        painted[self._gone(drawing)] = 255
        return Areas(painted, emptied=nothing)

    def cover(self, drawing: Drawing, scene: np.ndarray, areas: Areas) -> np.ndarray:
        # Between two pictures of the same strokes an outline holds, or it would flicker.
        # The quickest picture is too rough for that.
        holds = drawing.quality is not None and drawing.quality.full_size
        if holds:
            before = drawing.cover
        elif drawing.starts_from_nothing:
            before = np.zeros_like(drawing.strokes)
        else:
            before = np.where(self._gone(drawing), np.uint8(0), drawing.base_cover)
        return cut_out(scene, drawing.strokes, self._reach, before, areas.painted, holds)

    def _finished(self, drawing: Drawing) -> np.ndarray:
        if drawing.starts_from_nothing:
            return np.zeros_like(drawing.strokes)
        return np.where(drawing.base_cover > 0, np.uint8(255), np.uint8(0))

    def _gone(self, drawing: Drawing) -> np.ndarray:
        """Where something showed because of strokes that were erased."""
        if not drawing.erased.any():
            return np.zeros(drawing.erased.shape, dtype=bool)
        gone = _closer(drawing.erased, drawing.strokes) & (
            (drawing.base_cover > 0) | (widen(drawing.erased, self._reach) > 0))
        return self._without_what_stays(drawing, np.where(gone, np.uint8(255), np.uint8(0))) > 0


KINDS = {"band": Band, "outlines": Outlines, "canvas": Canvas}


def _pieces_with(area: np.ndarray, places: np.ndarray) -> np.ndarray:
    """The connected pieces of *area* that have some of the *places* in them."""
    count, pieces = cv2.connectedComponents(area)
    found = np.zeros(count, dtype=bool)
    found[pieces[places]] = True
    found[0] = False  # this is not a piece but everything else
    return found[pieces]


def _closer(strokes: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Where one of the *strokes* is closer than any of the *others*."""
    if not others.any():
        return np.ones(strokes.shape, dtype=bool)
    return distance_from(strokes > 0) < distance_from(others > 0)

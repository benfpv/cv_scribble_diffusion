"""The drawings that undo and redo go back and forth between."""

from typing import Callable, List, Optional

from cv_scribble_diffusion.generation.drawing import Drawing

_LIMIT = 30
_AUTOMATIC_LIMIT = 10


class History:
    """Earlier drawings, and the later ones that an undo has left.

    Pictures that were made without the user have a limit of their own: however
    many there are, they never push out something the user did.
    """

    def __init__(self):
        self._earlier: List[Drawing] = []  # the latest one last
        self._later: List[Drawing] = []    # the next one last

    def add(self, drawing: Drawing):
        """Keep *drawing*, because another one takes its place."""
        self._later.clear()
        self._earlier.append(drawing)
        for automatic, limit in ((True, _AUTOMATIC_LIMIT), (False, _LIMIT)):
            places = [place for place, kept in enumerate(self._earlier)
                      if kept.automatic is automatic]
            if len(places) > limit:
                del self._earlier[places[0]]

    @property
    def can_undo(self) -> bool:
        return bool(self._earlier)

    @property
    def can_redo(self) -> bool:
        return bool(self._later)

    def undo(self, current: Drawing) -> Optional[Drawing]:
        """The drawing before the *current* one, or None."""
        return self._move(current, self._earlier, self._later)

    def redo(self, current: Drawing) -> Optional[Drawing]:
        """The drawing that was left by the last undo, or None."""
        return self._move(current, self._later, self._earlier)

    @staticmethod
    def _move(current: Drawing, source: List[Drawing], target: List[Drawing]
              ) -> Optional[Drawing]:
        if not source:
            return None
        target.append(current)
        return source.pop()

    def update(self, change: Callable[[Drawing], Drawing]):
        """Replace every earlier drawing by what *change* makes of it."""
        self._earlier = [change(drawing) for drawing in self._earlier]

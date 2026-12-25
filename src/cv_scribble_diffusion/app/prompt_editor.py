"""Prompt text editing for the OpenCV window.

OpenCV has no text field, so cursor, selection, draft, and commit are handled
here. The editor performs only text mechanics; its owner puts a changed prompt
to use through the ``on_change`` callback.
"""

import time
from typing import Callable, Optional, Tuple, Union

from cv_scribble_diffusion.app.keys import Key
from cv_scribble_diffusion.ui.prompt_box import PromptInfo

# Type aliases for the injected collaborators.
CursorIndexFn = Callable[[str, int, int], int]  # text, cursor, window x
NotifyFn = Callable[..., None]
ChangeFn = Callable[[str], None]


def _printable(text: str) -> str:
    """The characters that the font of the window has and every OpenCV reports."""
    return "".join(ch for ch in text if 32 <= ord(ch) <= 126)


class PromptEditor:
    """Single-line prompt editor with selection, cursor, and draft/commit."""

    def __init__(self, text: str, max_chars: int, cursor_index_fn: CursorIndexFn,
                 notify: NotifyFn, on_change: ChangeFn):
        self._max_chars = max_chars
        self._cursor_index_fn = cursor_index_fn
        self._notify = notify
        self._on_change = on_change

        self._text = _printable(" ".join(text.splitlines()))[:max_chars]
        self._draft = self._text
        self._cursor = len(self._draft)
        self._editing = False
        self._selection_anchor: Optional[int] = None
        self._dragging = False

    # -- public state ---------------------------------------------------------

    @property
    def text(self) -> str:
        """The prompt as it was last applied."""
        return self._text

    @property
    def editing(self) -> bool:
        return self._editing

    @property
    def dragging(self) -> bool:
        return self._dragging

    # -- text helpers ---------------------------------------------------------

    def _clamp_cursor(self, cursor: int) -> int:
        return max(0, min(cursor, len(self._draft)))

    def _set_cursor(self, cursor: int, selecting: bool = False):
        if not selecting:
            self._selection_anchor = None
        elif self._selection_anchor is None:
            self._selection_anchor = self._cursor
        self._cursor = self._clamp_cursor(cursor)

    def selection_bounds(self) -> Optional[Tuple[int, int]]:
        """Return active selection as (start, end), or None."""
        if self._selection_anchor is None:
            return None
        anchor = self._clamp_cursor(self._selection_anchor)
        if anchor == self._cursor:
            return None
        return (min(anchor, self._cursor), max(anchor, self._cursor))

    def select_all(self):
        """Select the complete draft for replacement or deletion."""
        self._cursor = len(self._draft)
        self._selection_anchor = 0

    def insert_text(self, text: str):
        """Insert printable text, replacing the active selection if any."""
        text = _printable(text)
        if not text:
            return
        start, end = self.selection_bounds() or (self._cursor, self._cursor)
        available = self._max_chars - (len(self._draft) - (end - start))
        fitting = text[:max(0, available)]
        if len(fitting) < len(text):
            self._notify(f"Prompt limit reached ({self._max_chars} chars)")
        if fitting:
            self._draft = self._draft[:start] + fitting + self._draft[end:]
            self._set_cursor(start + len(fitting))

    def _delete(self, start: int, end: int):
        """Delete the selection if there is one, otherwise ``start..end``."""
        start, end = self.selection_bounds() or (max(0, start), end)
        self._draft = self._draft[:start] + self._draft[end:]
        self._set_cursor(start)

    # -- focus / commit lifecycle --------------------------------------------

    def begin_edit(self, cursor: Optional[int] = None):
        """Focus the editor and place the cursor, by default at the end."""
        self._set_cursor(len(self._draft) if cursor is None else cursor)
        self._dragging = False
        self._editing = True
        self._notify("Editing prompt: Enter applies, Esc cancels", duration_s=4.0)

    def commit(self):
        """Apply the draft."""
        changed = self._draft != self._text
        self._text = self._draft
        self._end_edit()
        if changed:
            self._on_change(self._text)

    def replace(self, text: str):
        """Show a prompt that is already in use, such as the one an undo came back to."""
        self._text = text
        self._end_edit()

    def cancel(self):
        """Discard edits and return to the applied prompt."""
        self._end_edit()
        self._notify("Prompt edit cancelled")

    def _end_edit(self):
        self._draft = self._text
        self._set_cursor(len(self._draft))
        self._editing = False
        self._dragging = False

    # -- pointer interaction --------------------------------------------------

    def _cursor_from_x(self, x: int) -> int:
        """Translate a window x coordinate to a draft cursor index."""
        return self._cursor_index_fn(self._draft, self._cursor, x)

    def begin_pointer_edit(self, x: int):
        """Focus the editor from a click and start a selection drag."""
        self.begin_edit(self._cursor_from_x(x))
        self._selection_anchor = self._cursor
        self._dragging = True

    def update_selection_from_x(self, x: int):
        """Extend the selection to the cursor location under *x*."""
        self._set_cursor(self._cursor_from_x(x), selecting=True)

    def end_selection_drag(self):
        """End mouse-based selection. What is selected stays selected."""
        self._dragging = False

    def edit_all(self):
        """Focus the editor with the whole prompt selected."""
        self.begin_edit()
        self.select_all()

    # -- keyboard -------------------------------------------------------------

    def handle_key(self, key: Union[Key, str]):
        """Handle a key while the field is focused."""
        cursor = self._cursor
        selection = self.selection_bounds()
        if isinstance(key, str):
            self.insert_text(key)
        elif key is Key.ENTER:
            self.commit()
        elif key is Key.ESCAPE:
            self.cancel()
        elif key is Key.SELECT_ALL:
            self.select_all()
        elif key is Key.BACKSPACE:
            self._delete(cursor - 1, cursor)
        elif key is Key.DELETE:
            self._delete(cursor, cursor + 1)
        elif key is Key.LEFT:
            self._set_cursor(selection[0] if selection else cursor - 1)
        elif key is Key.RIGHT:
            self._set_cursor(selection[1] if selection else cursor + 1)
        elif key is Key.HOME:
            self._set_cursor(0)
        elif key is Key.END:
            self._set_cursor(len(self._draft))

    # -- rendering ------------------------------------------------------------

    def info(self) -> PromptInfo:
        """What the prompt field shows now."""
        return PromptInfo(
            text=self._draft,
            editing=self._editing,
            cursor=self._cursor,
            cursor_visible=self._editing and int(time.monotonic() * 2) % 2 == 0,
            selection=self.selection_bounds(),
        )

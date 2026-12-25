"""Unit tests for the standalone PromptEditor component."""

import pytest

from cv_scribble_diffusion.app.keys import Key
from cv_scribble_diffusion.app.prompt_editor import PromptEditor


def _character_at_x(text, _cursor, x):
    """Cursor mapper for a font whose characters are one pixel wide."""
    return max(0, min(x, len(text)))


class Editor(PromptEditor):
    """A PromptEditor that is being edited and records what it reports."""

    def __init__(self, prompt="abcdef", cursor=None, max_chars=160):
        self.notices = []
        self.changes = []
        super().__init__(
            text=prompt,
            max_chars=max_chars,
            cursor_index_fn=_character_at_x,
            notify=lambda message, **_kw: self.notices.append(message),
            on_change=self.changes.append,
        )
        self.begin_edit(cursor)

    @property
    def draft(self):
        return self.info().text

    @property
    def cursor(self):
        return self.info().cursor

    def press(self, *keys):
        for key in keys:
            self.handle_key(key)
        return self

    def select(self, start, end):
        self.begin_pointer_edit(start)
        self.update_selection_from_x(end)
        self.end_selection_drag()
        return self


# -- applying -------------------------------------------------------------------

def test_initial_prompt_is_cleaned():
    assert Editor("line\none caf\u00e9").text == "line one caf"


def test_editing_starts_from_the_applied_prompt_at_its_end():
    editor = Editor("sky")
    assert (editor.editing, editor.draft, editor.cursor) == (True, "sky", 3)


def test_draft_is_not_applied_before_enter():
    editor = Editor("sky").press("!")
    assert editor.text == "sky"
    editor.press(Key.ENTER)
    assert editor.text == "sky!"
    assert not editor.editing
    assert editor.changes == ["sky!"]


def test_unchanged_prompt_is_not_reported():
    assert Editor("same").press(Key.ENTER).changes == []


def test_escape_discards_the_draft():
    editor = Editor("keep").press("x", Key.ESCAPE)
    assert (editor.text, editor.draft) == ("keep", "keep")
    assert not editor.editing
    assert editor.changes == []


# -- moving and deleting ------------------------------------------------------

@pytest.mark.parametrize("keys, cursor", [
    ([Key.LEFT], 2),
    ([Key.RIGHT], 4),
    ([Key.HOME], 0),
    ([Key.END], 6),
    ([Key.HOME, Key.LEFT], 0),
    ([Key.END, Key.RIGHT], 6),
])
def test_keys_move_the_cursor_within_the_text(keys, cursor):
    assert Editor(cursor=3).press(*keys).cursor == cursor


@pytest.mark.parametrize("cursor, key, draft", [
    (3, Key.BACKSPACE, "abdef"),
    (0, Key.BACKSPACE, "abcdef"),
    (3, Key.DELETE, "abcef"),
    (6, Key.DELETE, "abcdef"),
])
def test_deleting_one_character(cursor, key, draft):
    assert Editor(cursor=cursor).press(key).draft == draft


def test_typing_inserts_at_the_cursor():
    editor = Editor(cursor=3).press("X", "Y")
    assert (editor.draft, editor.cursor) == ("abcXYdef", 5)


def test_keys_without_a_meaning_are_ignored():
    editor = Editor().press(Key.TAB, Key.UNDO)
    assert editor.draft == "abcdef"
    assert editor.editing


# -- selecting ----------------------------------------------------------------

def test_select_all():
    assert Editor().press(Key.SELECT_ALL).selection_bounds() == (0, 6)


@pytest.mark.parametrize("start, end", [(1, 4), (4, 1)])
@pytest.mark.parametrize("key, draft, cursor", [
    (Key.BACKSPACE, "aef", 1),
    (Key.DELETE, "aef", 1),
    ("x", "axef", 2),
])
def test_keys_replace_the_selection(start, end, key, draft, cursor):
    editor = Editor().select(start, end).press(key)
    assert (editor.draft, editor.cursor) == (draft, cursor)
    assert editor.selection_bounds() is None


@pytest.mark.parametrize("key, cursor", [(Key.LEFT, 1), (Key.RIGHT, 4)])
def test_arrows_leave_the_selection_at_its_edge(key, cursor):
    editor = Editor().select(1, 4).press(key)
    assert editor.cursor == cursor
    assert editor.selection_bounds() is None


def test_click_without_dragging_selects_nothing():
    editor = Editor().select(3, 3)
    assert editor.cursor == 3
    assert editor.selection_bounds() is None


# -- length limit -------------------------------------------------------------

def test_text_beyond_the_limit_is_refused_with_a_notice():
    editor = Editor("", max_chars=3).press(*"abcdef")
    assert editor.draft == "abc"
    assert any("limit reached" in notice for notice in editor.notices)


def test_selection_can_be_replaced_at_the_limit():
    editor = Editor("abc", max_chars=3).select(2, 3).press("x")
    assert editor.draft == "abx"


def test_longer_text_is_cut_to_what_fits():
    editor = Editor("ab", max_chars=4)
    editor.insert_text("cdef")
    assert editor.draft == "abcd"


# -- what the field shows -------------------------------------------------------

def test_info_describes_the_edit():
    info = Editor("abc").press(Key.SELECT_ALL).info()
    assert (info.text, info.editing, info.cursor, info.selection) == ("abc", True, 3, (0, 3))


def test_cursor_blinks_only_while_editing(monkeypatch):
    now = iter([0.0, 0.5, 0.0])
    monkeypatch.setattr("cv_scribble_diffusion.app.prompt_editor.time.monotonic",
                        lambda: next(now))
    editor = Editor()
    assert editor.info().cursor_visible
    assert not editor.info().cursor_visible
    editor.press(Key.ENTER)
    assert not editor.info().cursor_visible

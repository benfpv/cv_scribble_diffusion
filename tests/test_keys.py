"""Tests for translating OpenCV key codes on each platform."""

import pytest

from cv_scribble_diffusion.app.keys import Key, decode_key

GTK_SHIFT, GTK_CONTROL, GTK_NUM_LOCK = 0x1 << 16, 0x4 << 16, 0x10 << 16


@pytest.mark.parametrize("code, key", [
    # Windows
    (2424832, Key.LEFT),
    (2490368, Key.UP),
    (2621440, Key.DOWN),
    (2555904, Key.RIGHT),
    (2359296, Key.HOME),
    (2293760, Key.END),
    (3014656, Key.DELETE),
    (8, Key.BACKSPACE),
    # Linux
    (0xFF51, Key.LEFT),
    (0xFF52, Key.UP),
    (0xFF54, Key.DOWN),
    (0xFF53, Key.RIGHT),
    (0xFF50, Key.HOME),
    (0xFF57, Key.END),
    (0xFFFF, Key.DELETE),
    (0xFF08, Key.BACKSPACE),
    # macOS
    (0xF702, Key.LEFT),
    (0xF700, Key.UP),
    (0xF701, Key.DOWN),
    (0xF703, Key.RIGHT),
    (0xF729, Key.HOME),
    (0xF72B, Key.END),
    (0xF728, Key.DELETE),
    (127, Key.BACKSPACE),
    # everywhere
    (27, Key.ESCAPE),
    (13, Key.ENTER),
    (9, Key.TAB),
    (1, Key.SELECT_ALL),
    (12, Key.CLEAR),
    (14, Key.NEW),
    (18, Key.VARY),
    (20, Key.STYLE),
    (25, Key.REDO),
    (26, Key.UNDO),
])
def test_special_keys(code, key):
    assert decode_key(code) is key


@pytest.mark.parametrize("char", list(" azAZ09QSPW~"))
def test_characters_are_themselves(char):
    assert decode_key(ord(char)) == char


@pytest.mark.parametrize("code, key", [
    (GTK_NUM_LOCK | 0xFF51, Key.LEFT),
    (GTK_CONTROL | ord("z"), Key.UNDO),
    (GTK_CONTROL | ord("n"), Key.NEW),
    (GTK_CONTROL | ord("a"), Key.SELECT_ALL),
    (GTK_CONTROL | ord("c"), None),
    (GTK_SHIFT | ord("A"), "A"),
    (GTK_NUM_LOCK | ord("5"), "5"),
])
def test_gtk_modifiers(code, key):
    assert decode_key(code) == key


@pytest.mark.parametrize("code", [
    -1,        # no key
    0x700000,  # F1 on Windows
    0xFFBE,    # F1 on Linux
    0xFF55,    # Page Up on Linux, which ends in the letter U
    0xE9,      # é
    0x449,     # щ
])
def test_other_keys_are_not_taken_for_a_character(code):
    assert decode_key(code) is None

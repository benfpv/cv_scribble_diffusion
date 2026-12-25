"""Input translation for the application.

Turns raw OpenCV mouse and keyboard events into prompt edits, actions, and
strokes. What each of those does is up to the ``app`` it is given.
"""
import sys
import time

import cv2

from cv_scribble_diffusion.app.keys import Key, decode_key
from cv_scribble_diffusion.ui.palette import BRUSH_SIZE
from cv_scribble_diffusion.ui.toolbar import QUALITY
from cv_scribble_diffusion.utils.geometry import contains

# No letter, digit, or space is a shortcut: someone who types a prompt without
# clicking the field first would change the drawing.
_KEY_ACTIONS = {
    Key.ESCAPE: "exit",
    Key.ENTER: "save",
    Key.TAB: "mask",
    Key.UNDO: "undo",
    Key.REDO: "redo",
    Key.VARY: "vary",
    Key.STYLE: "style",
    Key.NEW: "new",
    Key.CLEAR: "clear",
    Key.UP: "tool_before",
    Key.DOWN: "tool_after",
    Key.LEFT: "brush_dec",
    Key.RIGHT: "brush_inc",
}
if sys.platform != "win32":
    # OpenCV reports Cmd+Z on a Mac, and Ctrl+Z on some builds for Linux, as the
    # letter alone. The two take each other back, so a typed one loses nothing.
    _KEY_ACTIONS.update({"z": "undo", "y": "redo"})

# These replace the picture or write a file, so they need a press of their own each time:
# neither a key that is held nor the second half of a double-click counts.
_DELIBERATE_ACTIONS = {"vary", "new", "clear", "save"}
# A double-click would open these and close them again.
_SLIDER_ACTIONS = {BRUSH_SIZE, QUALITY}
_HELD_SECONDS = 1.2  # a held key is reported again within this time

# Two presses make a double-click if they are this close to each other.
_DOUBLE_CLICK_SECONDS = 0.5
_DOUBLE_CLICK_DISTANCE = 4


class InputController:
    """Translates raw mouse/keyboard events into application actions."""

    def __init__(self, app):
        self.app = app
        self._pressed = False
        self._sliding = False
        self._last_press = (float("-inf"), 0, 0)  # time, x, y
        self._last_key = (float("-inf"), None)  # time, key
        self._left_prompt = False  # whether that key did, so it does nothing else while held

    # -- keyboard -------------------------------------------------------------

    def handle_key(self, key_code: int):
        """Handle a key code from OpenCV: a prompt edit or a shortcut."""
        key = decode_key(key_code)
        if key is None:
            return
        pressed_at, last_key = self._last_key
        now = time.monotonic()
        self._last_key = (now, key)
        held = key == last_key and now - pressed_at < _HELD_SECONDS
        action = _KEY_ACTIONS.get(key)
        if self.app.prompt.editing:
            self.app.prompt.handle_key(key)
            self._left_prompt = not self.app.prompt.editing
            return
        self._left_prompt = self._left_prompt and held
        if self._left_prompt or (held and action in _DELIBERATE_ACTIONS):
            return
        if action is not None:
            self.app.perform(action, source="Keyboard")
        elif isinstance(key, str) and self.app.ui.prompt_area is not None:
            self.app.notify("To change the prompt, click on it first")

    # -- mouse ----------------------------------------------------------------

    def handle_mouse(self, event, x, y, flags, _param):
        """OpenCV mouse callback.

        A double-click is reported in three ways: Windows and Qt send it instead
        of the second press, GTK after that press, and macOS sends the press only.
        """
        self.app.mouse_at = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self._press(x, y, double=self._is_double_click(x, y))
        elif event == cv2.EVENT_LBUTTONDBLCLK:
            if not self._pressed or self.app.ui.on_prompt(x, y):
                self._press(x, y, double=True)
        elif event == cv2.EVENT_MOUSEMOVE:
            if flags & cv2.EVENT_FLAG_LBUTTON:
                self._drag(x, y)
            else:
                self.app.button_help.point_at(self.app.ui.action_at(x, y))
                # macOS does not report a button that is released outside the window.
                self._let_go()
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag(x, y)
            self._let_go()

    def _is_double_click(self, x: int, y: int) -> bool:
        pressed_at, last_x, last_y = self._last_press
        return (time.monotonic() - pressed_at <= _DOUBLE_CLICK_SECONDS
                and max(abs(x - last_x), abs(y - last_y)) <= _DOUBLE_CLICK_DISTANCE)

    def _press(self, x: int, y: int, double: bool):
        app = self.app
        self._pressed = True
        self._last_press = (time.monotonic(), x, y)
        app.button_help.pressed()
        action = app.ui.action_at(x, y)
        if app.open_slider is not None:
            if contains(app.ui.slider_area(app.open_slider), x, y):
                app.disarm_exit()
                self._sliding = True
                app.slide_to(x)
                return
            if action != app.open_slider:  # its own button closes it as well
                app.open_slider = None
        if app.ui.on_prompt(x, y):
            app.disarm_exit()
            if double:
                app.prompt.edit_all()
            else:
                app.prompt.begin_pointer_edit(x)
            return
        if app.prompt.editing:
            app.prompt.commit()

        if double and action in _DELIBERATE_ACTIONS | _SLIDER_ACTIONS:
            return
        if action is not None:
            app.perform(action, source="Mouse")
            return
        app.disarm_exit()
        if app.ui.on_canvas(x, y):
            app.begin_stroke(*app.ui.canvas_position(x, y))

    def _drag(self, x: int, y: int):
        """The mouse is at another place while the button is held."""
        app = self.app
        if self._sliding:
            app.slide_to(x)
        elif app.prompt.dragging:
            app.prompt.update_selection_from_x(x)
        elif app.brush.drawing:
            app.continue_stroke(*app.ui.canvas_position(x, y))
            if not app.ui.on_canvas(x, y):
                app.end_stroke()

    def _let_go(self):
        """The button is not held any more."""
        app = self.app
        self._pressed = self._sliding = False
        app.prompt.end_selection_drag()
        if app.brush.drawing:
            app.end_stroke()

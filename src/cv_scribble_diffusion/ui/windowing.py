"""The window as the system sees it: how large it can be, where it opens, when it is closed."""

import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass
from typing import Optional

import cv2

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.ui.shapes import Colour

_SMALLEST_SCALE = 0.5  # below this, nothing can be read any more
_SHARE_OF_SCREEN = 0.85  # of the usable height or width, which leaves room on every side

# Names of the Windows API.
_SM_CYCAPTION = 4
_SM_CXSIZEFRAME = 32
_SM_CYSIZEFRAME = 33
_SM_CXPADDEDBORDER = 92
_SPI_GETWORKAREA = 0x30
_GWL_STYLE = -16
_WS_MAXIMIZEBOX = 0x10000
_SWP_ONLY_THE_FRAME = 0x37  # not the size, place, order, or focus, but draw the frame anew
_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWA_CAPTION_COLOR = 35


@dataclass(frozen=True)
class Screen:
    """The part of the main screen that a window can use, without the taskbar."""
    left: int
    top: int
    width: int
    height: int
    frame: Size  # what the frame of a window adds to its width and height


def read_screen(user32=None) -> Optional[Screen]:
    """Look at the main screen. Returns None on systems that OpenCV cannot tell about.

    Has to be called before the first window opens: Windows then leaves the
    enlarging to the app, instead of stretching a small window until it is blurred.
    """
    try:
        user32 = user32 or ctypes.windll.user32
    except AttributeError:  # only Windows has it
        return None
    user32.SetProcessDPIAware()
    area = wintypes.RECT()
    if not user32.SystemParametersInfoW(_SPI_GETWORKAREA, 0, ctypes.byref(area), 0):
        return None
    padding = user32.GetSystemMetrics(_SM_CXPADDEDBORDER)
    frame = (2 * (user32.GetSystemMetrics(_SM_CXSIZEFRAME) + padding),
             2 * (user32.GetSystemMetrics(_SM_CYSIZEFRAME) + padding)
             + user32.GetSystemMetrics(_SM_CYCAPTION))
    return Screen(area.left, area.top, area.right - area.left, area.bottom - area.top, frame)


def fitting_scale(size: Size, screen: Optional[Screen], wanted: float = 0.0) -> float:
    """The scale for a window whose content has this *size* at a scale of 1.

    Without a *wanted* one, the window takes the same share of every screen. On a small
    screen it takes more, up to a scale of 1, so that it can be read. It is never larger
    than the screen.
    """
    if screen is None:
        return wanted or 1.0

    def filling(share: float) -> float:
        return min((share * screen.width - screen.frame[0]) / size[0],
                   (share * screen.height - screen.frame[1]) / size[1])

    wanted = wanted or max(1.0, filling(_SHARE_OF_SCREEN))
    return max(_SMALLEST_SCALE, min(wanted, filling(1.0)))


def open_window(name: str, size: Size, screen: Optional[Screen], colour: Colour):
    """Open a window for content of this *size*, in the middle of the screen if that is known.

    *colour* is the one behind the content, which the title bar gets as well where it can.
    """
    # The plain kind: some builds of OpenCV would add a toolbar and shortcuts of their own.
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    if screen is not None:
        _remove_maximize_button(name)
        _colour_title_bar(name, colour)
        cv2.moveWindow(
            name,
            screen.left + max(0, screen.width - screen.frame[0] - size[0]) // 2,
            screen.top + max(0, screen.height - screen.frame[1] - size[1]) // 2)


def _remove_maximize_button(name: str, user32=None):
    """The content has a fixed size, so a maximised window would be mostly empty."""
    user32 = user32 or ctypes.windll.user32
    window = wintypes.HWND(user32.FindWindowW(None, name))
    if window:
        style = user32.GetWindowLongW(window, _GWL_STYLE)
        user32.SetWindowLongW(window, _GWL_STYLE, style & ~_WS_MAXIMIZEBOX)
        user32.SetWindowPos(window, None, 0, 0, 0, 0, _SWP_ONLY_THE_FRAME)


def _colour_title_bar(name: str, colour: Colour, user32=None, dwmapi=None):
    """Give the title bar a colour. Older versions of Windows can only make it dark or light."""
    user32, dwmapi = user32 or ctypes.windll.user32, dwmapi or ctypes.windll.dwmapi
    window = wintypes.HWND(user32.FindWindowW(None, name))
    if window:
        blue, green, red = colour
        values = {_DWMWA_USE_IMMERSIVE_DARK_MODE: int(max(colour) < 128),
                  _DWMWA_CAPTION_COLOR: blue << 16 | green << 8 | red}
        for attribute, value in values.items():
            value = wintypes.DWORD(value)
            # A version that does not know one of them says so and changes nothing.
            dwmapi.DwmSetWindowAttribute(
                window, attribute, ctypes.byref(value), ctypes.sizeof(value))


def mouse_left(name: str, user32=None) -> bool:
    """Whether the mouse is not on the content of the window. Only for Windows.

    OpenCV reports where the mouse is on the content, but not that it has left it.
    """
    user32 = user32 or ctypes.windll.user32
    window, place = wintypes.HWND(user32.FindWindowW(None, name)), wintypes.POINT()
    if not window or not user32.GetCursorPos(ctypes.byref(place)):
        return False
    # OpenCV puts the content into a window of its own inside the one with the title bar.
    content = user32.FindWindowExW(window, None, None, None)
    return bool(content) and user32.WindowFromPoint(place) != content


class CloseWatch:
    """Notices when the user closes a window with its own close button.

    A window counts as closed only after it was seen open, because GTK builds
    of OpenCV never report one as visible. On macOS a minimised window looks
    just like a closed one, so there it never counts as closed.
    """

    def __init__(self, window_name: str):
        self._window_name = window_name
        self._seen_open = self._visible()

    def _visible(self) -> bool:
        try:
            return cv2.getWindowProperty(self._window_name, cv2.WND_PROP_VISIBLE) > 0
        except cv2.error:
            return False

    def closed(self) -> bool:
        """Whether the window was open before and is gone now."""
        if sys.platform == "darwin":
            return False
        visible = self._visible()
        self._seen_open = self._seen_open or visible
        return self._seen_open and not visible

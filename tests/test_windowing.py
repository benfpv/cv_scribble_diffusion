"""Tests for how the window fits the screen, and for noticing that it was closed."""

import ctypes

import cv2
import pytest

from cv_scribble_diffusion.ui import windowing
from cv_scribble_diffusion.ui.windowing import Screen


class _FakeUser32:
    """A screen of 1920x1080 with a taskbar at the bottom, as Windows describes it."""

    metrics = {4: 23, 32: 4, 33: 4, 92: 4}

    def __init__(self, knows_area=True):
        self.knows_area = knows_area
        self.calls = []

    def SetProcessDPIAware(self):
        self.calls.append("aware")

    def SystemParametersInfoW(self, what, _param, area, _flags):
        assert what == 0x30
        self.calls.append("area")
        rect = area._obj
        rect.left, rect.top, rect.right, rect.bottom = 0, 0, 1920, 1040
        return int(self.knows_area)

    def GetSystemMetrics(self, index):
        return self.metrics[index]


def test_screen_is_read_without_taskbar_and_frame():
    assert windowing.read_screen(_FakeUser32()) == Screen(0, 0, 1920, 1040, frame=(16, 39))


def test_windows_is_told_first_not_to_stretch_the_window():
    user32 = _FakeUser32()
    windowing.read_screen(user32)
    assert user32.calls == ["aware", "area"]


def test_other_systems_do_not_tell_their_screen(monkeypatch):
    monkeypatch.delattr(windowing.ctypes, "windll", raising=False)
    assert windowing.read_screen() is None
    assert windowing.read_screen(_FakeUser32(knows_area=False)) is None


@pytest.mark.skipif(not hasattr(ctypes, "windll"), reason="only Windows has it")
def test_windows_has_everything_that_is_asked_for():
    for name in ("SetProcessDPIAware", "SystemParametersInfoW", "GetSystemMetrics",
                 "FindWindowW", "FindWindowExW", "GetCursorPos",
                 "WindowFromPoint"):
        assert getattr(ctypes.windll.user32, name)


def _screen(width, height, left=0, top=0):
    return Screen(left, top, width, height, frame=(16, 39))


@pytest.mark.parametrize("screen, wanted, scale", [
    (_screen(1920, 1040), 0.0, 845 / 600),      # 85% of the height, with the frame
    (_screen(1000, 2000), 0.0, 834 / 568),      # or of the width
    (_screen(3840, 2080), 1.25, 1.25),          # as the settings say
    (_screen(1920, 1040), 1.6, 1.6),
    (_screen(1366, 728), 0.0, 1.0),             # so that it can be read
    (_screen(1366, 639), 3.0, 1.0),             # as large as it fits
    (_screen(516, 2000), 0.0, 500 / 568),
    (_screen(200, 200), 0.0, 0.5),              # but never too small to read
    (None, 0.0, 1.0),
    (None, 1.5, 1.5),
])
def test_scale_follows_the_screen_and_fits_it(screen, wanted, scale):
    assert windowing.fitting_scale((568, 600), screen, wanted) == pytest.approx(scale)


@pytest.mark.parametrize("size", [(568, 600), (900, 600), (400, 800)])
@pytest.mark.parametrize("width, height", [
    (1920, 1040), (2560, 1400), (3840, 2080), (3440, 1400), (5120, 1400), (1200, 1880),
    (7680, 4240)])
def test_window_takes_the_same_share_of_every_screen(width, height, size):
    """Whatever its resolution and shape, and whatever the shape of the window."""
    scale = windowing.fitting_scale(size, _screen(width, height))
    shares = (scale * size[0] + 16) / width, (scale * size[1] + 39) / height
    assert max(shares) == pytest.approx(0.85)


@pytest.fixture
def calls(monkeypatch):
    """What OpenCV is asked for, in order."""
    steps = []
    monkeypatch.setattr(cv2, "namedWindow", lambda name, flags: steps.append((name, flags)))
    monkeypatch.setattr(cv2, "moveWindow", lambda name, x, y: steps.append((name, x, y)))
    monkeypatch.setattr(
        windowing, "_remove_maximize_button", lambda name: steps.append((name, "no maximising")))
    monkeypatch.setattr(
        windowing, "_colour_title_bar", lambda name, colour: steps.append((name, colour)))
    return steps


PLAIN = cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL


@pytest.mark.parametrize("screen, place", [
    (_screen(1000, 839), (292, 250)),
    (_screen(1000, 839, left=60, top=40), (352, 290)),  # beside a taskbar on the left
    (_screen(300, 200), (0, 0)),                        # the title bar stays reachable
])
def test_window_opens_in_the_middle_of_the_screen(calls, screen, place):
    windowing.open_window("Scribble Diffusion", (400, 300), screen, (14, 11, 11))
    assert calls == [("Scribble Diffusion", PLAIN), ("Scribble Diffusion", "no maximising"),
                     ("Scribble Diffusion", (14, 11, 11)), ("Scribble Diffusion", *place)]


def test_system_places_the_window_on_an_unknown_screen(calls):
    windowing.open_window("Scribble Diffusion", (400, 300), None, (14, 11, 11))
    assert calls == [("Scribble Diffusion", PLAIN)]


@pytest.mark.parametrize("window", [1234, 0])
def test_only_the_maximize_button_is_removed(window):
    """And nothing at all is changed if the window cannot be found."""
    changed = []

    class User32:
        def FindWindowW(self, _kind, name):
            assert name == "Scribble Diffusion"
            return window

        def GetWindowLongW(self, _window, _index):
            return 0x14CB0000

        def SetWindowLongW(self, window, index, style):
            changed.append((window.value, index, style))

        def SetWindowPos(self, window, *_place):
            changed.append(window.value)

    windowing._remove_maximize_button("Scribble Diffusion", User32())
    assert changed == ([(1234, -16, 0x14CA0000), 1234] if window else [])


@pytest.mark.parametrize("window, colour, told", [
    (1234, (14, 11, 11), {20: 1, 35: 0x0E0B0B}),   # dark, and blue above green above red
    (1234, (228, 238, 243), {20: 0, 35: 0xE4EEF3}),
    (0, (14, 11, 11), {}),
])
def test_title_bar_gets_the_colour_of_the_window(window, colour, told):
    values = {}

    class User32:
        def FindWindowW(self, _kind, name):
            assert name == "Scribble Diffusion"
            return window

    class Dwmapi:
        def DwmSetWindowAttribute(self, window, attribute, value, size):
            assert window.value == 1234 and size == 4
            values[attribute] = value._obj.value
            return -1  # an old version of Windows, which does not know it

    windowing._colour_title_bar("Scribble Diffusion", colour, User32(), Dwmapi())
    assert values == told


# -- the mouse ------------------------------------------------------------------

@pytest.mark.parametrize("under_the_mouse, window, content, knows, left", [
    (77, 12, 77, True, False),
    (12, 12, 77, True, True),   # the title bar, which is not the content
    (0, 12, 77, True, True),
    (12, 0, 77, True, False),   # no such window: better not to claim anything
    (12, 12, 0, True, False),
    (12, 12, 77, False, False),
])
def test_mouse_that_left_the_content_is_noticed(under_the_mouse, window, content, knows, left):
    class User32:
        def FindWindowW(self, _kind, name):
            assert name == "Scribble Diffusion"
            return window

        def FindWindowExW(self, inside, *_others):
            return content if inside.value == 12 else 500  # any window on the desktop

        def GetCursorPos(self, place):
            place._obj.x, place._obj.y = 300, 200
            return knows

        def WindowFromPoint(self, place):
            assert (place.x, place.y) == (300, 200)
            return under_the_mouse

    assert windowing.mouse_left("Scribble Diffusion", User32()) is left


# -- closing ------------------------------------------------------------------

def _closed_after(monkeypatch, reports, platform="linux"):
    """What CloseWatch says as OpenCV reports the window's visibility, one by one."""
    values = iter(reports)

    def report(_name, prop):
        assert prop == cv2.WND_PROP_VISIBLE
        value = next(values)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(windowing.sys, "platform", platform)
    monkeypatch.setattr(windowing.cv2, "getWindowProperty", report)
    watch = windowing.CloseWatch("Scribble Diffusion")
    return [watch.closed() for _ in reports[1:]]  # the first is read at the start


@pytest.mark.parametrize("gone", [0.0, -1.0, cv2.error("no such window")])
def test_window_is_closed_once_it_was_open_and_is_gone(monkeypatch, gone):
    assert _closed_after(monkeypatch, [0.0, 0.0, 1.0, 1.0, gone]) == [False, False, False, True]


def test_window_closed_in_the_first_round_is_noticed(monkeypatch):
    assert _closed_after(monkeypatch, [1.0, 0.0]) == [True]


def test_window_that_never_reports_visible_does_not_end_the_app(monkeypatch):
    """OpenCV built with GTK cannot tell and always returns -1."""
    assert not any(_closed_after(monkeypatch, [-1.0] * 5))


def test_minimised_window_on_macos_is_not_closed(monkeypatch):
    assert not any(_closed_after(monkeypatch, [1.0, 0.0, 0.0], platform="darwin"))

"""App behaviour that needs no running display loop: input, notices, saving, exit."""

import sys
from dataclasses import replace

import cv2
import numpy as np
import pytest
from PIL import Image

from conftest import (
    MockPipeline,
    button_point,
    canvas_point,
    click,
    drag,
    draw,
    full_size_config,
    move,
    press,
    prompt_point,
    release,
    slider_point,
    small_config,
    strokes,
    type_keys,
    wait_until,
)
from cv_scribble_diffusion.app import app as app_module
from cv_scribble_diffusion.app import input_controller
from cv_scribble_diffusion.app.app import App
from cv_scribble_diffusion.generation.state import Mode, Phase
from cv_scribble_diffusion.ui.reveal.styles import STYLES
from cv_scribble_diffusion.ui.text import text_size
from cv_scribble_diffusion.ui.windowing import Screen

CTRL_A, BACKSPACE, TAB, ENTER, ESC = 1, 8, 9, 13, 27
CTRL_L, CTRL_N, CTRL_R, CTRL_T, CTRL_Z = 12, 14, 18, 20, 26
UP, DOWN = 2490368, 2621440  # as Windows reports them


@pytest.fixture
def clock(monkeypatch):
    """Time as the app sees it, moved by the test."""
    class Clock:
        now = 1000.0

    monkeypatch.setattr(app_module.time, "monotonic", lambda: Clock.now)
    return Clock


def _give_picture(app, colour=(200, 40, 30)):
    """Show a picture of that colour, as if the engine had painted it."""
    state = app.engine._state
    picture = Image.new("RGB", state.drawing.picture.size, colour)
    state.drawing = replace(state.drawing, picture=picture)


def _click_button(app, action):
    click(app, *button_point(app, action))


def _report_double_click(app, x, y):
    app.input.handle_mouse(cv2.EVENT_LBUTTONDBLCLK, x, y, cv2.EVENT_FLAG_LBUTTON, None)


# How each window system reports the second press of a double-click.
SECOND_PRESS = {
    "Windows and Qt": [_report_double_click],
    "GTK": [press, _report_double_click],
    "macOS": [press],
}


@pytest.fixture(params=SECOND_PRESS.values(), ids=SECOND_PRESS)
def double_click(request):
    def run(app, x, y):
        click(app, x, y)
        for report in request.param:
            report(app, x, y)
        release(app, x, y)

    return run


# -- window -------------------------------------------------------------------

@pytest.mark.parametrize("wanted", [0.0, 1.5])
def test_window_is_as_large_as_the_screen_or_the_settings_say(
        monkeypatch, patch_cv_window, wanted):
    screen = Screen(0, 0, 3840, 2080, frame=(26, 71))
    opened = []
    monkeypatch.setattr(app_module, "read_screen", lambda: screen)
    monkeypatch.setattr(app_module, "open_window", lambda *args: opened.append(args))
    cfg = full_size_config()
    cfg.ui.window_scale = wanted

    app = App(cfg, MockPipeline())

    scale = app.ui.scale
    if wanted:
        assert scale == wanted
    else:
        assert app.ui.window_size[1] + 71 == pytest.approx(0.85 * 2080, abs=3)
    assert opened == [("Scribble Diffusion", app.ui.window_size, screen, app.ui.look.room)]
    draw(app, (int(100 * scale), int(50 * scale)))  # in pixels of the window
    ys, xs = np.nonzero(strokes(app))
    assert abs(ys.mean() - 50) <= 1 and abs(xs.mean() - 100) <= 1


def _welcome(app):
    """The words that show on the canvas now."""
    lines, strength = app._welcome(app.engine.status.can_undo)
    return lines if strength > 0 else []


def test_empty_canvas_says_what_to_do(clock, app):
    assert _welcome(app)[0] == "Draw something"
    assert not any("Undo" in line for line in _welcome(app))
    draw(app, (8, 10))
    move(app, *button_point(app, "clear"))
    clock.now += 1
    assert _welcome(app) == []
    app.perform("clear", source="Test")
    clock.now += 1
    assert "Undo brings back" in _welcome(app)[-1]


def test_words_on_the_canvas_make_way_for_the_mouse(clock, app):
    _welcome(app)
    canvas, button = canvas_point(app, 30, 30), button_point(app, "vary")
    for place, strength in ((canvas, 0.0), (button, 1.0), (canvas, 0.0)):
        move(app, *place)
        clock.now += 0.1
        assert 0 < app._welcome(False)[1] < 1
        clock.now += 0.3
        assert app._welcome(False)[1] == strength


def test_words_do_not_change_while_they_fade_away(clock, app):
    words = _welcome(app)
    assert words
    press(app, *canvas_point(app, 8, 10))
    app._hand_over_ink()
    clock.now += 0.1
    assert app.engine.status.can_undo and _welcome(app) == words
    clock.now += 0.3
    assert _welcome(app) == []


def test_mouse_that_left_the_window_is_forgotten(app, monkeypatch):
    left = []
    monkeypatch.setattr(app_module, "mouse_left", lambda _name: bool(left))
    place = button_point(app, "vary")
    for is_told, has_left, stays in ((False, True, True), (True, False, True),
                                     (True, True, False)):
        app._sees_mouse_leave = is_told
        left[:] = [1] * has_left
        move(app, *place)
        app._notice_mouse_leaving()
        assert (app.mouse_at == place) == (app.button_help.pointed_at == "vary") == stays


def test_welcome_is_on_the_screen_until_the_mouse_is_there(clock, app):
    x1, y1, x2, y2 = app.ui.canvas_area
    middle = np.s_[y1 + 12:y2 - 12, x1 + 2:x2 - 2]
    assert np.any(app._compose_frame()[middle])
    move(app, *canvas_point(app, 30, 30))
    clock.now += 1
    assert not np.any(app._compose_frame()[middle])


# -- help for the buttons -------------------------------------------------------

def test_button_is_explained_when_the_mouse_rests_on_it(app, clock):
    move(app, *button_point(app, "vary"))
    assert app.button_help.action is None  # it could be on its way to another one
    clock.now += 0.6
    assert app.button_help.action == "vary"
    x, y = button_point(app, "vary")
    beside = np.s_[y - 5:y + 5, app.ui.stage_area[2] - 200:app.ui.stage_area[2] - 10]
    draw(app, (30, 30))  # or the name of the button would be there
    move(app, *canvas_point(app, 30, 30))
    move(app, x, y)
    clock.now += 0.6
    assert app._compose_frame()[beside].max() > 200
    move(app, *canvas_point(app, 8, 10))
    assert app.button_help.action is None
    assert app._compose_frame()[beside].max() < 60


def test_button_lights_up_as_soon_as_the_mouse_is_on_it(app, clock):
    move(app, *button_point(app, "vary"))
    assert app.button_help.pointed_at == "vary" == app._controls(app.engine.status).hovered
    move(app, *canvas_point(app, 8, 10))
    assert app.button_help.pointed_at is None
    move(app, *button_point(app, "vary"))
    clock.now += 6  # nobody says that the mouse left the window
    assert app.button_help.pointed_at is None


def test_every_button_needs_a_rest_of_its_own(app, clock):
    move(app, *button_point(app, "vary"))
    clock.now += 0.6
    move(app, *button_point(app, "new"))
    assert app.button_help.action is None


def test_help_ends_although_nobody_says_that_the_mouse_left(app, clock):
    move(app, *button_point(app, "vary"))
    clock.now += 6
    assert app.button_help.action is None
    move(app, *button_point(app, "vary"))
    assert app.button_help.action == "vary"


def test_help_does_not_come_back_after_a_press(app, clock):
    move(app, *button_point(app, "mask"))
    clock.now += 0.6
    _click_button(app, "mask")
    move(app, *button_point(app, "mask"))
    clock.now += 1
    assert app.button_help.action is None
    move(app, *button_point(app, "save"))
    clock.now += 0.6
    assert app.button_help.action == "save"


# -- drawing ------------------------------------------------------------------

def test_dot_asks_for_a_picture(app):
    assert app.engine.status.phase is Phase.IDLE
    draw(app, (8, 10))
    assert app.engine.status.phase is Phase.READY
    assert strokes(app)[10, 8]


def test_line_reaches_the_point_where_the_button_is_released(app):
    """The mouse can move on between the last report and the release."""
    press(app, *canvas_point(app, 8, 10))
    release(app, *canvas_point(app, 40, 10))
    assert np.all(strokes(app)[10, 8:41])


def test_stroke_goes_on_to_the_canvas_edge_and_ends_there(app):
    press(app, *canvas_point(app, 30, 10))
    drag(app, *canvas_point(app, -20, 10))
    assert not app.brush.drawing
    assert np.all(strokes(app)[10, 0:31])

    # Coming back without a new press does not draw on.
    before = strokes(app)
    drag(app, *canvas_point(app, 40, 40))
    release(app, *canvas_point(app, 40, 40))
    assert np.array_equal(strokes(app), before)


def test_stroke_ends_when_the_release_was_not_reported(app):
    """macOS says nothing about a button that is released outside the window."""
    press(app, *canvas_point(app, 8, 10))
    drag(app, *canvas_point(app, 20, 10))
    move(app, *canvas_point(app, 40, 40))
    assert not app.brush.drawing
    assert strokes(app)[10, 20]  # what was drawn is kept
    assert not strokes(app)[30:].any()  # and no line goes to where the mouse came back


def test_stroke_is_kept_when_its_end_was_missed(app):
    press(app, *canvas_point(app, 8, 10))
    press(app, *canvas_point(app, 40, 40))
    release(app, *canvas_point(app, 40, 40))
    assert strokes(app)[10, 8] and strokes(app)[40, 40]
    app.perform("undo", source="Test")
    assert strokes(app)[10, 8] and not strokes(app)[40, 40]


def test_quick_second_click_draws_a_line(app):
    draw(app, (8, 10))
    _report_double_click(app, *canvas_point(app, 8, 30))
    drag(app, *canvas_point(app, 50, 30))
    release(app, *canvas_point(app, 50, 30))

    assert strokes(app)[30, 45]
    app.perform("undo", source="Test")
    assert not strokes(app)[30, 45]
    assert strokes(app)[10, 8]


def test_two_quick_clicks_on_a_button_count_twice(app, double_click):
    for x in (8, 30, 52):
        draw(app, (x, 10))
    double_click(app, *button_point(app, "undo"))
    assert strokes(app)[10, 8] and not strokes(app)[:, 20:].any()


# -- undo and clear -----------------------------------------------------------

def test_undo_removes_the_last_stroke_only(app):
    draw(app, (8, 10))
    draw(app, (40, 10))
    app.perform("undo", source="Test")
    assert strokes(app)[10, 8]
    assert not strokes(app)[10, 40]
    assert app.engine.status.phase is Phase.READY


def test_stroke_that_reached_the_engine_in_parts_is_one_step(app):
    """The display loop hands over the ink of every frame."""
    press(app, *canvas_point(app, 8, 10))
    for x in (20, 30, 40):
        app._hand_over_ink()
        drag(app, *canvas_point(app, x, 10))
    release(app, *canvas_point(app, 40, 10))
    assert np.all(strokes(app)[10, 8:41])
    app.perform("undo", source="Test")
    assert not strokes(app).any()


def test_undo_during_a_stroke_removes_that_stroke(app):
    draw(app, (8, 10))
    press(app, *canvas_point(app, 40, 10))
    app.perform("undo", source="Test")
    assert not app.brush.drawing
    release(app, *canvas_point(app, 40, 10))
    assert strokes(app)[10, 8]
    assert not strokes(app)[10, 40]


def test_clear_during_a_stroke_ends_that_stroke(app):
    press(app, *canvas_point(app, 8, 10))
    app.perform("clear", source="Test")
    drag(app, *canvas_point(app, 40, 10))
    release(app, *canvas_point(app, 40, 10))
    assert not strokes(app).any()


def test_clear_drops_everything_at_once(app):
    draw(app, (8, 10))
    app.perform("clear", source="Test")
    assert not strokes(app).any()
    assert app.engine.status.phase is Phase.IDLE


@pytest.mark.parametrize("action", ["undo", "clear"])
def test_stroke_that_was_still_being_drawn_is_not_lost(app, action):
    press(app, *canvas_point(app, 8, 10))
    app.perform(action, source="Test")
    assert not strokes(app).any()
    app.perform("redo" if action == "undo" else "undo", source="Test")
    assert strokes(app)[10, 8]


def test_undo_brings_back_the_prompt_in_the_field(app):
    before = app.prompt.text
    draw(app, (8, 10))
    click(app, *prompt_point(app))
    type_keys(app, CTRL_A, *"neon city", ENTER)
    app.perform("undo", source="Test")
    assert app.prompt.text == app.prompt.info().text == app.engine.drawing.prompt == before
    app.perform("redo", source="Test")
    assert app.prompt.text == app.engine.drawing.prompt == "neon city"


# -- colours and eraser ---------------------------------------------------------

RED = (216, 53, 43)


def _colour_at(app, x, y):
    return tuple(app.engine.drawing.colours[y, x])


def test_stroke_gets_the_colour_that_was_taken(app):
    draw(app, (8, 10))
    _click_button(app, "colour_1")
    draw(app, (30, 10))
    _click_button(app, "auto")
    draw(app, (50, 10))
    assert _colour_at(app, 30, 10) == (*RED, 255)
    assert _colour_at(app, 8, 10) == _colour_at(app, 50, 10) == (0, 0, 0, 0)


def test_arrow_keys_go_through_the_tools_and_stop_at_the_ends(app):
    seen = []
    for key in [UP] + [DOWN] * 13 + [UP]:
        type_keys(app, key)
        seen.append(app.brush.tool.action)
    colours = [f"colour_{number}" for number in range(1, 11)]
    assert seen == ["auto", *colours, "eraser", "eraser", "eraser", "colour_10"]


def test_arrow_keys_take_no_tool_that_nobody_can_see(patch_cv_window):
    cfg = small_config()
    cfg.ui.show_palette = False
    app = App(cfg, MockPipeline())
    type_keys(app, DOWN)
    assert app.brush.tool.action == "auto"


def test_new_tool_does_not_change_a_stroke_that_is_being_drawn(app):
    press(app, *canvas_point(app, 8, 10))
    type_keys(app, DOWN)
    drag(app, *canvas_point(app, 40, 10))
    release(app, *canvas_point(app, 40, 10))
    assert strokes(app)[10, 8] and _colour_at(app, 8, 10) == (0, 0, 0, 0)
    assert not strokes(app)[10, 40]


def test_eraser_removes_strokes_and_one_undo_brings_them_back(app):
    for x in (8, 32, 56):
        draw(app, (x, 40))
    before = strokes(app)
    _click_button(app, "eraser")
    press(app, *canvas_point(app, 32, 4))  # it meets the stroke later
    app._hand_over_ink()
    for y in (12, 36, 44, 60):
        drag(app, *canvas_point(app, 32, y))
        app._hand_over_ink()
    release(app, *canvas_point(app, 32, 60))
    assert [bool(strokes(app)[40, x]) for x in (8, 32, 56)] == [True, False, True]
    app.perform("undo", source="Test")
    assert strokes(app) is before


def test_eraser_that_meets_nothing_says_so_and_is_no_step(app):
    draw(app, (56, 56))
    before = app.engine.drawing
    app.perform("eraser", source="Test")
    draw(app, (10, 10), (30, 10))
    assert app.engine.drawing is before
    assert "Nothing to erase here" in app.notice


def test_erasing_the_last_stroke_says_how_to_get_it_back(app):
    draw(app, (8, 10))
    app.perform("eraser", source="Test")
    draw(app, (8, 10))
    assert not strokes(app).any()
    assert "Undo" in app.notice
    app.perform("undo", source="Test")
    assert strokes(app)[10, 8]


def test_undo_during_erasing_takes_that_back(app):
    draw(app, (8, 10))
    before = strokes(app)
    app.perform("eraser", source="Test")
    press(app, *canvas_point(app, 8, 10))
    app.perform("undo", source="Test")
    assert strokes(app) is before


def _canvas(app):
    x1, y1, x2, y2 = app.ui.canvas_area
    return app._compose_frame()[y1:y2, x1:x2]


@pytest.fixture
def no_paint(app, monkeypatch):
    """Without the paint that spreads below the strokes while a test looks at them."""
    monkeypatch.setattr(app.animator, "add_ink", lambda *_: None)


def test_strokes_are_shown_in_their_colour(app, no_paint):
    app.perform("colour_1", source="Test")
    draw(app, (8, 10))
    assert tuple(_canvas(app)[10, 8]) == RED[::-1]
    app.perform("mask", source="Test")
    assert not _canvas(app)[10, 8].any()
    press(app, *canvas_point(app, 40, 10))  # the stroke being drawn shows all the same
    assert tuple(_canvas(app)[10, 40]) == RED[::-1]
    assert not _canvas(app)[30, 40].any()


def test_hidden_strokes_are_shown_to_the_eraser(app, no_paint):
    draw(app, (8, 10))
    app.perform("mask", source="Test")
    app.perform("eraser", source="Test")
    assert _canvas(app)[10, 8].any()


def test_colours_are_shown_at_another_display_size(patch_cv_window):
    cfg = small_config(size=(128, 128))
    cfg.ui.present_size = (64, 64)
    cfg.ui.brush_thickness = 1
    app = App(cfg, MockPipeline())
    app.perform("colour_1", source="Test")
    draw(app, (8, 10), (40, 10))
    assert np.all(_canvas(app)[10, 9:40] == RED[::-1])


def test_ring_follows_the_mouse_while_the_eraser_is_over_the_canvas(app, no_paint):
    draw(app, (4, 4))  # or the hint would be there
    app.perform("eraser", source="Test")
    move(app, *canvas_point(app, 32, 32))
    ringed = _canvas(app).copy()
    assert ringed[32 - app.brush.radius, 32].any() and not ringed[32, 32].any()
    left, top = app.ui.canvas_area[:2]
    move(app, left - 2, top + 32)  # half of a ring there would still be on the canvas
    assert not _canvas(app)[12:52].any()
    app.perform("auto", source="Test")
    move(app, *canvas_point(app, 32, 32))
    assert not _canvas(app)[12:52].any()


# -- accidents ------------------------------------------------------------------

@pytest.mark.parametrize("platform_letters", [True, False])
def test_typing_beside_the_prompt_field_changes_nothing(app, monkeypatch, platform_letters):
    """On some systems Z and Y have to work alone, but they take each other back."""
    letters = {"z": "undo", "y": "redo"} if platform_letters else {}
    keys = {key: action for key, action in input_controller._KEY_ACTIONS.items()
            if not isinstance(key, str)}
    monkeypatch.setattr(input_controller, "_KEY_ACTIONS", {**keys, **letters})
    draw(app, (8, 10))
    draw(app, (40, 10))
    before = strokes(app)
    type_keys(app, *"a zany blue Unicorn, 2 lazy clouds")
    if platform_letters:
        app.perform("redo", source="Test")
        app.perform("redo", source="Test")
    assert strokes(app) is before
    assert app.engine.status.mode is Mode.REFINE
    if not platform_letters:
        assert "click on it first" in app.notice


@pytest.mark.parametrize("letter", list("aAnNlLrRtTuUzZyY ") + list("0123456789"))
def test_nothing_that_can_be_typed_replaces_the_picture(letter):
    assert input_controller._KEY_ACTIONS.get(letter) in (None, "undo", "redo")


def test_letters_are_shortcuts_only_where_they_have_to_be():
    letters = {key for key in input_controller._KEY_ACTIONS if isinstance(key, str)}
    assert letters == (set() if sys.platform == "win32" else {"z", "y"})


def test_vary_is_lit_while_the_app_varies(app):
    x, y = button_point(app, "vary")

    def brightness():
        return app._compose_frame()[y - 12, x].sum()

    before = brightness()
    app.perform("vary", source="Test")
    assert brightness() > before
    app.perform("vary", source="Test")
    assert brightness() == before


@pytest.mark.parametrize("way", ["key", "button"])
def test_styles_follow_each_other_and_begin_again(app, way):
    """The settings say with which one the app starts."""
    names, told = list(STYLES), []
    start = names.index(app.cfg.reveal.style)
    for _ in names:
        if way == "key":
            type_keys(app, CTRL_T)
        else:
            _click_button(app, "style")
        told.append(app.notice)
        assert type(app.animator._paint) is STYLES[names[(start + len(told)) % len(names)]].paint
    assert told == [STYLES[name].about for name in names[start + 1:] + names[:start + 1]]


def test_another_style_changes_nothing_of_the_drawing(app):
    """Not even the stroke that is being drawn ends."""
    draw(app, (8, 10))
    press(app, *canvas_point(app, 30, 10))
    app._hand_over_ink()
    before = app.engine.drawing
    type_keys(app, CTRL_T)
    assert app.engine.drawing is before and app.brush.drawing
    drag(app, *canvas_point(app, 50, 10))
    release(app, *canvas_point(app, 50, 10))
    assert strokes(app)[10, 48]
    app.perform("undo", source="Test")
    assert not strokes(app)[10, 30:].any() and strokes(app)[10, 8]


def test_buttons_that_would_do_nothing_are_dim(app):
    def off():
        return set(app._controls(app.engine.status).off)

    assert off() == {"undo", "redo", "new", "save", "clear"}
    draw(app, (8, 10))
    assert off() == {"redo", "save"}  # there is no picture of it yet
    _give_picture(app)
    assert off() == {"redo"}
    app.perform("undo", source="Test")
    assert off() == {"undo", "new", "save", "clear"}


def test_controls_step_back_while_one_draws(app, clock):
    def strength():
        return app._controls(app.engine.status).strength

    strength()
    press(app, *canvas_point(app, 8, 10))
    clock.now += 0.5
    assert strength() < 0.3
    release(app, *canvas_point(app, 8, 10))
    clock.now += 0.5
    assert strength() < 0.3  # another stroke may follow
    move(app, *button_point(app, "undo"))
    clock.now += 0.5
    assert strength() == 1.0


def test_controls_stay_if_the_settings_say_so(patch_cv_window, clock):
    cfg = small_config()
    cfg.ui.fade_controls = False
    app = App(cfg, MockPipeline())
    press(app, *canvas_point(app, 8, 10))
    clock.now += 0.5
    assert app._controls(app.engine.status).strength == 1.0


def _count_steps(app):
    steps = 0
    while app.engine.undo():
        steps += 1
    return steps


@pytest.mark.parametrize("key", [CTRL_N, CTRL_L, CTRL_R, ENTER])
def test_held_key_counts_once(app, clock, key):
    performed = []
    app.perform = lambda action, source: performed.append(action)
    type_keys(app, key)
    clock.now += 0.9  # some systems wait this long before they repeat a key
    for _ in range(50):
        type_keys(app, key)
        clock.now += 0.03
    assert len(performed) == 1
    clock.now += 2
    type_keys(app, key)
    assert len(performed) == 2


def test_held_undo_goes_on(app, clock):
    for x in (8, 24, 40):
        draw(app, (x, 10))
    type_keys(app, CTRL_Z, CTRL_Z, CTRL_Z)
    assert not strokes(app).any()


@pytest.mark.parametrize("action", ["new", "clear", "vary", "save"])
def test_double_click_on_a_button_that_is_not_to_be_hit_twice_counts_once(
        app, action, double_click):
    draw(app, (8, 10))
    performed = []
    app.perform = lambda name, source: performed.append(name)
    double_click(app, *button_point(app, action))
    assert performed == [action]


@pytest.mark.parametrize("action, told", [
    ("undo", "Nothing to undo"), ("redo", "Nothing to redo"), ("new", "Nothing is drawn yet"),
    ("clear", "Nothing to clear"), ("save", "There is no picture yet"),
])
def test_action_without_an_effect_says_so(app, action, told):
    app.perform(action, source="Test")
    assert app.notice == told
    assert _count_steps(app) == 0


@pytest.mark.parametrize("action", ["new", "clear", "vary"])
def test_message_says_how_to_get_the_picture_back(app, action):
    draw(app, (8, 10))
    app.perform(action, source="Test")
    assert "Undo" in app.notice


def test_message_fits_beside_the_smallest_canvas(app):
    x1, _y1, x2, _y2 = app.ui.stage_area
    draw(app, (8, 10))
    for action in ("vary", "undo", "redo", "vary", "vary", "new",
                   "clear", "undo", "exit", "colour_1", "auto", "eraser"):
        app.perform(action, source="Test")
        assert text_size(app.notice, 12)[0] < x2 - x1 - 44
    for erased_at in ((50, 50), (8, 10)):
        draw(app, erased_at)
        assert text_size(app.notice, 12)[0] < x2 - x1 - 44


# -- sliders and the size of the brush ------------------------------------------

@pytest.mark.parametrize("action", ["size", "quality"])
def test_slider_is_opened_and_closed_by_its_control(app, clock, action):
    _click_button(app, action)
    assert app.open_slider == action
    clock.now += 1
    _click_button(app, action)
    assert app.open_slider is None


def test_double_click_leaves_a_slider_open(app, double_click):
    double_click(app, *button_point(app, "size"))
    assert app.open_slider == "size"


def test_one_slider_takes_the_place_of_the_other(app):
    _click_button(app, "size")
    _click_button(app, "quality")
    assert app.open_slider == "quality"


@pytest.mark.parametrize("action, least, most", [("size", 1, 20), ("quality", 2, 86)])
def test_slider_reaches_every_value_and_shows_it(app, action, least, most):
    def value():
        return app.brush.size if action == "size" else app.engine.status.max_steps

    _click_button(app, action)
    for wanted in range(least, most + 1):
        if action == "size":
            app.brush.size = wanted
        else:
            app.engine.set_max_steps(wanted)
        shown = app._slider_value()
        click(app, *slider_point(app, shown))
        assert abs(value() - wanted) <= max(0, (most - least) // 40)
    assert shown == 1.0


def test_slider_follows_the_mouse_until_the_button_is_released(app):
    _click_button(app, "size")
    x, y = slider_point(app, 0.0)
    press(app, x, y)
    assert app.brush.size == 1
    drag(app, x + 5000, y + 300)
    assert app.brush.size == 20 and not strokes(app).any()
    release(app, x + 5000, y + 300)
    drag(app, x, y)  # with a button that was pressed in another window
    assert app.brush.size == 20 and app.open_slider == "size"


def test_drawing_closes_a_slider_and_is_not_held_up_by_it(app):
    _click_button(app, "size")
    draw(app, (8, 10))
    assert app.open_slider is None
    assert strokes(app)[10, 8]


def test_slider_covers_what_is_under_it(patch_cv_window):
    app = App(full_size_config(), MockPipeline())
    _click_button(app, "size")
    x, y = slider_point(app, 0.5)
    assert app.ui.on_canvas(x, y)
    click(app, x, y)
    assert not strokes(app).any()


def test_escape_closes_a_slider_first(app):
    _click_button(app, "quality")
    type_keys(app, ESC, ESC)
    assert app.open_slider is None and not app.exit_triggered
    type_keys(app, ESC)
    assert app.exit_triggered


def test_change_of_the_steps_is_announced_once(app):
    _click_button(app, "quality")
    x, y = slider_point(app, 1.0)
    press(app, x, y)
    assert "86 steps" in app.notice
    app.notify("something else")
    drag(app, x + 5, y)
    assert app.notice == "something else"


def test_open_slider_is_on_the_screen(app):
    draw(app, (30, 30))
    before = app._compose_frame()
    _click_button(app, "size")
    x1, y1, x2, y2 = app.ui.slider_area("size")
    assert np.any(before[y1:y2, x1:x2] != app._compose_frame()[y1:y2, x1:x2])


def test_brush_stays_within_the_configured_range(app):
    for _ in range(100):
        app.perform("brush_inc", source="Test")
    assert app.brush.size == app.cfg.ui.max_brush_thickness
    for _ in range(100):
        app.perform("brush_dec", source="Test")
    assert app.brush.size == app.cfg.ui.min_brush_thickness


@pytest.mark.parametrize("drawing_takes, frame_takes", [(0.02, 0.05), (0.2, 0.2)])
def test_time_spent_on_a_frame_counts_towards_the_frame_rate(
        app, monkeypatch, drawing_takes, frame_takes):
    class Clock:
        now = 0.0
        monotonic = perf_counter = staticmethod(lambda: Clock.now)

        @staticmethod
        def sleep(seconds):
            assert seconds <= 0.004  # or the mouse would be asked too rarely
            Clock.now += seconds

    shown_at = []

    def show(_name, _frame):
        shown_at.append(Clock.now)
        Clock.now += drawing_takes
        if len(shown_at) == 4:
            app.exit_triggered = True

    monkeypatch.setattr(app_module, "time", Clock)
    monkeypatch.setattr("cv2.imshow", show)
    app.cfg.ui.display_fps = 20

    app.run()

    assert np.diff(shown_at[:4]) == pytest.approx([frame_takes] * 3)


# -- exit confirmation --------------------------------------------------------

def test_exit_needs_a_second_request(app, clock):
    type_keys(app, ESC)
    assert not app.exit_triggered
    assert "again to quit" in app.notice

    clock.now += 2
    type_keys(app, ESC)
    assert app.exit_triggered


def test_exit_request_expires(app, clock):
    type_keys(app, ESC)
    clock.now += 3
    type_keys(app, ESC)
    assert not app.exit_triggered


@pytest.mark.parametrize("other", ["key", "stroke", "prompt", "button"])
def test_exit_request_is_forgotten_after_anything_else(app, clock, other):
    type_keys(app, ESC)
    if other == "key":
        type_keys(app, TAB)
    elif other == "stroke":
        draw(app, (8, 10))
    elif other == "button":
        _click_button(app, "mask")
    else:
        click(app, *prompt_point(app))
        type_keys(app, ENTER)
    type_keys(app, ESC)
    assert not app.exit_triggered


# -- prompt field in the window -----------------------------------------------

def test_prompt_is_edited_with_mouse_and_keyboard(app):
    click(app, *prompt_point(app))
    assert app.prompt.editing
    type_keys(app, CTRL_A, *"neon city", ENTER)
    assert app.prompt.text == "neon city"
    assert not app.prompt.editing


def test_shortcuts_are_text_while_the_prompt_is_edited(app):
    draw(app, (8, 10))
    click(app, *prompt_point(app))
    type_keys(app, CTRL_A, *"z u Z", ENTER)
    assert app.prompt.text == "z u Z"
    assert strokes(app).any()


def test_escape_leaves_the_prompt_without_asking_to_exit(app):
    before = app.prompt.text
    click(app, *prompt_point(app))
    type_keys(app, "x", ESC)
    assert app.prompt.text == before
    assert not app.prompt.editing
    type_keys(app, ESC)
    assert not app.exit_triggered


@pytest.mark.parametrize("key", [ENTER, ESC])
def test_key_that_leaves_the_prompt_does_nothing_else_while_it_is_held(app, clock, key):
    """Or the app would be closed, or save a picture that nobody asked for."""
    click(app, *prompt_point(app))
    performed = []
    app.perform = lambda action, source: performed.append(action)
    type_keys(app, key)
    clock.now += 0.9
    for _ in range(50):
        type_keys(app, key)
        clock.now += 0.03
    assert not app.prompt.editing and performed == []
    clock.now += 2
    type_keys(app, key)
    assert len(performed) == 1


def test_double_click_selects_the_whole_prompt(app, double_click):
    double_click(app, *prompt_point(app))
    assert app.prompt.editing
    type_keys(app, "x", ENTER)
    assert app.prompt.text == "x"


def test_slow_double_click_counts_if_the_window_system_says_so(app, clock):
    """How quick it has to be is a setting of the desktop."""
    x, y = prompt_point(app)
    click(app, x, y)
    clock.now += 0.8
    press(app, x, y)
    _report_double_click(app, x, y)
    release(app, x, y)
    assert app.prompt.info().selection == (0, len(app.prompt.text))


@pytest.mark.parametrize("seconds, distance", [(0.8, 0), (0.1, 20)])
def test_two_separate_clicks_only_place_the_cursor(app, clock, seconds, distance):
    x, y = prompt_point(app)
    click(app, x, y)
    clock.now += seconds
    click(app, x - distance, y)
    assert app.prompt.info().selection is None


@pytest.mark.parametrize("end", [release, move], ids=["released", "release not reported"])
def test_dragging_over_the_prompt_selects_text(patch_cv_window, end):
    app = App(full_size_config(), MockPipeline())
    x1, y1, x2, _y2 = app.ui.prompt_area
    press(app, x1 + 1, y1 + 12)
    drag(app, x2 + 200, y1 + 12)
    end(app, x2 + 200, y1 + 12)
    drag(app, x1 + 1, y1 + 12)  # with a button that was pressed in another window
    assert app.prompt.info().selection == (0, len(app.prompt.text))


def test_clicking_the_canvas_applies_the_prompt_and_draws(app):
    click(app, *prompt_point(app))
    type_keys(app, CTRL_A, *"blue lake")
    draw(app, (8, 10))
    assert app.prompt.text == "blue lake"
    assert strokes(app).any()


# -- notices and saving -------------------------------------------------------

def test_notice_expires(app, clock):
    app.notify("hello", duration_s=2)
    clock.now += 1.9
    assert app.notice == "hello"
    clock.now += 0.2
    assert app.notice is None


def test_saving_twice_in_a_second_keeps_both(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_module.time, "strftime", lambda _format: "saved_image_x")
    _give_picture(app)

    for _ in range(3):
        app.perform("save", source="Test")

    names = sorted(path.name for path in (tmp_path / "saved").iterdir())
    assert names == ["saved_image_x.png", "saved_image_x_1.png", "saved_image_x_2.png"]
    assert app.notice.endswith("saved_image_x_2.png")


def test_picture_is_saved_in_its_own_size_without_the_strokes(tmp_path, monkeypatch,
                                                              patch_cv_window):
    monkeypatch.chdir(tmp_path)
    cfg = small_config(size=(96, 64))
    cfg.ui.present_size = (48, 32)
    cfg.ui.save_dir = ""  # the folder the app runs in
    app = App(cfg, MockPipeline())
    draw(app, (8, 10))
    _give_picture(app, (200, 40, 30))
    app.perform("save", source="Test")
    with Image.open(next(tmp_path.glob("*.png"))) as saved:
        assert saved.size == (96, 64)
        assert np.all(np.asarray(saved) == (200, 40, 30))


def test_nothing_is_saved_before_there_is_a_picture(app, tmp_path, monkeypatch):
    """It would be a black one, and the message would say that all is well."""
    monkeypatch.chdir(tmp_path)
    type_keys(app, ENTER)
    draw(app, (8, 10))
    app.perform("save", source="Test")
    assert not list(tmp_path.rglob("*.png"))
    assert app.notice == "There is no picture yet"


def test_failed_save_is_reported(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def fail(*_args):
        raise PermissionError("read-only folder")

    monkeypatch.setattr("PIL.Image.Image.save", fail)
    _give_picture(app)
    app.perform("save", source="Test")
    assert "Save failed" in app.notice


# -- what is shown ------------------------------------------------------------

def test_ink_spreads_on_the_canvas_at_once(app):
    """The engine is not even running here."""
    app.perform("colour_1", source="Test")
    draw(app, (30, 30), (34, 30))
    assert wait_until(lambda: app.animator.current_frame()[30, 32, 2] >= RED[0] * 0.5)
    blue, green, red = app.animator.current_frame()[30, 32].astype(int)
    assert red > 2 * max(blue, green)


def test_paint_knows_how_wide_the_line_is_in_the_picture(patch_cv_window, monkeypatch):
    """The canvas can have another size, and the width decides how far paint goes."""
    widths = []
    for present_size in ((64, 64), (128, 128)):
        cfg = small_config()
        cfg.ui.present_size = present_size
        cfg.ui.brush_thickness = 4
        app = App(cfg, MockPipeline())
        monkeypatch.setattr(app.animator, "add_ink", lambda *of_line: widths.append(of_line[-1]))
        draw(app, (30, 30))
    assert widths[0] == 2 * widths[1] > 0


def test_eraser_brings_no_paint(app, monkeypatch):
    draw(app, (30, 30))
    app.perform("eraser", source="Test")
    monkeypatch.setattr(app.animator, "add_ink", None)
    draw(app, (30, 30), (34, 30))
    assert not strokes(app).any()


def test_ink_reaches_the_animation_before_the_engine(app, monkeypatch):
    """Or a picture of it could seem to have begun before it was drawn."""
    order = []
    monkeypatch.setattr(app.animator, "add_ink", lambda *_: order.append("animation"))
    monkeypatch.setattr(app.engine, "add_strokes", lambda *_: order.append("engine"))
    draw(app, (30, 30))
    assert order == ["animation", "engine"]


def test_progress_bar_is_empty_when_nothing_is_wanted(app):
    x1, y1, _x2, _y2 = app.ui.progress_area
    draw(app, (30, 30))
    app.perform("undo", source="Test")
    app.animator.generation_started(None, None, None, None)
    app.animator.step_finished(1, 2, lambda: None)  # leaves the progress at full
    assert app._compose_frame()[y1, x1 + 2].max() < 60
    draw(app, (8, 10))
    assert app._compose_frame()[y1, x1 + 2].max() > 200


def test_stroke_being_drawn_is_shown_even_with_hidden_strokes(app, no_paint):
    draw(app, (8, 10))
    app.perform("mask", source="Test")
    x, y = canvas_point(app, 8, 10)
    assert not app._compose_frame()[y, x].any()

    press(app, *canvas_point(app, 40, 10))
    frame = app._compose_frame()
    x, y = canvas_point(app, 40, 10)
    assert frame[y, x].any()


def test_empty_canvas_is_not_being_painted(app, monkeypatch):
    draw(app, (8, 10))
    busy = app.engine.status
    assert busy.phase is not Phase.IDLE
    app.perform("clear", source="Test")
    monkeypatch.setattr(type(app.engine), "status", busy)  # it has yet to notice
    shown = []
    monkeypatch.setattr(app.ui, "compose_frame", lambda **parts: shown.append(parts))
    app._compose_frame()
    assert not shown[0]["status"].painting and shown[0]["progress"] == 0


def test_nothing_is_done_before_there_is_a_picture(app, monkeypatch):
    shown = []
    compose = app.ui.compose_frame
    monkeypatch.setattr(app.ui, "compose_frame",
                        lambda **parts: shown.append(parts["status"]) or compose(**parts))
    app._compose_frame()
    draw(app, (8, 10))
    app._compose_frame()
    assert [(status.painting, status.has_picture) for status in shown] == [
        (False, False), (True, False)]

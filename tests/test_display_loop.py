"""The display loop and the engine running together, driven as a user would."""

import threading
import time

import numpy as np
import pytest
from PIL import Image

from conftest import (
    MockPipeline,
    button_point,
    canvas_point,
    click,
    drag,
    full_size_config,
    move,
    press,
    prompt_point,
    slider_point,
    small_config,
    type_keys,
    wait_until,
)
from cv_scribble_diffusion.generation.state import GenerationState, Mode, Phase

pytestmark = pytest.mark.threaded

ESC, ENTER, TAB, CTRL_A = 27, 13, 9, 1
CTRL_L, CTRL_N, CTRL_R, CTRL_Y, CTRL_Z = 12, 14, 18, 25, 26
LEFT, RIGHT = 2424832, 2555904  # as Windows reports them


def _is_blank(run):
    """Nothing drawn, no picture, and nothing of one on the screen."""
    return (not run.app.engine.drawing.has_strokes and run.picture_is_blank()
            and not np.any(run.app.animator.current_frame()))


def _fade_running(run):
    return run.status.picture_count > 0 and not run.app.animator.wait_until_shown(timeout=0)


# -- undo and clear while a picture is generated ------------------------------

def test_two_undos_during_generation_leave_a_blank_canvas(start_app):
    run = start_app(dots=(10, 40))

    run.press_key(CTRL_Z)
    run.press_key(CTRL_Z)
    assert run.status.phase is Phase.RESETTING
    assert _is_blank(run)  # at once, not when the models let go
    run.pipe.release.set()

    assert wait_until(lambda: run.status.phase is Phase.IDLE)
    assert _is_blank(run)


def test_undo_during_a_fade_is_not_lost(start_app):
    run = start_app(dots=(10,), fade_seconds=0.9)
    run.pipe.release.set()
    assert wait_until(lambda: _fade_running(run))
    assert not run.picture_is_blank()

    run.press_key(CTRL_Z)

    assert wait_until(lambda: run.status.phase is Phase.IDLE)
    assert _is_blank(run)


def test_stroke_after_undo_during_generation_is_kept(start_app):
    run = start_app(dots=(10,))

    run.press_key(CTRL_Z)
    run.draw((40, 10))
    run.pipe.release.set()

    assert wait_until(lambda: run.status.picture_count >= 1)
    assert run.has_stroke(40)
    assert not run.has_stroke(10)

    run.press_key(CTRL_Z)
    assert wait_until(lambda: run.status.phase is Phase.IDLE)
    assert _is_blank(run)


@pytest.mark.parametrize("control", ["clear", CTRL_L])
def test_stroke_after_clear_during_generation_is_generated(start_app, control):
    run = start_app(dots=(10,))

    _use(run, control)
    run.draw((40, 10))
    assert run.status.phase is Phase.RESETTING
    run.pipe.release.set()

    assert wait_until(lambda: run.status.picture_count >= 1)
    assert run.has_stroke(40)
    assert not run.has_stroke(10)
    assert not run.picture_is_blank()


def test_clear_during_a_fade_starts_from_nothing(start_app):
    run = start_app(dots=(10,), fade_seconds=0.9)
    run.pipe.release.set()
    assert wait_until(lambda: _fade_running(run))

    run.click_button("clear")

    assert wait_until(lambda: run.status.phase is Phase.IDLE)
    assert _is_blank(run)


def test_clear_while_a_result_is_taken_over_wins(start_app, monkeypatch):
    run = start_app(dots=(10,), fade_seconds=0.9)
    finish = GenerationState.finish
    clearing = threading.Thread(target=run.app.engine.clear)

    def finish_late(*args):
        clearing.start()
        time.sleep(0.1)
        finish(*args)

    monkeypatch.setattr(GenerationState, "finish", finish_late)
    run.pipe.release.set()

    assert wait_until(lambda: run.status.phase is Phase.IDLE)
    clearing.join(timeout=5)
    assert _is_blank(run)


# -- timing ---------------------------------------------------------------------

def test_first_stroke_is_picked_up_at_once(start_app, monkeypatch):
    # Without this, the engine would also look by itself soon.
    monkeypatch.setattr("cv_scribble_diffusion.generation.worker._STOP_CHECK_SECONDS", 4)
    run = start_app()
    time.sleep(0.1)  # the engine is waiting by now

    run.draw((10, 10))

    assert run.pipe.waiting.wait(timeout=2)


def test_stroke_is_generated_while_it_is_being_drawn(start_app):
    run = start_app()
    run.do(lambda: press(run.app, *canvas_point(run.app, 10, 10)))
    run.do(lambda: drag(run.app, *canvas_point(run.app, 30, 10)))
    assert run.app.brush.drawing
    assert run.pipe.waiting.wait(timeout=5)
    assert wait_until(lambda: run.has_stroke(30))


def test_stroke_during_a_fade_is_picked_up_at_once(start_app):
    run = start_app(dots=(10,), pipeline=MockPipeline(), fade_seconds=0.9)
    assert wait_until(lambda: _fade_running(run))
    pictures = len(run.pipe.runs)

    run.draw((40, 10))

    assert wait_until(lambda: len(run.pipe.runs) > pictures, timeout=0.4)


def test_new_prompt_reaches_the_models(start_app):
    run = start_app(pipeline=MockPipeline())

    def replace_prompt():
        click(run.app, *prompt_point(run.app))
        type_keys(run.app, CTRL_A, *"crystal forest", ENTER)

    run.do(replace_prompt)
    run.draw((10, 10))

    assert wait_until(lambda: run.pipe.runs)
    assert run.pipe.runs[0][0] == "crystal forest"


@pytest.mark.parametrize("has_field, used", [
    (True, "caf in the r"), (False, "caf\u00e9 in the rain"),
])
def test_prompt_of_the_settings_is_used_as_the_field_shows_it(start_app, has_field, used):
    cfg = small_config()
    cfg.inference.prompt = "caf\u00e9 in the rain"
    cfg.ui.show_prompt_box = has_field
    cfg.ui.prompt_max_chars = 12
    run = start_app(dots=(10,), pipeline=MockPipeline(), cfg=cfg)
    assert wait_until(lambda: run.pipe.runs)
    assert run.pipe.runs[0][0] == used


def test_mouse_and_keyboard_are_asked_more_often_than_frames_are_shown(start_app):
    """At 15 frames per second, a curve would otherwise become a few straight lines."""
    run = start_app()
    run.app.cfg.ui.display_fps = 15
    asked, shown = run.asked, run.shown
    time.sleep(0.3)
    assert run.asked - asked > 3 * (run.shown - shown) > 0


# -- every control ------------------------------------------------------------

@pytest.fixture
def run_full_size(start_app, tmp_path, monkeypatch):
    """The app in its default size, with one stroke."""
    monkeypatch.chdir(tmp_path)
    cfg = full_size_config()
    cfg.reveal.start_threshold = 2.0  # no previews, so the canvas stays black
    run = start_app(cfg=cfg)
    run.draw((100, 100), (200, 200))
    return run


def _use(run, control):
    if isinstance(control, str):
        x, y = button_point(run.app, control)
        width, height = run.app.ui.window_size
        assert 0 <= x < width and 0 <= y < height
        run.click_button(control)
    else:
        run.press_key(control)


@pytest.mark.parametrize("control", ["clear", CTRL_L])
def test_controls_clear(run_full_size, control):
    _use(run_full_size, control)
    assert not run_full_size.app.engine.drawing.has_strokes


@pytest.mark.parametrize("undo, redo", [("undo", "redo"), (CTRL_Z, CTRL_Y)])
def test_controls_undo_and_redo(run_full_size, undo, redo):
    run_full_size.draw((300, 100), (400, 200))
    _use(run_full_size, undo)
    assert run_full_size.has_stroke(150)
    assert not run_full_size.has_stroke(350)
    _use(run_full_size, redo)
    assert run_full_size.has_stroke(350)


@pytest.mark.parametrize("control", ["new", CTRL_N])
def test_controls_paint_another_picture(run_full_size, control):
    before = run_full_size.app.engine.drawing
    _use(run_full_size, control)
    after = run_full_size.app.engine.drawing
    assert after.seed != before.seed and after.strokes is before.strokes


@pytest.mark.parametrize("control", ["vary", CTRL_R])
def test_controls_change_the_mode(run_full_size, control):
    _use(run_full_size, control)
    assert run_full_size.status.mode is Mode.VARY
    if control == CTRL_R:  # a key that is held counts once
        _use(run_full_size, TAB)
    else:
        time.sleep(0.6)  # no double-click
    _use(run_full_size, control)
    assert run_full_size.status.mode is Mode.REFINE


@pytest.mark.parametrize("control", ["save", ENTER])
def test_controls_save_the_picture(run_full_size, control, tmp_path):
    run_full_size.pipe.colour = (255, 0, 0)
    run_full_size.pipe.release.set()
    assert wait_until(lambda: run_full_size.status.picture_count >= 1)

    _use(run_full_size, control)

    saved, = tmp_path.glob("saved/saved_image_*.png")
    with Image.open(saved) as image:
        assert image.size == (512, 512)
        assert image.getpixel((150, 150)) == (255, 0, 0)


@pytest.mark.parametrize("control", ["mask", TAB])
def test_controls_hide_and_show_the_strokes(run_full_size, control):
    run = run_full_size
    x, y = canvas_point(run.app, 150, 150)

    def shows_the_stroke():  # which is lighter than the paint that spreads from it
        return run.last_frame[y, x].min() > 130

    assert shows_the_stroke()
    _use(run, control)
    assert wait_until(lambda: not shows_the_stroke())
    _use(run, control)
    assert wait_until(shows_the_stroke)


@pytest.mark.parametrize("control, change", [
    (LEFT, -1), (RIGHT, 1),
])
def test_keys_change_the_brush(run_full_size, control, change):
    before = run_full_size.app.brush.size
    _use(run_full_size, control)
    assert run_full_size.app.brush.size == before + change


def test_sliders_change_the_brush_and_the_steps(run_full_size):
    run = run_full_size
    for action, read, most in (("size", lambda: run.app.brush.size, 20),
                               ("quality", lambda: run.status.max_steps, 86)):
        run.click_button(action)
        run.do(lambda: click(run.app, *slider_point(run.app, 1.0)))
        assert read() == most
        run.do(lambda: click(run.app, *slider_point(run.app, 0.5)))
        assert most / 5 < read() < most / 3
        run.click_button(action)
        assert run.app.open_slider is None


def test_words_come_back_for_a_mouse_that_leaves_quickly(run_full_size, monkeypatch):
    """The window system does not report a mouse that is not over the window any more."""
    run = run_full_size
    monkeypatch.setattr("cv_scribble_diffusion.app.app.mouse_left", lambda _name: True)
    run.do(lambda: move(run.app, *canvas_point(run.app, 100, 100)))
    assert run.app.mouse_at == canvas_point(run.app, 100, 100)
    run.app._sees_mouse_leave = True
    assert wait_until(lambda: not run.app.ui.on_canvas(*run.app.mouse_at))


def test_escape_exits_on_the_second_request(run_full_size):
    run_full_size.pipe.release.set()
    _use(run_full_size, ESC)
    assert not run_full_size.app.exit_triggered
    _use(run_full_size, ESC)
    run_full_size.loop.join(timeout=5)
    assert not run_full_size.loop.is_alive()


# -- closing ------------------------------------------------------------------

def test_closing_the_window_ends_the_app_without_reopening_it(start_app):
    run = start_app()

    def close():
        run.window_open = False
        run.shown_at_close = run.shown

    run.do(close)

    run.loop.join(timeout=5)
    assert not run.loop.is_alive()
    assert run.shown == run.shown_at_close
    assert not run.app.engine.running


def test_exit_says_that_the_app_is_closing(start_app):
    run = start_app()
    before = run.last_frame

    run.do(run.app.trigger_exit)
    run.loop.join(timeout=5)

    x1, y1, x2, y2 = run.app.ui.stage_area
    middle = np.s_[(y1 + y2) // 2 - 6:(y1 + y2) // 2 + 6, (x1 + x2) // 2 - 60:(x1 + x2) // 2 + 60]
    assert run.last_frame[middle].max() > 200 and np.any(run.last_frame[middle] != before[middle])


def test_exit_does_not_wait_for_a_fade(start_app):
    cfg = small_config(fade_seconds=0.9)
    cfg.inference.mode = "vary"  # where the engine does
    run = start_app(dots=(10,), cfg=cfg)
    run.pipe.release.set()
    assert wait_until(lambda: run.app.engine.drawing.finished and _fade_running(run))

    started = time.monotonic()
    run.do(run.app.trigger_exit)
    run.loop.join(timeout=5)

    assert not run.app.engine.running
    assert time.monotonic() - started < 0.8


def test_error_in_the_display_loop_still_ends_the_engine(start_app, monkeypatch):
    run = start_app()
    errors = []
    monkeypatch.setattr("threading.excepthook", lambda args: errors.append(args.exc_value))

    def fail():
        raise RuntimeError("a mistake in the window")

    run._actions.put((fail, threading.Event()))
    run.loop.join(timeout=5)

    assert str(errors[0]) == "a mistake in the window"
    assert not run.app.engine.running


def test_error_of_the_models_is_shown_until_a_picture_succeeds(start_app):
    class FailsOnce(MockPipeline):
        failed = threading.Event()

        def on_step(self, step):
            if not self.failed.is_set():
                self.failed.set()
                raise RuntimeError("Simulated failure")

    run = start_app(dots=(10,), pipeline=FailsOnce())
    assert wait_until(lambda: run.status.error == "Simulated failure")
    red = run.app.ui.look.error
    assert wait_until(lambda: np.any(np.all(run.last_frame == red, axis=2)))
    assert wait_until(lambda: run.status.picture_count >= 1)
    assert wait_until(lambda: not np.any(np.all(run.last_frame == red, axis=2)))

"""Stand-ins and fixtures for tests that run without a GPU, models, or a display."""

import queue
import threading
import time

import cv2
import numpy as np
import pytest
from PIL import Image

from cv_scribble_diffusion.app.app import App
from cv_scribble_diffusion.config import (
    AppConfig,
    InferenceConfig,
    LoggingConfig,
    RevealConfig,
    UIConfig,
)
from cv_scribble_diffusion.generation.drawing import Quality

# -- model stand-ins --------------------------------------------------------


class MockPipeline:
    """Pipeline that finishes at once with a grey picture."""

    colour = (128, 128, 128)

    def __init__(self):
        self.runs = []  # (prompt, steps, size)
        self.inputs = []

    def generate(self, inputs, prompt, steps, on_step):
        self.runs.append((prompt, steps, inputs.size))
        self.inputs.append(inputs)
        for step in range(steps):
            self.on_step(step)
            on_step(step, steps, lambda: np.full((8, 8, 3), self.colour, dtype=np.uint8))
        self.on_finish()
        return Image.new("RGB", inputs.size, self.colour)

    def on_step(self, step):
        """Runs before each step."""

    def on_finish(self):
        """Runs after the last step."""


class GatedPipeline(MockPipeline):
    """Pipeline that paints white, but waits after its last step for the test."""

    colour = (255, 255, 255)

    def __init__(self):
        super().__init__()
        self.waiting = threading.Event()
        self.release = threading.Event()

    def on_finish(self):
        self.waiting.set()
        self.release.wait(timeout=10)


def painted(drawing, result, areas, region=None, quality=None, finished=False):
    """The *drawing* after a cycle with that *result*, all of which shows."""
    scene = drawing.scene_with(result, region, areas)
    everything = np.full_like(drawing.strokes, 255)
    return drawing.painted(scene, everything, quality or Quality(2, True), finished)


# -- the app without a window -----------------------------------------------


@pytest.fixture
def patch_cv_window(monkeypatch):
    """No-op the window calls so App() can be constructed headlessly, at a scale of 1."""
    monkeypatch.setattr("cv_scribble_diffusion.app.app.read_screen", lambda: None)
    monkeypatch.setattr("cv2.namedWindow", lambda *a, **kw: None)
    monkeypatch.setattr("cv2.imshow", lambda *a, **kw: None)
    monkeypatch.setattr("cv2.pollKey", lambda: -1)
    monkeypatch.setattr("cv2.moveWindow", lambda *a, **kw: None)
    monkeypatch.setattr("cv2.setMouseCallback", lambda *a, **kw: None)
    monkeypatch.setattr("cv2.getWindowProperty", lambda *a, **kw: 1.0)
    monkeypatch.setattr("cv2.destroyAllWindows", lambda: None)


def small_config(fade_seconds=0.0, size=(64, 64), drawings_dir="") -> AppConfig:
    """A small picture, which keeps the tests fast. No drawings are kept unless wanted."""
    return AppConfig(
        inference=InferenceConfig(
            image_size=size,
            min_image_size=32,
            min_inference_steps=2,
            max_inference_steps=6,
            inference_steps_change=2,
        ),
        reveal=RevealConfig(fade_seconds=fade_seconds),
        ui=UIConfig(drawings_dir=drawings_dir),
        logging=LoggingConfig(enabled=False),
    )


def full_size_config() -> AppConfig:
    """The defaults, without files."""
    return AppConfig(ui=UIConfig(drawings_dir=""), logging=LoggingConfig(enabled=False))


@pytest.fixture
def app(patch_cv_window):
    """An App on a small canvas whose display loop is not running."""
    return App(small_config(), MockPipeline())


def strokes(app):
    """The strokes the engine has, as an array."""
    return app.engine.drawing.strokes


def canvas_point(app, x, y):
    """Window position of a point on the canvas."""
    return app.ui.canvas_area[0] + x, app.ui.canvas_area[1] + y


def button_point(app, action):
    """Window position of the middle of a control."""
    x1, y1, x2, y2 = app.ui.area_of(action)
    return (x1 + x2) // 2, (y1 + y2) // 2


def slider_point(app, value):
    """Window position on the open slider, from 0 for its left end to 1."""
    x1, y1, x2, y2 = app.ui.slider_area(app.open_slider)
    xs = [x for x in range(x1, x2) if app.ui.slider_value(app.open_slider, x) >= value]
    return xs[0], (y1 + y2) // 2


def prompt_point(app):
    """Window position inside the prompt field."""
    x1, y1, x2, y2 = app.ui.prompt_area
    return (x1 + x2) // 2, (y1 + y2) // 2


def press(app, x, y):
    """Press the mouse button at a window position, as OpenCV reports it."""
    app.input.handle_mouse(cv2.EVENT_LBUTTONDOWN, x, y, cv2.EVENT_FLAG_LBUTTON, None)


def drag(app, x, y):
    """Move the mouse with the button held."""
    app.input.handle_mouse(cv2.EVENT_MOUSEMOVE, x, y, cv2.EVENT_FLAG_LBUTTON, None)


def move(app, x, y):
    """Move the mouse without the button."""
    app.input.handle_mouse(cv2.EVENT_MOUSEMOVE, x, y, 0, None)


def release(app, x, y):
    app.input.handle_mouse(cv2.EVENT_LBUTTONUP, x, y, 0, None)


def click(app, x, y):
    press(app, x, y)
    release(app, x, y)


def draw(app, *points):
    """Drag over canvas points; a single one makes a dot."""
    where = [canvas_point(app, x, y) for x, y in points]
    press(app, *where[0])
    for point in where[1:]:
        drag(app, *point)
    release(app, *where[-1])


def type_keys(app, *keys):
    """Press keys, given as characters or as OpenCV key codes."""
    for key in keys:
        app.input.handle_key(ord(key) if isinstance(key, str) else key)


def wait_until(condition, timeout=5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.002)
    return False


class RunningApp:
    """Runs ``App.run`` on a thread and performs user actions on that thread.

    OpenCV delivers mouse and key events inside ``pollKey``, so actions are run
    from there as well.
    """

    def __init__(self, monkeypatch, pipeline, cfg):
        self._actions = queue.Queue()
        self.asked = 0  # how often for input
        self.shown = 0  # how many frames
        self.last_frame = None
        self.window_open = True
        monkeypatch.setattr("cv2.pollKey", self._poll_key)
        monkeypatch.setattr("cv2.imshow", self._show)
        monkeypatch.setattr("cv2.getWindowProperty", lambda *_: float(self.window_open))
        self.pipe = pipeline
        self.app = App(cfg, pipeline)
        self.loop = threading.Thread(target=self.app.run, daemon=True)

    @property
    def status(self):
        return self.app.engine.status

    def _poll_key(self):
        self.asked += 1
        try:
            action, done = self._actions.get_nowait()
        except queue.Empty:
            return -1
        code = action()
        done.set()
        return code if isinstance(code, int) else -1

    def _show(self, _name, frame):
        self.shown += 1
        self.last_frame = frame

    def do(self, action):
        """Run *action* on the display loop and let the loop finish that round."""
        done = threading.Event()
        self._actions.put((action, done))
        assert done.wait(timeout=5)
        shown = self.shown
        wait_until(lambda: self.shown > shown or not self.loop.is_alive())

    def press_key(self, code):
        self.do(lambda: code)

    def click_button(self, action):
        self.do(lambda: click(self.app, *button_point(self.app, action)))

    def draw(self, *points):
        self.do(lambda: draw(self.app, *points))

    def has_stroke(self, x):
        return bool(np.any(strokes(self.app)[:, x]))

    def picture_is_blank(self):
        return not np.any(np.asarray(self.app.engine.drawing.picture))

    def stop(self):
        self.app.trigger_exit()
        if isinstance(self.pipe, GatedPipeline):
            self.pipe.release.set()
        self.loop.join(timeout=5)


@pytest.fixture
def start_app(monkeypatch, patch_cv_window):
    """Start the display loop and the engine, with dots already drawn."""
    running = []

    def start(dots=(), pipeline=None, cfg=None, fade_seconds=0.0):
        run = RunningApp(monkeypatch, pipeline or GatedPipeline(),
                         cfg or small_config(fade_seconds))
        for x in dots:
            draw(run.app, (x, 10))
        run.loop.start()
        running.append(run)
        assert wait_until(lambda: run.last_frame is not None)
        if dots and isinstance(run.pipe, GatedPipeline):
            assert run.pipe.waiting.wait(timeout=5)
        return run

    yield start
    for run in running:
        run.stop()

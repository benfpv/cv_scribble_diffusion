"""The engine on its own, as a script or another front end would use it."""

import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from conftest import GatedPipeline, MockPipeline, small_config, wait_until
from cv_scribble_diffusion.generation.engine import Engine
from cv_scribble_diffusion.generation.interfaces import EngineView, PictureTooLargeError
from cv_scribble_diffusion.generation.state import Mode, Phase

SRC = Path(__file__).resolve().parents[1] / "src"


def varying_engine(make_engine, pipe, view):
    """An engine that has finished a picture of one stroke and waits until it has been shown."""
    cfg = small_config()
    cfg.inference.mode = "vary"
    engine = make_engine(pipe, view, cfg=cfg)
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: engine.drawing.finished)
    time.sleep(0.05)
    assert len(pipe.runs) == 2
    return engine


def ink(*boxes, size=(64, 64)):
    """A mask with boxes (x1, y1, x2, y2) drawn on it."""
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        mask[y1:y2, x1:x2] = 150
    return mask


DOT = ink((10, 10, 13, 13))
OTHER_DOT = ink((40, 10, 43, 13))
EVERYWHERE = ink((2, 2, 62, 62))


class RecordingView(EngineView):
    """Notes what it is told. The test decides when a picture has been shown."""

    def __init__(self, shown=True):
        self.events = []
        self.previews = []
        self.shown = threading.Event()
        if shown:
            self.shown.set()

    def generation_started(self, region, new_strokes, new_area, varied_strokes):
        self.events.append(("started", region, new_strokes, new_area, varied_strokes))

    def step_finished(self, step, total_steps, preview):
        self.events.append(("step", step, total_steps))
        self.previews.append(preview)

    def picture_ready(self, picture, seconds):
        self.events.append(("ready", picture))

    def picture_replaced(self, picture):
        self.events.append(("replaced", picture))

    def wait_until_shown(self, timeout):
        return self.shown.wait(timeout)

    def named(self, name):
        return [event for event in list(self.events) if event[0] == name]


@pytest.fixture
def make_engine():
    """Build engines, and stop them after the test."""
    engines = []

    def make(pipeline=None, view=None, size=(64, 64), cfg=None):
        engine = Engine(cfg or small_config(size=size), pipeline or MockPipeline(), view)
        engine.pipe = pipeline
        engines.append(engine)
        return engine

    yield make
    for engine in engines:
        if isinstance(engine.pipe, GatedPipeline):
            engine.pipe.release.set()
        engine.stop()


def is_blank(engine):
    return not (engine.drawing.has_strokes or np.any(np.asarray(engine.drawing.picture)))


# -- one engine, any front end ------------------------------------------------

def test_engine_needs_neither_the_window_nor_the_models():
    """A browser demo must not have to load the parts of the OpenCV app."""
    script = (
        "import sys\n"
        "import cv_scribble_diffusion.generation.engine\n"
        "names = [n for n in sys.modules if n.startswith(('cv_scribble_diffusion.ui',"
        " 'cv_scribble_diffusion.app')) or n in ('torch', 'diffusers')]\n"
        "sys.exit(' '.join(names) or 0)\n"
    )
    search_path = os.pathsep.join([str(SRC), *filter(None, sys.path)])
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=50,
        env={**os.environ, "PYTHONPATH": search_path})
    assert done.returncode == 0, done.stderr


@pytest.mark.threaded
def test_example_in_the_readme_works(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("cv_scribble_diffusion.generation.pipeline.DiffusionPipeline",
                        lambda *_settings: MockPipeline())
    readme = (SRC.parent / "README.md").read_text(encoding="utf-8")
    example, = (block for block in re.findall(r"```python\n(.+?)```", readme, re.S)
                if "Engine(" in block)
    exec(example, {})
    with Image.open(tmp_path / "circle.png") as picture:
        assert picture.size == (512, 512)
        assert picture.getpixel((256, 136)) == (128, 128, 128)


@pytest.mark.threaded
def test_pictures_follow_each_other_without_a_front_end(make_engine):
    pipe = MockPipeline()
    engine = make_engine(pipe)
    engine.add_strokes(EVERYWHERE)
    engine.start()

    assert wait_until(lambda: engine.drawing.finished)
    assert wait_until(lambda: engine.status.phase is Phase.IDLE)

    assert [steps for _prompt, steps, _size in pipe.runs] == [2, 4, 6]
    assert [size for _prompt, _steps, size in pipe.runs] == [(32, 32), (64, 64), (64, 64)]
    assert len({inputs.noise for inputs in pipe.inputs}) == 1  # so they resemble each other
    assert np.all(np.asarray(engine.drawing.picture) == 128)
    assert engine.status.steps == 6
    time.sleep(0.1)
    assert len(pipe.runs) == 3  # a finished picture leaves the graphics card alone


@pytest.mark.threaded
def test_varied_pictures_follow_until_the_user_wants_to_keep_one(make_engine):
    cfg = small_config()
    cfg.inference.mode = "vary"
    pipe, view = MockPipeline(), RecordingView()
    engine = make_engine(pipe, view, cfg=cfg)
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: engine.status.picture_count >= 5)
    assert {steps for _prompt, steps, _size in pipe.runs[1:]} == {6}
    assert len({inputs.noise.seed for inputs in pipe.inputs[1:5]}) == 4

    engine.set_mode(Mode.REFINE)
    kept = engine.drawing.picture
    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    time.sleep(0.05)
    assert engine.drawing.picture is kept


@pytest.mark.threaded
def test_varied_picture_is_shown_before_the_next_one_starts(make_engine):
    cfg = small_config()
    cfg.inference.mode = "vary"
    pipe, view, shown = MockPipeline(), RecordingView(), threading.Semaphore(0)
    view.wait_until_shown = lambda timeout: shown.acquire(timeout=timeout)
    engine = make_engine(pipe, view, cfg=cfg)
    engine.add_strokes(DOT)
    engine.start()
    for pictures in (2, 3, 4):  # the second is the first one that another replaces
        assert wait_until(lambda pictures=pictures: len(view.named("ready")) == pictures)
        time.sleep(0.08)
        assert len(pipe.runs) == pictures
        shown.release()


@pytest.mark.threaded
def test_stroke_during_a_variation_drops_it(make_engine):
    class WaitsForAVariation(MockPipeline):
        waiting, go_on = threading.Event(), threading.Event()

        def on_finish(self):
            if len(self.runs) == 3:
                self.waiting.set()
                self.go_on.wait(timeout=5)

    cfg = small_config()
    cfg.inference.mode = "vary"
    pipe = WaitsForAVariation()
    engine = make_engine(pipe, cfg=cfg)
    engine.add_strokes(DOT)
    engine.start()
    assert pipe.waiting.wait(timeout=5)
    engine.add_strokes(OTHER_DOT)
    pipe.go_on.set()
    assert wait_until(lambda: len(pipe.runs) >= 4)
    assert pipe.runs[3][1] == 2
    assert engine.drawing.strokes[11, 41]
    assert pipe.inputs[3].noise.seed == pipe.inputs[1].noise.seed != pipe.inputs[2].noise.seed


@pytest.mark.threaded
def test_front_end_is_told_what_happens(make_engine):
    view, pipe = RecordingView(), SteppedPipeline(quality=4)
    engine = make_engine(pipe, view)
    engine.add_strokes(DOT)
    engine.start()
    assert pipe.waiting.wait(timeout=5)  # in the next cycle

    names = [event[0] for event in view.events]
    assert names == ["started", "step", "step", "ready", "started"]
    _name, region, new_strokes, new_area, varied_strokes = view.events[0]
    assert region is None  # too small a picture for a crop
    assert np.array_equal(new_strokes > 0, DOT > 0)
    assert np.count_nonzero(new_area) > np.count_nonzero(new_strokes)
    assert view.events[1:3] == [("step", 0, 2), ("step", 1, 2)]
    assert view.previews[0]().shape == (8, 8, 3)
    assert view.events[3][1] is engine.drawing.picture
    pipe.go_on.set()


@pytest.mark.threaded
def test_front_end_learns_how_many_steps_there_really_are(make_engine):
    """Some schedulers run the models twice for a step."""
    class TwicePerStep(MockPipeline):
        def generate(self, inputs, prompt, steps, on_step):
            return super().generate(inputs, prompt, 2 * steps - 1, on_step)

    view = RecordingView()
    engine = make_engine(TwicePerStep(), view)
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: view.named("ready"))
    assert view.named("step")[:3] == [("step", 0, 3), ("step", 1, 3), ("step", 2, 3)]


@pytest.mark.threaded
def test_display_does_not_wait_while_the_front_end_prepares_a_picture(make_engine):
    class SlowView(RecordingView):
        preparing = threading.Event()
        prepared = threading.Event()

        def generation_started(self, *args, **kwargs):
            self.preparing.set()
            self.prepared.wait(timeout=5)

    view = SlowView()
    engine = make_engine(MockPipeline(), view)
    engine.add_strokes(DOT)
    engine.start()
    assert view.preparing.wait(timeout=5)

    display = threading.Thread(target=lambda: engine.status, daemon=True)
    display.start()
    display.join(timeout=2)
    waited = display.is_alive()
    view.prepared.set()
    assert not waited


@pytest.mark.threaded
def test_refinement_has_no_new_strokes(make_engine):
    view = RecordingView()
    engine = make_engine(MockPipeline(), view)
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: len(view.named("started")) >= 2)
    assert view.named("started")[1][1:] == (None, None, None, None)


@pytest.mark.threaded
@pytest.mark.parametrize("mode, pictures", [("refine", 3), ("vary", 2)])
def test_better_picture_does_not_wait_until_this_one_has_been_shown(make_engine, mode, pictures):
    """Each wait would leave the rough one on the screen for longer."""
    cfg = small_config()
    cfg.inference.mode = mode
    pipe = MockPipeline()
    engine = make_engine(pipe, RecordingView(shown=False), cfg=cfg)
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: engine.drawing.finished)
    assert len(pipe.runs) == pictures


# -- strokes ------------------------------------------------------------------

def test_strokes_add_up_and_ask_for_a_picture(make_engine):
    engine = make_engine()
    assert engine.status.phase is Phase.IDLE
    engine.add_strokes(DOT)
    engine.add_strokes(OTHER_DOT)
    assert engine.drawing.strokes[11, 11] and engine.drawing.strokes[11, 41]
    assert engine.status.phase is Phase.READY


def test_empty_strokes_change_nothing(make_engine):
    engine = make_engine()
    engine.add_strokes(ink())
    assert engine.status.phase is Phase.IDLE


@pytest.mark.parametrize("wrong", [
    np.zeros((32, 64), dtype=np.uint8), np.zeros((64, 64), dtype=np.float32),
])
def test_strokes_of_another_shape_are_refused(make_engine, wrong):
    with pytest.raises(ValueError, match="uint8 array of shape"):
        make_engine().add_strokes(wrong)


@pytest.mark.threaded
@pytest.mark.parametrize("size", [(96, 64), (64, 96)])
def test_pictures_need_not_be_square(make_engine, size):
    pipe = MockPipeline()
    engine = make_engine(pipe, size=size)
    width, height = size
    mask = ink((width - 6, height - 6, width - 2, height - 2), (2, 2, 6, 6), size=size)
    engine.add_strokes(mask)
    engine.start()

    assert wait_until(lambda: engine.status.picture_count >= 2)
    assert np.array_equal(engine.drawing.strokes, mask)
    assert engine.drawing.picture.size == size
    assert engine.drawing.picture.getpixel((width - 4, height - 4)) == (128, 128, 128)
    assert {size for _prompt, _steps, size in pipe.runs} == {
        (48, 32) if width > height else (32, 48), size}


# -- new strokes do not wait for old work --------------------------------------

class SteppedPipeline(MockPipeline):
    """Waits at each step of a cycle with at least *quality* steps until the test lets it go on."""

    def __init__(self, quality):
        super().__init__()
        self.quality = quality
        self.waiting = threading.Event()
        self.go_on = threading.Event()
        self.steps = []  # (steps of the cycle, step), for the cycles that wait

    def on_step(self, step):
        steps = self.runs[-1][1]
        if steps >= self.quality:
            self.steps.append((steps, step))
            self.waiting.set()
            self.go_on.wait(timeout=5)


@pytest.mark.threaded
def test_stroke_during_a_refinement_is_taken_up_at_its_next_step(make_engine):
    pipe = SteppedPipeline(quality=4)
    engine = make_engine(pipe)
    engine.add_strokes(DOT)
    engine.start()
    assert pipe.waiting.wait(timeout=5)

    engine.add_strokes(OTHER_DOT)
    pipe.go_on.set()

    assert wait_until(lambda: len(pipe.steps) >= 2)
    assert pipe.steps[:2] == [(4, 0), (4, 0)]  # not on to the next step
    assert [steps for _prompt, steps, _size in pipe.runs[:4]] == [2, 4, 2, 4]


@pytest.mark.threaded
def test_stroke_during_the_fastest_cycle_lets_it_finish(make_engine):
    """Or someone who keeps drawing would never see a picture."""
    pipe = SteppedPipeline(quality=2)
    view = RecordingView()
    engine = make_engine(pipe, view)
    engine.add_strokes(DOT)
    engine.start()
    assert pipe.waiting.wait(timeout=5)

    engine.add_strokes(OTHER_DOT)
    pipe.go_on.set()

    assert wait_until(lambda: len(pipe.steps) >= 3)
    assert pipe.steps[:3] == [(2, 0), (2, 1), (2, 0)]  # to its end, then the next one
    new_strokes = view.named("started")[1][2]
    assert new_strokes[11, 41] and not new_strokes[11, 11]
    assert engine.drawing.strokes[11, 41] and engine.drawing.strokes[11, 11]


@pytest.mark.threaded
def test_stroke_does_not_wait_until_a_picture_has_been_shown(make_engine):
    view, pipe = RecordingView(shown=False), MockPipeline()
    engine = varying_engine(make_engine, pipe, view)

    engine.add_strokes(OTHER_DOT)

    assert wait_until(lambda: len(pipe.runs) >= 3, timeout=1)
    new_strokes = view.named("started")[2][2]
    assert new_strokes[11, 41] and not new_strokes[11, 11]


@pytest.mark.threaded
@pytest.mark.parametrize("moment", ["on_step", "on_finish"])
def test_first_picture_of_half_a_stroke_makes_room_for_the_whole(
        make_engine, monkeypatch, moment):
    """Or two rough pictures would follow each other for one stroke."""
    monkeypatch.setattr("cv_scribble_diffusion.generation.state._RESTS_AFTER", 0)

    class DrawsOn(MockPipeline):
        def draw_on(self, *_):
            if len(self.runs) == 1 and not engine.drawing.strokes[11, 41]:
                engine.add_strokes(OTHER_DOT, continues=True)

    pipe, view = DrawsOn(), RecordingView()
    setattr(pipe, moment, pipe.draw_on)
    engine = make_engine(pipe, view)
    engine.add_strokes(DOT)
    engine.start()

    assert wait_until(lambda: engine.drawing.finished)
    assert [steps for _prompt, steps, _size in pipe.runs] == [2, 2, 4, 6]
    assert len(view.named("ready")) == 3
    new_strokes = view.named("started")[1][2]
    assert new_strokes[11, 11] and new_strokes[11, 41]


@pytest.mark.threaded
@pytest.mark.parametrize("rests_after, pictures", [(0, [2, 4]), (60, [1, 2, 3, 4])],
                         ids=["with rests", "without"])
def test_whoever_keeps_drawing_sees_pictures(make_engine, monkeypatch, rests_after, pictures):
    """Whatever a slow computer takes for one, at least every other one is shown."""
    monkeypatch.setattr("cv_scribble_diffusion.generation.state._RESTS_AFTER", rests_after)

    class KeepsDrawing(MockPipeline):
        def on_step(self, step):
            if step == 0 and len(self.runs) <= 4:
                x = 6 * len(self.runs)
                engine.add_strokes(ink((x, 30, x + 3, 33)), continues=True)

    class Counting(RecordingView):
        ready_after = []

        def picture_ready(self, picture, seconds):
            self.ready_after.append(len(pipe.runs))

    pipe, view = KeepsDrawing(), Counting()
    engine = make_engine(pipe, view)
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: engine.drawing.finished)
    assert [runs for runs in view.ready_after if runs <= 4] == pictures


@pytest.mark.threaded
def test_first_picture_leaves_what_is_finished_around_the_stroke(make_engine):
    """It is rough, so what is sharp is only given up for a better one."""
    size = (192, 192)
    cfg = small_config(size=size)
    cfg.inference.mask_dilate = 40
    pipe, view = MockPipeline(), RecordingView()
    engine = make_engine(pipe, view, cfg=cfg)
    outline = np.zeros(size, dtype=np.uint8)
    cv2.circle(outline, (96, 96), 60, 255, 3)
    engine.add_strokes(outline)
    engine.start()
    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    pictures = len(view.named("ready"))

    pipe.colour = (255, 255, 255)
    engine.add_strokes(ink((125, 95, 128, 98), size=size))
    assert wait_until(lambda: engine.drawing.finished)

    first, *_, last = (np.asarray(event[1]) for event in view.named("ready")[pictures:])
    near, farther = (96, 126), (96, 157)
    assert np.all(first[near] == 255) and np.all(last[near] == 255)
    assert np.all(first[farther] == 128) and np.all(last[farther] == 255)
    _name, region, _new_strokes, answered, _varied = view.named("started")[pictures]
    left, top = region[:2] if region else (0, 0)
    assert answered[near[0] - top, near[1] - left]
    assert not answered[farther[0] - top, farther[1] - left]
    # The models paint all of it, so that the next picture resembles this one.
    quick, better = (np.asarray(inputs.inpaint_mask).mean() for inputs in
                     pipe.inputs[pictures:pictures + 2])
    assert quick >= better


@pytest.mark.threaded
def test_better_picture_is_kept_although_something_new_is_drawn(make_engine):
    """It is there by then, and better than what is on the screen."""
    class DrawsMeanwhile(MockPipeline):
        def on_finish(self):
            if len(self.runs) == 2:
                engine.add_strokes(OTHER_DOT)

    pipe, view = DrawsMeanwhile(), RecordingView()
    engine = make_engine(pipe, view)
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: engine.drawing.finished)
    assert [steps for _prompt, steps, _size in pipe.runs] == [2, 4, 2, 4, 6]
    assert len(view.named("ready")) == 5


# -- nothing is lost ----------------------------------------------------------

def finished_engine(make_engine, pipe=None, view=None):
    """An engine that has finished the picture of one stroke."""
    engine = make_engine(pipe or MockPipeline(), view)
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    return engine


def test_undo_and_redo_go_through_the_strokes(make_engine):
    view = RecordingView()
    engine = make_engine(view=view)
    engine.add_strokes(DOT)
    before = engine.drawing.strokes
    engine.add_strokes(OTHER_DOT)
    after = engine.drawing.strokes

    assert engine.undo() is True
    assert engine.drawing.strokes is before
    assert engine.status.phase is Phase.READY
    assert view.events == [("replaced", engine.drawing.picture)]

    assert engine.undo() is True
    assert is_blank(engine)
    assert engine.status.phase is Phase.IDLE
    assert engine.undo() is False

    assert engine.redo() and engine.redo()
    assert engine.drawing.strokes is after
    assert engine.redo() is False


def test_ink_of_one_stroke_is_undone_together(make_engine):
    engine = make_engine()
    engine.add_strokes(DOT)
    engine.add_strokes(OTHER_DOT, continues=True)
    engine.undo()
    assert is_blank(engine)


def test_erasing_is_a_step_of_its_own(make_engine):
    engine = make_engine()
    engine.add_strokes(DOT)
    engine.add_strokes(OTHER_DOT, continues=True)
    assert engine.erase(DOT) is True
    assert engine.erase(ink((40, 10, 41, 13)), continues=True) is True
    assert engine.drawing.strokes[11, 42] and not engine.drawing.strokes[11, 40]
    assert engine.status.phase is Phase.READY
    engine.undo()
    assert engine.drawing.strokes[11, 11] and engine.drawing.strokes[11, 40]


def test_erasing_everything_bit_by_bit_is_one_step(make_engine):
    engine = make_engine()
    engine.add_strokes(DOT)
    engine.add_strokes(OTHER_DOT)
    before = engine.drawing.strokes
    engine.erase(DOT)
    engine.erase(OTHER_DOT, continues=True)
    assert is_blank(engine)
    engine.undo()
    assert engine.drawing.strokes is before


def test_erasing_nothing_is_no_step(make_engine):
    engine = make_engine()
    engine.add_strokes(DOT)
    before = engine.drawing
    assert engine.erase(OTHER_DOT) is False
    assert engine.drawing is before
    engine.undo()
    assert is_blank(engine)


@pytest.mark.threaded
def test_canvas_is_empty_at_once_when_the_last_stroke_is_erased(make_engine):
    view = RecordingView()
    pipe = GatedPipeline()
    engine = make_engine(pipe, view)
    engine.set_prompt("a lake")
    engine.add_strokes(DOT)
    engine.start()
    assert pipe.waiting.wait(timeout=5)

    engine.erase(EVERYWHERE)
    assert is_blank(engine) and engine.drawing.prompt == "a lake"
    assert not np.any(np.asarray(view.named("replaced")[-1][1]))
    pipe.release.set()

    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    assert is_blank(engine) and not view.named("ready")


@pytest.mark.threaded
def test_erasing_takes_the_picture_around_the_stroke_away(make_engine):
    cfg = small_config()
    cfg.inference.mask_dilate = 8
    engine = make_engine(MockPipeline(), cfg=cfg)
    engine.add_strokes(DOT)
    engine.add_strokes(OTHER_DOT)
    engine.start()
    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    before = np.asarray(engine.drawing.picture)
    assert before[11, 41].any()

    engine.erase(OTHER_DOT)

    assert wait_until(lambda: engine.drawing.finished)
    after = np.asarray(engine.drawing.picture)
    assert not after[:, 30:].any()
    assert np.array_equal(after[:, :30], before[:, :30])


@pytest.mark.threaded
@pytest.mark.parametrize("parts", [
    [OTHER_DOT], [ink((40, 10, 42, 13)), ink((42, 10, 43, 13))]], ids=["at once", "bit by bit"])
def test_nothing_is_painted_once_only_unfinished_strokes_are_gone(make_engine, parts):
    """Whoever corrects a line at once has the finished picture back at once."""
    pipe, view = GatedPipeline(), RecordingView()
    engine = make_engine(pipe, view)
    engine.add_strokes(DOT)
    pipe.release.set()
    engine.start()
    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    before = engine.drawing

    pipe.waiting.clear()
    pipe.release.clear()
    engine.add_strokes(OTHER_DOT)
    assert pipe.waiting.wait(timeout=5)  # the picture with the wrong line is on its way
    runs = len(pipe.runs)
    for number, part in enumerate(parts):
        assert engine.erase(part, continues=number > 0)

    def is_as_before(drawing):
        return (drawing.finished and np.array_equal(drawing.strokes, before.strokes)
                and np.array_equal(np.asarray(drawing.picture), np.asarray(before.picture)))

    assert is_as_before(engine.drawing)
    assert view.named("replaced")[-1][1] is engine.drawing.picture
    pipe.release.set()
    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    engine.set_max_steps(20)
    time.sleep(0.05)
    assert is_as_before(engine.drawing) and engine.status.phase is Phase.IDLE
    assert len(pipe.runs) == runs

    engine.undo()  # the wrong line is a step like any other
    assert engine.drawing.strokes[11, 41] and not engine.drawing.finished
    assert wait_until(lambda: engine.drawing.finished)
    assert len(pipe.runs) > runs


@pytest.mark.threaded
def test_vary_goes_on_after_a_line_is_corrected(make_engine):
    engine = finished_engine(make_engine)
    engine.set_mode(Mode.VARY)
    assert wait_until(lambda: engine.status.picture_count >= 5)
    engine.add_strokes(OTHER_DOT)
    assert engine.erase(OTHER_DOT)
    pictures = engine.status.picture_count
    assert engine.status.mode is Mode.VARY
    assert wait_until(lambda: engine.status.picture_count >= pictures + 3)


@pytest.mark.threaded
def test_colours_reach_the_models(make_engine):
    pipe = MockPipeline()
    engine = make_engine(pipe)
    engine.add_strokes(DOT, (210, 50, 40))
    engine.start()
    assert wait_until(lambda: engine.drawing.finished)
    assert [inputs.colours.size for inputs in pipe.inputs] == [(32, 32), (64, 64), (64, 64)]
    assert pipe.inputs[-1].colours.getpixel((11, 11)) == (210, 50, 40, 255)


def test_clear_starts_from_nothing(make_engine):
    engine = make_engine()
    engine.set_prompt("a lake")
    engine.add_strokes(DOT)
    assert engine.clear() is True
    assert is_blank(engine)
    assert engine.status.steps is None and not engine.drawing.finished  # there is no picture
    assert engine.drawing.prompt == "a lake"
    assert engine.status.phase is Phase.IDLE
    assert engine.clear() is False


@pytest.mark.threaded
@pytest.mark.parametrize("replace_it", [
    Engine.clear,
    Engine.paint_anew,
    lambda engine: engine.set_prompt("another prompt"),
    lambda engine: engine.add_strokes(OTHER_DOT),
    lambda engine: engine.add_strokes(DOT, (210, 50, 40)),
    lambda engine: engine.erase(ink((9, 9, 11, 14))),
    lambda engine: engine.erase(DOT),
    lambda engine: engine.set_mode(Mode.VARY),
], ids=["clear", "new", "prompt", "stroke", "colour", "part erased", "all erased", "vary"])
def test_whatever_replaces_a_picture_undo_brings_it_back(make_engine, replace_it):
    pipe, view = MockPipeline(), RecordingView()
    engine = finished_engine(make_engine, pipe, view)
    before = engine.drawing

    pictures = engine.status.picture_count
    replace_it(engine)
    wait_until(lambda: engine.status.picture_count > pictures, timeout=0.3)
    while engine.drawing.picture is not before.picture:
        assert engine.undo()

    assert engine.drawing.prompt == before.prompt
    assert engine.drawing.seed == before.seed
    assert engine.drawing.strokes is before.strokes
    assert engine.drawing.colours is before.colours
    assert view.named("replaced")[-1][1] is before.picture
    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    runs = len(pipe.runs)
    time.sleep(0.05)
    assert len(pipe.runs) == runs  # it is there again without being painted again


@pytest.mark.threaded
def test_variation_is_announced_with_all_strokes(make_engine):
    """The front end lets it grow out of them. Any other picture goes on from the last one."""
    view = RecordingView()
    engine = make_engine(MockPipeline(), view)
    engine.add_strokes(DOT)
    engine.add_strokes(OTHER_DOT)
    engine.start()
    assert wait_until(lambda: engine.drawing.finished)
    pictures = len(view.named("started"))
    engine.set_mode(Mode.VARY)
    assert wait_until(lambda: len(view.named("started")) > pictures)

    *others, variation = view.named("started")[:pictures + 1]
    assert all(varied_strokes is None for *_, varied_strokes in others)
    _name, _region, *news, varied_strokes = variation
    assert news == [None, None]
    assert np.array_equal(varied_strokes > 0, (DOT > 0) | (OTHER_DOT > 0))


@pytest.mark.threaded
def test_picture_from_before_varying_outlasts_any_number_of_others(make_engine):
    engine = finished_engine(make_engine)
    before = engine.drawing.picture
    engine.set_mode(Mode.VARY)
    assert wait_until(lambda: engine.status.picture_count >= 40)
    engine.set_mode(Mode.REFINE)

    undone = 0
    while engine.drawing.picture is not before:
        assert engine.undo()
        undone += 1
    assert 2 <= undone <= 12


@pytest.mark.threaded
def test_picture_kept_while_varying_outlasts_any_number_of_others(make_engine):
    engine = finished_engine(make_engine)
    for pictures in (8, 60):
        engine.set_mode(Mode.VARY)
        assert wait_until(lambda pictures=pictures: engine.status.picture_count >= pictures)
        engine.set_mode(Mode.REFINE)
        if pictures == 8:
            kept = engine.drawing.picture
    while engine.drawing.picture is not kept:
        assert engine.undo()


@pytest.mark.threaded
def test_undo_while_varying_goes_back_one_picture_and_keeps_it(make_engine):
    pipe = MockPipeline()
    engine = finished_engine(make_engine, pipe)
    engine.set_mode(Mode.VARY)
    assert wait_until(lambda: engine.status.picture_count >= 8)

    engine.undo()

    kept = engine.drawing.picture
    assert engine.status.mode is Mode.REFINE
    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    time.sleep(0.05)
    assert engine.drawing.picture is kept
    assert engine.redo()  # an undo too many is no loss either
    assert engine.drawing.picture is not kept


def test_undo_to_an_empty_canvas_goes_on_varying(make_engine):
    cfg = small_config()
    cfg.inference.mode = "vary"
    engine = make_engine(cfg=cfg)
    engine.add_strokes(DOT)
    engine.undo()
    assert engine.status.mode is Mode.VARY


@pytest.mark.threaded
def test_new_picture_has_other_noise_and_is_painted_everywhere(make_engine):
    pipe = MockPipeline()
    engine = finished_engine(make_engine, pipe)
    assert engine.paint_anew() is True
    assert wait_until(lambda: engine.drawing.finished)
    first, new = pipe.inputs[0], pipe.inputs[3]
    assert first.noise.seed != new.noise.seed
    assert np.array_equal(np.asarray(first.inpaint_mask), np.asarray(new.inpaint_mask))


def test_nothing_to_paint_anew_on_an_empty_canvas(make_engine):
    engine = make_engine()
    assert engine.paint_anew() is False
    assert engine.undo() is False


@pytest.mark.threaded
def test_stroke_changes_nothing_but_its_surroundings(make_engine):
    """A finished picture must not change where nothing is drawn."""
    cfg = small_config()
    cfg.inference.mask_dilate = 8
    pipe = MockPipeline()
    engine = make_engine(pipe, cfg=cfg)
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    before = np.asarray(engine.drawing.picture)

    pipe.colour = (255, 255, 255)
    engine.add_strokes(OTHER_DOT)
    assert wait_until(lambda: engine.drawing.finished)

    after = np.asarray(engine.drawing.picture)
    assert np.all(after[11, 41] == 255)
    assert np.array_equal(after[:, :30], before[:, :30]) and before[11, 11].any()


def test_status_names_the_steps_of_the_picture_being_generated(make_engine):
    engine = make_engine()
    assert engine.status.steps is None
    engine.add_strokes(DOT)
    for steps in (2, 4, 6):
        job = engine._state.take_job(timeout=0)
        assert engine.status.steps == steps
        engine._state.finish(job, job.drawing.picture, job.drawing.cover)
        engine._state.settle()
    assert engine.status.steps == 6


@pytest.mark.threaded
def test_more_steps_wake_a_finished_picture(make_engine):
    pipe = MockPipeline()
    engine = finished_engine(make_engine, pipe)
    engine.set_max_steps(engine.status.max_steps + 2)
    assert wait_until(lambda: pipe.runs[-1][1] == 8 and engine.status.phase is Phase.IDLE)


@pytest.mark.threaded
def test_undo_after_a_picture_does_not_reveal_its_strokes_again(make_engine):
    """The strokes a picture was made from are kept together with it."""
    view, pipe = RecordingView(), SteppedPipeline(quality=4)
    engine = make_engine(pipe, view)
    engine.add_strokes(DOT)
    engine.start()
    assert pipe.waiting.wait(timeout=5)  # the first picture is there

    engine.add_strokes(OTHER_DOT)
    pipe.go_on.set()
    assert wait_until(lambda: len(view.named("ready")) >= 2)
    engine.undo()

    assert wait_until(lambda: engine.drawing.finished)
    names = [event[0] for event in view.events]
    later = view.events[names.index("replaced"):]
    news = [event[2] for event in later if event[0] == "started"]
    assert news and all(new_strokes is None for new_strokes in news)


@pytest.mark.threaded
def test_undo_keeps_a_picture_that_was_finished_during_the_stroke(make_engine):
    """Or the screen would be black until the picture is generated again."""
    view = RecordingView()
    pipe = GatedPipeline()
    engine = make_engine(pipe, view)
    engine.add_strokes(DOT)
    engine.start()
    assert pipe.waiting.wait(timeout=5)

    engine.add_strokes(OTHER_DOT)
    pipe.release.set()
    assert wait_until(lambda: view.named("ready"))

    engine.undo()
    assert view.named("replaced")[-1][1].getpixel((11, 11)) == (255, 255, 255)
    assert np.array_equal(engine.drawing.strokes, DOT)
    engine.undo()
    assert not np.any(np.asarray(view.named("replaced")[-1][1]))


@pytest.mark.threaded
def test_clear_ends_the_running_cycle_at_its_next_step(make_engine):
    pipe = SteppedPipeline(quality=2)
    engine = make_engine(pipe)
    engine.add_strokes(DOT)
    engine.start()
    assert pipe.waiting.wait(timeout=5)

    engine.clear()
    pipe.go_on.set()

    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    assert pipe.steps == [(2, 0)]


@pytest.mark.threaded
def test_picture_of_a_cleared_cycle_is_dropped(make_engine):
    view = RecordingView()
    pipe = GatedPipeline()
    engine = make_engine(pipe, view)
    engine.add_strokes(DOT)
    engine.start()
    assert pipe.waiting.wait(timeout=5)

    engine.clear()
    assert engine.status.phase is Phase.RESETTING
    pipe.release.set()

    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    assert is_blank(engine)
    assert not view.named("ready")
    assert engine.status.picture_count == 0


# -- prompt and quality ---------------------------------------------------------

def test_new_prompt_asks_for_a_picture_if_something_is_drawn(make_engine):
    engine = make_engine()
    engine.set_prompt("a lake")
    assert engine.status.phase is Phase.IDLE
    assert engine.undo() is False  # there was nothing to lose
    engine.add_strokes(DOT)
    before = engine.drawing
    engine.set_prompt("a lake")  # the same
    assert engine.drawing is before
    engine.set_prompt("a forest")
    assert engine.status.phase is Phase.READY
    assert engine._state.take_job(timeout=0).drawing.prompt == "a forest"


def test_most_steps_stay_within_the_settings(make_engine):
    engine = make_engine()
    assert engine.set_max_steps(1000) == 86
    assert engine.set_max_steps(-1000) == 2
    assert engine.set_max_steps(4) == 4 == engine.status.max_steps


# -- failures -----------------------------------------------------------------

class SmallCard(MockPipeline):
    """Has memory for a limited number of pixels only."""

    def __init__(self, pixels):
        super().__init__()
        self.pixels = pixels

    def generate(self, inputs, prompt, steps, on_step):
        width, height = inputs.size
        if width * height > self.pixels:
            self.runs.append((prompt, steps, inputs.size))
            raise PictureTooLargeError(f"Not enough GPU memory for {width}x{height}")
        return super().generate(inputs, prompt, steps, on_step)


@pytest.mark.threaded
def test_size_that_does_not_fit_is_not_tried_again(make_engine):
    pipe = SmallCard(pixels=48 * 40)
    engine = make_engine(pipe)
    engine.add_strokes(EVERYWHERE)
    engine.start()

    assert wait_until(lambda: engine.status.error)
    assert engine.status.error == "Not enough GPU memory for 64x64"
    assert wait_until(lambda: engine.drawing.finished)
    sizes = [size for _prompt, _steps, size in pipe.runs]
    assert sizes == [(32, 32), (64, 64), (56, 56), (48, 48), (40, 40), (40, 40)]
    assert engine.status.error is None


@pytest.mark.threaded
def test_crop_that_does_not_fit_becomes_a_smaller_picture(make_engine):
    cfg = small_config(size=(256, 256))
    cfg.inference.crop_pad = cfg.inference.mask_dilate = 16
    pipe = SmallCard(pixels=60 * 60)
    engine = make_engine(pipe, cfg=cfg)
    engine.add_strokes(ink((100, 100, 140, 140), size=(256, 256)))
    engine.start()

    assert wait_until(lambda: engine.status.picture_count >= 1)
    assert [size for _prompt, _steps, size in pipe.runs[:2]] == [(80, 80), (32, 32)]
    assert engine.drawing.picture.getpixel((120, 120)) == (128, 128, 128)


class FailingPipeline(MockPipeline):
    """Fails until its failures are used up."""

    def __init__(self, failures):
        super().__init__()
        self.failures = failures

    def on_step(self, step):
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("Simulated failure")


@pytest.mark.threaded
def test_failure_is_reported_and_tried_again(make_engine):
    engine = make_engine(FailingPipeline(1))
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: engine.status.error == "Simulated failure")
    assert wait_until(lambda: engine.status.picture_count >= 1)
    assert engine.status.error is None


@pytest.mark.threaded
@pytest.mark.parametrize("give_up", [Engine.clear, Engine.undo])
def test_clear_and_undo_forget_an_error(make_engine, give_up):
    engine = make_engine(FailingPipeline(100))
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: engine.status.error)
    give_up(engine)
    assert engine.status.error is None


@pytest.mark.threaded
def test_repeated_failures_are_counted(make_engine, monkeypatch):
    monkeypatch.setattr("cv_scribble_diffusion.generation.worker._FIRST_RETRY_SECONDS", 0.001)
    engine = make_engine(FailingPipeline(100))
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: "Failed 6 times, see the log" in (engine.status.error or ""))


@pytest.mark.threaded
def test_failures_before_a_success_are_not_counted(make_engine, monkeypatch):
    class FailsTwiceWithASuccessBetween(MockPipeline):
        go_on = threading.Event()

        def on_step(self, step):
            if len(self.runs) in (1, 3):
                raise RuntimeError("Simulated failure")
            if len(self.runs) == 4:
                self.go_on.wait(timeout=5)

    monkeypatch.setattr("cv_scribble_diffusion.generation.worker._FAILURES_BEFORE_WARNING", 2)
    pipe = FailsTwiceWithASuccessBetween()
    engine = make_engine(pipe)
    engine.add_strokes(DOT)
    engine.start()
    assert wait_until(lambda: len(pipe.runs) == 4)
    error = engine.status.error
    pipe.go_on.set()
    assert error == "Simulated failure"


@pytest.mark.threaded
def test_failure_of_a_cleared_cycle_leaves_no_error(make_engine):
    class FailsWhenReleased(GatedPipeline):
        def on_finish(self):
            super().on_finish()
            raise RuntimeError("too late to matter")

    pipe = FailsWhenReleased()
    engine = make_engine(pipe)
    engine.add_strokes(DOT)
    engine.start()
    assert pipe.waiting.wait(timeout=5)

    engine.clear()
    pipe.release.set()

    assert wait_until(lambda: engine.status.phase is Phase.IDLE)
    assert engine.status.error is None


@pytest.mark.threaded
def test_stopping_ends_the_wait_for_a_picture_to_be_shown(make_engine):
    engine = varying_engine(make_engine, MockPipeline(), RecordingView(shown=False))
    assert engine.running

    engine.stop(timeout=1)
    assert not engine.running

"""Unit tests for the state shared by the front end and the worker."""

import threading
import time

import numpy as np
import pytest
from PIL import Image

from cv_scribble_diffusion.config import InferenceConfig
from cv_scribble_diffusion.generation.drawing import Quality
from cv_scribble_diffusion.generation.state import GenerationState, Mode, Phase

SIZE = (16, 16)
ALL = np.full((16, 16), 255, dtype=np.uint8)  # shows
WHITE, RED = (Image.new("RGB", SIZE, colour) for colour in ("white", "red"))


@pytest.fixture
def state():
    return GenerationState(InferenceConfig(
        image_size=SIZE, min_image_size=8, min_inference_steps=2, max_inference_steps=8,
        inference_steps_change=4))


def _draw(state):
    state.edit(state.drawing.with_ink(np.ones((16, 16), dtype=np.uint8)))


def _paint(state, result=WHITE):
    """Run one cycle to its end and return its job."""
    job = state.take_job(timeout=0)
    state.finish(job, result, ALL)
    state.settle()
    return job


def _colour(drawing):
    return drawing.picture.getpixel((8, 8))


def _earlier(state):
    """The drawings that undo goes back to, the oldest first."""
    kept = []
    state.history.update(lambda drawing: kept.append(drawing) or drawing)
    return kept


# -- lifecycle ----------------------------------------------------------------

def test_request_is_taken_once(state):
    assert state.phase is Phase.IDLE
    _draw(state)
    assert state.take_job(timeout=0) is not None
    assert state.phase is Phase.GENERATING
    _draw(state)  # the running cycle goes on
    assert state.phase is Phase.GENERATING
    assert state.take_job(timeout=0) is None


def test_job_keeps_what_it_started_from(state):
    _draw(state)
    job, drawing = state.take_job(timeout=0), state.drawing
    assert not state.is_outdated(job)
    _draw(state)
    assert job.drawing is drawing
    assert state.is_outdated(job)


def test_cycle_that_began_within_a_stroke_misses_the_rest_of_it(state, monkeypatch):
    """But not before the stroke is whole, which is when the hand rests."""
    now = 100.0
    monkeypatch.setattr("cv_scribble_diffusion.generation.state.time.monotonic", lambda: now)
    _draw(state)
    state.take_job(timeout=0)
    now += 1
    assert not state.misses_half_a_stroke()  # it has all there is
    for _ in range(2):
        state.edit(state.drawing, undoable=False)
        assert not state.misses_half_a_stroke()
        now += 0.05
    now += 0.2
    assert state.misses_half_a_stroke()
    _draw(state)  # another stroke does not make the first one whole for that cycle
    now += 1
    assert state.misses_half_a_stroke()
    state.settle()
    state.take_job(timeout=0)
    assert not state.misses_half_a_stroke()


def test_cycle_of_a_whole_stroke_misses_nothing_of_it(state, monkeypatch):
    """However the user goes on after that."""
    monkeypatch.setattr("cv_scribble_diffusion.generation.state._RESTS_AFTER", 0)
    _draw(state)
    state.take_job(timeout=0)
    _draw(state)
    state.edit(state.drawing, undoable=False)
    assert not state.misses_half_a_stroke()


def test_dropping_a_running_cycle_waits_for_the_worker(state):
    _draw(state)
    state.take_job(timeout=0)
    state.restart()
    assert state.phase is Phase.RESETTING
    _draw(state)
    assert state.phase is Phase.RESETTING
    state.settle()
    assert state.phase is Phase.READY


def test_nothing_is_wanted_of_an_empty_canvas(state):
    for ask in (state.request, state.restart, state.settle):
        ask()
        assert state.phase is Phase.IDLE


@pytest.mark.threaded
def test_waiting_worker_wakes_at_once(state):
    waited = []

    def wait():
        started = time.monotonic()
        state.take_job(timeout=5)
        waited.append(time.monotonic() - started)

    worker = threading.Thread(target=wait)
    worker.start()
    time.sleep(0.05)
    _draw(state)
    worker.join(timeout=5)

    assert waited[0] < 1
    assert state.phase is Phase.GENERATING


# -- refine -------------------------------------------------------------------

def test_picture_gets_better_until_it_is_finished(state):
    _draw(state)
    jobs = [_paint(state) for _ in range(3)]
    assert [job.quality for job in jobs] == [Quality(2, False), Quality(6, True), Quality(8, True)]
    assert len({job.drawing.seed for job in jobs}) == 1
    assert state.drawing.finished
    assert state.phase is Phase.IDLE  # the graphics card can rest


def test_app_starts_with_few_pictures_on_the_way_to_the_finished_one():
    """More of them hardly look different and only delay it."""
    state = GenerationState(InferenceConfig(image_size=SIZE, min_image_size=8))
    _draw(state)
    assert [_paint(state).quality for _ in range(3)] == [
        Quality(2, False), Quality(10, True), Quality(18, True)]
    assert state.phase is Phase.IDLE


def test_full_size_is_reached_also_without_more_steps():
    state = GenerationState(InferenceConfig(
        image_size=SIZE, min_image_size=8, min_inference_steps=2, max_inference_steps=2))
    _draw(state)
    assert [_paint(state).quality for _ in range(2)] == [Quality(2, False), Quality(2, True)]
    assert state.phase is Phase.IDLE


def test_edit_starts_at_the_fastest_quality_again(state):
    _draw(state)
    _paint(state)
    _draw(state)
    assert _paint(state).quality == state.fastest


def test_more_steps_go_on_with_a_finished_picture(state):
    _draw(state)
    for _ in range(3):
        _paint(state)
    base = state.drawing.base
    state.limit_steps(14)
    assert [_paint(state).quality.steps for _ in range(2)] == [12, 14]
    assert state.phase is Phase.IDLE
    assert state.drawing.base is base  # the whole of the last part gets better


def test_fewer_steps_finish_the_picture(state):
    _draw(state)
    _paint(state)
    _paint(state)
    state.limit_steps(6)
    assert state.phase is Phase.IDLE
    assert state.drawing.finished


# -- vary ---------------------------------------------------------------------

def test_varying_goes_on_with_another_picture_each_time(state):
    state.mode = Mode.VARY
    _draw(state)
    jobs = [_paint(state) for _ in range(4)]
    best = Quality(8, True)
    assert [job.quality for job in jobs] == [Quality(2, False), best, best, best]
    seeds = [job.drawing.seed for job in jobs]
    assert seeds[0] == seeds[1]  # the first one is finished before others follow
    assert len(set(seeds)) == 3
    assert state.phase is Phase.READY


def test_picture_stays_until_the_next_one_is_there(state):
    state.mode = Mode.VARY
    _draw(state)
    _paint(state)
    _paint(state)
    before = state.drawing
    job = state.take_job(timeout=0)
    assert job.is_variation and state.drawing is before
    state.finish(job, RED, ALL)
    assert _colour(state.drawing) == (255, 0, 0)
    assert _earlier(state)[-1] is before


# -- history ------------------------------------------------------------------

def test_picture_the_user_drew_on_outlasts_the_automatic_ones(state):
    state.mode = Mode.VARY
    _draw(state)
    for _ in range(3):
        _paint(state)
    liked = state.drawing
    assert liked.automatic
    _draw(state)
    for _ in range(40):
        _paint(state)
    assert any(drawing.picture is liked.picture for drawing in _earlier(state))


def test_picture_belongs_to_the_drawing_it_was_made_from(state):
    """Also if more was drawn meanwhile, or an undo would find one without a picture."""
    _draw(state)
    job = state.take_job(timeout=0)
    _draw(state)
    _draw(state)

    state.finish(job, WHITE, ALL)

    blank, own, later = _earlier(state)
    assert _colour(blank) == (0, 0, 0)
    assert _colour(own) == (255, 255, 255) and own.quality == Quality(2, False)
    for drawing in (later, state.drawing):  # they show it, but still need their own
        assert _colour(drawing) == (255, 255, 255)
        assert drawing.generated_strokes is job.drawing.strokes
        assert drawing.quality is None


def test_better_picture_does_not_replace_others_of_the_same_strokes(state):
    """Pictures that were made one after another all belong to the same edit."""
    state.mode = Mode.VARY
    _draw(state)
    for result in (WHITE, WHITE, RED):
        _paint(state, result)
    state.go_to(state.drawing)
    state.limit_steps(12)
    job = state.take_job(timeout=0)
    assert not job.is_variation
    _draw(state)
    state.finish(job, Image.new("RGB", SIZE, "blue"), ALL)
    assert [_colour(drawing) for drawing in _earlier(state)] == [
        (0, 0, 0), (255, 255, 255), (255, 0, 0)]


def test_drawing_of_the_history_comes_back_as_it_was(state):
    _draw(state)
    for _ in range(3):
        _paint(state)
    finished = state.drawing
    _draw(state)
    state.go_to(finished)
    assert state.drawing.picture is finished.picture
    assert state.phase is Phase.IDLE  # nothing is painted again


def test_unfinished_drawing_of_the_history_gets_better_from_where_it_was(state):
    _draw(state)
    _paint(state)
    before = state.drawing
    _draw(state)
    state.go_to(before)
    assert _paint(state).quality == Quality(6, True)

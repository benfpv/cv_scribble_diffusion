"""Tests for the list of drawings that undo and redo use."""

from dataclasses import replace

import pytest

from cv_scribble_diffusion.generation import history as history_module
from cv_scribble_diffusion.generation.drawing import Drawing
from cv_scribble_diffusion.generation.history import History

BLANK = Drawing.blank((8, 8), "", 0)


def drawing(number, automatic=False):
    return replace(BLANK, seed=number, automatic=automatic)


@pytest.fixture(autouse=True)
def small_limits(monkeypatch):
    monkeypatch.setattr(history_module, "_LIMIT", 3)
    monkeypatch.setattr(history_module, "_AUTOMATIC_LIMIT", 2)


def walk_back(history, current):
    """The seeds that undo comes to, one after another."""
    seeds = []
    while (current := history.undo(current)) is not None:
        seeds.append(current.seed)
    return seeds


def test_undo_and_redo_go_back_and_forth():
    history = History()
    history.add(drawing(1))
    history.add(drawing(2))
    last = drawing(3)

    second = history.undo(last)
    first = history.undo(second)
    assert (first.seed, second.seed) == (1, 2)
    assert history.undo(first) is None
    assert history.redo(first) is second
    assert history.redo(second) is last
    assert history.redo(last) is None


def test_new_step_after_an_undo_ends_the_redo():
    history = History()
    history.add(drawing(1))
    before = history.undo(drawing(2))
    history.add(before)
    assert history.redo(drawing(3)) is None
    assert walk_back(history, drawing(3)) == [1]


def test_only_the_latest_steps_are_kept():
    history = History()
    for number in range(5):
        history.add(drawing(number))
    assert walk_back(history, drawing(5)) == [4, 3, 2]


def test_automatic_pictures_never_push_out_a_step_of_the_user():
    history = History()
    for number in range(3):
        history.add(drawing(number))
    for number in range(10, 60):
        history.add(drawing(number, automatic=True))
    assert walk_back(history, drawing(99)) == [59, 58, 2, 1, 0]


def test_drawings_can_be_updated():
    history = History()
    history.add(drawing(1))
    history.add(drawing(2))
    history.update(lambda kept: drawing(kept.seed * 10))
    assert walk_back(history, drawing(3)) == [20, 10]

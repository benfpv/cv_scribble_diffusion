"""Tests for the water that carries the paint of the style "ink"."""

import cv2
import numpy as np
import pytest

from cv_scribble_diffusion.ui.reveal.water import RESTS, Water

GRID = (96, 64)  # width, height


def line(size=GRID, thickness=3):
    width, height = size
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.line(mask, (width // 4, height // 2), (width * 3 // 4, height // 2), 255, thickness)
    return mask


def water(size=GRID):
    return Water(size, np.random.default_rng(7))


def run(water, start, seconds, rate=60):
    """Let time pass, frame by frame."""
    for number in range(1, round(seconds * rate) + 1):
        water.step(start + number / rate)


@pytest.mark.parametrize("size", [(1, 1), (3, 2), (40, 300), (256, 256)])
def test_water_fits_any_grid(size):
    there = water(size)
    there.add(line(size), width=3, now=0.0)
    run(there, 0.0, 0.5)
    assert (there.ink.shape, there.ink.dtype) == (size[::-1], np.float32)
    assert 0 <= there.ink.min() and 0 < there.ink.max() <= 1


def test_ink_leaves_its_line_little_by_little():
    there = water()
    there.add(line(), width=3, now=0.0)
    assert not there.ink.any()
    wide = []
    for number in range(6):
        run(there, number * 0.2, 0.2)
        wide.append(np.count_nonzero(there.ink.max(axis=1) > 0.2))
    assert wide[0] < wide[2] < wide[-1]
    assert np.ptp(there.ink[32, 30:66]) > 0.05  # and unevenly


def test_ink_glides_and_never_skips():
    """No wisp is somewhere else from one frame to the next."""
    there, drawn = water((256, 256)), line((256, 256), thickness=8)
    there.add(drawn, width=8, now=0.0)
    away = cv2.dilate(drawn, np.ones((21, 21), np.uint8)) == 0  # where no ink is poured in
    changes = []
    for number in range(1, 150):
        nearby = cv2.dilate(there.ink, np.ones((5, 5), np.uint8))
        there.step(number / 60)
        changes.append((there.ink - nearby)[away].max())
    assert there.ink[away].max() > 0.2
    assert max(changes) < 0.1  # what is new in a cell was next to it before


def test_what_flows_into_a_place_flows_out_of_it():
    """Or the ink would pile up in blobs with hard edges instead of curling."""
    there = water((256, 256))
    there.add(line((256, 256), thickness=4), width=4, now=0.0)
    most = 0.0
    for number in range(1, 140):
        there.step(number / 60)
        flow = there._flow
        out = (cv2.Sobel(flow[:, :, 0], cv2.CV_32F, 1, 0)
               + cv2.Sobel(flow[:, :, 1], cv2.CV_32F, 0, 1)) / 8  # of each cell, in a tick
        most = max(most, float(np.abs(out).max()) / max(float(np.abs(flow).max()), 1e-9))
    assert most < 0.3  # as a share of the fastest flow


def test_water_comes_to_rest_after_the_last_ink():
    there = water()
    there.add(line(), width=3, now=0.0)
    run(there, 0.0, 2.0)
    there.add(line(), width=3, now=2.0)
    run(there, 2.0, RESTS - 0.5)
    moving = there.ink
    there.step(2 + RESTS - 0.48)
    assert not np.array_equal(there.ink, moving)
    run(there, 2 + RESTS - 0.48, 0.6)
    resting = there.ink
    run(there, 2 + RESTS + 0.12, 1.0)
    assert np.array_equal(there.ink, resting)
    assert resting.max() > 0.2  # the ink is still there


def test_water_does_not_stop_with_a_jerk():
    there = water()
    there.add(line(), width=3, now=0.0)
    changes = []
    for number in range(1, round(RESTS * 60) + 5):
        before = there.ink
        there.step(number / 60)
        changes.append(np.abs(there.ink - before).max())
    assert max(changes[-8:]) < 0.01


@pytest.mark.parametrize("rate", [20, 30, 144])
def test_water_moves_alike_at_any_frame_rate(rate):
    seen = []
    for frames in (60, rate):
        there = water()
        there.add(line(), width=3, now=0.0)
        run(there, 0.0, 1.0, frames)
        seen.append(there.ink)
    assert np.abs(seen[0] - seen[1]).mean() < 0.02


def test_long_pause_is_not_made_up_for():
    """It would take long to work out, and the water would be somewhere else at once."""
    there = water()
    there.add(line(), width=3, now=0.0)
    run(there, 0.0, 0.2)
    before = there.ink
    there.step(1000.0)
    assert np.abs(there.ink - before).mean() < 0.05


def test_ink_after_a_pause_begins_at_that_moment():
    there = water()
    there.step(0.0)
    there.add(line(), width=3, now=60.0)
    there.step(60.01)
    assert not there.ink.any()  # this is less than a tick
    there.step(60.02)
    assert there.ink.any()


def test_thin_line_brings_less_ink():
    """Or a detailed drawing would drown in it."""
    amounts = []
    for width in (0.5, 1, 4):
        there = water()
        there.add(line(thickness=1), width, now=0.0)
        run(there, 0.0, 1.0)
        amounts.append(there.ink.sum())
    assert amounts[0] < 0.9 * amounts[1] < 0.6 * amounts[2]


def test_cleared_water_is_like_new():
    there, fresh = water(), water()
    there.add(line(), width=3, now=0.0)
    run(there, 0.0, 0.7)
    there.clear()
    assert not there.ink.any()
    for one in (there, fresh):
        one.add(line(), width=3, now=5.0)
        run(one, 5.0, 0.5)
    assert np.array_equal(there.ink, fresh.ink)

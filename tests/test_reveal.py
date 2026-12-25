"""Tests for the parts of the animation: styles, how paint spreads, and how pictures hand over."""

import cv2
import numpy as np
import pytest

from cv_scribble_diffusion.config import RevealConfig, UIConfig
from cv_scribble_diffusion.ui.look import LOOKS
from cv_scribble_diffusion.ui.reveal.fields import clouds, smooth
from cv_scribble_diffusion.ui.reveal.front import Front
from cv_scribble_diffusion.ui.reveal.handover import Handover, Shown
from cv_scribble_diffusion.ui.reveal.spreads import Spread
from cv_scribble_diffusion.ui.reveal.styles import STYLES

GRID = (96, 64)  # width, height
SHAPE = (64, 96)
RED, BLUE = (0, 0, 200), (200, 0, 0)  # as BGR


def chance():
    return np.random.default_rng(7)


def ink(*points, radius=0):
    """A mask with a dot at each (x, y)."""
    mask = np.zeros(SHAPE, dtype=np.uint8)
    for point in points:
        cv2.circle(mask, point, radius, 255, -1)
    return mask


def even(speed=30.0):
    return Spread(speed=np.full(SHAPE, speed, np.float32), reach=np.ones(SHAPE, np.float32))


def run(front, start, seconds, rate=60):
    """Let time pass, frame by frame."""
    for number in range(1, round(seconds * rate) + 1):
        front.step(start + number / rate)


def arrived(front):
    return (front.age > 0) & (front.presence > 0)


# -- fields -----------------------------------------------------------------------

def test_smooth_goes_from_0_to_1_and_stays_there():
    values = smooth(np.linspace(-1, 2, 31, dtype=np.float32))
    assert values.dtype == np.float32
    assert (values[0], values[10], values[20], values[-1]) == (0, 0, 1, 1)
    assert np.all(np.diff(values) >= 0)


@pytest.mark.parametrize("size", [(1, 1), (3, 2), (96, 64)])
def test_clouds_fit_any_grid(size):
    noise = clouds(size, (21, 5), chance())
    assert (noise.shape, noise.dtype) == (size[::-1], np.float32)
    assert np.isfinite(noise).all()


# -- styles -------------------------------------------------------------------------

def test_every_style_and_look_can_be_chosen_and_nothing_else():
    """The settings list the names themselves, because they know nothing of the window."""
    for group, setting, names in ((RevealConfig, "style", STYLES), (UIConfig, "look", LOOKS)):
        with pytest.raises(ValueError) as error:
            group(**{setting: "no such name"})
        assert str(error.value) == f"{setting} must be one of {tuple(names)}"
        for name in names:
            group(**{setting: name})


@pytest.mark.parametrize("name", STYLES)
@pytest.mark.parametrize("size", [(1, 1), GRID, (256, 256)])
def test_every_spread_has_a_speed_and_a_reach_everywhere(name, size):
    spread = STYLES[name].spread(size, chance())
    for field in (spread.speed, spread.reach):
        assert (field.shape, field.dtype) == (size[::-1], np.float32)
        assert field.min() > 0


@pytest.mark.parametrize("name", STYLES)
def test_every_paint_appears_from_nothing_and_settles(name):
    """These are what keeps a style from jumping, whatever it looks like."""
    paint = STYLES[name].paint(GRID, chance())
    paint.add(ink((48, 32), radius=4), width=9, now=0.0)

    def strength(age):
        paint.step(max(age, 0.0))
        values = paint.strength(np.full(SHAPE, age, np.float32))
        assert (values.shape, values.dtype) == (SHAPE, np.float32)
        assert values.min() >= 0 and values.max() <= 1
        return values

    assert not strength(-1e9).any()
    assert not strength(0.0).any()
    ages = np.arange(0, paint.settles + 0.5, 1 / 60)
    values = [strength(age) for age in ages]
    assert max(np.abs(b - a).max() for a, b in zip(values, values[1:], strict=False)) < 0.35
    # A paint may move in ticks, so it can take a moment longer.
    assert np.array_equal(values[np.searchsorted(ages, paint.settles + 0.04)], values[-1])
    assert np.array_equal(values[-1], strength(1e5))
    assert values[-1].max() > 0.5  # or nobody would see it


# -- how paint spreads ----------------------------------------------------------------

def test_paint_grows_from_the_ink_and_ends():
    front = Front(even(), limit=24)
    front.add(ink((48, 32)), RED, width=1, now=100.0)
    sizes = []
    for number in range(60):
        front.step(100 + number / 60)
        sizes.append(np.count_nonzero(arrived(front)))
    assert sizes == sorted(sizes)
    assert sizes[5] < sizes[10] < sizes[15] < sizes[-1]
    row = arrived(front)[32]
    # 5 cells, and 4.5 more because the line is a cell wide.
    assert row[39:58].all() and not row[:38].any() and not row[59:].any()


@pytest.mark.parametrize("width, limit, reach", [(0.5, 24, 7), (2, 24, 14), (9, 20, 20)])
def test_a_thin_line_keeps_its_paint_to_itself(width, limit, reach):
    """Or a detailed drawing would drown in it. A thick one still ends at the limit."""
    front = Front(even(speed=100), limit)
    front.add(ink((48, 32)), RED, width, now=0.0)
    run(front, 0.0, 1.0)
    assert np.flatnonzero(arrived(front)[32]).max() - 48 == pytest.approx(reach, abs=1)


def test_spread_can_fade_out_over_all_of_its_way():
    """Like a glow. Otherwise it only does so at its end."""
    amounts = []
    for fades in (0.0, 1.0):
        spread = Spread(even().speed, even().reach, fades)
        front = Front(spread, limit=20)
        front.add(ink((48, 32)), RED, width=9, now=0.0)
        run(front, 0.0, 2.0)
        amounts.append(front.presence[32, 48:68])
    sudden, soft = amounts
    assert sudden[10] == pytest.approx(1.0)
    assert soft[1] > 0.9 and soft[10] == pytest.approx(0.5, abs=0.05) and soft[18] < 0.1
    assert np.all(np.diff(soft) <= 0)


@pytest.mark.parametrize("name", STYLES)
def test_paint_always_hangs_together(name):
    front = Front(STYLES[name].spread(GRID, chance()), limit=24)
    front.add(ink((48, 32)), RED, width=4, now=0.0)
    for number in range(1, 60):
        front.step(number / 60)
        pieces, _ = cv2.connectedComponents(arrived(front).view(np.uint8))
        assert pieces == 2  # the paint and what is around it


@pytest.mark.parametrize("speed, seconds", [(30, 0.4), (100, 0.12)])
def test_paint_is_as_fast_at_any_frame_rate(speed, seconds):
    sizes = []
    for rate in (25, 50, 150):
        front = Front(even(speed), limit=30)
        front.add(ink((48, 32)), RED, width=9, now=0.0)
        run(front, 0.0, seconds, rate)
        sizes.append(np.count_nonzero(arrived(front)))
    assert max(sizes) - min(sizes) < 0.15 * min(sizes)


def test_paint_is_nearly_as_fast_in_every_direction():
    """Or a dot would grow into a diamond."""
    front = Front(even(), limit=30)
    front.add(ink((48, 32)), RED, width=9, now=0.0)
    run(front, 0.0, 0.7)
    there = arrived(front)
    straight = np.count_nonzero(there[32, 48:])
    diagonal = np.count_nonzero(there[range(32, 64), range(48, 80)]) * 2 ** 0.5
    assert diagonal == pytest.approx(straight, rel=0.15)


def test_ink_after_a_pause_spreads_from_nothing():
    """Next to paint that has been there for a while, it must not be there at once."""
    front = Front(even(), limit=8)
    front.add(ink((30, 32)), RED, width=9, now=0.0)
    run(front, 0.0, 1.0)
    before = arrived(front)
    front.add(ink((44, 32)), RED, width=9, now=60.0)
    front.step(60.02)
    new = arrived(front) & ~before
    assert 0 < np.count_nonzero(new) < 30


def test_paint_stays_exact_when_the_computer_has_run_for_long():
    """Seconds since the start of a computer are too large for float32."""
    sizes = []
    for start in (0.0, 5e7):
        front = Front(even(), limit=30)
        front.add(ink((48, 32)), RED, width=9, now=start)
        run(front, start, 0.3)
        sizes.append(np.count_nonzero(arrived(front)))
    assert sizes[0] == sizes[1]


def test_paint_has_the_colour_of_the_closest_ink():
    front = Front(even(), limit=20)
    front.add(ink((20, 32)), RED, width=9, now=0.0)
    front.add(ink((60, 32)), BLUE, width=9, now=0.0)
    run(front, 0.0, 1.0)
    assert front.colours[32, 25] == pytest.approx(RED, abs=2)
    assert front.colours[32, 55] == pytest.approx(BLUE, abs=2)


def test_new_paint_has_its_colour_from_the_start():
    """Not that of what was there before, or black."""
    front = Front(even(), limit=20)
    front.add(ink((48, 32)), RED, width=9, now=0.0)
    for number in range(1, 30):
        front.step(number / 60)
        assert np.abs(front.colours[arrived(front)] - RED).max(initial=0) <= 1


def test_new_ink_changes_paint_that_is_there_little_by_little():
    front = Front(even(), limit=20)
    front.add(ink((20, 32)), RED, width=9, now=0.0)
    run(front, 0.0, 1.0)
    front.add(ink((32, 32)), BLUE, width=9, now=1.0)
    seen = [(front.colours.copy(), front.presence.copy())]
    for number in range(1, 90):
        front.step(1 + number / 60)
        seen.append((front.colours.copy(), front.presence.copy()))
    there = seen[0][1] > 0
    for (colour, presence), (next_colour, next_presence) in zip(seen, seen[1:], strict=False):
        assert np.abs(next_colour - colour)[there].max() < 25
        assert np.abs(next_presence - presence)[there].max() < 0.1
    assert front.colours[32, 30] == pytest.approx(BLUE, abs=2)
    assert seen[0][0][32, 30] == pytest.approx(RED, abs=2)


def test_paint_goes_on_changing_while_ink_is_added():
    """A stroke that is being drawn adds some just before every frame."""
    front = Front(even(), limit=20)
    front.add(ink((20, 32)), RED, width=9, now=0.0)
    run(front, 0.0, 1.0)
    for number in range(60, 120):
        front.add(ink((32, 32)), BLUE, width=9, now=number / 60)
        front.step(number / 60)
    assert front.colours[32, 30] == pytest.approx(BLUE, abs=2)


def test_no_dark_seam_stays_between_two_strokes():
    """The end of the first paint is thin. The second one has to fill it."""
    front = Front(even(), limit=10)
    front.add(ink((20, 32)), RED, width=9, now=0.0)
    run(front, 0.0, 1.0)
    assert front.presence[32, 29] < 0.5
    front.add(ink((33, 32)), RED, width=9, now=1.0)
    run(front, 1.0, 1.0)
    assert front.presence[32, 20:34].min() == pytest.approx(1.0)


# -- how paint dries --------------------------------------------------------------------

def test_answered_paint_dries_and_leaves_nothing():
    front = Front(even(), limit=10)
    front.add(ink((48, 32)), RED, width=9, now=0.0)
    run(front, 0.0, 1.0)
    front.answered(begun=0.5, delays=np.full(SHAPE, 0.5, np.float32), now=1.0)
    run(front, 1.0, 0.4)
    assert front.presence.max() == pytest.approx(1.0)  # the delay is not over
    run(front, 1.4, 0.4)
    assert 0 < front.presence.max() < 0.8
    run(front, 1.8, 0.5)
    assert not front.wet
    assert not arrived(front).any()

    front.add(ink((48, 32)), BLUE, width=9, now=3.0)  # and it takes new ink like at first
    run(front, 3.0, 0.1)
    assert 0 < np.count_nonzero(arrived(front)) < 60


def test_paint_waits_for_a_picture_that_knows_all_of_the_ink():
    front = Front(even(), limit=10)
    front.add(ink((30, 32)), RED, width=9, now=0.0)
    run(front, 0.0, 1.0)
    front.add(ink((60, 32)), RED, width=9, now=1.0)
    front.answered(begun=0.9, delays=np.zeros(SHAPE, np.float32), now=1.1)
    run(front, 1.1, 2.0)
    assert front.wet
    assert front.presence[32, 30] == front.presence[32, 60] == pytest.approx(1.0)
    front.answered(begun=1.0, delays=np.zeros(SHAPE, np.float32), now=3.1)
    run(front, 3.1, 1.0)
    assert not front.wet


def test_ink_on_drying_paint_keeps_it():
    front = Front(even(), limit=10)
    front.add(ink((48, 32)), RED, width=9, now=0.0)
    run(front, 0.0, 1.0)
    front.answered(begun=0.5, delays=np.zeros(SHAPE, np.float32), now=1.0)
    run(front, 1.0, 0.3)
    before = front.presence[32, 48]
    front.add(ink((48, 32)), RED, width=9, now=1.3)
    front.step(1.32)
    assert before <= front.presence[32, 48] < before + 0.1
    run(front, 1.32, 1.0)
    assert front.presence[32, 48] == pytest.approx(1.0)


def test_front_says_when_nothing_changes_any_more():
    """Then no more frames are drawn, also while the paint waits for a slow picture."""
    front = Front(even(), limit=10)
    assert front.still(settles=0.6)
    front.add(ink((48, 32)), RED, width=9, now=0.0)
    seen = []
    for number in range(1, 180):
        front.step(number / 60)
        if front.still(settles=0.6):
            break
        seen.append(front.presence.copy())
    assert 0.8 < len(seen) / 60 < 2.0
    front.step(9.0)
    assert np.array_equal(front.presence, seen[-1])
    assert front.age[arrived(front)].min() > 0.6


# -- how pictures hand over ----------------------------------------------------------------

def shown(value, cover=1.0):
    return Shown(np.full((128, 192, 3), value, np.uint8), np.full(SHAPE, cover, np.float32))


def test_handover_ends_on_the_picture_itself():
    handover, last = Handover(shown(0)), shown(200)
    handover.begin(last, np.zeros(SHAPE, np.float32), seconds=1.0, now=10.0)
    assert np.all(handover.shown(10.0).image == 0)
    assert 95 <= handover.shown(10.5).image.mean() <= 105
    assert handover.shown(10.99) is not last
    assert handover.shown(11.0) is last


def test_every_place_waits_for_its_delay():
    delays = np.zeros(SHAPE, np.float32)
    delays[:, 48:] = 1.0
    handover = Handover(shown(0, cover=0.0))
    handover.begin(shown(200), delays, seconds=0.5, now=10.0)
    there = handover.shown(10.6)
    assert np.all(there.image[:, :90] == 200) and not there.image[:, 100:].any()
    assert np.all(there.cover[:, :48] == 1) and not there.cover[:, 48:].any()
    assert handover.ends == pytest.approx(11.5)


def test_next_picture_starts_from_what_is_on_the_screen():
    handover = Handover(shown(0))
    handover.begin(shown(200), np.zeros(SHAPE, np.float32), seconds=1.0, now=10.0)
    before = handover.shown(10.4)
    handover.begin(shown(50), np.zeros(SHAPE, np.float32), seconds=1.0, now=10.4)
    after = handover.shown(10.4)
    assert np.array_equal(before.image, after.image)
    assert np.array_equal(before.cover, after.cover)


def test_handover_without_a_fade_is_over_at_once():
    handover, last = Handover(shown(0)), shown(200)
    handover.begin(last, np.zeros(SHAPE, np.float32), seconds=0.0, now=10.0)
    assert handover.shown(10.0) is last

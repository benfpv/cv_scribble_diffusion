"""Tests for how strokes and pictures appear on the screen. They hold for every style."""

from itertools import pairwise

import cv2
import numpy as np
import pytest
from PIL import Image

from cv_scribble_diffusion.config import AppConfig, InferenceConfig, RevealConfig, UIConfig
from cv_scribble_diffusion.ui import animator as animator_module
from cv_scribble_diffusion.ui.animator import Animator
from cv_scribble_diffusion.ui.reveal.styles import STYLES, style_after
from cv_scribble_diffusion.utils.strokes import widen

SIZE = (128, 128)
MIDDLE = (64, 64)
RED = (200, 0, 0)  # as RGB
SEED = 3  # the shapes of the paint


@pytest.fixture
def clock(monkeypatch):
    """Time as the animator sees it, moved by the test."""
    class Clock:
        now = 100.0

    monkeypatch.setattr(animator_module.time, "monotonic", lambda: Clock.now)
    return Clock


@pytest.fixture(params=STYLES)
def make_animator(request, clock):
    def make(size=SIZE, present_size=None, mask_dilate=48, **reveal) -> Animator:
        settings = {"style": request.param, "start_threshold": 0.0, **reveal}
        return Animator(AppConfig(
            inference=InferenceConfig(image_size=size, mask_dilate=mask_dilate),
            reveal=RevealConfig(**settings),
            ui=UIConfig(present_size=present_size)), np.random.default_rng(SEED))
    return make


def ink(*points, size=SIZE, radius=3):
    """A mask with a dot at each (x, y)."""
    mask = np.zeros(size[::-1], dtype=np.uint8)
    for point in points:
        cv2.circle(mask, point, radius, 150, -1)
    return mask


def start(animator, new=None, region=None, reach=48, varied=None):
    """Announce a cycle for *new* strokes, a mask of the whole picture, or without any.

    It can be a variation of all the strokes, *varied*.
    """
    if new is None:
        animator.generation_started(region, None, None, varied)
        return
    if region is not None:
        x1, y1, x2, y2 = region
        new = new[y1:y2, x1:x2]
    animator.generation_started(region, new, widen(new, reach), None)


def step(animator, number, total, value):
    animator.step_finished(number, total, lambda: np.full((16, 16, 3), value, dtype=np.uint8))


def picture(value, size=SIZE):
    colour = (value,) * 3 if isinstance(value, int) else value
    return Image.new("RGB", size, colour)


def is_grey(frame, value):
    return np.all(frame == value)


def watch(animator, clock, seconds, seen=None, rate=100):
    """Look at every frame for a while. Returns the last one."""
    for _ in range(round(seconds * rate)):
        clock.now += 1 / rate
        frame = animator.current_frame()
        if seen is not None:
            seen.append(frame.astype(int))
    return animator.current_frame()


def largest_jump(seen):
    return max(np.abs(after - before).max() for before, after in pairwise(seen))


# -- paint ------------------------------------------------------------------------

def test_ink_spreads_long_before_a_picture_is_there(make_animator, clock):
    animator = make_animator()
    animator.add_ink(ink(MIDDLE), RED, width=6)
    sizes = [np.count_nonzero(watch(animator, clock, 0.1).max(axis=2) > 10) for _ in range(6)]
    assert sizes == sorted(sizes)
    assert 0 < sizes[0] < sizes[2] < sizes[-1]
    blue, green, red = animator.current_frame()[MIDDLE]
    assert red > 80 > 10 > max(blue, green)


def test_paint_after_a_clear_is_like_the_first(make_animator, clock):
    """Nothing of what was there before comes back with it."""
    films = []
    for before in ((), ((30, 64), (100, 64))):
        animator = make_animator()
        for point in before:
            animator.add_ink(ink(point), RED, width=6)
        watch(animator, clock, 0.5)
        animator.picture_replaced(picture(0))
        clock.now = 200.0
        seen = []
        animator.add_ink(ink(MIDDLE), RED, width=6)
        watch(animator, clock, 1.0, seen)
        films.append(np.array(seen))
    assert np.array_equal(*films)


def test_ink_without_a_colour_spreads_too(make_animator, clock):
    animator = make_animator()
    animator.add_ink(ink(MIDDLE), None, width=6)
    colour = watch(animator, clock, 1.0)[MIDDLE].astype(int)
    assert colour.min() > 20
    assert colour.max() - colour.min() < 40  # nearly grey: it promises no colour


@pytest.mark.parametrize("reach", [12, 30])
def test_paint_stays_where_the_picture_may_change(make_animator, clock, reach):
    animator = make_animator(mask_dilate=reach)
    animator.add_ink(ink(MIDDLE), RED, width=40)
    frame = watch(animator, clock, 2.0)
    assert not frame[widen(ink(MIDDLE), reach + 4) == 0].any()  # 4 pixels are two cells
    assert frame.any()


def test_paint_only_hints_at_itself_on_a_picture(make_animator, clock):
    animator = make_animator()
    animator.picture_replaced(picture(120))
    animator.add_ink(ink(MIDDLE), RED, width=6)
    frame = watch(animator, clock, 1.0)
    assert 3 < np.abs(frame.astype(int) - 120).max() < 30


def test_small_dark_places_of_a_picture_stay_dark(make_animator, clock):
    """They belong to the picture; only where there is none does the paint show fully."""
    animator = make_animator()
    animator.picture_replaced(Image.fromarray(cv2.bitwise_not(ink(MIDDLE, radius=2) // 150 * 255))
                              .convert("RGB"))
    assert not animator.current_frame()[MIDDLE].any()
    animator.add_ink(ink(MIDDLE), RED, width=6)
    assert watch(animator, clock, 1.0)[MIDDLE].max() < 60


def test_paint_goes_away_once_its_picture_is_there(make_animator, clock):
    """Also where that picture is black."""
    animator = make_animator()
    animator.add_ink(ink(MIDDLE), RED, width=6)
    clock.now += 0.02
    start(animator, ink(MIDDLE))
    watch(animator, clock, 0.5)
    animator.picture_ready(picture(0), seconds=0.5)
    assert watch(animator, clock, 0.1).any()
    assert not watch(animator, clock, 3.0).any()


def test_paint_stays_for_ink_that_the_picture_does_not_know(make_animator, clock):
    animator = make_animator()
    animator.add_ink(ink((30, 64)), RED, width=6)
    start(animator, ink((30, 64)), reach=10)
    clock.now += 0.02
    animator.add_ink(ink((100, 64)), RED, width=6)
    watch(animator, clock, 0.5)
    animator.picture_ready(picture(0), seconds=0.5)
    assert watch(animator, clock, 3.0)[64, 100, 2] > 80


def test_paint_covers_the_same_share_of_a_picture_of_any_size(make_animator, clock):
    """A line that is twice as wide in a picture twice as large looks the same."""
    shares = []
    for scale in (1, 2):
        size = (512 * scale, 512 * scale)
        animator = make_animator(size, present_size=(256, 256), mask_dilate=96 * scale)
        middle = (256 * scale, 256 * scale)
        animator.add_ink(ink(middle, size=size, radius=2 * scale), RED, width=4 * scale)
        shares.append(np.count_nonzero(watch(animator, clock, 1.0).max(axis=2) > 10) / 256 ** 2)
    assert shares[0] == pytest.approx(shares[1], rel=0.1)


def test_paint_can_have_another_size_than_the_picture(make_animator, clock):
    animator = make_animator(size=(192, 128), present_size=(96, 160))
    animator.add_ink(ink((48, 96), size=(192, 128)), RED, width=6)
    frame = watch(animator, clock, 0.4)
    assert frame.shape == (160, 96, 3)
    ys, xs = np.nonzero(frame.max(axis=2) > 10)
    assert xs.min() < 24 < xs.max() < 50
    assert 120 - 48 * 1.25 - 5 < ys.min() < 120 < ys.max()


@pytest.mark.parametrize("wet", [False, True])
def test_nothing_is_worked_out_while_nothing_moves(make_animator, clock, monkeypatch, wet):
    """A slow computer needs the time for the models."""
    animator = make_animator()
    if wet:
        animator.add_ink(ink(MIDDLE), RED, width=6)
    frame = watch(animator, clock, 4.0)
    assert frame.any() == wet
    monkeypatch.setattr(animator, "_advance", None)
    clock.now += 1
    assert animator.current_frame() is frame


# -- another style ----------------------------------------------------------------

def _use_next_style(animator):
    animator.use_style(style_after(animator._cfg.style))


@pytest.mark.parametrize("seconds", [0.5, 4.0], ids=["spreading", "at rest"])
def test_wet_paint_fades_away_with_its_style(make_animator, clock, seconds):
    animator = make_animator()
    animator.add_ink(ink(MIDDLE), RED, width=6)
    seen = [watch(animator, clock, seconds).astype(int)]
    _use_next_style(animator)
    seen.append(animator.current_frame().astype(int))
    watch(animator, clock, 1.0, seen)
    assert seen[0].any() and not seen[-1].any()
    assert largest_jump(seen) < 20


def test_wet_paint_is_gone_at_once_without_fades(make_animator, clock):
    animator = make_animator(fade_seconds=0.0)
    animator.add_ink(ink(MIDDLE), RED, width=6)
    assert watch(animator, clock, 1.0).any()
    _use_next_style(animator)
    assert not animator.current_frame().any()


def test_new_ink_spreads_in_the_new_style(make_animator, clock):
    """Also while the paint of the old one still fades away."""
    animator = make_animator()
    animator.add_ink(ink((30, 64)), RED, width=6)
    watch(animator, clock, 0.5)
    _use_next_style(animator)
    wanted = STYLES[style_after(animator._cfg.style)]
    assert type(animator._paint) is wanted.paint
    animator.add_ink(ink((100, 64)), RED, width=6)
    frame = watch(animator, clock, 1.0)
    assert frame[64, 100, 2] > 80 and not frame[64, 30].any()


def test_picture_does_not_mind_another_style(make_animator, clock):
    """Neither one that is on its way nor one that is still fading in."""
    animator = make_animator()
    animator.add_ink(ink(MIDDLE), RED, width=6)
    clock.now += 0.02
    start(animator, ink(MIDDLE))
    _use_next_style(animator)
    animator.picture_ready(picture(200), seconds=0.9)
    animator.add_ink(ink((100, 64)), RED, width=6)
    seen = []
    watch(animator, clock, 0.3, seen)
    _use_next_style(animator)
    watch(animator, clock, 2.0, seen)
    assert is_grey(animator.current_frame(), 200)
    assert largest_jump(seen) < 40
    assert animator.wait_until_shown(0)


# -- previews -------------------------------------------------------------------

def test_preview_spreads_from_the_stroke(make_animator, clock):
    animator = make_animator()
    new = ink(MIDDLE)
    start(animator, new, reach=30)
    clock.now += 0.6
    step(animator, 0, 2, 200)
    sizes = [np.count_nonzero(watch(animator, clock, 0.1).max(axis=2) > 100) for _ in range(12)]
    assert sizes == sorted(sizes)
    assert sizes[4] < sizes[-1]
    frame = animator.current_frame()
    assert np.all(frame[MIDDLE] == 200)
    assert not frame[widen(new, 32) == 0].any()


def test_preview_hides_the_paint(make_animator, clock):
    """On a slow computer it is all there is for a while."""
    animator = make_animator()
    animator.add_ink(ink(MIDDLE), RED, width=6)
    start(animator, ink(MIDDLE))
    watch(animator, clock, 1.0)
    step(animator, 0, 9, 200)
    blue, green, red = watch(animator, clock, 2.5)[MIDDLE]
    assert min(blue, green, red) > 160


def test_preview_goes_on_from_where_the_last_one_is(make_animator, clock):
    """A new one must not throw it back, however little of the last one was shown."""
    animator = make_animator()
    start(animator, ink(MIDDLE))
    seen = []
    for number in range(6):
        clock.now += 0.2
        step(animator, number, 6, 200)
        watch(animator, clock, 0.2, seen)
    brightness = [frame.sum() for frame in seen]
    assert brightness == sorted(brightness)
    assert brightness[-1] > brightness[4]


def test_previews_in_quick_succession_reach_the_whole_area(make_animator, clock):
    """If each one set out from the stroke again, none would ever get far."""
    animator = make_animator()
    start(animator, ink(MIDDLE), reach=40)
    clock.now += 0.6
    for number in range(12):
        step(animator, number, 12, 200)
        frame = watch(animator, clock, 0.1)
    assert frame[64, 64 + 28].min() > 150


def test_early_previews_are_not_shown_or_even_decoded(make_animator, clock):
    animator = make_animator(start_threshold=0.5)
    start(animator, ink(MIDDLE))

    def decode():
        raise AssertionError("decoded for nothing")

    animator.step_finished(0, 4, decode)
    assert not watch(animator, clock, 1.0).any()


def test_quickest_picture_shows_no_grain(make_animator, clock):
    """What is there of it after the first of two steps would flash up and go again."""
    animator = make_animator(start_threshold=RevealConfig().start_threshold)
    start(animator, ink(MIDDLE))

    def decode():
        raise AssertionError("decoded for nothing")

    animator.step_finished(0, 2, decode)
    assert not watch(animator, clock, 0.5).any()
    step(animator, 1, 2, 200)
    assert np.all(watch(animator, clock, 1.5)[MIDDLE] == 200)


def test_first_preview_takes_as_long_as_all_the_steps_before_it(make_animator, clock):
    """Not only as long as the last of them, or it would pop up."""
    animator = make_animator(start_threshold=0.9)
    start(animator, ink(MIDDLE))
    for number in range(4):
        clock.now += 0.2
        step(animator, number, 4, 200)
    assert 0 < watch(animator, clock, 0.25)[MIDDLE].max() < 80
    assert np.all(watch(animator, clock, 0.6)[MIDDLE] == 200)


def test_refinement_shows_no_previews(make_animator, clock):
    """Where nothing is new, the picture so far is better than a preview."""
    animator = make_animator()
    animator.picture_replaced(picture(90))
    start(animator)
    step(animator, 0, 2, 200)
    assert is_grey(watch(animator, clock, 1.0), 90)
    assert animator.progress == 0.5


def test_preview_decoded_across_a_clear_is_not_shown(make_animator, clock):
    """A clear can come while a preview is being decoded."""
    animator = make_animator()
    start(animator, ink(MIDDLE))

    def decode():
        animator.picture_replaced(picture(0))
        return np.full((8, 8, 3), 200, dtype=np.uint8)

    animator.step_finished(0, 2, decode)
    assert not watch(animator, clock, 2.0).any()


def test_start_of_a_dropped_picture_after_a_clear_shows_nothing(make_animator, clock):
    """The engine may still announce a picture that a clear has just dropped."""
    animator = make_animator()
    animator.picture_replaced(picture(0))
    start(animator, ink(MIDDLE))
    assert not watch(animator, clock, 2.0).any()
    assert animator.wait_until_shown(timeout=0)

    start(animator, ink(MIDDLE))  # and the next one starts as usual
    step(animator, 1, 2, 200)
    assert watch(animator, clock, 2.0)[MIDDLE].all()


@pytest.mark.parametrize("size, present_size, region, shown", [
    ((64, 64), (128, 128), (16, 16, 48, 48), (32, 32, 96, 96)),
    ((96, 64), None, (16, 16, 56, 48), (16, 16, 56, 48)),
    ((96, 64), (48, 128), (16, 16, 56, 48), (8, 32, 28, 96)),
])
def test_crop_is_shown_in_its_place(make_animator, clock, size, present_size, region, shown):
    animator = make_animator(size, present_size)
    start(animator, ink((32, 32), size=size), region, reach=99)
    step(animator, 1, 2, 200)
    frame = watch(animator, clock, 2.0)
    x1, y1, x2, y2 = shown
    assert frame.shape[1::-1] == (present_size or size)
    assert np.all(frame[y1:y2, x1:x2].any(axis=2))
    frame = frame.copy()
    frame[y1:y2, x1:x2] = 0
    assert not frame.any()


# -- finished pictures ------------------------------------------------------------

@pytest.mark.parametrize("painted", [False, True])
@pytest.mark.parametrize("new", [False, True])
def test_fade_ends_exactly_on_the_picture(make_animator, clock, new, painted):
    """What is on the screen is then what is saved, also where paint was."""
    pixels = np.random.default_rng(1).integers(0, 256, (*SIZE, 3), dtype=np.uint8)
    animator = make_animator()
    if painted:
        animator.add_ink(ink(MIDDLE), RED, width=6)
    start(animator, ink(MIDDLE) if new else None)
    step(animator, 1, 2, 200)
    animator.picture_ready(Image.fromarray(pixels), seconds=1.0)
    assert not animator.wait_until_shown(timeout=0)

    watch(animator, clock, 0.5)
    assert not animator.wait_until_shown(timeout=0)

    frame = watch(animator, clock, 4.0)
    assert np.array_equal(frame, pixels[:, :, ::-1])
    assert animator.wait_until_shown(timeout=0)
    assert animator.progress == 1.0


def test_next_picture_ends_the_wait_for_the_fade(make_animator):
    animator = make_animator()
    start(animator, ink(MIDDLE))
    animator.picture_ready(picture(200), seconds=1.0)
    assert not animator.wait_until_shown(timeout=0)
    start(animator, ink(MIDDLE))
    assert animator.wait_until_shown(timeout=0)


@pytest.mark.parametrize("new", [False, True])
def test_without_a_fade_the_picture_is_there_at_once(make_animator, new):
    animator = make_animator(fade_seconds=0.0)
    start(animator, ink(MIDDLE) if new else None)
    animator.picture_ready(picture((255, 0, 0)), seconds=1.0)
    assert np.all(animator.current_frame() == (0, 0, 255))
    assert animator.wait_until_shown(timeout=0)
    assert animator.progress == 1.0


@pytest.mark.parametrize("seconds, fade", [(0.01, 0.15), (0.4, 0.4), (60.0, 0.9)])
def test_fade_takes_as_long_as_the_picture_took_within_limits(
        make_animator, clock, seconds, fade):
    """Or pictures that follow each other quickly would never be there completely."""
    animator = make_animator(fade_seconds=0.9)
    start(animator)
    animator.picture_ready(picture(200), seconds)
    clock.now += fade - 0.02
    animator.current_frame()
    assert not animator.wait_until_shown(timeout=0)
    clock.now += 0.04
    animator.current_frame()
    assert animator.wait_until_shown(timeout=0)


def test_picture_sets_out_from_the_paint(make_animator, clock):
    """Where paint is, the picture is there first, and farther away it follows."""
    animator = make_animator()
    animator.add_ink(ink(MIDDLE), RED, width=1)
    start(animator, ink(MIDDLE))
    watch(animator, clock, 1.0)
    animator.picture_ready(picture((0, 200, 0)), seconds=0.4)
    green = watch(animator, clock, 0.35)[:, :, 1]
    near, middle, far = (widen(ink(MIDDLE), reach) > 0 for reach in (10, 34, 44))
    assert green[near].mean() > green[far & ~middle].mean() + 60


def test_variation_grows_out_of_all_strokes(make_animator, clock):
    """It can look entirely different, so what is drawn changes first and the rest follows."""
    animator = make_animator(fade_seconds=0.9)
    animator.picture_replaced(picture(50))
    start(animator, varied=ink((10, 64), (40, 64)))
    animator.picture_ready(picture(200), seconds=4.0)
    row = watch(animator, clock, 0.8)[64, :, 0].astype(int)
    assert row[10] > 180 and row[40] > 180
    assert row[25] > 150 > row[80] > row[100] > row[127]
    assert row[127] < 55
    assert not animator.wait_until_shown(timeout=0)
    assert is_grey(watch(animator, clock, 1.1), 200)
    assert animator.wait_until_shown(timeout=0)


def test_variation_does_not_wait_for_places_that_stay_black(make_animator, clock):
    """Or a small drawing would change at once, and then nothing would happen for long."""
    def small(value):
        frame = np.zeros((128, 128, 3), np.uint8)
        frame[4:44, 4:44] = value
        return Image.fromarray(frame)

    animator = make_animator(fade_seconds=0.9)
    animator.picture_replaced(small(100))
    start(animator, varied=ink((10, 10)))
    animator.picture_ready(small(200), seconds=4.0)
    frame = watch(animator, clock, 0.8)[:, :, 0].astype(int)
    assert frame[10, 10] > 190
    assert frame[40, 40] < 110
    watch(animator, clock, 1.05)  # all is over after two fades, however large the canvas is
    assert animator.wait_until_shown(timeout=0)


@pytest.mark.parametrize("before, after", [(30, 128), (128, 30)])
def test_variation_reaches_the_farthest_change_last(make_animator, clock, before, after):
    """Whether something appears there or goes away."""
    def filled(side, value):
        frame = np.zeros((128, 128, 3), np.uint8)
        frame[:side, :side] = value
        return Image.fromarray(frame)

    animator = make_animator(fade_seconds=0.9)
    animator.picture_replaced(filled(before, 100))
    start(animator, varied=ink((5, 5)))
    animator.picture_ready(filled(after, 200), seconds=4.0)
    done = watch(animator, clock, 0.9)[:, :, 0].astype(int)
    changed = np.abs(done - (0 if before < after else 100))
    assert changed[45, 45] > 2 * changed[90, 90] > changed[120, 120]


def test_better_picture_takes_over_everywhere_at_the_same_time(make_animator, clock):
    animator = make_animator(fade_seconds=0.9)
    animator.picture_replaced(picture(50))
    start(animator, varied=ink(MIDDLE))
    start(animator)  # nothing of the variation is left
    animator.picture_ready(picture(200), seconds=4.0)
    frame = watch(animator, clock, 0.45)
    assert 100 < frame.min() == frame.max() < 150


def test_picture_leaves_no_ring_around_the_strokes(make_animator, clock):
    """A first picture can fill the whole canvas. Far away it must not be sooner than near."""
    animator = make_animator()
    animator.add_ink(ink(MIDDLE), RED, width=1)
    start(animator, ink(MIDDLE), reach=30)
    seen = []
    animator.picture_ready(picture((0, 200, 0)), seconds=0.9)
    watch(animator, clock, 2.0, seen)
    near, inside, outside = (widen(ink(MIDDLE), reach) > 0 for reach in (18, 28, 34))
    assert all(frame[inside & ~near][:, 1].mean() > frame[~outside][:, 1].mean() - 10
               for frame in seen)
    assert is_grey(seen[-1][:, :, 1], 200)


def test_paint_stays_until_the_picture_has_reached_it(make_animator, clock):
    """Or the canvas would get dark between the two."""
    animator = make_animator()
    animator.add_ink(ink(MIDDLE), RED, width=6)
    start(animator, ink(MIDDLE))
    painted = watch(animator, clock, 2.0)[:, :, 2].astype(int)
    seen = []
    animator.picture_ready(picture(200), seconds=0.9)
    watch(animator, clock, 3.0, seen)
    darkest = np.min([frame[:, :, 2] for frame in seen], axis=0)
    assert np.all(darkest > 0.7 * painted - 5)


def test_frames_never_jump(make_animator, clock):
    """From the first ink to the end of the last picture, in every combination of layers."""
    animator = make_animator()
    seen = [animator.current_frame().astype(int)]
    first, second = ink((40, 64)), ink((80, 64))
    animator.add_ink(first, RED, width=6)
    start(animator, first)
    watch(animator, clock, 0.4, seen)
    for number, value in enumerate((120, 200, 80)):
        step(animator, number, 3, value)
        watch(animator, clock, 0.4, seen)
    animator.add_ink(second, (0, 0, 250), width=6)  # close to the first, in another colour
    watch(animator, clock, 0.1, seen)
    animator.picture_ready(picture(150), seconds=1.0)
    watch(animator, clock, 0.4, seen)  # the fade is not over yet when
    start(animator, second)            # the next cycle starts
    watch(animator, clock, 0.4, seen)
    animator.picture_ready(picture(110), seconds=0.4)
    watch(animator, clock, 0.2, seen)
    start(animator)
    animator.picture_ready(picture(60), seconds=0.4)
    watch(animator, clock, 3.0, seen)
    # Paint appears within a tenth of a second or so, which is this much for a frame.
    assert largest_jump(seen) <= 32
    assert is_grey(seen[-1], 60)


# -- undo and clear -----------------------------------------------------------------

def test_replaced_picture_is_there_at_once_and_ends_every_animation(
        make_animator, clock, monkeypatch):
    animator = make_animator()
    animator.add_ink(ink(MIDDLE), RED, width=6)
    start(animator, ink(MIDDLE))
    step(animator, 0, 2, 200)
    animator.picture_ready(picture(250), seconds=1.0)

    animator.picture_replaced(picture(60))

    assert is_grey(animator.current_frame(), 60)
    assert animator.wait_until_shown(timeout=0)
    assert animator.progress == 0.0
    assert is_grey(watch(animator, clock, 3.0), 60)

    animator.picture_replaced(picture(90))
    monkeypatch.setattr(animator, "_advance", None)  # there is nothing to work out
    assert is_grey(animator.current_frame(), 90)


def test_undone_paint_does_not_come_back_with_new_ink(make_animator, clock):
    animator = make_animator()
    animator.add_ink(ink((24, 64)), RED, width=2)
    watch(animator, clock, 1.0)
    animator.picture_replaced(picture(0))
    animator.add_ink(ink((104, 64)), RED, width=2)
    frame = watch(animator, clock, 1.0)
    assert frame[:, 80:].any()
    assert not frame[:, :48].any()


def test_step_of_a_dropped_picture_shows_nothing(make_animator, clock):
    """The models finish a step that has begun, also after a clear."""
    animator = make_animator()
    start(animator, ink(MIDDLE))
    animator.picture_replaced(picture(0))
    step(animator, 1, 2, 200)
    assert not watch(animator, clock, 2.0).any()


def test_restored_picture_stays_until_another_covers_it(make_animator, clock):
    """After an undo, the next picture starts from it, not from black."""
    animator = make_animator()
    animator.picture_replaced(picture(120))
    start(animator, ink(MIDDLE), reach=30)
    assert is_grey(animator.current_frame(), 120)
    step(animator, 0, 2, 250)
    frame = watch(animator, clock, 2.0)
    assert np.all(frame[0] == 120)
    assert np.all(frame[MIDDLE] == 250)

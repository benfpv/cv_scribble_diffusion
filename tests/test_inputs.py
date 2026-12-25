"""Tests for the pure helpers that prepare one generation cycle."""

import numpy as np
import pytest
from PIL import Image

from conftest import painted
from cv_scribble_diffusion.config import InferenceConfig
from cv_scribble_diffusion.generation.areas import Band, Canvas
from cv_scribble_diffusion.generation.drawing import Areas, Drawing
from cv_scribble_diffusion.generation.inputs import (
    CanvasNoise,
    build_inpaint_inputs,
    crop_around,
    cut,
    new_strokes,
)
from cv_scribble_diffusion.utils.strokes import (
    resize_colours,
    resize_strokes,
    spread_colours,
    widen,
)

RED, BLUE = (210, 50, 40), (50, 100, 220)


def _mask(*boxes, size=(64, 64)):
    """A stroke mask with boxes (x1, y1, x2, y2) drawn on it."""
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        mask[y1:y2, x1:x2] = 150
    return mask


def _drawing(mask):
    height, width = mask.shape
    return Drawing.blank((width, height), "", 5).with_ink(mask)


def _build(drawing, region, size):
    return build_inpaint_inputs(drawing, Band(3).areas(drawing), region, size, reach=3)


def _crop(mask, pad=4, min_dim=16, area=None):
    area = np.zeros_like(mask) if area is None else area
    return crop_around(mask, area, InferenceConfig(crop_pad=pad, crop_min_dim=min_dim))


# -- crop decision ------------------------------------------------------------

def test_small_stroke_uses_a_crop():
    mask = _mask((240, 240, 272, 272), size=(512, 512))
    assert crop_around(mask, mask, InferenceConfig()) == (176, 176, 336, 336)


@pytest.mark.parametrize("boxes", [
    [(10, 10, 500, 500)],                       # one large stroke
    [(10, 10, 30, 30), (470, 470, 490, 490)],   # two far apart
])
def test_strokes_across_the_canvas_use_the_full_picture(boxes):
    mask = _mask(*boxes, size=(512, 512))
    assert crop_around(mask, mask, InferenceConfig()) is None


def test_crop_covers_all_that_is_painted():
    """An area can reach farther than the room around the strokes."""
    mask = _mask((200, 200, 210, 210), size=(512, 512))
    x1, y1, x2, y2 = _crop(mask, area=_mask((130, 205, 206, 300), size=(512, 512)))
    assert (x1, y1, x2, y2) == (128, 192, 216, 304)


def test_too_small_a_crop_uses_the_full_picture():
    mask = _mask((256, 256, 257, 257), size=(512, 512))
    assert _crop(mask, pad=0, min_dim=64) is None


def test_two_close_strokes_share_one_crop():
    mask = _mask((200, 200, 215, 215), (250, 250, 265, 265), size=(512, 512))
    x1, y1, x2, y2 = crop_around(mask, mask, InferenceConfig())
    assert x1 <= 200 - 64 and y1 <= 200 - 64
    assert x2 >= 265 + 64 and y2 >= 265 + 64


@pytest.mark.parametrize("start", range(0, 61))
def test_crop_covers_the_padded_stroke_wherever_it_is(start):
    """No strip of a stroke may be left out, least of all at the canvas edge."""
    end = start + 4
    x1, y1, x2, y2 = _crop(_mask((start, start, end, end)), min_dim=8)
    assert (x1, x2) == (y1, y2)
    assert 0 <= x1 <= max(0, start - 4)
    assert min(64, end + 4) <= x2 <= 64
    assert x1 % 8 == x2 % 8 == 0


def test_crop_of_a_wide_picture_stays_inside_it():
    x1, y1, x2, y2 = _crop(_mask((90, 26, 94, 30), size=(96, 32)), min_dim=8)
    assert x1 <= 86 and x2 == 96
    assert y1 <= 22 and y2 == 32


# -- strokes --------------------------------------------------------------------

@pytest.mark.parametrize("size", [(30, 30), (30, 64), (30, 100)])
@pytest.mark.parametrize("column", range(8))
def test_thin_lines_survive_shrinking(column, size):
    """Also when only one side shrinks, or the other one even grows."""
    shrunk = resize_strokes(_mask((column, 0, column + 1, 64)), size)
    assert shrunk.shape == size[::-1]
    assert np.all(np.any(shrunk, axis=1))


def test_resizing_strokes_keeps_their_value_and_empty_stays_empty():
    assert set(np.unique(resize_strokes(_mask((8, 8, 24, 24)), (32, 32)))) == {0, 150}
    assert not np.any(resize_strokes(_mask(), (32, 32)))


@pytest.mark.parametrize("size", [(64, 64), (30, 30), (100, 100), (30, 100)])
def test_colours_fit_the_strokes_at_every_size(size):
    """A thin line must neither lose its colour nor become dark."""
    ink = _mask((7, 0, 8, 64), (41, 0, 42, 64))
    drawing = _drawing(ink * 0).with_ink(_mask((7, 0, 8, 64)), RED).with_ink(_mask((41, 0, 42, 64)))
    strokes = resize_strokes(drawing.strokes, size) > 0
    colours = resize_colours(drawing.colours, size)
    left = np.zeros_like(strokes)
    left[:, :size[0] // 3] = True
    assert np.all(colours[strokes & left] == (*RED, 255))
    assert not colours[~(strokes & left)].any()


def test_every_place_gets_the_colour_of_the_closest_stroke():
    drawing = _drawing(_mask()).with_ink(_mask((10, 0, 12, 64)), RED).with_ink(
        _mask((30, 0, 32, 64)), BLUE).with_ink(_mask((50, 0, 52, 64)))
    spread = spread_colours(drawing.colours, drawing.strokes)
    assert np.all(spread[:, :20] == (*RED, 255))
    assert np.all(spread[:, 22:40] == (*BLUE, 255))
    assert np.all(spread[:, 43:, 3] == 0)  # the models choose there
    assert np.all(spread[:, 43:, :3] == BLUE)  # but nothing dark is next to a colour


def test_new_strokes_are_those_the_picture_was_not_made_from():
    old, both = _mask((5, 5, 9, 9)), _mask((5, 5, 9, 9), (20, 20, 24, 24))
    drawing = _drawing(old)
    drawing = painted(drawing, drawing.picture, Areas(old, old * 0)).with_ink(both - old)
    assert np.array_equal(new_strokes(drawing) > 0, (both - old) > 0)


def test_cut_takes_the_region_or_everything():
    mask = _mask((10, 20, 14, 28))
    assert np.all(cut(mask, (10, 20, 14, 28)) == 150)
    assert cut(mask, None) is mask


def test_widening_reaches_the_same_distance_in_every_direction():
    ys, xs = np.nonzero(widen(_mask((32, 32, 33, 33)), 10))
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (22, 42, 22, 42)
    assert np.all((xs - 32) ** 2 + (ys - 32) ** 2 <= 100)


def test_widening_by_nothing_keeps_the_strokes():
    mask = _mask((10, 10, 20, 20))
    assert np.array_equal(widen(mask, 0) > 0, mask > 0)


# -- pipeline inputs ----------------------------------------------------------

def _sizes(inputs):
    return {image.size
            for image in (inputs.init_image, inputs.inpaint_mask, inputs.control_image)}


def test_crop_is_generated_at_its_own_size():
    inputs = _build(_drawing(_mask((20, 20, 28, 28))), (16, 8, 40, 40), (32, 32))
    assert _sizes(inputs) == {(24, 32)} == {inputs.size}


@pytest.mark.parametrize("size", [(48, 48), (64, 64)])
def test_full_picture_is_generated_at_the_wanted_size(size):
    inputs = _build(_drawing(_mask((2, 2, 62, 62))), None, size)
    assert _sizes(inputs) == {size} == {inputs.size}


def test_control_image_is_white_where_strokes_are():
    mask = _mask((10, 10, 20, 20))
    mask[30, 30] = 1  # faint ink counts in full
    control = np.asarray(_build(_drawing(mask), None, (64, 64)).control_image)
    assert np.array_equal(control, np.repeat((mask > 0)[:, :, None] * np.uint8(255), 3, axis=2))


@pytest.mark.parametrize("region", [None, (16, 16, 40, 40)])
def test_picture_may_change_around_the_strokes_only(region):
    inputs = _build(_drawing(_mask((20, 20, 28, 28))), region, (32, 32))
    may_change = np.asarray(inputs.inpaint_mask)
    drawn = np.asarray(inputs.control_image)[:, :, 0]
    assert set(np.unique(may_change)) == {0, 255}
    assert np.all(may_change[drawn > 0] == 255)
    assert np.count_nonzero(may_change) > np.count_nonzero(drawn)


def test_thin_stroke_reaches_the_models_at_the_smallest_size():
    drawing = _drawing(_mask((5, 2, 6, 62), (58, 2, 59, 62)))
    control = np.asarray(_build(drawing, None, (32, 32)).control_image)
    assert control[16, 2, 0] == 255
    assert control[16, 29, 0] == 255


@pytest.mark.parametrize("region", [None, (0, 0, 64, 56)])
def test_models_see_all_strokes_but_change_only_the_unfinished_part(region):
    first = _drawing(_mask((8, 8, 12, 12)))
    everywhere = np.full((64, 64), 255, dtype=np.uint8)
    finished = painted(first, Image.new("RGB", (64, 64), "red"),
                       Areas(everywhere, everywhere * 0), finished=True)
    inputs = _build(finished.with_ink(_mask((40, 40, 44, 44))), region, (64, 64))
    control, may_change = np.asarray(inputs.control_image), np.asarray(inputs.inpaint_mask)
    assert control[10, 10].all() and control[42, 42].all()
    assert may_change[42, 42] and not may_change[10, 10]
    assert inputs.init_image.getpixel((10, 10)) == (255, 0, 0)


def _coloured():
    """A red dot, and a plain one beside it."""
    return _drawing(_mask((20, 20, 24, 24))).with_ink(_mask((20, 20, 24, 24)), RED).with_ink(
        _mask((30, 20, 34, 24)))


@pytest.mark.parametrize("region, place", [(None, (0, 0)), ((16, 8, 48, 40), (16, 8))])
def test_colours_reach_the_models_around_coloured_strokes_only(region, place):
    inputs = _build(_coloured(), region, (64, 64))
    x, y = place
    assert inputs.colours.size == inputs.size
    assert inputs.colours.getpixel((21 - x, 18 - y)) == (*RED, 255)
    assert inputs.colours.getpixel((32 - x, 22 - y))[3] == 0  # closer to the plain one
    assert inputs.colours.getpixel((21 - x, 28 - y))[3] == 0  # nothing is painted there


def test_colours_stay_near_their_strokes_when_more_is_painted():
    """Or one red dot would make the whole canvas red."""
    drawing = _coloured()
    inputs = build_inpaint_inputs(drawing, Canvas(3).areas(drawing), None, (64, 64), reach=3)
    assert np.asarray(inputs.inpaint_mask).all()
    assert inputs.colours.getpixel((21, 18)) == (*RED, 255)
    assert inputs.colours.getpixel((21, 28))[3] == 0


def test_colours_have_the_size_of_a_smaller_picture():
    inputs = _build(_coloured(), None, (32, 32))
    assert inputs.colours.size == (32, 32)
    assert inputs.colours.getpixel((11, 11)) == (*RED, 255)


def test_models_get_no_colours_unless_there_is_one_to_paint():
    assert _build(_drawing(_mask((20, 20, 24, 24))), None, (64, 64)).colours is None
    everywhere = np.full((64, 64), 255, dtype=np.uint8)
    drawing = _coloured()
    finished = painted(drawing, drawing.picture, Areas(everywhere, everywhere * 0),
                       finished=True)
    assert _build(finished.with_ink(_mask((50, 50, 54, 54))), None, (64, 64)).colours is None


@pytest.mark.parametrize("region, place", [(None, (0, 0)), ((0, 0, 48, 64), (0, 0))])
def test_models_do_not_see_what_was_erased(region, place):
    everywhere = np.full((64, 64), 255, dtype=np.uint8)
    drawing = _drawing(_mask((8, 8, 12, 12), (30, 30, 34, 34)))
    finished = painted(drawing, Image.new("RGB", (64, 64), "red"),
                       Areas(everywhere, everywhere * 0), finished=True)
    inputs = _build(finished.without(_mask((28, 28, 36, 36))), region, (64, 64))
    assert not np.asarray(inputs.control_image)[32, 32].any()
    assert inputs.init_image.getpixel((32, 32)) == (0, 0, 0)
    assert inputs.init_image.getpixel((10, 10)) == (255, 0, 0)
    assert finished.picture.getpixel((32, 32)) == (255, 0, 0)  # the history still holds it


# -- noise ------------------------------------------------------------------------

def _noise(region, size, seed=5):
    return CanvasNoise(seed, (512, 384), region).values(4, size)


def test_place_on_the_canvas_keeps_its_noise():
    """Whichever part is generated, or a better picture would show something else."""
    whole = _noise((0, 0, 512, 384), (512, 384))
    assert (whole.shape, whole.dtype) == ((4, 48, 64), np.float32)
    part = _noise((64, 80, 320, 384), (256, 304))
    assert np.array_equal(part, whole[:, 10:48, 8:40])


@pytest.mark.parametrize("size", [(256, 192), (360, 272), (504, 376)])
def test_smaller_picture_has_noise_from_the_same_places(size):
    whole, small = _noise((0, 0, 512, 384), (512, 384)), _noise((0, 0, 512, 384), size)
    columns, rows = size[0] // 8, size[1] // 8
    assert small.shape == (4, rows, columns)
    for x, y in ((0, 0), (columns // 2, rows // 3), (columns - 1, rows - 1)):
        assert np.array_equal(small[:, y, x], whole[:, y * 48 // rows, x * 64 // columns])
    assert 0.9 < small.std() < 1.1  # as strong as the models expect it


def test_every_seed_has_its_own_noise():
    everything = (0, 0, 512, 384), (512, 384)
    assert np.array_equal(_noise(*everything), _noise(*everything))
    assert not np.any(_noise(*everything) == _noise(*everything, seed=6))

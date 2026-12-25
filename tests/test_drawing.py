"""Tests for the drawing and for the brush that adds to it."""

import numpy as np
import pytest
from PIL import Image

from conftest import painted
from cv_scribble_diffusion.config import AppConfig, InferenceConfig, UIConfig
from cv_scribble_diffusion.generation.areas import Band
from cv_scribble_diffusion.generation.drawing import Areas, Drawing, Quality
from cv_scribble_diffusion.ui.brush import Brush
from cv_scribble_diffusion.ui.palette import ERASER

RED, GREEN = (255, 0, 0), (0, 255, 0)


def make_brush(size=(512, 512), **ui) -> Brush:
    return Brush(AppConfig(inference=InferenceConfig(image_size=size), ui=UIConfig(**ui)))


# -- drawing ------------------------------------------------------------------

def blank(size=(64, 64)) -> Drawing:
    return Drawing.blank(size, "a lake", 7)


def dot(x, y, size=(64, 64)):
    ink = np.zeros(size[::-1], dtype=np.uint8)
    ink[y, x] = 150
    return ink


def paint(drawing, colour, finished=False, region=None, area=None):
    size = drawing.base.size if region is None else (region[2] - region[0], region[3] - region[1])
    if area is None:
        area = np.full(drawing.strokes.shape, 255, dtype=np.uint8)
    return painted(drawing, Image.new("RGB", size, colour), Areas(area, np.zeros_like(area)),
                   region, finished=finished)


def areas_of(drawing, reach=8):
    return Band(reach).areas(drawing)


def test_blank_drawing_has_the_wanted_size():
    drawing = blank((64, 32))
    assert drawing.strokes.shape == (32, 64)
    assert drawing.picture.size == (64, 32)
    assert not drawing.has_strokes


def test_ink_makes_a_new_drawing_and_stays_at_full_strength():
    before = blank((8, 8))
    ink = np.full((8, 8), 150, dtype=np.uint8)
    drawing = before.with_ink(ink).with_ink(ink)
    assert np.all(drawing.strokes == 255)
    assert not before.has_strokes  # the history may still hold it


def test_what_is_outside_of_the_area_stays_exactly_as_it_was():
    before = paint(blank((512, 512)).with_ink(dot(9, 9, (512, 512))), RED, finished=True)
    drawing = before.with_ink(dot(130, 216, (512, 512)))
    area = np.zeros((512, 512), dtype=np.uint8)
    area[200:300, 100:180] = 255
    area[250:300, 100:140] = 0  # an inner corner, into which a blurred edge would reach

    after = paint(drawing, GREEN, region=(64, 160, 256, 352), area=area)

    picture = np.asarray(after.picture)
    assert np.all(picture[area == 0] == RED)
    assert np.all(picture[212:238, 112:168] == GREEN)
    assert 0 < picture[202, 140, 1] < 255  # the edge is soft
    assert np.all(np.asarray(before.picture) == RED)  # others may still be reading it


@pytest.mark.parametrize("width", [1, 2, 5, 30])
def test_narrow_area_shows_as_well(width):
    """With a small mask_dilate it is hardly wider than the strokes."""
    area = np.zeros((64, 64), dtype=np.uint8)
    area[20:20 + width] = 255
    picture = np.asarray(paint(blank(), RED, area=area).picture)
    assert np.all(picture[20 + width // 2] == RED)


def test_area_at_the_edge_of_the_canvas_is_taken_over_completely():
    assert np.all(np.asarray(paint(blank(), RED).picture) == RED)


def test_smaller_result_is_enlarged():
    everywhere = np.full((64, 64), 255, dtype=np.uint8)
    drawing = painted(blank(), Image.new("RGB", (32, 32), RED), Areas(everywhere, everywhere * 0),
                      quality=Quality(2, False))
    assert drawing.picture.size == (64, 64)


def test_stroke_leaves_a_finished_picture_alone():
    finished = paint(blank().with_ink(dot(10, 10)), RED, finished=True)
    drawing = finished.with_ink(dot(40, 40))
    assert drawing.base is finished.picture
    assert drawing.unfinished[40, 40] and not drawing.unfinished[10, 10]
    assert drawing.strokes[40, 40] and drawing.strokes[10, 10]


def test_stroke_on_an_unfinished_picture_is_painted_together_with_it():
    unfinished = paint(blank().with_ink(dot(10, 10)), RED)
    drawing = unfinished.with_ink(dot(40, 40))
    assert not np.any(np.asarray(drawing.base))
    assert drawing.unfinished[40, 40] and drawing.unfinished[10, 10]
    assert drawing.picture is unfinished.picture  # shown until there is a new one


def test_drawing_over_a_stroke_again_and_again_counts_as_new():
    drawing = blank()
    for _ in range(4):
        drawing = paint(drawing.with_ink(dot(10, 10)), RED, finished=True)
    assert drawing.with_ink(dot(10, 10)).unfinished[10, 10]


@pytest.mark.parametrize("change, seed, prompt", [
    (lambda drawing: drawing.with_seed(8), 8, "a lake"),
    (lambda drawing: drawing.with_prompt("a forest"), 7, "a forest"),
])
def test_another_seed_or_prompt_paints_everything_again(change, seed, prompt):
    finished = paint(blank().with_ink(dot(10, 10)), RED, finished=True)
    drawing = change(finished)
    assert (drawing.seed, drawing.prompt) == (seed, prompt)
    assert not np.any(np.asarray(drawing.base))
    assert np.array_equal(drawing.unfinished, finished.strokes)
    assert drawing.quality is None and not drawing.finished
    assert drawing.picture is finished.picture


# -- colours --------------------------------------------------------------------

def test_stroke_has_its_colour_and_the_latest_one_wins():
    before = blank().with_ink(dot(10, 10), RED)
    drawing = before.with_ink(dot(20, 10))
    assert tuple(drawing.colours[10, 10]) == (*RED, 255)
    assert not drawing.colours[10, 20].any()
    assert tuple(drawing.with_ink(dot(10, 10), GREEN).colours[10, 10]) == (*GREEN, 255)
    assert not drawing.with_ink(dot(10, 10)).colours.any()
    assert tuple(before.colours[10, 10]) == (*RED, 255)  # the history may still hold it


def test_another_colour_over_a_finished_stroke_is_painted():
    finished = paint(blank().with_ink(dot(10, 10), RED), RED, finished=True)
    assert areas_of(finished.with_ink(dot(10, 10), GREEN)).painted[10, 10]


@pytest.mark.parametrize("change", [
    lambda drawing: drawing.with_seed(8), lambda drawing: drawing.with_prompt("a forest")])
def test_colours_stay_when_everything_is_painted_again(change):
    drawing = blank().with_ink(dot(10, 10), RED)
    assert np.array_equal(change(drawing).colours, drawing.colours)


# -- erasing --------------------------------------------------------------------

def box(x1, y1, x2, y2, size=(64, 64)):
    mask = np.zeros(size[::-1], dtype=np.uint8)
    mask[y1:y2, x1:x2] = 150
    return mask


def three_dots():
    """A finished red picture of dots, of which the last two are close to each other."""
    ink = dot(6, 32) + dot(40, 32) + dot(50, 32)
    drawing = blank().with_ink(ink, GREEN)
    return paint(drawing, RED, finished=True, area=areas_of(drawing).painted)


def test_erased_stroke_is_gone_with_its_colour():
    before = three_dots()
    drawing = before.without(box(45, 25, 55, 40))
    assert not drawing.strokes[32, 50] and not drawing.colours[32, 50].any()
    assert drawing.strokes[32, 40] and tuple(drawing.colours[32, 40]) == (*GREEN, 255)
    assert before.strokes[32, 50]  # the history may still hold it
    assert drawing.quality is None and not drawing.finished


def test_erasing_where_nothing_is_changes_nothing():
    drawing = three_dots()
    assert drawing.without(box(20, 0, 30, 64)) is drawing


def test_picture_around_an_erased_stroke_goes_too_and_the_rest_stays():
    before = three_dots()
    drawing = before.without(box(45, 25, 55, 40))
    areas = areas_of(drawing)
    assert areas.emptied[32, 56] and not areas.painted[32, 56]
    assert areas.painted[32, 44] and not areas.emptied[32, 44]  # close to the one that is left

    after = np.asarray(painted(drawing, Image.new("RGB", (64, 64), GREEN), areas).picture)

    assert not after[32, 51:].any()
    assert after[32, 45, 1] > 50  # it fades out towards what is empty
    assert np.array_equal(after[:, :30], np.asarray(before.picture)[:, :30])
    assert np.asarray(before.picture)[32, 6, 0] == 255


def test_what_was_erased_outside_of_the_painted_region_goes_as_well():
    drawing = three_dots().without(box(0, 25, 12, 40))
    after = painted(drawing, Image.new("RGB", (32, 64), GREEN), areas_of(drawing),
                    region=(32, 0, 64, 64))
    assert not np.asarray(after.picture)[:, :16].any()


def test_every_better_picture_leaves_out_what_was_erased():
    """And so does one after another stroke, as long as none of them is finished."""
    drawing = three_dots().without(box(45, 25, 55, 40))
    for change in (lambda same: same, lambda same: same.with_ink(dot(20, 10))):
        drawing = change(paint(drawing, GREEN))
        assert areas_of(drawing).emptied[32, 56]
    finished = paint(drawing, GREEN, finished=True)
    assert not areas_of(finished.with_ink(dot(20, 50))).emptied.any()


def test_what_was_erased_before_stays_gone_when_more_is_erased():
    drawing = three_dots().without(box(45, 25, 55, 40)).without(box(0, 25, 12, 40))
    assert areas_of(drawing).emptied[32, 56] and areas_of(drawing).emptied[32, 6]


def test_nothing_is_left_to_erase_once_everything_is_painted_again():
    drawing = three_dots().without(box(45, 25, 55, 40))
    assert drawing.erased.any()
    assert not drawing.with_seed(8).erased.any() and not drawing.with_prompt("a").erased.any()


def test_finished_stroke_that_was_drawn_over_is_still_erased():
    """The base shows it, whatever was drawn on top of it since."""
    drawing = three_dots().with_ink(dot(50, 32)).without(box(45, 25, 55, 40))
    assert drawing.erased[32, 50]
    assert areas_of(drawing).emptied[32, 56]


def test_stroke_that_was_never_finished_leaves_nothing_to_erase():
    drawing = three_dots().with_ink(dot(20, 10)).without(box(15, 5, 25, 15))
    assert not drawing.erased.any() and not drawing.unfinished.any()
    assert not drawing.needs_painting
    assert np.array_equal(drawing.strokes, three_dots().strokes)


@pytest.mark.parametrize("edit", [
    lambda drawing: drawing.with_ink(dot(20, 10)),
    lambda drawing: drawing.without(box(45, 25, 55, 40)),
    lambda drawing: drawing.with_ink(dot(50, 32)).without(box(45, 25, 55, 40)),
    lambda drawing: drawing.with_prompt("another prompt"),
    lambda drawing: drawing.with_seed(5),
], ids=["stroke", "erased", "drawn over and erased", "prompt", "seed"])
def test_any_other_edit_has_to_be_painted(edit):
    assert edit(three_dots()).needs_painting


def test_stroke_where_another_was_erased_is_painted_and_new():
    drawing = three_dots().without(box(45, 25, 55, 40)).with_ink(dot(50, 32))
    areas = areas_of(drawing)
    assert areas.painted[32, 56] and not areas.emptied.any()
    assert not drawing.generated_strokes[32, 50] and drawing.generated_strokes[32, 40]


@pytest.mark.parametrize("wrong", [np.zeros((9, 9), np.uint8), np.zeros((64, 64), np.float32)])
def test_eraser_of_another_shape_is_refused(wrong):
    with pytest.raises(ValueError, match="uint8 array of shape"):
        blank().without(wrong)


def test_eraser_is_wider_than_the_brush():
    brush = make_brush(brush_thickness=2)
    brush.begin(100, 100)
    drawn = np.count_nonzero(brush.take_ink())
    brush.tool = ERASER
    brush.begin(100, 100)
    rubbed = brush.take_ink()
    assert np.count_nonzero(rubbed) > 20 * drawn
    assert np.ptp(np.nonzero(rubbed)[0]) // 2 == brush.radius
    assert brush.dot_radius == 1  # the size of the brush stays what it was


# -- strokes of the brush -------------------------------------------------------

def test_dot_is_there_at_once_and_as_wide_as_a_line():
    brush = make_brush(brush_thickness=10)
    brush.begin(100, 100)
    ys, xs = np.nonzero(brush.stroke)
    assert np.ptp(xs) + 1 >= 14 and np.ptp(ys) + 1 >= 14
    assert np.array_equal(brush.take_ink(), brush.stroke)


def test_ink_is_taken_once():
    brush = make_brush()
    assert brush.take_ink() is None
    brush.begin(40, 40)
    first = brush.take_ink()
    assert brush.take_ink() is None
    brush.move(90, 40)
    second = brush.take_ink()
    assert not np.any((first > 0) & (second > 0))
    assert np.all((first > 0)[40, 40:91] | (second > 0)[40, 40:91])


def test_moving_without_a_stroke_draws_nothing():
    brush = make_brush()
    brush.move(100, 100)
    assert brush.take_ink() is None


def test_dropped_stroke_is_gone():
    brush = make_brush()
    brush.begin(40, 40)
    brush.drop()
    assert not brush.drawing
    assert not brush.stroke.any()
    assert brush.take_ink() is None


def test_line_to_a_point_outside_goes_on_to_the_edge():
    """Pulled to the nearest point on the canvas, it would end at another height."""
    brush = make_brush(size=(64, 64))
    brush.begin(32, 32)
    brush.move(96, 64)
    ink = brush.take_ink()
    assert ink[48, 63]
    assert not ink[60:].any()


def test_thin_line_is_kept_on_a_smaller_picture():
    """The display can be larger than the picture; a thin line must not vanish."""
    brush = make_brush(size=(64, 64), present_size=(128, 128), brush_thickness=1)
    for x in range(41, 49):
        brush.begin(x, 10)
        brush.move(x, 100)
        ink = brush.take_ink()
        assert ink.shape == (64, 64)
        assert np.all(np.any(ink[5:51], axis=1))


# -- brush size -----------------------------------------------------------------

@pytest.mark.parametrize("wanted, kept", [(-10, 4), (8, 8), (999, 12)])
def test_brush_stays_within_its_limits(wanted, kept):
    limits = dict(min_brush_thickness=4, max_brush_thickness=12)
    assert make_brush(brush_thickness=wanted, **limits).size == kept
    brush = make_brush(brush_thickness=6, **limits)
    brush.size = wanted
    assert brush.size == kept


@pytest.mark.parametrize("size, radius", [(1, 0), (9, 6), (10, 7)])
def test_dot_radius_follows_the_line_width(size, radius):
    assert make_brush(brush_thickness=size).dot_radius == radius

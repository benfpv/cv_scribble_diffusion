"""Tests for the kinds of areas: where the models paint, and how much of that shows."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from PIL import Image

from conftest import MockPipeline, small_config, wait_until
from cv_scribble_diffusion.config import InferenceConfig
from cv_scribble_diffusion.generation.areas import KINDS, Band, Canvas, Outlines
from cv_scribble_diffusion.generation.drawing import Drawing, Quality
from cv_scribble_diffusion.generation.engine import Engine
from cv_scribble_diffusion.generation.interfaces import EngineView, PictureTooLargeError
from cv_scribble_diffusion.generation.outlines import cut_out
from cv_scribble_diffusion.generation.state import Phase
from cv_scribble_diffusion.generation.storage import load_drawing, save_drawing
from cv_scribble_diffusion.utils.strokes import distance_from, widen

SIDE = 320
REACH = 40
RED, GREEN, BLUE, SKY = (220, 40, 30), (40, 170, 60), (40, 60, 200), (150, 190, 230)
LEFT, RIGHT = (90, 160), (240, 160)
QUICK, GOOD, BEST = Quality(2, False), Quality(6, True), Quality(10, True)


def ring(middle, radius=20, width=4):
    """A stroke around *middle*."""
    ink = np.zeros((SIDE, SIDE), dtype=np.uint8)
    cv2.circle(ink, middle, radius, 150, width)
    return ink


def disc(middle, radius):
    """Everything up to *radius* from *middle*, as a mask of booleans."""
    ys, xs = np.mgrid[:SIDE, :SIDE]
    return np.hypot(xs - middle[0], ys - middle[1]) <= radius


def picture_of(*things, background=SKY):
    """What the models could paint: discs of (middle, radius, colour), with a little noise."""
    picture = np.full((SIDE, SIDE, 3), background, dtype=np.float32)
    for middle, radius, colour in things:
        picture[disc(middle, radius)] = colour
    picture += np.random.default_rng(1).normal(0, 4, picture.shape)
    return Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8))


def blank():
    return Drawing.blank((SIDE, SIDE), "", 1)


def paint(kind, drawing, result, quality=GOOD, finished=False):
    """What the worker does after the models have painted *result*."""
    areas = kind.areas(drawing)
    if not quality.full_size:
        areas = kind.areas_at_first(drawing, areas)
    scene = drawing.scene_with(result, None, areas)
    return drawing.painted(scene, kind.cover(drawing, np.asarray(scene), areas), quality, finished)


def shown(drawing):
    return np.asarray(drawing.picture).any(axis=2)


def share_of(wanted, mask):
    """How much of *wanted* is in *mask*."""
    return np.count_nonzero(wanted & mask) / np.count_nonzero(wanted)


# -- all kinds ------------------------------------------------------------------

def test_every_kind_can_be_chosen_and_nothing_else():
    """The settings list the names themselves, because they know nothing of the engine."""
    with pytest.raises(ValueError) as error:
        InferenceConfig(area="no such name")
    assert str(error.value) == f"area must be one of {tuple(KINDS)}"
    for name in KINDS:
        InferenceConfig(area=name)


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize("reach", [0, 1, REACH])
def test_every_stroke_reaches_the_picture(name, reach):
    """Also a thin one that ends in the open and that the picture has nothing for."""
    line = np.zeros((SIDE, SIDE), dtype=np.uint8)
    cv2.polylines(line, [np.array([(20, 30), (150, 80), (90, 200), (300, 310)])], False, 150, 1)
    drawing = paint(KINDS[name](reach), blank().with_ink(line), picture_of((LEFT, 50, RED)))
    assert np.all(drawing.cover[line > 0] == 255)
    if reach > 0:
        assert np.all(shown(drawing)[line > 0])


@pytest.mark.parametrize("name", KINDS)
def test_finished_picture_only_changes_around_a_new_stroke(name):
    kind = KINDS[name](REACH)
    before = paint(kind, blank().with_ink(ring(LEFT)), picture_of((LEFT, 40, RED)), BEST, True)
    drawing = before.with_ink(ring(RIGHT))
    for quality in (QUICK, GOOD, BEST):
        drawing = paint(kind, drawing, picture_of((RIGHT, 40, GREEN), background=BLUE), quality)
    far = ~disc(RIGHT, 22 + 2 * REACH + 2)
    assert np.array_equal(np.asarray(drawing.picture)[far], np.asarray(before.picture)[far])
    assert np.asarray(drawing.picture)[RIGHT[1], RIGHT[0], 1] > 120


@pytest.mark.parametrize("name", KINDS)
def test_what_was_erased_is_gone_and_the_rest_stays(name):
    kind = KINDS[name](REACH)
    before = paint(kind, blank().with_ink(ring(LEFT) + ring(RIGHT)),
                   picture_of((LEFT, 40, RED), (RIGHT, 40, GREEN)), BEST, True)
    drawing = before.without(ring(RIGHT, width=9))
    for quality in (QUICK, GOOD):
        drawing = paint(kind, drawing, picture_of((LEFT, 40, RED)), quality)
    after = np.asarray(drawing.picture).astype(int)
    for picture in (after, np.asarray(drawing.scene).astype(int)):  # nor is it hidden there
        green = picture[:, :, 1] > picture[:, :, 2] + 60
        assert not green[disc(RIGHT, 60)].any()
    assert shown(drawing)[disc(RIGHT, 60)].all() if name == "canvas" else \
        not shown(drawing)[disc(RIGHT, 60)].any()
    near = disc(LEFT, 60)
    assert np.array_equal(after[near], np.asarray(before.picture)[near])


@pytest.mark.parametrize("name, whole", [("band", False), ("outlines", False), ("canvas", True)])
def test_picture_that_is_not_ready_shows_where_it_answers_the_strokes(name, whole):
    """Outlines are not known by then, and a scene that shrinks to them would be a jump."""
    kind, drawing = KINDS[name](REACH), blank().with_ink(ring(LEFT))
    band = Band(REACH).areas(drawing).painted
    first = kind.answer(drawing, drawing.strokes)
    assert first.all() if whole else np.array_equal(first, band)
    later = paint(kind, drawing, picture_of()).with_ink(ring(RIGHT))
    assert not kind.answer(later, ring(RIGHT))[LEFT[1], LEFT[0]]


@pytest.mark.parametrize("name", ["band", "canvas"])
def test_another_picture_has_the_shape_of_the_setting_whatever_it_had_before(name):
    drawing = paint(Outlines(REACH), blank().with_ink(ring(LEFT)), picture_of((LEFT, 40, RED)),
                    BEST, True)
    kind, sky = KINDS[name](REACH), picture_of()
    again = paint(kind, drawing.with_ink(ring(RIGHT)).with_seed(2), sky)
    fresh = paint(kind, blank().with_ink(ring(LEFT) + ring(RIGHT)), sky)
    assert np.array_equal(np.asarray(again.picture), np.asarray(fresh.picture))


# -- thin lines -----------------------------------------------------------------

def line(*points, width=1):
    """A stroke along *points*."""
    ink = np.zeros((SIDE, SIDE), dtype=np.uint8)
    cv2.polylines(ink, [np.array(points)], False, 150, width)
    return ink


def farthest(area, ink):
    """How many pixels *area* goes away from *ink*."""
    return distance_from(ink)[area > 0].max()


def finished_with(name, ink, reach=REACH):
    """A kind, and a drawing of *ink* that shows a finished picture everywhere near it."""
    kind = KINDS[name](reach)
    everywhere = picture_of((LEFT, 2 * SIDE, RED))
    return kind, paint(kind, blank().with_ink(ink), everywhere, BEST, True)


FULL = line(*((x, y) for x in range(0, SIDE, 40) for y in (0, SIDE - 1)), width=3)
MIDDLE = line((100, 160), (220, 160))


@pytest.mark.parametrize("name", KINDS)
def test_thin_line_only_changes_what_is_close_to_it(name):
    """And a wide one as much as ever, with nothing in between that jumps."""
    kind, finished = finished_with(name, FULL)
    reaches = []
    for width in (1, 2, 3, 4, 5, 6, 25):
        ink = line((100, 160), (220, 160), width=width)
        drawing = finished.with_ink(ink)
        reaches.append(farthest(kind.areas(drawing).painted, ink))
        assert np.array_equal(kind.answer(drawing, ink), kind.areas(drawing).painted)
    assert reaches[0] < REACH / 2
    assert reaches == sorted(reaches)
    assert np.diff(reaches).max() < REACH / 3
    assert reaches[-1] == REACH


@pytest.mark.parametrize("name", KINDS)
def test_wide_stroke_beside_a_thin_line_does_not_widen_it(name):
    kind, finished = finished_with(name, FULL)
    thin, wide = line((20, 60), (300, 60)), line((60, 260), (260, 260), width=25)
    area = kind.areas(finished.with_ink(thin + wide)).painted
    assert farthest(np.where(np.arange(SIDE)[:, None] < 130, area, 0), thin) < REACH / 2
    assert area[260 - 12 - REACH + 2, 160]


@pytest.mark.parametrize("name", ["band", "outlines"])
def test_thin_line_gets_all_the_room_where_nothing_is_yet(name):
    """The models need it to make something of the line, and nothing can be lost there."""
    drawing = blank().with_ink(MIDDLE)
    kind, finished = finished_with(name, line((5, 5), (5, 6)))
    assert KINDS[name](REACH).areas(drawing).painted[160 - REACH + 1, 160]
    beside = kind.areas(finished.with_ink(MIDDLE)).painted
    assert beside[160 - REACH + 1, 160] or finished.base_cover[160 - REACH + 1, 160]


def test_thin_line_partly_beside_something_finished_has_room_on_the_other_side():
    kind, finished = finished_with("band", line((160, 20), (160, 300)))
    ink = line((210, 20), (210, 300))
    area = kind.areas(finished.with_ink(ink)).painted
    assert area[160, 210 + REACH - 1]
    assert not area[160, 210 - REACH + 5]


@pytest.mark.parametrize("ink", [
    line((130, 130), (190, 130), (190, 190), (130, 190), (130, 130)),
    line((130, 210), (130, 130), (190, 130), (190, 210)),
], ids=["closed", "open below"])
@pytest.mark.parametrize("name", KINDS)
def test_what_thin_lines_go_around_is_painted_with_them(name, ink):
    """A window or a door would else have something old in its middle."""
    kind, finished = finished_with(name, FULL)
    area = kind.areas(finished.with_ink(ink)).painted
    assert area[130:190, 130:190].all()
    assert not area[130 - REACH + 5, 160]


def test_separate_thin_lines_leave_what_is_between_them():
    kind, finished = finished_with("canvas", FULL)
    two = line((100, 130), (220, 130)) + line((100, 190), (220, 190))
    assert not kind.areas(finished.with_ink(two)).painted[160, 160]


def test_thin_lines_inside_an_empty_outline_get_all_the_room():
    """Eyes in the outline of a face: the face is not finished before it has them."""
    face, eye = ring((160, 160), 100, 2), ring((130, 140), 8, 1)
    kind, finished = finished_with("band", face)
    assert not shown(finished)[160, 160]
    drawing = finished.with_ink(eye)
    assert np.array_equal(kind.areas(drawing).painted, widen(eye, REACH))
    # Once there is something, what comes next is a detail of it.
    filled = paint(kind, finished.with_ink(line((100, 160), (220, 160), width=40)),
                   picture_of(), BEST, True)
    assert farthest(kind.areas(filled.with_ink(eye)).painted, eye) < REACH / 2


def test_line_outside_of_an_empty_outline_leaves_the_outline_alone():
    kind, finished = finished_with("band", ring((130, 160), 100, 2))
    beside = line((250, 100), (250, 220))
    area = kind.areas(finished.with_ink(beside)).painted
    assert not area[160, 250 - REACH + 5]


@pytest.mark.parametrize("name", KINDS)
def test_unfinished_strokes_that_cross_are_not_finished(name):
    """Where they do, the ink is stronger than that of each of them."""
    kind, across = KINDS[name](REACH), line((160, 100), (160, 220))
    crossing = blank().with_ink(MIDDLE).with_ink(across).with_ink(MIDDLE)
    assert not crossing.finished_strokes.any()
    assert np.array_equal(kind.areas(crossing).painted,
                          kind.areas(blank().with_ink(cv2.max(MIDDLE, across))).painted)
    finished = paint(kind, crossing, picture_of(), BEST, True).with_ink(ring(LEFT))
    assert np.count_nonzero(finished.finished_strokes) > 200


def test_hatching_of_many_lines_is_as_wide_as_each_of_them():
    """Lines too small to go around anything are not looked at one by one."""
    kind, finished = finished_with("canvas", FULL)
    hatching = np.zeros((SIDE, SIDE), dtype=np.uint8)
    for x in range(60, 260, 8):
        cv2.line(hatching, (x, 150), (x + 12, 165), 150, 1)
    area = kind.areas(finished.with_ink(hatching)).painted
    assert area[hatching > 0].all()
    assert farthest(area, hatching) < REACH / 2
    small = line((150, 150), (150, 162), (162, 162))
    assert kind.areas(finished.with_ink(small)).painted[150:162, 150:162].all()


# -- the quickest picture ----------------------------------------------------------

FACE, EYE = ring((160, 160), 100, 2), ring((160, 90), 6, 1)  # the eye is close to the outline


@pytest.mark.parametrize("name", KINDS)
def test_quickest_picture_leaves_what_is_finished(name):
    """It is rough, so sharp parts only make room for a better one."""
    kind, finished = finished_with(name, FACE)
    drawing = finished.with_ink(EYE)
    quick = paint(kind, drawing, picture_of(background=BLUE), QUICK)
    good = paint(kind, quick, picture_of(background=BLUE), GOOD)

    before, first, then = (np.asarray(one.picture).astype(int) for one in (finished, quick, good))
    beside = disc((160, 60), 6)  # part of the band around the outline, and near the eye
    assert np.array_equal(first[beside], before[beside])
    assert first[90, 160, 2] > first[90, 160, 0]  # the eye itself is answered at once
    if name == "band":
        assert np.all(then[beside][:, 2] > then[beside][:, 0])


@pytest.mark.parametrize("width", [1, 6, 25])
@pytest.mark.parametrize("name", KINDS)
def test_quickest_picture_stays_right_at_a_stroke_of_any_width(name, width):
    kind, finished = finished_with(name, FULL)
    ink = line((130, 130), (190, 130), (190, 190), (130, 190), (130, 130), width=width)
    drawing = finished.with_ink(ink)
    areas = kind.areas(drawing)
    first = kind.areas_at_first(drawing, areas).painted
    assert farthest(np.where(disc((160, 160), 30), np.uint8(0), first), ink) <= 16
    assert first[130:190, 130:190].all()  # and in what its lines go around
    assert not np.any(first[areas.painted == 0])


@pytest.mark.parametrize("name", KINDS)
def test_quickest_picture_leaves_no_dark_seam(name):
    """Around an empty middle, what is finished fades out, and the new part begins there."""
    kind, finished = finished_with(name, FACE)
    drawing = finished.with_ink(EYE)
    quick = paint(kind, drawing, picture_of(background=RED), QUICK)
    inner = distance_from(np.where(kind.areas(drawing).painted > 0, np.uint8(0), np.uint8(255)))
    assert np.asarray(quick.picture)[inner > 10][:, 0].min() > 180


@pytest.mark.parametrize("name", KINDS)
def test_quickest_picture_is_all_there_is_at_first(name):
    kind, drawing = KINDS[name](REACH), blank().with_ink(EYE)
    areas = kind.areas(drawing)
    assert np.array_equal(kind.areas_at_first(drawing, areas).painted, areas.painted)


@pytest.mark.parametrize("drawn", [None, line((150, 90), (170, 90)), line((150, 250), (170, 250))],
                         ids=["nothing", "in their place", "elsewhere"])
@pytest.mark.parametrize("name", KINDS)
def test_erased_things_are_gone_with_the_quickest_picture(name, drawn):
    """Whatever else is drawn before there is one."""
    kind, finished = finished_with(name, cv2.max(FACE, EYE))
    drawing = finished.without(cv2.dilate(EYE, np.ones((3, 3), np.uint8)))
    if drawn is not None:
        drawing = drawing.with_ink(drawn)
    quick = paint(kind, drawing, picture_of(background=BLUE), QUICK)
    place = np.asarray(quick.picture)[disc((160, 90), 6)].astype(int)
    assert np.all(place[:, 2] > place[:, 0])


# -- erasing thin lines ----------------------------------------------------------

WINDOW = line((130, 130), (190, 130), (190, 190), (130, 190), (130, 130))
AROUND_WINDOW = line((40, 40), (280, 40), (280, 280), (40, 280), (40, 40), width=3)


def without_window(name, others=AROUND_WINDOW, erased=WINDOW):
    """A finished picture with a window, and the drawing after it was erased."""
    kind, finished = finished_with(name, cv2.max(others, erased))
    return kind, finished, finished.without(erased)


def changed_by(kind, drawing):
    areas = kind.areas(drawing)
    return (areas.painted > 0) | (areas.emptied > 0)


@pytest.mark.parametrize("name", ["outlines", "canvas"])
def test_erasing_a_detail_only_changes_what_is_close_to_it(name):
    kind, finished, drawing = without_window(name)
    changed = changed_by(kind, drawing)
    assert farthest(changed, WINDOW) <= 30  # which is its middle
    assert changed[130:190, 130:190].all()  # nothing of it stays there
    assert not changed[130 - REACH // 2, 160]
    after = paint(kind, drawing, picture_of(background=BLUE), BEST, True)
    assert np.array_equal(np.asarray(after.picture)[~changed],
                          np.asarray(finished.picture)[~changed])
    assert shown(after)[60:260, 60:260].all()  # no gap between what is new and what stays


def test_erasing_a_detail_of_a_band_leaves_the_band_of_the_others():
    """Farther away from them it gets black again."""
    kind, _finished, drawing = without_window("band", erased=line((78, 100), (78, 220)))
    areas = kind.areas(drawing)
    assert areas.painted[160, 70] and not areas.painted[160, 50]
    assert areas.emptied[160, 100]
    after = paint(kind, drawing, picture_of(background=BLUE), BEST, True)
    fading = np.asarray(after.picture)[160, 72:90].astype(int)
    assert np.all(fading[:, 0] <= fading[:, 2])  # nothing red of what was there


@pytest.mark.parametrize("name", KINDS)
def test_wide_detail_takes_along_as_much_as_ever(name):
    wide = line((130, 160), (190, 160), width=21)
    kind, _finished, drawing = without_window(name, erased=wide)
    assert changed_by(kind, drawing)[160 - 11 - REACH + 3, 160]


@pytest.mark.parametrize("name", KINDS)
def test_thing_of_its_own_goes_completely_although_its_lines_are_thin(name):
    """Also if a part of it is close to something that stays."""
    sun, beside = ring((200, 160), 20, 1), line((120, 20), (120, 300))
    kind, _finished, drawing = without_window(name, beside, sun)
    changed = changed_by(kind, drawing)
    assert changed[160, 200 + 20 + REACH - 2]
    assert changed[160, 165]
    assert name == "band" or not changed[160, 122]


def test_piece_of_an_erased_thing_that_hangs_apart_goes_as_well():
    """An outline can have left one out there, which nobody could erase any more."""
    sun, beside = ring((200, 160), 20, 1), line((60, 20), (60, 300))
    kind, finished = finished_with("outlines", cv2.max(beside, sun))
    apart = disc((290, 160), 10)
    cover = np.where(disc((200, 160), 30) | apart, np.uint8(255), np.uint8(0))
    drawing = replace(finished, cover=cover).without(sun)
    assert kind.areas(drawing).painted[apart].all()
    assert not shown(paint(kind, drawing, picture_of(), BEST, True))[apart].any()


@pytest.mark.parametrize("name", KINDS)
def test_detail_and_a_thing_of_its_own_can_be_erased_together(name):
    house = line((20, 20), (170, 20), (170, 170), (20, 170), (20, 20), width=3)
    detail, sun = line((75, 95), (115, 95)), ring((260, 250), 15, 1)
    kind, _finished, drawing = without_window(name, house, cv2.max(detail, sun))
    changed = changed_by(kind, drawing)
    assert changed[250, 260 + 15 + REACH - 2]
    assert not changed[95 - REACH + 8, 95] or name == "band"
    assert not kind.areas(drawing).painted[95 - REACH + 3, 95]


@pytest.mark.parametrize("name", KINDS)
def test_last_stroke_goes_completely(name):
    kind, _finished, drawing = without_window(name, np.zeros_like(WINDOW))
    assert changed_by(kind, drawing)[130 - REACH + 2, 160]


@pytest.mark.parametrize("ink", [
    line((250, 60), (250, 260)), line((140, 160), (180, 160)),
], ids=["beside", "inside"])
@pytest.mark.parametrize("name", KINDS)
def test_line_that_is_erased_before_it_is_finished_leaves_no_trace(name, ink):
    """Whoever corrects a line must not lose anything of what is finished around it."""
    house = line((100, 100), (220, 100), (220, 220), (100, 220), (100, 100), width=3)
    kind, finished = finished_with(name, house)
    drawing = finished.with_ink(ink)
    for seen in (drawing, paint(kind, drawing, picture_of(background=BLUE), QUICK)):
        corrected = seen.without(ink)
        assert not changed_by(kind, corrected).any()
        after = paint(kind, corrected, picture_of(background=BLUE), BEST, True)
        assert np.array_equal(np.asarray(after.picture), np.asarray(finished.picture))


def test_black_of_an_erased_detail_has_a_soft_edge():
    """Also where the models paint nothing next to it."""
    kind, _finished, drawing = without_window("band", erased=line((101, 100), (101, 220)))
    areas = kind.areas(drawing)
    edge = np.flatnonzero(areas.emptied[160])[0]
    assert not areas.painted[160, edge - 6:edge].any()
    after = paint(kind, drawing, picture_of(background=RED), BEST, True)
    red = np.asarray(after.picture)[160, edge - 12:edge + 1, 0].astype(int)
    assert red[0] > 200 and red[-1] == 0
    assert np.abs(np.diff(red)).max() < 60


# -- canvas ---------------------------------------------------------------------

def test_first_picture_fills_the_canvas():
    drawing = paint(Canvas(REACH), blank().with_ink(ring(LEFT)), picture_of((LEFT, 40, RED)))
    assert np.array_equal(np.asarray(drawing.picture), np.asarray(picture_of((LEFT, 40, RED))))


def test_another_stroke_before_it_is_finished_still_paints_all_of_it():
    kind = Canvas(REACH)
    drawing = paint(kind, blank().with_ink(ring(LEFT)), picture_of()).with_ink(ring(RIGHT))
    assert kind.areas(drawing).painted.all()


def test_large_thing_is_painted_over_completely_when_its_stroke_is_erased():
    """A small ring can have become a large sun, of which no rim may stay."""
    kind = Canvas(REACH)
    sun = picture_of((LEFT, 70, RED))
    drawing = paint(kind, blank().with_ink(ring(LEFT) + ring((290, 40), 9)), sun, BEST, True)
    areas = kind.areas(drawing.without(ring(LEFT, width=9)))
    assert not areas.emptied.any()
    assert share_of(disc(LEFT, 69), areas.painted > 0) > 0.99
    assert not areas.painted[disc((290, 40), 12)].any()


# -- outlines -------------------------------------------------------------------

def test_thing_ends_where_it_ends_in_the_picture():
    drawing = paint(Outlines(REACH), blank().with_ink(ring(LEFT)), picture_of((LEFT, 48, RED)))
    assert share_of(disc(LEFT, 46), shown(drawing)) > 0.99
    assert share_of(shown(drawing), disc(LEFT, 52)) > 0.99
    assert np.asarray(drawing.scene).any(axis=2).all()  # what is hidden is kept


def test_outline_holds_from_one_better_picture_to_the_next():
    """A little is allowed, or it would not fit any more what became clearer."""
    kind = Outlines(REACH)
    good = paint(kind, blank().with_ink(ring(LEFT)), picture_of((LEFT, 40, RED)))
    better = paint(kind, good, picture_of((LEFT, 62, RED)), BEST)
    grown = shown(better) & ~shown(good)
    assert not grown[~disc(LEFT, 50)].any()
    smaller = paint(kind, good, picture_of((LEFT, 26, RED)), BEST)
    assert shown(smaller)[disc(LEFT, 32)].all()


def test_outline_of_the_quickest_picture_does_not_bind_the_next_one():
    kind = Outlines(REACH)
    quick = paint(kind, blank().with_ink(ring(LEFT)), picture_of((LEFT, 30, RED)), QUICK)
    good = paint(kind, quick, picture_of((LEFT, 62, RED)))
    assert share_of(disc(LEFT, 60), shown(good)) > 0.99


def test_new_thing_beside_a_finished_one_has_its_own_shape():
    """It can be larger than the band, and shows nothing of what was hidden before."""
    kind = Outlines(REACH)
    finished = paint(kind, blank().with_ink(ring(LEFT)), picture_of((LEFT, 40, RED)), BEST, True)
    drawing = paint(kind, finished.with_ink(ring(RIGHT, 12)),
                    picture_of((LEFT, 40, RED), (RIGHT, 60, GREEN)))
    assert share_of(disc(RIGHT, 58), shown(drawing)) > 0.98
    assert share_of(shown(drawing), disc(RIGHT, 65) | disc(LEFT, 45)) > 0.99
    assert np.all(drawing.cover >= finished.cover)


def test_new_thing_gets_the_hidden_room_around_it_but_no_more():
    kind = Outlines(REACH)
    finished = paint(kind, blank().with_ink(ring(LEFT)), picture_of((LEFT, 40, RED)), BEST, True)
    area = kind.areas(finished.with_ink(ring((200, 160), 14))).painted
    assert area[160, 270]  # beyond the band
    assert not area[160, 140]  # closer to the other thing
    assert not area[160, 310] and not area[300, 200]  # too far away

    large = paint(kind, blank().with_ink(ring(LEFT)), picture_of((LEFT, 75, RED)), BEST, True)
    area = kind.areas(large.with_ink(ring((225, 160), 14))).painted
    assert large.cover[160, 163] and not area[160, 163]  # that is finished


def test_finished_thing_does_not_fade_where_a_new_one_touches_it():
    kind = Outlines(REACH)
    finished = paint(kind, blank().with_ink(ring(LEFT)), picture_of((LEFT, 40, RED)), BEST, True)
    drawing = finished.with_ink(ring((165, 160), 10))
    touched = (kind.areas(drawing).painted > 0) & (finished.cover > 0) & (finished.cover < 255)
    assert touched.any()
    drawing = paint(kind, drawing, picture_of(((165, 160), 20, GREEN)), QUICK)
    assert np.all(drawing.cover >= finished.cover)


def test_what_a_closed_line_goes_around_belongs_to_it():
    """Also when its middle is far from the line, and nothing like what is close to it."""
    middle = (160, 160)
    picture = picture_of((middle, 100, GREEN), (middle, 50, RED))
    drawing = paint(Outlines(REACH), blank().with_ink(ring(middle, 100, 3)), picture)
    assert shown(drawing)[disc(middle, 98)].all()


def test_same_picture_has_the_same_outline():
    """Also a confusing one, for which it is a matter of chance."""
    confusing = np.random.default_rng(5).integers(0, 255, (20, 20, 3), dtype=np.uint8)
    picture = cv2.resize(confusing, (SIDE, SIDE), interpolation=cv2.INTER_CUBIC)
    everywhere, nothing = np.full((SIDE, SIDE), 255, np.uint8), np.zeros((SIDE, SIDE), np.uint8)
    covers = []
    for seed in (3, 4):
        cv2.setRNGSeed(seed)  # as if something else had used it meanwhile
        covers.append(cut_out(picture, ring(LEFT), REACH, nothing, everywhere, holds=False))
    assert np.array_equal(*covers)


def test_only_what_belongs_to_a_stroke_shows():
    """Not a second thing of the same colour nearby, and no hole in the one that does."""
    picture = np.asarray(picture_of((LEFT, 40, RED), ((90, 178), 5, SKY), ((160, 160), 12, RED)))
    everywhere, nothing = np.full((SIDE, SIDE), 255, np.uint8), np.zeros((SIDE, SIDE), np.uint8)
    cover = cut_out(picture, ring(LEFT, 30), REACH, nothing, everywhere, holds=False)
    assert np.all(cover[disc(LEFT, 36)] == 255)
    assert not cover[disc((160, 160), 14)].any()


@pytest.mark.parametrize("size", [(8, 8), (640, 24), (24, 640), (200, 136)])
@pytest.mark.parametrize("holds", [False, True])
@pytest.mark.parametrize("free_cells", [1, 6, None])
def test_cutting_works_at_any_size_and_with_nothing_to_tell_apart(size, holds, free_cells):
    width, height = size
    strokes, free = np.zeros((height, width), np.uint8), np.zeros((height, width), np.uint8)
    strokes[height // 2, 2:5] = 150
    free[:, :free_cells] = 255
    before = np.zeros_like(strokes)
    before[:, 3:] = 255
    cover = cut_out(np.full((height, width, 3), 128, np.uint8), strokes, REACH, before, free, holds)
    assert (cover.shape, cover.dtype) == ((height, width), np.uint8)
    assert np.array_equal(cover[free == 0], before[free == 0])
    assert np.all(cover[(strokes > 0) & (free > 0)] == 255)


# -- the whole engine -------------------------------------------------------------

class Scenery(MockPipeline):
    """Paints a white disc in the middle of a dark blue background."""

    def generate(self, inputs, prompt, steps, on_step):
        super().generate(inputs, prompt, steps, on_step)
        picture = Image.new("RGB", inputs.size, (20, 30, 90))
        width, height = inputs.size
        picture.paste("white", (width // 4, height // 4, width * 3 // 4, height * 3 // 4))
        return picture


def engine_of(name, pipe, view=None, size=(128, 96)):
    cfg = small_config(size=size)
    cfg.inference.crop_pad = 16
    cfg.inference.area, cfg.inference.mask_dilate = name, 24
    return Engine(cfg, pipe, view or EngineView())


def drawn(size=(128, 96), at=(64, 48)):
    ink = np.zeros(size[::-1], dtype=np.uint8)
    cv2.circle(ink, at, 8, 150, 2)
    return ink


def finish(engine):
    assert wait_until(lambda: engine.drawing.finished and engine.status.phase is Phase.IDLE)
    return np.asarray(engine.drawing.picture)


@pytest.mark.threaded
@pytest.mark.parametrize("name", KINDS)
def test_drawing_erasing_and_undoing_works_with_every_kind(name, tmp_path):
    pipe = Scenery()
    engine = engine_of(name, pipe)
    engine.start()
    try:
        engine.add_strokes(drawn())
        first = finish(engine)
        corner = first[2, 2]
        assert np.array_equal(corner, (20, 30, 90) if name == "canvas" else (0, 0, 0))
        assert np.all(first[48, 64] == 255)

        engine.add_strokes(drawn(at=(110, 20)))
        second = finish(engine)
        engine.erase(drawn(at=(110, 20)))
        finish(engine)
        engine.undo()
        assert np.array_equal(finish(engine), second)
        engine.undo()
        assert np.array_equal(finish(engine), first)

        path = str(tmp_path / "drawing.npz")
        save_drawing(engine.drawing, path)
        kept = load_drawing(path, (128, 96))
        assert np.array_equal(np.asarray(kept.picture), first)
        assert np.array_equal(kept.cover, engine.drawing.cover)
        assert np.array_equal(np.asarray(kept.scene), np.asarray(engine.drawing.scene))
    finally:
        engine.stop()


@pytest.mark.threaded
@pytest.mark.parametrize("name", ["outlines", "canvas"])
def test_whole_canvas_is_painted_smaller_if_it_does_not_fit_into_memory(name):
    class Small(Scenery):
        def generate(self, inputs, *args):
            if inputs.size[0] * inputs.size[1] > 100 * 80:
                raise PictureTooLargeError("too large")
            return super().generate(inputs, *args)

    engine = engine_of(name, Small())
    engine.start()
    try:
        engine.add_strokes(drawn())
        assert finish(engine).shape == (96, 128, 3)
    finally:
        engine.stop()


@pytest.mark.threaded
def test_view_is_told_where_the_kind_answers():
    class Noted(EngineView):
        areas = []

        def generation_started(self, region, new_strokes, new_area, varied_strokes):
            if new_area is not None:
                self.areas.append((region, new_strokes, new_area))

    view = Noted()
    size = (256, 192)
    engine = engine_of("canvas", Scenery(), view, size)
    engine.start()
    try:
        engine.add_strokes(drawn(size))
        finish(engine)
        engine.add_strokes(drawn(size, at=(110, 60)))
        finish(engine)
    finally:
        engine.stop()
    first, second = view.areas[0], view.areas[-1]
    assert first[0] is None and first[2].all()
    assert second[2].any() and not second[2].all()
    x1, y1, x2, y2 = second[0]
    assert second[1].shape == second[2].shape == (y2 - y1, x2 - x1)

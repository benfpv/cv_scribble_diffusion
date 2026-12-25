"""Tests for the layout of the window, mouse positions, and what is drawn."""

import time
from itertools import pairwise

import numpy as np
import pytest

from cv_scribble_diffusion.config import AppConfig, InferenceConfig, UIConfig
from cv_scribble_diffusion.ui.look import LOOKS
from cv_scribble_diffusion.ui.overlay import StatusInfo, UIOverlay, state_text
from cv_scribble_diffusion.ui.prompt_box import PromptInfo
from cv_scribble_diffusion.ui.strip import Controls
from cv_scribble_diffusion.ui.text import draw_text, shortened, text_size

STATUS = StatusInfo(painting=False, varying=False, has_picture=False)
PROMPT = PromptInfo("sky")
BUTTONS = {"undo", "redo", "new", "vary", "quality", "style", "mask", "save", "clear"}
TOOLS = {"auto", *(f"colour_{number}" for number in range(1, 11)), "eraser", "size"}


def make_ui(size=(512, 512), scale=1.0, **ui) -> UIOverlay:
    return UIOverlay(
        AppConfig(inference=InferenceConfig(image_size=size), ui=UIConfig(**ui)), scale)


def compose(ui, picture=None, ink=None, progress=0.0, status=STATUS, prompt=PROMPT, tool="auto",
            dot_radius=0, lit=(), off=(), hovered=None, strength=1.0, **parts):
    """Compose a frame, over a black picture unless one is given."""
    if picture is None:
        width, height = ui._display_size
        picture = np.zeros((height, width, 3), dtype=np.uint8)
    controls = Controls(tool, dot_radius, lit, off, hovered, strength)
    return ui.compose_frame(picture, ink, progress, status, prompt, controls, **parts)


def part(frame, area):
    x1, y1, x2, y2 = area
    return frame[y1:y2, x1:x2]


def changed(before, after):
    """Mask of the pixels that differ."""
    return np.any(before != after, axis=2)


def bounds(mask):
    """The area in which *mask* is set."""
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def is_inside(inner, outer):
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and inner[2] <= outer[2] and inner[3] <= outer[3])


def contrast(one, other):
    """How well two colours can be told apart, as the WCAG measures it: from 1 to 21."""
    def luminance(colour):
        share = np.array(colour[::-1], dtype=float) / 255
        linear = np.where(share <= 0.04045, share / 12.92, ((share + 0.055) / 1.055) ** 2.4)
        return linear @ (0.2126, 0.7152, 0.0722)
    light, dark = sorted((luminance(one), luminance(other)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


# -- layout -------------------------------------------------------------------

@pytest.mark.parametrize("ui, window, canvas", [
    ({}, (640, 606), (64, 16, 576, 528)),
    ({"show_toolbar": False}, (592, 606), (64, 16, 576, 528)),
    ({"show_palette": False}, (592, 606), (16, 16, 528, 528)),
    ({"show_prompt_box": False}, (640, 544), (64, 16, 576, 528)),
    ({"present_size": (800, 400)}, (928, 494), (64, 16, 864, 416)),
])
def test_window_is_laid_out_around_the_canvas(ui, window, canvas):
    ui = make_ui(**ui)
    assert ui.window_size == window
    assert ui.canvas_area == canvas
    frame = compose(ui)
    assert (frame.shape[1], frame.shape[0]) == window


@pytest.mark.parametrize("size", [(64, 64), (256, 512), (512, 128)])
def test_controls_fit_beside_a_small_picture(size):
    ui = make_ui(size)
    width, height = ui.window_size
    areas = [ui.area_of(action) for action in BUTTONS | TOOLS]
    assert all(is_inside(area, (0, 0, width, height)) for area in areas)
    assert all(y2 - y1 >= 12 for _x1, y1, _x2, y2 in areas)
    x1, y1, x2, y2 = ui.canvas_area
    assert (x2 - x1, y2 - y1) == size
    left, top, right, bottom = ui.stage_area
    assert abs((x1 - left) - (right - x2)) <= 1 and abs((y1 - top) - (bottom - y2)) <= 1


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.25, 2.0])
def test_parts_of_the_window_do_not_overlap(scale):
    ui = make_ui(scale=scale)
    for (_, _, _, bottom), (_, top, _, _) in pairwise(
            [ui.canvas_area, ui.progress_area, ui.prompt_area]):
        assert bottom <= top
    assert ui.area_of("auto")[2] <= ui.canvas_area[0]
    assert ui.canvas_area[2] <= ui.area_of("undo")[0]


@pytest.mark.parametrize("x, y, position", [
    (64, 16, (0, 0)), (575, 527, (511, 511)), (96, 34, (32, 18)),
])
def test_positions_on_the_canvas(x, y, position):
    ui = make_ui()
    assert ui.on_canvas(x, y)
    assert ui.canvas_position(x, y) == position


@pytest.mark.parametrize("x, y", [(63, 60), (576, 60), (100, 15), (100, 528)])
def test_positions_beside_the_canvas(x, y):
    assert not make_ui().on_canvas(x, y)


# -- larger and smaller windows -------------------------------------------------

@pytest.mark.parametrize("scale", [0.5, 0.75, 1.25, 1.5, 2.0, 3.0])
def test_everything_in_the_window_has_the_same_scale(scale):
    plain, ui = make_ui(), make_ui(scale=scale)
    for area, scaled in [(plain.canvas_area, ui.canvas_area), (plain.prompt_area, ui.prompt_area),
                         (plain.area_of("clear"), ui.area_of("clear")),
                         (plain.area_of("size"), ui.area_of("size")),
                         (plain.slider_area("quality"), ui.slider_area("quality"))]:
        assert np.allclose(np.array(area) * scale, scaled, atol=5)
    assert np.allclose(np.array(plain.window_size) * scale, ui.window_size, rtol=0.03)
    frame = compose(ui)
    assert (frame.shape[1], frame.shape[0]) == ui.window_size


@pytest.mark.parametrize("scale", [0.5, 1.25, 2.0])
def test_mouse_reaches_all_of_the_picture_at_any_scale(scale):
    ui = make_ui(scale=scale)
    x1, y1, x2, y2 = ui.canvas_area
    assert ui.canvas_position(x1, y1) == (0, 0)
    right, bottom = ui.canvas_position(x2 - 1, y2 - 1)
    assert 510 <= right <= 511 and 510 <= bottom <= 511
    assert ui.canvas_position((x1 + x2) // 2, (y1 + y2) // 2) == (256, 256)


def test_picture_fills_the_canvas_at_any_scale():
    picture = np.zeros((512, 512, 3), dtype=np.uint8)
    picture[:, 256:] = 200
    ui = make_ui(scale=2.0)
    canvas = part(compose(ui, picture=picture), ui.canvas_area)
    assert canvas.shape == (1024, 1024, 3)
    assert not canvas[500, 100:500].any() and np.all(canvas[500, 530:1000] == 200)


# -- the room around the picture ------------------------------------------------

def test_picture_lights_up_the_window_next_to_it():
    ui = make_ui()
    picture = np.zeros((512, 512, 3), dtype=np.uint8)
    picture[:200, :200] = (0, 0, 255)
    dark = compose(ui).astype(int)
    lit = compose(ui, picture=picture).astype(int)
    blue, green, red = (lit - dark)[60, 56]  # left of the red part
    assert red > 20 and max(abs(blue), abs(green)) <= 1
    assert np.abs(lit - dark)[60, 580].max() <= 2  # not on the other side


def test_light_follows_the_picture_and_goes_with_it():
    ui = make_ui()
    dark = compose(ui)
    lit = compose(ui, picture=np.full((512, 512, 3), 200, dtype=np.uint8))
    assert lit[60, 56].sum() > dark[60, 56].sum() + 60
    assert np.array_equal(compose(ui), dark)


@pytest.mark.parametrize("glow, painted", [(1.0, 2), (0.0, 0)])
def test_light_is_only_worked_out_for_another_picture(monkeypatch, glow, painted):
    ui = make_ui(glow=glow)
    calls, paint_room = [], ui._room._paint
    monkeypatch.setattr(ui._room, "_paint", lambda picture: calls.append(1) or paint_room(picture))
    for shade in (100, 200):
        picture = np.full((512, 512, 3), shade, dtype=np.uint8)
        for _ in range(3):
            compose(ui, picture=picture)
    assert len(calls) == painted


def test_light_can_be_turned_off():
    ui = make_ui(glow=0.0)
    differs = changed(compose(ui), compose(ui, picture=np.full((512, 512, 3), 200, np.uint8)))
    part(differs, ui.canvas_area)[:] = False
    assert not differs.any()


@pytest.mark.parametrize("look", LOOKS)
@pytest.mark.parametrize("glow", [1.0, 5.0])
def test_text_and_icons_can_be_read_beside_a_white_picture(look, glow):
    ui = make_ui(look=look, glow=glow)
    frame = compose(ui, picture=np.full((512, 512, 3), 255, dtype=np.uint8))
    x1, _y1, _x2, y2 = ui.area_of("save")
    brightest = part(frame, (x1, y2 + 10, x1 + 40, y2 + 60)).reshape(-1, 3).max(axis=0)
    assert contrast(ui.look.ink, brightest) > 4.5


@pytest.mark.parametrize("look", LOOKS.values(), ids=LOOKS)
def test_colours_of_a_look_can_be_told_apart(look):
    for text in (look.ink, look.muted):
        assert contrast(text, look.room) > 4.5 and contrast(text, look.panel) > 4.5
    assert contrast(look.accent, look.room) > 3 and contrast(look.error, look.panel) > 3


def test_every_look_can_be_set():
    for name in LOOKS:
        assert make_ui(look=name).look is LOOKS[name]


def test_canvas_has_round_corners():
    ui = make_ui(glow=0.0)
    canvas = part(compose(ui, picture=np.full((512, 512, 3), 255, np.uint8)), ui.canvas_area)
    for y, x in ((0, 0), (0, 511), (511, 0), (511, 511)):
        assert canvas[y, x].max() < 40
    for y, x in ((0, 20), (20, 0), (511, 491), (5, 5), (506, 506)):
        assert np.all(canvas[y, x] == 255)


def test_picture_that_changes_does_not_slow_the_window_down():
    ui = make_ui()
    pictures = [np.full((512, 512, 3), shade, dtype=np.uint8) for shade in range(20)]
    compose(ui)
    took = []
    for picture in pictures:
        started = time.perf_counter()
        compose(ui, picture=picture)
        took.append(time.perf_counter() - started)
    assert np.median(took) < 0.012  # about 3 ms on a usual computer


# -- controls -------------------------------------------------------------------

@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("size, colours", [((512, 512), 10), ((64, 64), 10), ((512, 512), 40)])
def test_every_control_is_hit_where_it_is_drawn(size, colours, scale):
    ui = make_ui(size, scale, brush_colours=("#d8352b",) * colours)
    actions = [tool.action for tool in ui.tools] + ["size"]
    for strip in (actions, ["undo", "redo", "new", "vary", "quality", "style", "mask", "save",
                            "clear"]):
        areas = [ui.area_of(action) for action in strip]
        for action, (x1, y1, x2, y2) in zip(strip, areas, strict=True):
            assert ui.action_at(x1, y1) == ui.action_at(x2 - 1, y2 - 1) == action
            assert ui.shows(action)
        assert all(above[3] <= below[1] for above, below in pairwise(areas))


def test_no_control_is_hit_elsewhere():
    ui = make_ui()
    for x, y in ((0, 0), (5, 100), (58, 100), (300, 300), (582, 100), (635, 100)):
        assert ui.action_at(x, y) is None


@pytest.mark.parametrize("hidden, gone, there", [
    ("show_palette", "auto", "undo"), ("show_toolbar", "undo", "auto"),
])
def test_window_without_one_of_its_strips(hidden, gone, there):
    ui = make_ui(**{hidden: False})
    assert not ui.shows(gone) and ui.shows(there)
    with pytest.raises(KeyError):
        ui.area_of(gone)
    compose(ui, help_for=there, welcome=["Draw something"])


def test_buttons_that_belong_together_stand_together():
    ui = make_ui()

    def gap(above, below):
        return ui.area_of(below)[1] - ui.area_of(above)[3]

    assert gap("undo", "redo") == gap("new", "vary") == gap("style", "mask") == 0
    assert gap("redo", "new") == gap("quality", "style") > 5
    assert gap("save", "clear") > 100  # not to be hit by mistake


def test_every_button_shows_an_icon_of_its_own():
    ui = make_ui(glow=0.0)
    frame = compose(ui)
    icons = [part(frame, ui.area_of(action)) for action in sorted(BUTTONS)]
    for number, icon in enumerate(icons):
        assert np.count_nonzero(icon.max(axis=2) > 120) > 30
        assert all(changed(icon, other).any() for other in icons[:number])


@pytest.mark.parametrize("action", sorted(BUTTONS | TOOLS - {"auto"}))
def test_control_lights_up_under_the_mouse(action):
    ui = make_ui()
    plain, hovered = compose(ui), compose(ui, hovered=action)
    assert hovered.sum() > plain.sum()
    assert is_inside(bounds(changed(plain, hovered)), ui.area_of(action))


@pytest.mark.parametrize("action", ["undo", "redo", "new", "save", "clear"])
def test_button_that_would_do_nothing_is_dim(action):
    ui = make_ui(glow=0.0)
    area = ui.area_of(action)
    on, off = compose(ui), compose(ui, off={action})
    assert is_inside(bounds(changed(on, off)), area)
    assert part(off, area).max() < part(on, area).max() / 1.8


def test_vary_is_lit_in_the_accent_while_it_is_on():
    ui = make_ui()
    x1, y1, x2, _y2 = ui.area_of("vary")
    frame = compose(ui, lit={"vary"}, tool="colour_1")
    assert tuple(frame[y1 + 7, (x1 + x2) // 2]) == (43, 53, 216)


def test_icon_says_whether_strokes_are_shown():
    ui = make_ui()
    differs = changed(compose(ui), compose(ui, lit={"mask"}))
    assert is_inside(bounds(differs), ui.area_of("mask"))


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("action", sorted(BUTTONS | TOOLS))
def test_help_is_shown_beside_its_control(action, scale):
    ui = make_ui(scale=scale)
    x1, y1, x2, y2 = bounds(changed(compose(ui), compose(ui, help_for=action)))
    left, _top, right, _bottom = ui.stage_area
    beside = ui.area_of(action)
    assert is_inside((x1, y1, x2, y2), ui.stage_area)
    if beside[0] < left:
        assert abs(x1 - (left + 8 * scale)) <= 2
    else:
        assert abs(x2 - (right - 8 * scale)) <= 2
    assert y1 < (beside[1] + beside[3]) / 2 < y2


@pytest.mark.parametrize("size", [(512, 512), (64, 64)])
def test_help_fits_onto_the_stage(size):
    ui = make_ui(size)
    left, _top, right, _bottom = ui.stage_area
    for strip, _area in ui._strips:
        for action in strip.areas:
            text, key = strip.help_for(action)
            assert text_size(text, 12)[0] + text_size(key, 10.5)[0] < right - left - 60


def test_help_names_the_shortcut():
    ui = make_ui()
    without = {action for strip, _area in ui._strips for action in strip.areas
               if not strip.help_for(action)[1]}
    assert without == {"quality"}


# -- what to draw with ----------------------------------------------------------

def test_palette_has_the_colours_of_the_settings_between_auto_and_eraser():
    ui = make_ui(brush_colours=("#102030", "#FFffFF"))
    assert [(tool.action, tool.colour, tool.erases) for tool in ui.tools] == [
        ("auto", None, False), ("colour_1", (16, 32, 48), False),
        ("colour_2", (255, 255, 255), False), ("eraser", None, True)]
    x1, y1, x2, y2 = ui.area_of("colour_1")
    assert tuple(compose(ui)[(y1 + y2) // 2, (x1 + x2) // 2]) == (48, 32, 16)  # BGR


@pytest.mark.parametrize("colour", ["#000000", "#0b0b0e", "#ffffff"])
def test_every_colour_can_be_seen_in_the_palette(colour):
    ui = make_ui(brush_colours=(colour,))
    x1, y1, x2, y2 = ui.area_of("colour_1")
    line = compose(ui)[(y1 + y2) // 2, x1:x2].astype(int).sum(axis=1)
    assert np.abs(np.diff(line)).max() > 50


@pytest.mark.parametrize("strength", [1.0, 0.22])
@pytest.mark.parametrize("action", ["auto", "colour_3", "colour_10", "eraser"])
def test_current_tool_is_marked(action, strength):
    """On white as well as on a dark colour, and also while the others step back."""
    ui = make_ui()
    marked = compose(ui, tool=action, strength=strength)
    differs = changed(marked, compose(ui, tool="colour_7", strength=strength))
    x1, y1, x2, y2 = ui.area_of(action)
    middle = (y1 + y2) // 2, (x1 + x2) // 2
    assert np.array_equal(part(marked, (x1, y1, x2, y2)),
                          part(compose(ui, tool=action), (x1, y1, x2, y2)))
    assert differs[middle[0] - 14, middle[1]] and differs[middle[0], middle[1] + 14]
    assert marked[middle[0] - 14, middle[1]].min() > 200


@pytest.mark.parametrize("radius", [1, 2, 7, 14])
def test_size_of_the_brush_is_shown(radius):
    ui = make_ui()
    x1, y1, x2, y2 = bounds(changed(compose(ui), compose(ui, dot_radius=radius)))
    assert abs((x2 - x1) - (2 * radius + 1)) <= 2 and abs((y2 - y1) - (2 * radius + 1)) <= 2
    assert is_inside((x1, y1, x2, y2), ui.area_of("size"))


def test_dark_colour_is_lighter_where_it_has_to_be_seen():
    ui = make_ui(brush_colours=("#000000", "#101040", "#d8352b"))
    assert ui._accent_of("colour_3") == (43, 53, 216)
    assert ui._accent_of("auto") == ui._accent_of("eraser") == ui.look.accent
    for action in ("colour_1", "colour_2"):
        assert contrast(ui._accent_of(action), ui.look.room) > 2.5


@pytest.mark.parametrize("light", [0, 255])
def test_ring_shows_what_the_eraser_removes(light):
    ui = make_ui(scale=2.0)
    picture = np.full((512, 512, 3), light, dtype=np.uint8)
    canvas = part(compose(ui, picture=picture, eraser=(100, 200, 12)), ui.canvas_area)
    differs = np.abs(canvas[20:-20, 20:-20].astype(int) - light).max(axis=2) > 100
    differs = np.pad(differs, 20)
    x1, y1, x2, y2 = bounds(differs)
    assert abs((x1 + x2) / 2 - 200) <= 2 and abs((y1 + y2) / 2 - 400) <= 2
    assert 24 <= (x2 - x1) / 2 <= 30
    assert not differs[400, 200]


def test_eraser_at_the_edge_stays_on_the_canvas():
    ui = make_ui()
    differs = changed(compose(ui), compose(ui, eraser=(0, 0, 20)))
    assert is_inside(bounds(differs), ui.canvas_area)


# -- controls that step back ----------------------------------------------------

def test_controls_step_back_and_the_picture_does_not():
    ui = make_ui(glow=0.0)
    picture = np.full((512, 512, 3), 90, dtype=np.uint8)
    shown = compose(ui, picture=picture)
    back = compose(ui, picture=picture, strength=0.22)
    assert np.array_equal(part(shown, ui.canvas_area), part(back, ui.canvas_area))
    for action in sorted(BUTTONS | TOOLS - {"auto"}):
        area = ui.area_of(action)
        assert part(back, area).max() < 0.6 * part(shown, area).max()


def test_what_matters_can_be_read_while_the_controls_step_back():
    ui = make_ui()
    status = StatusInfo(True, False, True, notice="Saved")
    frame = compose(ui, strength=0.22, status=status)
    assert part(frame, ui.prompt_area)[:, :200].max() > 95
    _x1, y1, _x2, y2 = ui.canvas_area
    assert frame[y2 - 38:y2 - 8, 300:340].max() > 110


# -- sliders ------------------------------------------------------------------------

@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("size", [(512, 512), (64, 64)])
@pytest.mark.parametrize("action", ["size", "quality"])
def test_slider_opens_beside_its_control(action, size, scale):
    ui = make_ui(size, scale)
    x1, y1, x2, y2 = ui.slider_area(action)
    assert is_inside((x1, y1, x2, y2), ui.stage_area)
    beside = ui.area_of(action)
    assert y1 < (beside[1] + beside[3]) / 2 < y2
    differs = changed(compose(ui), compose(ui, slider=(action, 0.5)))
    assert bounds(differs) == (x1, y1, x2, y2)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("value", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("action", ["size", "quality"])
def test_slider_is_moved_where_its_knob_is_drawn(action, value, scale):
    ui = make_ui(scale=scale)
    area = ui.slider_area(action)
    differs = changed(part(compose(ui, slider=(action, value)), area),
                      part(compose(ui, slider=(action, 0.6)), area))
    row = np.flatnonzero(differs[differs.shape[0] // 2 - round(5 * scale)])
    knobs = np.split(row, np.flatnonzero(np.diff(row) > 1) + 1)
    knob = knobs[0] if value < 0.6 else knobs[-1]
    assert ui.slider_value(action, area[0] + int(knob.mean())) == pytest.approx(value, abs=0.03)


def test_slider_stops_at_its_ends():
    ui = make_ui()
    x1, _y1, x2, _y2 = ui.slider_area("size")
    assert ui.slider_value("size", x1 - 500) == 0.0 == ui.slider_value("size", x1)
    assert ui.slider_value("size", x2 + 500) == 1.0 == ui.slider_value("size", x2)


def test_open_slider_is_not_hidden_by_help():
    ui = make_ui()
    assert np.array_equal(compose(ui, slider=("size", 0.5), help_for="size"),
                          compose(ui, slider=("size", 0.5)))


# -- text -----------------------------------------------------------------------

@pytest.mark.parametrize("x, middle", [(-15, 20), (10, 3), (70, 20), (10, 38), (500, 500),
                                       (-500, -500)])
def test_text_is_cut_off_at_the_edge_of_the_picture(x, middle):
    whole = np.zeros((240, 380, 3), dtype=np.uint8)
    draw_text(whole, "Scribble", 100 + x, 100 + middle, 14, (255, 255, 255))
    image = np.zeros((40, 100, 3), dtype=np.uint8)
    draw_text(image, "Scribble", x, middle, 14, (255, 255, 255))
    assert np.array_equal(image, whole[100:140, 100:200])


@pytest.mark.parametrize("align, place", [(0, 0), (0.5, 0.5), (1, 1)])
def test_text_stands_where_it_is_aligned(align, place):
    image = np.zeros((60, 300, 3), dtype=np.uint8)
    draw_text(image, "HHHH", 150, 30, 20, (255, 255, 255), align=align)
    x1, y1, x2, y2 = bounds(image.any(axis=2))
    assert abs(x1 + place * (x2 - x1) - 150) <= 3
    assert abs((y1 + y2) / 2 - 30) <= 1


def test_text_that_is_too_long_ends_with_dots():
    assert shortened("Saved", 12, 200) == "Saved"
    short = shortened("a very long message " * 9, 12, 200)
    assert short.startswith("a very long") and short.endswith("...")
    assert 180 < text_size(short, 12)[0] <= 200


# -- the canvas ---------------------------------------------------------------

# -- the canvas ---------------------------------------------------------------

def test_strokes_are_shown_on_top_of_the_picture():
    ui = make_ui()
    picture = np.full((512, 512, 3), 40, dtype=np.uint8)
    ink = np.zeros((512, 512), dtype=np.uint8)
    ink[100, 100], ink[101, 100] = 150, 255
    canvas = part(compose(ui, picture=picture, ink=ink), ui.canvas_area)
    assert tuple(canvas[100, 100]) == (190, 190, 190)
    assert tuple(canvas[101, 100]) == (255, 255, 255)
    assert tuple(canvas[102, 100]) == (40, 40, 40)
    assert not np.any(ink[102]) and np.all(picture == 40)


def test_coloured_strokes_are_shown_in_their_colour():
    ui = make_ui()
    picture = np.full((512, 512, 3), 40, dtype=np.uint8)
    ink = np.zeros((512, 512), dtype=np.uint8)
    colours = np.zeros((512, 512, 4), dtype=np.uint8)
    ink[100, 100:102] = 150
    colours[100, 101:103] = (210, 50, 30, 255)
    canvas = part(compose(ui, picture=picture, ink=ink, colours=colours), ui.canvas_area)
    assert tuple(canvas[100, 100]) == (190, 190, 190)
    assert tuple(canvas[100, 101]) == (30, 50, 210)
    assert tuple(canvas[100, 102]) == (40, 40, 40)  # no stroke is there
    assert np.all(picture == 40)


def test_welcome_is_written_in_the_middle_of_the_canvas():
    ui = make_ui()
    lines = ["Draw something", "And another line"]
    differs = part(changed(compose(ui), compose(ui, welcome=lines)), ui.canvas_area)
    x1, y1, x2, y2 = bounds(differs[:, 150:350])
    assert abs((x1 + x2) / 2 + 150 - 256) <= 4
    assert abs((y1 + y2) / 2 - 256) <= 20


def test_welcome_names_the_controls_beside_them():
    ui = make_ui()
    differs = changed(compose(ui), compose(ui, welcome=["Draw something"]))
    left, _top, right, _bottom = ui.stage_area
    named = BUTTONS | {"auto", "colour_6", "eraser", "size"}
    for action in BUTTONS | TOOLS:
        x1, y1, _x2, y2 = ui.area_of(action)
        middle = (y1 + y2) // 2
        beside = (left, left + 60) if x1 < left else (right - 60, right)
        written = differs[middle - 3:middle + 3, slice(*beside)].any()
        assert written == (action in named), action


def test_welcome_fades_with_the_names_of_the_controls():
    ui = make_ui()
    nothing = compose(ui)
    whole, half, gone = (
        compose(ui, welcome=["Draw something"], welcome_strength=strength).astype(int) - nothing
        for strength in (1.0, 0.5, 0.0))
    assert not gone.any()
    left, _top, right, _bottom = ui.stage_area
    for x1, x2 in ((left, left + 100), (200, 440), (right - 100, right)):
        assert 0.4 < half[:, x1:x2].max() / whole[:, x1:x2].max() < 0.6


def test_message_at_the_end_is_above_everything():
    ui = make_ui()
    picture = np.full((512, 512, 3), 200, dtype=np.uint8)
    frame = compose(ui, picture=picture, banner="Closing safely...", welcome=["Draw something"],
                    help_for="save", status=StatusInfo(True, False, True, notice="Saved"))
    canvas = part(frame, ui.canvas_area)
    assert np.all(canvas[100, 100] == 70)  # the picture is dimmed
    assert canvas[250:262, 200:310].max() > 220  # white letters on a dark panel
    assert canvas[240, 256].max() < 60
    assert np.all(canvas[490, 100:400] == 70)  # no notice


# -- progress -------------------------------------------------------------------

@pytest.mark.parametrize("progress, filled", [(0.25, 124), (0.5, 248), (1.0, 496)])
def test_line_of_the_progress_grows_from_the_left(progress, filled):
    ui = make_ui()
    line = part(compose(ui, progress=progress, tool="colour_1"), ui.progress_area)
    is_red = np.all(line == (43, 53, 216), axis=2)
    assert is_red.shape[1] == 496
    assert np.all(is_red[:, :filled]) and not np.any(is_red[:, filled:])


def test_there_is_no_line_without_progress():
    ui = make_ui()
    area = ui.progress_area
    row = part(compose(ui, progress=0.0), (area[0], area[1] - 2, area[2], area[3] + 2))
    assert row.max() < 30


# -- what the picture is doing ----------------------------------------------------

@pytest.mark.parametrize("painting, varying, has_picture, text", [
    (False, False, False, ""), (False, True, False, ""), (True, False, False, "painting"),
    (True, False, True, "painting"), (True, True, True, "varying"), (False, False, True, "done"),
])
def test_state_of_the_picture_in_a_word(painting, varying, has_picture, text):
    assert state_text(StatusInfo(painting, varying, has_picture)) == text


def test_state_is_shown_in_the_prompt_field_unless_it_is_edited():
    ui = make_ui()

    def right_part(status, **edit):
        frame = compose(ui, status=status, prompt=PromptInfo("sky", **edit))
        return part(frame, ui.prompt_area)[4:-4, -90:-20]

    done = StatusInfo(False, False, True)
    assert changed(right_part(STATUS), right_part(done)).any()
    assert np.array_equal(right_part(STATUS, editing=True), right_part(done, editing=True))


# -- messages -----------------------------------------------------------------------

def _message(ui, **values):
    """The part of the window that a message is in."""
    x1, _y1, x2, y2 = ui.stage_area
    return part(compose(ui, status=StatusInfo(False, False, True, **values)),
                (x1, y2 - 40, x2, y2 - 6))


def test_notice_is_shown_in_the_middle_and_as_wide_as_its_text():
    ui = make_ui()
    x1, _y1, x2, _y2 = bounds(changed(_message(ui), _message(ui, notice="Saved")))
    assert abs((x1 + x2) / 2 - 256) <= 1
    assert abs((x2 - x1) - (text_size("Saved", 12)[0] + 26)) <= 1


def test_error_has_a_red_dot_and_shows_its_first_line():
    ui = make_ui()

    def is_red(message):
        return np.count_nonzero(np.all(message == ui.look.error, axis=2)) > 15

    message = _message(ui, error="Out of memory")
    assert is_red(message) and not is_red(_message(ui, notice="Out of memory"))
    assert np.array_equal(message, _message(ui, error="Out of memory\nmore of it"))


@pytest.mark.parametrize("size", [(512, 512), (64, 64)])
@pytest.mark.parametrize("kind", ["notice", "error"])
def test_long_message_stays_on_the_stage(size, kind):
    ui = make_ui(size)
    x1, _y1, x2, _y2 = bounds(changed(_message(ui), _message(ui, **{kind: "too long " * 40})))
    assert x1 >= 7 and x2 <= ui.stage_area[2] - ui.stage_area[0] - 7


@pytest.mark.parametrize("size", [(512, 512), (64, 64)])
@pytest.mark.parametrize("beside", [
    {"slider": ("size", 0.5)}, {"slider": ("quality", 0.5)}, {"help_for": "size"},
    {"help_for": "clear"}, {"help_for": "eraser"}, {"help_for": "undo"},
])
def test_message_makes_room_for_what_is_open(size, beside):
    ui = make_ui(size, glow=0.0)
    noticed = StatusInfo(False, False, True, notice="a message that needs a lot of room here")
    nothing, message = compose(ui), changed(compose(ui), compose(ui, status=noticed))
    x1, y1, x2, y2 = bounds(changed(nothing, compose(ui, **beside)))
    moved = changed(compose(ui, **beside), compose(ui, status=noticed, **beside))
    ui_state = part(message, ui.prompt_area)
    ui_state[:] = False  # it says "done" there
    part(moved, ui.prompt_area)[:] = False
    assert not moved[y1:y2, x1:x2].any()
    assert np.count_nonzero(moved) == np.count_nonzero(message)
    assert is_inside(bounds(moved), ui.stage_area)


def test_notice_is_shown_before_an_error():
    """An error can stay for long; it must not hide what comes after it."""
    ui = make_ui()
    assert np.array_equal(_message(ui, notice="Saved", error="Out of memory"),
                          _message(ui, notice="Saved"))


# -- prompt field ---------------------------------------------------------------

def _field(ui, text="neon city", **edit):
    return part(compose(ui, prompt=PromptInfo(text, **edit)), ui.prompt_area)


def test_prompt_field_is_hit_inside_only():
    ui = make_ui()
    x1, y1, x2, y2 = ui.prompt_area
    assert ui.on_prompt(x1, y1) and ui.on_prompt(x2 - 1, y2 - 1)
    assert not ui.on_prompt(x2, y1) and not ui.on_prompt(x1, y2)
    assert not make_ui(show_prompt_box=False).on_prompt(x1, y1)


def test_every_place_in_the_text_can_be_clicked():
    ui = make_ui()
    x1, _y1, x2, _y2 = ui.prompt_area
    places = [ui.prompt_cursor_index("abcdef", 6, x) for x in range(x1, x2)]
    assert places == sorted(places)
    assert set(places) == set(range(7))


@pytest.mark.parametrize("cursor", [0, 80, 160])
def test_click_in_a_long_prompt_reaches_the_part_that_is_shown(cursor):
    ui = make_ui()
    x1, _y1, x2, _y2 = ui.prompt_area
    text = "abcdefgh" * 20
    places = [ui.prompt_cursor_index(text, cursor, x) for x in range(x1, x2)]
    assert places == sorted(places)
    assert places[0] <= cursor <= places[-1]
    assert places[-1] - places[0] > 20


def test_long_prompt_does_not_slow_the_window_down():
    ui = make_ui()
    prompt = PromptInfo("a long prompt " * 11, editing=True, cursor=100)
    compose(ui, prompt=prompt)
    took = []
    for _ in range(20):
        started = time.perf_counter()
        compose(ui, prompt=prompt)
        ui.prompt_cursor_index(prompt.text, prompt.cursor, 300)
        took.append(time.perf_counter() - started)
    assert np.median(took) < 0.012  # about 3 ms on a usual computer


def test_text_and_placeholder_are_drawn():
    ui = make_ui()
    pictures = [_field(ui, text) for text in ("neon city", "blue lake", "")]
    assert np.any(pictures[0] != pictures[1])
    assert np.any(pictures[1] != pictures[2])


def test_editing_lights_up_the_edge_and_shows_the_cursor():
    ui = make_ui()
    assert tuple(_field(ui, editing=True)[0, 256]) == ui.look.accent
    assert _field(ui)[0, 256].max() < 60
    cursor = changed(_field(ui, editing=True, cursor=4),
                     _field(ui, editing=True, cursor=4, cursor_visible=True))
    assert np.count_nonzero(np.any(cursor, axis=0)) == 1


def test_length_turns_red_at_the_limit():
    ui = make_ui(prompt_max_chars=9)

    def is_red(text):
        length = _field(ui, text, editing=True)[:, -70:-20].astype(int)
        return (length[:, :, 2] - length[:, :, 0]).max() > 80

    assert is_red("neon city") and not is_red("neon cit")


def test_selected_text_is_highlighted():
    ui = make_ui()

    def width(start, end):
        differs = changed(_field(ui, editing=True, cursor=4),
                          _field(ui, editing=True, cursor=4, selection=(start, end)))
        return np.count_nonzero(np.any(differs, axis=0))

    assert 0 < width(0, 4) < width(0, 9)


@pytest.mark.parametrize("cursor", [0, 80, 160])
def test_long_prompt_stays_left_of_its_counter(cursor):
    ui = make_ui()

    def right_part(text):
        field = _field(ui, text, editing=True, cursor=cursor, cursor_visible=True,
                       selection=(0, len(text)))
        return field[4:-4, -80:-20]

    assert np.array_equal(right_part("x" * 160), right_part("W" * 160))

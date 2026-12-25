"""The window around the picture: where everything is, and how it looks."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from cv_scribble_diffusion.config import AppConfig, Size
from cv_scribble_diffusion.ui.icons import icon
from cv_scribble_diffusion.ui.look import LOOKS
from cv_scribble_diffusion.ui.palette import BRUSH_SIZE, Palette, tools_with
from cv_scribble_diffusion.ui.prompt_box import PromptBox, PromptInfo
from cv_scribble_diffusion.ui.room import Room
from cv_scribble_diffusion.ui.shapes import (
    Colour,
    box,
    disc,
    paint,
    paint_centred,
    ring,
    soft_box,
)
from cv_scribble_diffusion.ui.slider import Slider
from cv_scribble_diffusion.ui.strip import STRIP_WIDTH, Controls, Strip
from cv_scribble_diffusion.ui.text import draw_text, shortened, text_size
from cv_scribble_diffusion.ui.toolbar import QUALITY, Toolbar
from cv_scribble_diffusion.utils.colorspace import gray_to_bgr, rgba_to_bgr
from cv_scribble_diffusion.utils.geometry import Region, contains, overlap

# All sizes and lengths are for a scale of 1.

_MARGIN = 16  # around the canvas where nothing else is
_STRIP_GAP = 12  # on both sides of a strip
_SMALLEST_STAGE = (400, 340)  # or the controls would not fit beside a small canvas
_CORNER = 10  # radius of the corners of the canvas

_PROGRESS_GAP = 6
_PROGRESS_INSET = 8
_PROGRESS_LINE = 2
_PROGRESS_BLUR = 3
_PROGRESS_STRENGTHS = (0.10, 0.6)  # of the whole way, and of the light around the line
_PROMPT_GAP = 14
_PROMPT_HEIGHT = 48

_LABEL_SIZE = 11.5
_LABEL_STRENGTH = 0.55
_WELCOME_SIZES = (21, 12)  # of the first line and the others
_WELCOME_LINE_HEIGHT = 20
_SCRIBBLE = 130
_SCRIBBLE_LINE = 2.6

_BESIDE = 8  # between the edge of the canvas and what lies on it
_PANEL_HEIGHT = 30
_PANEL_PADDING = 13
_PANEL_STRENGTH = 0.94
_TEXT_SIZE = 12
_KEY_SIZE = 10.5
_KEY_GAP = 16
_NOTICE_WEAKEST = 0.55  # it can still be read while the controls step back
_ERROR_DOT = 3.5

_BANNER_SIZE = 17
_BANNER_HEIGHT = 48
_BANNER_DIMMED = 0.35  # what is left of the canvas behind it

_ERASER_SHADOW_STRENGTH = 0.7
_DARKEST_ACCENT = 90  # brightness, from 0 to 255


@dataclass(frozen=True)
class StatusInfo:
    """What the window says about the picture and what happened."""
    painting: bool     # whether a picture is on its way
    varying: bool      # whether other pictures follow, not better ones
    has_picture: bool
    notice: Optional[str] = None
    error: Optional[str] = None


class UIOverlay:
    """Lays out the window, draws it, and finds what is at a mouse position."""

    def __init__(self, cfg: AppConfig, scale: float = 1.0):
        ui = cfg.ui
        self.scale = scale
        self.look = LOOKS[ui.look]
        self.tools = tools_with(ui.brush_colours)
        self._display_size = cfg.present_size
        margin, strip = self._scaled(_MARGIN), self._scaled(STRIP_WIDTH)
        strip_gap = self._scaled(_STRIP_GAP)
        beside = strip + 2 * strip_gap

        # The canvas is in the middle of the stage, which is larger only if it has to be.
        canvas_width, canvas_height = map(self._scaled, cfg.present_size)
        stage_width = max(canvas_width, self._scaled(_SMALLEST_STAGE[0]))
        stage_height = max(canvas_height, self._scaled(_SMALLEST_STAGE[1]))
        left, top = beside if ui.show_palette else margin, margin
        right, bottom = left + stage_width, top + stage_height
        self.stage_area: Region = (left, top, right, bottom)
        x, y = left + (stage_width - canvas_width) // 2, top + (stage_height - canvas_height) // 2
        self.canvas_area: Region = (x, y, x + canvas_width, y + canvas_height)
        width = right + (beside if ui.show_toolbar else margin)

        self._strips: List[Tuple[Strip, Region]] = []
        size, corner = (strip, stage_height), strip / 2
        if ui.show_palette:
            self.palette = Palette(self.tools, size, self.look, scale)
            self._strips.append((self.palette, (strip_gap, top, strip_gap + strip, bottom)))
        if ui.show_toolbar:
            self.toolbar = Toolbar(size, self.look, scale)
            self._strips.append((
                self.toolbar, (right + strip_gap, top, right + strip_gap + strip, bottom)))
        rounded = [(area, corner) for _strip, area in self._strips]

        inset, y = self._scaled(_PROGRESS_INSET), bottom + self._scaled(_PROGRESS_GAP)
        self.progress_area: Region = (
            left + inset, y, right - inset, y + max(1, self._scaled(_PROGRESS_LINE)))
        self.prompt_area: Optional[Region] = None
        if ui.show_prompt_box:
            top = bottom + self._scaled(_PROMPT_GAP)
            height = self._scaled(_PROMPT_HEIGHT)
            bottom = top + height
            self.prompt_area = (left, top, right, bottom)
            self._prompt_box = PromptBox(
                (stage_width, height), ui.prompt_max_chars, self.look, scale)
            rounded.append((self.prompt_area, height / 2))
        self.window_size: Size = (width, bottom + margin)

        self._sliders: Dict[str, Slider] = {
            BRUSH_SIZE: Slider("thin", "thick", self.look, scale),
            QUALITY: Slider("faster", "finer", self.look, scale)}
        self._room = Room(self.window_size, self.canvas_area, rounded, self.look, ui.glow, scale)

    def _scaled(self, length: float) -> int:
        return round(length * self.scale)

    # -- mouse positions ------------------------------------------------------

    def action_at(self, x: int, y: int) -> Optional[str]:
        """The action of the control at a window position, or None."""
        for strip, area in self._strips:
            if contains(area, x, y):
                return strip.action_at(x - area[0], y - area[1])
        return None

    def shows(self, action: str) -> bool:
        """Whether there is a control for this *action*."""
        return any(action in strip.areas for strip, _area in self._strips)

    def area_of(self, action: str) -> Region:
        """Where the control for an *action* is in the window."""
        for strip, (left, top, _right, _bottom) in self._strips:
            if action in strip.areas:
                x1, y1, x2, y2 = strip.areas[action]
                return left + x1, top + y1, left + x2, top + y2
        raise KeyError(action)

    def on_canvas(self, x: int, y: int) -> bool:
        """Whether a window position is on the canvas."""
        return contains(self.canvas_area, x, y)

    def canvas_position(self, x: int, y: int) -> Tuple[int, int]:
        """Translate a window position, also one outside the canvas, to the display size."""
        x1, y1, x2, y2 = self.canvas_area
        width, height = self._display_size
        return (x - x1) * width // (x2 - x1), (y - y1) * height // (y2 - y1)

    def on_prompt(self, x: int, y: int) -> bool:
        """Whether a window position is in the prompt field."""
        return self.prompt_area is not None and contains(self.prompt_area, x, y)

    def prompt_cursor_index(self, text: str, cursor: int, x: int) -> int:
        """The place in the prompt closest to a window position."""
        return self._prompt_box.cursor_index(text, cursor, x - self.prompt_area[0])

    def slider_area(self, action: str) -> Region:
        """Where the slider that this *action* opens is in the window: beside its control."""
        return self._area_beside(action, self._sliders[action].size)

    def slider_value(self, action: str, x: int) -> float:
        """The value of that slider at a window position, from 0 to 1."""
        return self._sliders[action].value_at(x - self.slider_area(action)[0])

    def _area_beside(self, action: str, size: Size) -> Region:
        """A place of this *size* on the stage, next to the control for an *action*."""
        x1, y1, _x2, y2 = self.area_of(action)
        left, top, right, bottom = self.stage_area
        (width, height), gap = size, self._scaled(_BESIDE)
        x = left + gap if x1 < left else right - gap - width
        y = min(max((y1 + y2 - height) // 2, top), bottom - height)
        return x, y, x + width, y + height

    # -- drawing --------------------------------------------------------------

    def compose_frame(self, picture: np.ndarray, ink: Optional[np.ndarray], progress: float,
                      status: StatusInfo, prompt: PromptInfo, controls: Controls,
                      colours: Optional[np.ndarray] = None,
                      eraser: Optional[Tuple[int, int, int]] = None,
                      welcome: Sequence[str] = (), welcome_strength: float = 1.0,
                      help_for: Optional[str] = None,
                      slider: Optional[Tuple[str, float]] = None,
                      banner: Optional[str] = None) -> np.ndarray:
        """Draw the whole window.

        *picture* is BGR and *ink*, the strokes to show on top of it, is gray,
        both at display size. *colours* is RGBA, for the strokes that have one.
        *progress* runs from 0 to 1. *eraser* is the place (x, y) and radius of
        an eraser over the canvas, *welcome* some lines of text for an empty one
        and *welcome_strength* how strongly they show, from 0 to 1. *help_for* is
        the action whose control is explained, *slider* the action of the open
        slider and its value, and *banner* a message above all else.
        """
        accent, strength = self._accent_of(controls.tool), controls.strength
        room = self._room.lit_by(picture)
        frame = room.copy()

        canvas = _part(frame, self.canvas_area)
        drawing = picture if ink is None else _with_strokes(picture, ink, colours)
        height, width = canvas.shape[:2]
        cv2.resize(drawing, (width, height), dst=canvas, interpolation=(
            cv2.INTER_CUBIC if self.scale > 1 else cv2.INTER_AREA))
        if eraser is not None:
            self._draw_eraser(canvas, *eraser)
        if banner:
            cv2.convertScaleAbs(canvas, dst=canvas, alpha=_BANNER_DIMMED)
        _round_corners(canvas, _part(room, self.canvas_area), self._scaled(_CORNER))

        for strip, area in self._strips:
            strip.draw(_part(frame, area), controls, accent)
        self._draw_progress(frame, progress, accent)
        if self.prompt_area is not None:
            self._prompt_box.draw(_part(frame, self.prompt_area), prompt, state_text(status),
                                  accent, strength)

        if banner:
            self._draw_banner(frame, banner)
            return frame
        if welcome and welcome_strength > 0:
            self._draw_welcome(frame, welcome, welcome_strength)
        taken = None
        if slider is not None:
            action, value = slider
            taken = self.slider_area(action)
            self._sliders[action].draw(_part(frame, taken), value, accent)
        elif help_for is not None:
            taken = self._draw_help(frame, help_for)
        self._draw_message(frame, status, max(strength, _NOTICE_WEAKEST), taken)
        return frame

    def _accent_of(self, action: str) -> Colour:
        """What a tool lights up in: its colour, made lighter if it would not show."""
        colour = next((tool.colour for tool in self.tools if tool.action == action), None)
        if colour is None:
            return self.look.accent
        colour = colour[::-1]
        dark, light = _brightness(colour), _brightness(self.look.ink)
        share = max(0.0, (_DARKEST_ACCENT - dark) / (light - dark)) if light > dark else 0.0
        return tuple(round(own + (ink - own) * share)
                     for own, ink in zip(colour, self.look.ink, strict=True))

    def _draw_eraser(self, canvas: np.ndarray, x: int, y: int, radius: int):
        """Draw a ring around what the eraser removes at a position of the display size."""
        share = canvas.shape[1] / self._display_size[0]
        x, y, radius = round(x * share), round(y * share), radius * share
        # Without the wider one behind it, it would not show on a light picture.
        paint_centred(canvas, ring(radius, 3 * self.scale), x, y, self.look.panel,
                      _ERASER_SHADOW_STRENGTH)
        paint_centred(canvas, ring(radius, 1.2 * self.scale), x, y, self.look.ink)

    def _draw_progress(self, frame: np.ndarray, progress: float, accent: Colour):
        """Draw a line of light that grows from the left. There is none without progress."""
        if progress <= 0:
            return
        x1, y1, x2, y2 = self.progress_area
        width, height = x2 - x1, y2 - y1
        whole, light = _PROGRESS_STRENGTHS
        paint(frame, box(width, height), x1, y1, self.look.ink, whole)
        reached = frame[:, :x1 + round(width * progress)]
        soft = soft_box(width, height, _PROGRESS_BLUR * self.scale)
        margin = (soft.shape[0] - height) // 2
        paint(reached, soft, x1 - margin, y1 - margin, accent, light)
        paint(reached, box(width, height), x1, y1, accent)

    def _draw_welcome(self, frame: np.ndarray, lines: Sequence[str], strength: float):
        """Fill an empty canvas: what to do in the middle, and the names of the controls."""
        look, size = self.look, _LABEL_SIZE * self.scale
        left, top, right, bottom = self.stage_area
        gap = self._scaled(_PANEL_PADDING)
        for strip, area in self._strips:
            on_the_left = area[0] < left
            for action, label in strip.labels.items():
                draw_text(frame, label, left + gap if on_the_left else right - gap,
                          area[1] + strip.middle_of(action), size, look.ink,
                          _LABEL_STRENGTH * strength, align=0 if on_the_left else 1)

        x, y = (left + right) // 2, (top + bottom) // 2
        paint_centred(frame, icon("scribble", _SCRIBBLE * self.scale, _SCRIBBLE_LINE * self.scale),
                      x, y - self._scaled(2 * _WELCOME_LINE_HEIGHT), look.ink, strength)
        for number, line in enumerate(lines):
            draw_text(frame, line, x, y + self._scaled(
                          (number + (0.4 if number else 0)) * _WELCOME_LINE_HEIGHT),
                      _WELCOME_SIZES[min(number, 1)] * self.scale,
                      look.muted if number else look.ink, strength, align=0.5)

    def _draw_message(self, frame: np.ndarray, status: StatusInfo, strength: float,
                      taken: Optional[Region]):
        """Show a notice or an error at the lower edge of the stage, or above what is there."""
        # A notice comes first: it answers what the user just did and is gone in
        # seconds, while an error can stay for longer.
        is_error = not status.notice and bool(status.error)
        text = status.notice or (status.error or "").partition("\n")[0]  # the log has all of it
        if not text:
            return
        size, padding = _TEXT_SIZE * self.scale, self._scaled(_PANEL_PADDING)
        dot = padding if is_error else 0
        left, _top, right, bottom = self.stage_area
        text = shortened(text, size, right - left - 2 * self._scaled(_BESIDE) - 2 * padding - dot)
        width = text_size(text, size)[0] + 2 * padding + dot
        gap, height = self._scaled(_BESIDE), self._scaled(_PANEL_HEIGHT)
        x, y = (left + right - width) // 2, bottom - gap - height
        if taken is not None and overlap(taken, (x, y, x + width, y + height)):
            y = taken[1] - gap - height
        middle = self._draw_panel(frame, x, y, width, strength)
        if is_error:
            paint_centred(frame, disc(_ERROR_DOT * self.scale), x + padding + dot // 5, middle,
                          self.look.error, strength)
        draw_text(frame, text, x + padding + dot, middle, size, self.look.ink, strength)

    def _draw_help(self, frame: np.ndarray, action: str) -> Region:
        """Say beside a control what it does, and which key does the same. Returns where."""
        strip = next(strip for strip, _area in self._strips if action in strip.areas)
        text, key = strip.help_for(action)
        size, key_size = _TEXT_SIZE * self.scale, _KEY_SIZE * self.scale
        padding = self._scaled(_PANEL_PADDING)
        width = text_size(text, size)[0] + 2 * padding
        if key:
            width += self._scaled(_KEY_GAP) + text_size(key, key_size)[0]
        area = self._area_beside(action, (width, self._scaled(_PANEL_HEIGHT)))
        x, y, right, _bottom = area
        middle = self._draw_panel(frame, x, y, width)
        draw_text(frame, text, x + padding, middle, size, self.look.ink)
        draw_text(frame, key, right - padding, middle, key_size, self.look.muted, align=1)
        return area

    def _draw_panel(self, frame: np.ndarray, x: int, y: int, width: int,
                    strength: float = 1.0) -> int:
        """Draw what a text is on. Returns how far down its middle is."""
        height = self._scaled(_PANEL_HEIGHT)
        paint(frame, box(width, height, height / 2), x, y, self.look.panel,
              _PANEL_STRENGTH * strength)
        return y + height // 2

    def _draw_banner(self, frame: np.ndarray, message: str):
        """Write a message in the middle of the stage."""
        left, top, right, bottom = self.stage_area
        size, height = _BANNER_SIZE * self.scale, self._scaled(_BANNER_HEIGHT)
        width = text_size(message, size)[0] + height
        x, y = (left + right) // 2, (top + bottom) // 2
        paint_centred(frame, box(width, height, height / 2), x, y, self.look.panel,
                      _PANEL_STRENGTH)
        draw_text(frame, message, x, y, size, self.look.ink, align=0.5)


def _with_strokes(picture: np.ndarray, ink: np.ndarray, colours: Optional[np.ndarray]
                  ) -> np.ndarray:
    """The picture with the strokes on top: lighter, or in their own colour."""
    drawing = cv2.add(picture, gray_to_bgr(ink))
    if colours is not None:
        coloured = cv2.min(colours[:, :, 3], ink)
        cv2.copyTo(rgba_to_bgr(colours), coloured, drawing)
    return drawing


def _part(frame: np.ndarray, area: Region) -> np.ndarray:
    """A view of *area*: drawing into it cannot reach the rest of the frame."""
    x1, y1, x2, y2 = area
    return frame[y1:y2, x1:x2]


def _round_corners(canvas: np.ndarray, behind: np.ndarray, radius: int):
    """Let what is *behind* the canvas show at its corners."""
    height, width = canvas.shape[:2]
    outside = 255 - box(2 * radius, 2 * radius, radius)
    for top, y in ((0, 0), (radius, height - radius)):
        for left, x in ((0, 0), (radius, width - radius)):
            paint(canvas, outside[top:top + radius, left:left + radius], x, y,
                  behind[y:y + radius, x:x + radius])


def _brightness(colour: Colour) -> float:
    blue, green, red = colour
    return 0.114 * blue + 0.587 * green + 0.299 * red


def state_text(status: StatusInfo) -> str:
    """What the picture is doing, in a word."""
    if status.painting:
        return "varying" if status.varying else "painting"
    return "done" if status.has_picture else ""

"""What is on the canvas below the strokes, advanced by the display loop.

It has two layers. Below is the picture, which hands over to the next one. Above it is
the paint: it spreads from new ink at once, long before a picture can answer that. The
picture then sets out from where the paint is, and hides it. The paint has little
strength on a picture, so it shows on an empty canvas and only hints at itself elsewhere.
A variation, which can look entirely different, grows out of all the strokes. A better
picture is so much like the one before that it takes over everywhere at the same time.

Every change starts from what is on the screen at that moment, so nothing jumps. How the
paint looks and spreads is up to the style; nothing in here depends on which one it is.
"""

import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from cv_scribble_diffusion.config import AppConfig, Size
from cv_scribble_diffusion.generation.drawing import StrokeColour
from cv_scribble_diffusion.generation.interfaces import EngineView, Preview
from cv_scribble_diffusion.ui.reveal.fields import smooth
from cv_scribble_diffusion.ui.reveal.front import Front
from cv_scribble_diffusion.ui.reveal.handover import Handover, Shown
from cv_scribble_diffusion.ui.reveal.paints import Paint
from cv_scribble_diffusion.ui.reveal.spreads import Spread
from cv_scribble_diffusion.ui.reveal.styles import STYLES
from cv_scribble_diffusion.utils.colorspace import rgb_to_bgr
from cv_scribble_diffusion.utils.geometry import Region, scale_region
from cv_scribble_diffusion.utils.strokes import resize_strokes

_MOST_CELLS = 256  # along the longer side of the picture
_LEAST_CELL = 2  # pixels
_LEAST_FADE = 0.15  # seconds, for pictures that come faster than one can follow
_STYLE_FADE = 0.4  # seconds in which the paint of another style goes
_SOFT_EDGE = 8  # pixels in which a preview blends into what is around it
_ON_PICTURE = 0.15  # the share of its strength that paint has on a picture
_UNCOLOURED = (74, 81, 96)  # paint of strokes whose colour the models choose, as RGB


@dataclass(frozen=True, eq=False)
class _News:
    """The part of a picture that answers new strokes."""
    region: Region       # around it, at display size
    weight: np.ndarray   # how much of a preview shows there
    strokes: np.ndarray  # the cells with the new strokes


class Animator(EngineView):
    """Shows what is drawn and what the engine makes of it. Owns the frame on the screen."""

    def __init__(self, cfg: AppConfig, rng: Optional[np.random.Generator] = None):
        """*rng* decides the shapes of the paint, which differ from start to start without it."""
        self._cfg = cfg.reveal
        self._size = cfg.present_size
        self._picture_size = cfg.inference.image_size
        self._grid = _grid_for(self._picture_size)
        self._cell = self._picture_size[0] / self._grid[0]  # pixels of the picture

        self._limit = cfg.inference.mask_dilate / self._cell  # of how far paint spreads
        self._rng = rng or np.random.default_rng()
        self._paint, self._spread, self._front = self._parts_of(cfg.reveal.style)

        self._lock = threading.Lock()
        self._shown = threading.Event()
        self._cycle = 0  # tells a late preview that its cycle is over
        width, height = self._size
        self._show(np.zeros((height, width, 3), dtype=np.uint8))

    # -- display loop ---------------------------------------------------------

    def add_ink(self, ink: np.ndarray, colour: Optional[StrokeColour], width: float):
        """Let paint spread from *ink*, a mask of the picture's size with new lines.

        They are *width* pixels wide and have a *colour* (red, green, blue), or None if
        the models choose it. Give the ink to the engine after that, or a picture of it
        would seem to have begun too early to answer it.
        """
        cells, width = resize_strokes(ink, self._grid), width / self._cell
        with self._lock:
            now = time.monotonic()
            if not self._front.wet:
                self._paint.clear()
            self._front.add(cells, (colour or _UNCOLOURED)[::-1], width, now)
            self._paint.add(cells, width, now)
            self._moving = True

    def use_style(self, name: str):
        """Let new ink spread in another of the STYLES. Paint that is still wet fades away."""
        paint, spread, front = self._parts_of(name)
        with self._lock:
            now = time.monotonic()
            if self._front.wet:
                picture = self._handover.shown(now)
                self._handover.begin_from(Shown(self._with_paint(picture), picture.cover),
                                          min(_STYLE_FADE, self._cfg.fade_seconds), now)
                self._moving = True
            self._paint, self._spread, self._front = paint, spread, front

    def _parts_of(self, style_name: str) -> Tuple[Paint, Spread, Front]:
        style = STYLES[style_name]
        paint = style.paint(self._grid, self._rng)
        spread = style.spread(self._grid, self._rng)
        return paint, spread, Front(spread, self._limit)

    def current_frame(self) -> np.ndarray:
        """Advance the animation to now and return the BGR frame to show."""
        with self._lock:
            if self._moving:
                self._advance(time.monotonic())
            return self._frame

    @property
    def progress(self) -> float:
        """How far the current picture is, from 0 to 1."""
        return self._progress

    # -- engine ---------------------------------------------------------------

    def generation_started(self, region: Optional[Region], new_strokes: Optional[np.ndarray],
                           new_area: Optional[np.ndarray], varied_strokes: Optional[np.ndarray]):
        started = time.monotonic()
        news = None
        if new_strokes is not None:
            news = self._news_in(region or (0, 0, *self._picture_size), new_strokes, new_area)
        varied = None
        if varied_strokes is not None:
            varied = resize_strokes(varied_strokes, self._grid) > 0
        with self._lock:
            self._cycle += 1
            self._news, self._varied = news, varied
            self._delays: Optional[np.ndarray] = None  # of the answer to them, once there is one
            self._delays_from = 0.0
            self._started = self._previewed = started
            self._progress = 0.0
            self._shown.set()

    def step_finished(self, step: int, total_steps: int, preview: Preview):
        share = (step + 1) / total_steps
        with self._lock:
            self._progress = share
            cycle, news = self._cycle, self._news
            # Where nothing is new, the picture so far is better than a preview.
            if news is None or share < self._cfg.start_threshold:
                return
            now = time.monotonic()
            seconds, self._previewed = now - self._previewed, now

        x1, y1, x2, y2 = news.region
        image = _to_frame(preview(), (x2 - x1, y2 - y1))

        with self._lock:
            if cycle != self._cycle:
                return  # cleared or undone while it was decoded
            frame = self._picture.image.copy()
            frame[y1:y2, x1:x2] = cv2.blendLinear(
                image, frame[y1:y2, x1:x2], news.weight, 1.0 - news.weight)
            self._hand_over(self._as_shown(frame), seconds, time.monotonic())

    def picture_ready(self, picture: Image.Image, seconds: float):
        shown = self._as_shown(_to_frame(np.asarray(picture), self._size))
        with self._lock:
            now = time.monotonic()
            self._progress = 1.0
            self._shown.clear()
            over = self._hand_over(shown, seconds, now)
            self._picture = shown
            self._front.answered(self._started, over, now)

    def picture_replaced(self, picture: Image.Image):
        frame = _to_frame(np.asarray(picture), self._size)
        with self._lock:
            self._show(frame)

    def wait_until_shown(self, timeout: float) -> bool:
        return self._shown.wait(timeout)

    # -- what comes from the engine ---------------------------------------------

    def _news_in(self, region: Region, strokes: np.ndarray, area: np.ndarray) -> _News:
        """The answer to new *strokes* in an *area* around them, two masks of the *region*."""
        x1, y1, x2, y2 = scale_region(region, self._picture_size, self._size)
        to_edge = cv2.distanceTransform(area, cv2.DIST_L2, cv2.DIST_MASK_5)
        weight = np.minimum(to_edge / _SOFT_EDGE, 1.0)
        return _News(
            region=(x1, y1, x2, y2),
            weight=cv2.resize(weight, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR),
            strokes=resize_strokes(self._whole(strokes, region), self._grid) > 0)

    def _whole(self, part: np.ndarray, region: Region) -> np.ndarray:
        """A mask of the whole picture with *part* in its *region* and 0 elsewhere."""
        width, height = self._picture_size
        x1, y1, x2, y2 = region
        whole = np.zeros((height, width), dtype=np.uint8)
        whole[y1:y2, x1:x2] = part
        return whole

    def _as_shown(self, frame: np.ndarray) -> Shown:
        """*frame* with how much of the paint it hides: nothing where it is black."""
        brightest = cv2.resize(frame, self._grid, interpolation=cv2.INTER_AREA).max(axis=2)
        # A picture has dark places of its own, which are small.
        brightest = cv2.morphologyEx(brightest, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return Shown(frame, cover=smooth((brightest.astype(np.float32) - 4) / 60))

    # -- layers; the lock is held -----------------------------------------------

    def _show(self, frame: np.ndarray):
        """Show *frame* at once and end every animation."""
        self._cycle += 1
        self._frame = frame
        self._picture = self._as_shown(frame)  # the latest whole one
        self._handover = Handover(self._picture)
        self._front.clear()
        self._moving = False  # whether the frame still changes
        self._news: Optional[_News] = None
        self._varied: Optional[np.ndarray] = None  # the cells with the strokes of a variation
        self._delays = None
        # When the cycle began, and when a preview of it was last shown, if there was one.
        self._started = self._previewed = 0.0
        self._progress = 0.0
        self._shown.set()

    def _hand_over(self, picture: Shown, seconds: float, now: float) -> np.ndarray:
        """Go to *picture*, which took some *seconds*. Returns when it is there in each cell."""
        fade = max(min(_LEAST_FADE, self._cfg.fade_seconds), min(seconds, self._cfg.fade_seconds))
        if self._varied is not None:
            delays = self._delays_of_variation(self._varied, picture, fade)
        elif self._news is None:
            delays = np.zeros_like(picture.cover)
        else:
            if self._delays is None:  # the first answer to these strokes
                self._delays, self._delays_from = self._delays_of(self._news, fade), now
            # What a preview has reached has the next one at once.
            delays = np.maximum(self._delays - np.float32(now - self._delays_from), 0.0)
        self._handover.begin(picture, delays, fade, now)
        self._moving = True
        return delays + np.float32(fade)

    def _delays_of(self, news: _News, longest: float) -> np.ndarray:
        """When the answer to new strokes arrives in each cell. It sets out from the paint."""
        there = news.strokes | ((self._front.presence > 0.3) & (self._front.age > 0))
        delays = np.minimum(_distance_to(there) / self._spread.speed, np.float32(longest))
        return cv2.GaussianBlur(delays, (0, 0), 1.5)

    def _delays_of_variation(self, strokes: np.ndarray, picture: Shown, longest: float
                             ) -> np.ndarray:
        """When a variation arrives in each cell. It sets out from all the *strokes*."""
        distance = _distance_to(strokes)
        # On an otherwise black canvas nothing would happen for most of the time.
        changes = (picture.cover > 0) | (self._picture.cover > 0)
        farthest = max(float(distance.max(initial=0.0, where=changes)), 1.0)
        return np.minimum(distance / farthest, 1.0) * np.float32(longest)

    def _advance(self, now: float):
        """Bring the frame up to date."""
        self._front.step(now)
        if self._front.wet:
            self._paint.step(now)
        self._frame = self._with_paint(self._handover.shown(now))
        over = now >= self._handover.ends
        if over:
            self._shown.set()
        self._moving = not (over and self._front.still(self._paint.settles))

    def _with_paint(self, picture: Shown) -> np.ndarray:
        front = self._front
        if not front.wet:
            return picture.image
        strength = self._paint.strength(front.age) * front.presence
        strength *= 1.0 - (1.0 - _ON_PICTURE) * picture.cover
        weight = cv2.resize(strength, self._size, interpolation=cv2.INTER_LINEAR)
        colours = cv2.resize(cv2.convertScaleAbs(front.colours), self._size,
                             interpolation=cv2.INTER_LINEAR)
        return cv2.blendLinear(colours, picture.image, weight, 1.0 - weight)


def _grid_for(size: Size) -> Size:
    """How many cells a picture of *size* (w, h) has in each direction."""
    share = min(_MOST_CELLS / max(size), 1 / _LEAST_CELL)
    width, height = (max(1, round(side * share)) for side in size)
    return width, height


def _to_frame(rgb: np.ndarray, size: Size) -> np.ndarray:
    """Convert a uint8 RGB picture to a BGR frame of *size* (w, h)."""
    return cv2.resize(rgb_to_bgr(rgb), size, interpolation=cv2.INTER_LINEAR)


def _distance_to(cells: np.ndarray) -> np.ndarray:
    """How many cells it is from each one to the closest of *cells*, a mask."""
    return cv2.distanceTransform(
        np.where(cells, np.uint8(0), np.uint8(255)), cv2.DIST_L2, cv2.DIST_MASK_5)

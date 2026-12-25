"""The strokes, the picture painted from them, and what is still to be painted."""

from dataclasses import dataclass, replace
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.utils.geometry import Region

StrokeColour = Tuple[int, int, int]  # red, green, blue

SOFT_EDGE = 8  # pixels in which a new part blends into what is around it


@dataclass(frozen=True)
class Quality:
    """How much work goes into one picture."""
    steps: int
    full_size: bool  # the quickest picture is a smaller one


@dataclass(frozen=True, eq=False)
class Areas:
    """Where a picture is to change. Both are masks of the whole picture."""
    painted: np.ndarray  # to be painted by the models
    emptied: np.ndarray  # to become black


@dataclass(frozen=True, eq=False)
class Drawing:
    """What has been drawn and painted so far, with all that is needed to paint on.

    A drawing is never changed: every edit makes a new one. An undo history is
    therefore a list of earlier drawings, and any thread can read one safely.

    Every picture is painted onto the *base*, and only because of the *unfinished*
    and the *erased* strokes. What is finished stays exactly as it is.

    The models may paint more than is to be seen. So there are the *scene*, which
    is all they painted, its *cover*, and the *picture* that results from both.
    """

    strokes: np.ndarray            # uint8 (h, w), above 0 where something is drawn
    colours: np.ndarray            # uint8 RGBA (h, w, 4), 0 where the models choose the colour
    prompt: str
    seed: int                      # which noise the picture is made of
    base: Image.Image              # RGB, the finished part of the scene
    base_cover: np.ndarray         # uint8 (h, w), how much of it shows, up to 255
    base_strokes: np.ndarray       # the strokes it was painted from
    unfinished: np.ndarray         # the strokes that are not finished in it
    picture: Image.Image           # RGB, the latest picture; at first of an earlier edit
    generated_strokes: np.ndarray  # the strokes that picture was generated from
    scene: Image.Image             # RGB, all that is painted; of its own latest picture
    cover: np.ndarray              # uint8 (h, w), how much of the scene shows
    quality: Optional[Quality] = None  # of the picture; None if it is of an earlier edit
    finished: bool = False         # whether the picture has reached the best quality
    automatic: bool = False        # made without the user, who has not touched it since
    edit: int = 0                  # rises with every edit of the user

    @classmethod
    def blank(cls, size: Size, prompt: str, seed: int) -> "Drawing":
        """A black picture of *size* (w, h) without strokes."""
        width, height = size
        nothing = np.zeros((height, width), dtype=np.uint8)
        everything = np.full((height, width), 255, dtype=np.uint8)
        black = Image.new("RGB", size)
        return cls(
            strokes=nothing, colours=np.zeros((height, width, 4), dtype=np.uint8),
            prompt=prompt, seed=seed, base=black, base_cover=everything, base_strokes=nothing,
            unfinished=nothing, picture=black, generated_strokes=nothing, scene=black,
            cover=everything)

    @property
    def has_strokes(self) -> bool:
        return bool(np.any(self.strokes))

    @property
    def has_picture(self) -> bool:
        """Whether there is anything to see in the picture."""
        return self.picture.getbbox() is not None

    @property
    def starts_from_nothing(self) -> bool:
        """Whether no part of the picture is finished."""
        return self.base.getbbox() is None

    @property
    def finished_strokes(self) -> np.ndarray:
        """The strokes that are finished in the base."""
        # Subtracting would leave the places where unfinished strokes cross.
        return np.where(self.unfinished > 0, np.uint8(0), self.strokes)

    @property
    def erased(self) -> np.ndarray:
        """The strokes that the base still shows although they are gone.

        One that was never finished is not among them: without it, the base is right again.
        """
        return np.where(self.strokes > 0, np.uint8(0), self.base_strokes)

    @property
    def needs_painting(self) -> bool:
        """Whether there is anything left to paint. If not, the base is the picture."""
        return bool(self.unfinished.any() or self.erased.any())

    # -- edits ----------------------------------------------------------------

    def with_ink(self, ink: np.ndarray, colour: Optional[StrokeColour] = None) -> "Drawing":
        """The drawing with *ink*, a uint8 mask of the same size, added to it.

        Without a *colour*, the models choose one, also where another stroke had one.
        """
        self._check(ink)
        drawing = self._going_on()
        colours = self.colours.copy()
        colours[ink > 0] = (*colour, 255) if colour else 0
        return replace(drawing, strokes=cv2.add(self.strokes, ink), colours=colours,
                       unfinished=cv2.max(drawing.unfinished, ink))

    def without(self, mask: np.ndarray) -> "Drawing":
        """The drawing without the strokes under *mask*, or itself if there are none."""
        self._check(mask)
        rubbed = mask > 0
        if not self.strokes[rubbed].any():
            return self
        drawing = self._going_on()

        def rest_of(strokes: np.ndarray) -> np.ndarray:
            return np.where(rubbed, np.uint8(0), strokes)

        return replace(
            drawing, strokes=rest_of(self.strokes),
            colours=np.where(rubbed[:, :, None], np.uint8(0), self.colours),
            unfinished=rest_of(drawing.unfinished),
            generated_strokes=rest_of(self.generated_strokes))

    def with_prompt(self, prompt: str) -> "Drawing":
        """The same strokes, to be painted for another prompt."""
        return replace(self._unpainted(), prompt=prompt)

    def with_seed(self, seed: int) -> "Drawing":
        """The same strokes, to be painted as another picture."""
        return replace(self._unpainted(), seed=seed)

    def _check(self, mask: np.ndarray):
        if mask.shape != self.strokes.shape or mask.dtype != np.uint8:
            raise ValueError(
                f"Strokes must be a uint8 array of shape {self.strokes.shape}, "
                f"not {mask.dtype} {mask.shape}")

    def _going_on(self) -> "Drawing":
        """The drawing for an edit of its strokes. A finished picture becomes the base."""
        if not self.finished:
            return replace(self, quality=None)
        return replace(self, base=self.scene, base_cover=self.cover, base_strokes=self.strokes,
                       unfinished=np.zeros_like(self.strokes), quality=None, finished=False)

    def _unpainted(self) -> "Drawing":
        """The drawing with everything to be painted again. The picture stays until then."""
        return replace(self, base=Image.new("RGB", self.picture.size),
                       base_cover=np.full_like(self.strokes, 255),
                       base_strokes=np.zeros_like(self.strokes), unfinished=self.strokes,
                       quality=None, finished=False)

    # -- pictures -------------------------------------------------------------

    def scene_with(self, result: Image.Image, region: Optional[Region], areas: Areas
                   ) -> Image.Image:
        """The scene after a cycle that generated *region*, or everything if None.

        Only the *areas* change: one is taken over from the result, the other becomes black.
        """
        if region is None:
            whole = result.resize(self.base.size)
        else:
            whole = self.base.copy()
            whole.paste(result, region)
        # Between the two, fading into what was there would leave a faint outline of it.
        weight = soft_edged(cv2.max(areas.painted, areas.emptied))
        scene = Image.composite(whole, self.base, Image.fromarray(weight))
        if areas.emptied.any():
            scene = Image.composite(scene, Image.new("RGB", scene.size),
                                    Image.fromarray(soft_edged(cv2.bitwise_not(areas.emptied))))
        return scene

    def painted(self, scene: Image.Image, cover: np.ndarray, quality: Quality, finished: bool
                ) -> "Drawing":
        """The drawing with another *scene*, of which only what the *cover* says is to be seen."""
        picture = scene
        if not np.all(cover == 255):
            picture = Image.composite(scene, Image.new("RGB", scene.size), Image.fromarray(cover))
        return replace(self, picture=picture, scene=scene, cover=cover,
                       generated_strokes=self.strokes, quality=quality, finished=finished)

    def showing(self, other: "Drawing") -> "Drawing":
        """The drawing with the picture of an *other* one, until it has its own."""
        return replace(self, picture=other.picture, generated_strokes=other.generated_strokes)


def soft_edged(area: np.ndarray) -> np.ndarray:
    """*area* fading out towards its edge, and nothing at all outside of it."""
    to_edge = cv2.distanceTransform(area, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # A narrow area needs a narrower edge, or it would show nowhere completely.
    width = max(1.0, min(SOFT_EDGE, float(to_edge.max()) / 2))
    return (np.minimum(to_edge / width, 1.0) * 255).astype(np.uint8)

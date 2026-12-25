"""Pure helpers that prepare the inputs of one generation cycle.

The crop and mask decisions live here so they can be tested on their own. No
threading, no model loading, no global state.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from cv_scribble_diffusion.config import SIZE_MULTIPLE, InferenceConfig, Size
from cv_scribble_diffusion.generation.drawing import Areas, Drawing
from cv_scribble_diffusion.utils.colorspace import gray_to_rgb
from cv_scribble_diffusion.utils.geometry import Region
from cv_scribble_diffusion.utils.strokes import resize_strokes, spread_colours, widen


def _aligned_span(start: int, end: int, limit: int) -> Tuple[int, int]:
    """Widen ``start..end`` to where the latents of the canvas begin and end.

    *limit*, the size of the canvas, is such a place itself.
    """
    start, end = max(0, start), min(limit, end)
    return start // SIZE_MULTIPLE * SIZE_MULTIPLE, -(-end // SIZE_MULTIPLE) * SIZE_MULTIPLE


def crop_around(strokes: np.ndarray, painted: np.ndarray, cfg: InferenceConfig
                ) -> Optional[Region]:
    """The part of the picture worth generating, or None for all of it.

    A crop around the *strokes* and all that is to be *painted* is faster and
    sharper than the whole picture, but only if it is clearly smaller, and the
    models need some room to work with.
    """
    left, top, right, bottom = _edges(strokes)
    pad = cfg.crop_pad
    left, top, right, bottom = left - pad, top - pad, right + pad, bottom + pad
    if painted.any():
        others = _edges(painted)
        left, top = min(left, others[0]), min(top, others[1])
        right, bottom = max(right, others[2]), max(bottom, others[3])
    full_height, full_width = strokes.shape
    x1, x2 = _aligned_span(left, right, full_width)
    y1, y2 = _aligned_span(top, bottom, full_height)

    if min(x2 - x1, y2 - y1) < cfg.crop_min_dim:
        return None
    if (x2 - x1) * (y2 - y1) >= cfg.crop_area_threshold * full_width * full_height:
        return None
    return (x1, y1, x2, y2)


def _edges(mask: np.ndarray) -> Region:
    """The smallest region with everything that is set in *mask*."""
    x, y, width, height = cv2.boundingRect(mask)
    return x, y, x + width, y + height


def new_strokes(drawing: Drawing) -> np.ndarray:
    """Mask of what was drawn since the picture was generated."""
    return cv2.subtract(drawing.strokes, drawing.generated_strokes)


def cut(mask: np.ndarray, region: Optional[Region]) -> np.ndarray:
    """The part of *mask* inside *region*, or all of it if None."""
    if region is None:
        return mask
    x1, y1, x2, y2 = region
    return mask[y1:y2, x1:x2]


def _binary(mask: np.ndarray) -> np.ndarray:
    """White where *mask* is set, black elsewhere."""
    return np.where(mask > 0, np.uint8(255), np.uint8(0))


@dataclass(frozen=True)
class CanvasNoise:
    """The noise a picture is made of, for one region of the canvas.

    It decides what the models see in the strokes. Because it belongs to the
    canvas, a place keeps its noise whatever part and size is generated, and so
    a better picture resembles the one before.
    """

    seed: int
    canvas_size: Size
    region: Region

    def values(self, channels: int, size: Size) -> np.ndarray:
        """float32 noise (channels, h, w) for latents of a picture of *size*."""
        width, height = (side // SIZE_MULTIPLE for side in self.canvas_size)
        canvas = np.random.default_rng(self.seed).standard_normal(
            (channels, height, width), dtype=np.float32)
        x1, y1, x2, y2 = (side // SIZE_MULTIPLE for side in self.region)
        # For a smaller picture some values are left out; mixing them would weaken the noise.
        columns, rows = (
            start + np.arange(wanted // SIZE_MULTIPLE) * (end - start) // (wanted // SIZE_MULTIPLE)
            for start, end, wanted in ((x1, x2, size[0]), (y1, y2, size[1])))
        return canvas[:, rows[:, None], columns]


@dataclass(frozen=True)
class InpaintInputs:
    """What one run of the models starts from. The images all have the same size."""

    init_image: Image.Image     # the picture so far
    inpaint_mask: Image.Image   # white where it may change
    control_image: Image.Image  # the strokes, white on black
    noise: CanvasNoise
    # RGBA, the colour each place is to have; alpha is 0 where the models choose it.
    # None if they choose it everywhere.
    colours: Optional[Image.Image] = None

    @property
    def size(self) -> Size:
        return self.init_image.size


def build_inpaint_inputs(drawing: Drawing, areas: Areas, region: Optional[Region],
                         full_size: Size, reach: int) -> InpaintInputs:
    """Prepare *region* at its own size, or if None the whole picture at *full_size*.

    The colour of a stroke counts up to *reach* pixels around it.
    """
    base, area = drawing.base, areas.painted
    if areas.emptied.any():
        base = base.copy()
        base.paste((0, 0, 0), mask=Image.fromarray(areas.emptied))
    colours = _wanted_colours(drawing, cv2.min(area, widen(drawing.strokes, reach)))
    if region is not None:
        strokes, area = cut(drawing.strokes, region), cut(area, region)
        init_image, colours = base.crop(region), colours and colours.crop(region)
    else:
        strokes = resize_strokes(drawing.strokes, full_size)
        area = resize_strokes(area, full_size)
        init_image = base.resize(full_size)
        colours = colours and colours.resize(full_size, Image.Resampling.NEAREST)
    canvas_size = drawing.base.size
    return InpaintInputs(
        init_image=init_image,
        inpaint_mask=Image.fromarray(_binary(area)),
        control_image=Image.fromarray(gray_to_rgb(_binary(strokes))),
        noise=CanvasNoise(drawing.seed, canvas_size, region or (0, 0, *canvas_size)),
        colours=colours,
    )


def _wanted_colours(drawing: Drawing, area: np.ndarray) -> Optional[Image.Image]:
    """The colours of the strokes, spread over the part of *area* that is closest to them."""
    if not np.any(cv2.min(drawing.colours[:, :, 3], area)):
        return None
    colours = spread_colours(drawing.colours, drawing.strokes)
    colours[:, :, 3] = cv2.min(colours[:, :, 3], area)
    return Image.fromarray(colours)

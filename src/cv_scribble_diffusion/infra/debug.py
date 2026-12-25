"""Optional debug images: what went into every generation, and what came out.

All public methods do nothing when ``DebugConfig.enabled`` is False, so call
sites need no guard clauses. If the images cannot be written, a warning says so
and the app goes on without them.
"""

import os
import time
from typing import Optional

from PIL import Image, ImageDraw

from cv_scribble_diffusion.config import DebugConfig
from cv_scribble_diffusion.infra.runtime_logging import get_logger
from cv_scribble_diffusion.utils.geometry import Region

logger = get_logger(__name__)


class DebugWriter:
    """Writes numbered images to a folder."""

    def __init__(self, cfg: DebugConfig):
        self._dir = cfg.dir
        self._enabled = cfg.enabled
        self._counter = 0
        if cfg.enabled:
            logger.info("Writing debug images to %s", os.path.abspath(cfg.dir))

    def save(self, tag: str, image: Image.Image):
        """Save *image* under the next number, with *tag* in its name."""
        if not self._enabled:
            return
        self._counter += 1
        name = f"{self._counter:04d}_{time.strftime('%H%M%S')}_{tag}.png"
        try:
            os.makedirs(self._dir, exist_ok=True)
            image.save(os.path.join(self._dir, name))
        except OSError as exc:
            self._enabled = False
            logger.warning("No more debug images, because they cannot be written: %s", exc)

    def save_cycle(self, picture: Image.Image, region: Optional[Region], inputs, steps: int):
        """Save what a cycle starts from; a crop is marked in green on the picture."""
        if not self._enabled:
            return
        marked = picture.copy()
        if region is not None:
            x1, y1, x2, y2 = region
            ImageDraw.Draw(marked).rectangle(
                (x1, y1, x2 - 1, y2 - 1), outline=(0, 255, 0), width=2)
        width, height = inputs.size
        self.save(f"picture_{steps}steps_{width}x{height}", marked)
        self.save("init", inputs.init_image)
        self.save("mask", inputs.inpaint_mask)
        self.save("control", inputs.control_image)
        if inputs.colours is not None:
            self.save("colours", inputs.colours)

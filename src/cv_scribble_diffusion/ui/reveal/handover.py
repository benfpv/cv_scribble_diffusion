"""How one picture takes over from another, at every place in its own time."""

from dataclasses import dataclass

import cv2
import numpy as np

from cv_scribble_diffusion.ui.reveal.fields import smooth


@dataclass(frozen=True, eq=False)
class Shown:
    """A picture on the screen."""
    image: np.ndarray  # BGR, at display size
    cover: np.ndarray  # how much of the paint below it hides, for every cell from 0 to 1


class Handover:
    """Goes to a picture from whatever is on the screen at that moment, so nothing jumps."""

    def __init__(self, picture: Shown):
        self._before = self._after = picture
        self._begun = 0.0
        self._delays = np.zeros_like(picture.cover)
        self._seconds = 0.0
        self.ends = 0.0

    def begin(self, picture: Shown, delays: np.ndarray, seconds: float, now: float):
        """Fade to *picture* within some *seconds*, for every cell after its delay."""
        self._before, self._after = self.shown(now), picture
        self._begun, self._delays, self._seconds = now, delays, seconds
        self.ends = now + float(delays.max()) + seconds

    def begin_from(self, screen: Shown, seconds: float, now: float):
        """Fade from what is on the *screen* to the same picture, everywhere at once."""
        self._before, self._begun, self._seconds = screen, now, seconds
        self._delays = np.zeros_like(screen.cover)
        self.ends = now + seconds

    def shown(self, now: float) -> Shown:
        """What is on the screen *now*. In the end this is the picture itself."""
        if now >= self.ends:
            return self._after
        before, after = self._before, self._after
        share = smooth((np.float32(now - self._begun) - self._delays) / self._seconds)
        width_and_height = after.image.shape[1::-1]
        weight = cv2.resize(share, width_and_height, interpolation=cv2.INTER_LINEAR)
        return Shown(
            image=cv2.blendLinear(after.image, before.image, weight, 1.0 - weight),
            cover=before.cover + (after.cover - before.cover) * share)

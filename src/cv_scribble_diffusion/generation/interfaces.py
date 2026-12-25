"""What the engine expects from the models it runs and from the front end it serves."""

from typing import Callable, Optional, Protocol

import numpy as np
from PIL import Image

from cv_scribble_diffusion.generation.inputs import InpaintInputs
from cv_scribble_diffusion.utils.geometry import Region

Preview = Callable[[], np.ndarray]           # decodes to uint8 RGB when it is called
StepCallback = Callable[[int, int, Preview], None]  # step from 0, how many there are, preview


class ModelError(Exception):
    """A model cannot be loaded or used. The message tells the user what to do."""


class PictureTooLargeError(Exception):
    """There is too little memory for a picture of this size."""


class PicturePipeline(Protocol):
    """Runs the models once."""

    def generate(self, inputs: InpaintInputs, prompt: str, steps: int,
                 on_step: StepCallback) -> Image.Image:
        """Return the generated picture, in the size of the inputs.

        The same inputs, prompt, and steps give the same picture. ``on_step``
        runs after every step. There can be more of them than *steps*, because
        some schedulers run the models twice for one. An exception that
        ``on_step`` raises ends the run.
        """


class EngineView:
    """What the engine tells its front end. Override what the front end needs.

    The calls come from the engine's own thread and hold it up, so return
    quickly. Only ``picture_replaced`` comes from the thread that cleared, erased,
    undid, or redid something. A ``generation_started`` or ``step_finished`` of the picture
    that was dropped can still be running then, or come right after it.
    """

    def generation_started(self, region: Optional[Region], new_strokes: Optional[np.ndarray],
                           new_area: Optional[np.ndarray], varied_strokes: Optional[np.ndarray]):
        """A picture is being generated for *region*, or for everything if None.

        *new_strokes* is a mask of that region with what was drawn since the
        last picture, *new_area* the wider area that answers it, which can be
        all of the region. Both are None if nothing was drawn, and the picture is
        refined or painted anew.

        *varied_strokes* is a mask of the whole picture with everything drawn if this
        will be a variation, another finished picture instead of a better one. Else it
        is None.
        """

    def step_finished(self, step: int, total_steps: int, preview: Preview):
        """A step is done, counted from 0. Calling *preview* takes a moment."""

    def picture_ready(self, picture: Image.Image, seconds: float):
        """The whole picture after a generation that took *seconds*."""

    def picture_replaced(self, picture: Image.Image):
        """Another picture is current at once, because of a clear, an undo, or a redo.

        Or because the strokes that were not finished yet are erased, so that the finished
        picture from before them is right again.
        """

    def wait_until_shown(self, timeout: float) -> bool:
        """Wait until the latest picture has been shown long enough to go on.

        Return whether it has. A variation is not started before that, unless something is
        drawn. A better picture of the same strokes does not wait, so it can be ready
        while the one before still fades in.
        """
        return True

"""The application: connects the window, the brush, the animation, and the engine.

The display loop runs on the main thread. It handles input, hands new ink to the
engine, and shows frames; the engine generates pictures on its own thread.
"""
import os
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from cv_scribble_diffusion.app.button_help import ButtonHelp
from cv_scribble_diffusion.app.calm import Calm, Fade
from cv_scribble_diffusion.app.input_controller import InputController
from cv_scribble_diffusion.app.keeper import DrawingKeeper
from cv_scribble_diffusion.app.prompt_editor import PromptEditor
from cv_scribble_diffusion.config import AppConfig
from cv_scribble_diffusion.generation.drawing import Drawing
from cv_scribble_diffusion.generation.engine import Engine, EngineStatus
from cv_scribble_diffusion.generation.interfaces import PicturePipeline
from cv_scribble_diffusion.generation.state import Mode, Phase
from cv_scribble_diffusion.infra.runtime_logging import get_logger
from cv_scribble_diffusion.ui.animator import Animator
from cv_scribble_diffusion.ui.brush import Brush
from cv_scribble_diffusion.ui.overlay import StatusInfo, UIOverlay
from cv_scribble_diffusion.ui.palette import AUTO, BRUSH_SIZE, Tool
from cv_scribble_diffusion.ui.reveal.styles import STYLES, style_after
from cv_scribble_diffusion.ui.strip import Controls
from cv_scribble_diffusion.ui.toolbar import QUALITY
from cv_scribble_diffusion.ui.windowing import (
    CloseWatch,
    fitting_scale,
    mouse_left,
    open_window,
    read_screen,
)
from cv_scribble_diffusion.utils.strokes import resize_colours, resize_strokes

logger = get_logger(__name__)


_EXIT_CONFIRM_SECONDS = 2.5
_CLOSING_NOTICE = "Closing safely..."
_INPUT_INTERVAL = 0.004  # seconds between two looks at the mouse and keyboard
_NOWHERE = (-1, -1)  # where the mouse is while it is not in the window


class App:
    """Owns the parts of the application and the display loop."""

    def __init__(self, cfg: AppConfig, pipeline: PicturePipeline):
        self.cfg = cfg
        self.animator = Animator(cfg)
        self.engine = Engine(cfg, pipeline, self.animator)
        self.brush = Brush(cfg)
        self._stroke_begins = False  # whether it has yet to change the drawing
        self._before_stroke: Drawing = self.engine.drawing
        self.mouse_at = _NOWHERE
        screen = read_screen()
        self._sees_mouse_leave = screen is not None  # only Windows tells
        self.ui = UIOverlay(cfg, fitting_scale(
            UIOverlay(cfg).window_size, screen, cfg.ui.window_scale))
        self.button_help = ButtonHelp()
        self._calm = Calm(cfg.ui.fade_controls)
        self._welcome_fade = Fade()
        self._welcome_lines: List[str] = []
        self.open_slider: Optional[str] = None  # the action that opened it
        self.prompt = PromptEditor(
            text=cfg.inference.prompt,
            max_chars=cfg.ui.prompt_max_chars,
            cursor_index_fn=self.ui.prompt_cursor_index,
            notify=self.notify,
            on_change=self._use_prompt,
        )
        self.input = InputController(self)
        # The models get what the prompt field shows, also if that is not all of it.
        if cfg.ui.show_prompt_box and self.prompt.text != cfg.inference.prompt:
            logger.warning("The prompt field cannot show all of the prompt in the settings. "
                           "The prompt is now: %s", self.prompt.text)
            self.engine.set_prompt(self.prompt.text)

        # What was drawn the last times is there to go back to, but never in the way.
        self.keeper = DrawingKeeper(cfg.ui.drawings_dir, lambda: self.engine.drawing,
                                    self._cannot_keep)
        self.engine.remember(self.keeper.load(cfg.inference.image_size))

        self.exit_triggered = False
        self.mask_visible = True
        self._style = cfg.reveal.style
        self._exit_armed_until = 0.0
        self._notice: Optional[str] = None
        self._notice_until = 0.0

        # What controls and shortcuts do, by name; each returns what to log.
        self._actions = {
            "save": self._save_picture,
            "undo": self._undo,
            "redo": self._redo,
            "vary": self._toggle_mode,
            "new": self._paint_anew,
            "clear": self._clear,
            "style": self._change_style,
            "mask": self._toggle_mask,
            "brush_dec": lambda: self._change_brush(-1),
            "brush_inc": lambda: self._change_brush(1),
            BRUSH_SIZE: lambda: self._toggle_slider(BRUSH_SIZE),
            QUALITY: lambda: self._toggle_slider(QUALITY),
            "tool_before": lambda: self._change_tool(-1),
            "tool_after": lambda: self._change_tool(1),
            **{tool.action: lambda tool=tool: self._take_tool(tool) for tool in self.ui.tools},
        }

        self._window = cfg.ui.app_title
        open_window(self._window, self.ui.window_size, screen, self.ui.look.room)
        cv2.setMouseCallback(self._window, self.input.handle_mouse)
        logger.debug("Window ready: size=%s scale=%.2f", self.ui.window_size, self.ui.scale)

    # -- actions --------------------------------------------------------------

    def perform(self, action: str, source: str):
        """Carry out what a control or its keyboard shortcut is for."""
        if action == "exit":
            self._request_exit(source)
            return
        self.disarm_exit()
        logger.info("[%s] %s", source, self._actions[action]())

    # A stroke that is still being drawn ends first, so it is a step like any other.

    def _undo(self) -> str:
        self.end_stroke()
        varied = self.engine.status.mode is Mode.VARY
        was_empty = not self.engine.drawing.has_strokes
        if not self.engine.undo():
            return self._tell("Nothing to undo")
        self.prompt.replace(self.engine.drawing.prompt)
        if varied and self.engine.status.mode is Mode.REFINE:
            return self._tell("This picture stays. Vary goes on with others")
        if was_empty:
            return self._tell("Your last drawing is back")
        return self._tell("Undone. Redo brings it back")

    def _redo(self) -> str:
        self.end_stroke()
        if not self.engine.redo():
            return self._tell("Nothing to redo")
        self.prompt.replace(self.engine.drawing.prompt)
        return self._tell("Redone")

    def _toggle_mode(self) -> str:
        self.end_stroke()
        if self.engine.status.mode is Mode.VARY:
            self.engine.set_mode(Mode.REFINE)
            return self._tell("Refine: this picture stays")
        self.engine.set_mode(Mode.VARY)
        return self._tell("Vary: one picture after another. Undo goes back and stops")

    def _paint_anew(self) -> str:
        self.end_stroke()
        if not self.engine.paint_anew():
            return self._tell("Nothing is drawn yet")
        return self._tell("Another picture is coming. Undo brings this one back")

    def _clear(self) -> str:
        self.end_stroke()
        drawing = self.engine.drawing
        if not self.engine.clear():
            return self._tell("Nothing to clear")
        self.keeper.cleared(drawing)
        return self._tell("Cleared. Undo brings it back")

    def _save_picture(self) -> str:
        """Save the picture, without the strokes."""
        drawing = self.engine.drawing  # the engine can replace it at any time
        if not drawing.has_picture:
            return self._tell("There is no picture yet")
        folder = self.cfg.ui.save_dir
        stem = time.strftime("saved_image_%Y%m%d_%H%M%S")
        name = f"{stem}.png"
        n = 1
        while os.path.exists(os.path.join(folder, name)):  # saved more than once in a second
            name = f"{stem}_{n}.png"
            n += 1

        path = os.path.abspath(os.path.join(folder, name))
        try:
            os.makedirs(folder or ".", exist_ok=True)
            drawing.picture.save(path)
        except OSError as exc:
            self.notify("Save failed: could not write the file")
            return f"Could not save {path}: {exc}"
        self.notify(f"Saved {name}")
        return f"Saved {path}"

    def _change_style(self) -> str:
        """Take the next style. A stroke that is being drawn goes on in it."""
        self._style = style_after(self._style)
        self.animator.use_style(self._style)
        return self._tell(STYLES[self._style].about)

    def _toggle_mask(self) -> str:
        self.mask_visible = not self.mask_visible
        return f"Strokes {'shown' if self.mask_visible else 'hidden'}"

    def _change_brush(self, change: int) -> str:
        self.brush.size += change
        return f"Brush size: {self.brush.size}"

    def _toggle_slider(self, action: str) -> str:
        self.open_slider = None if self.open_slider == action else action
        return f"Slider for {action} {'opened' if self.open_slider else 'closed'}"

    def _take_tool(self, tool: Tool) -> str:
        self.end_stroke()
        self.brush.tool = tool
        if tool.erases:
            return self._tell("Eraser: rub over strokes to remove them")
        if tool.colour:
            return self._tell("New strokes are painted in this colour")
        return self._tell("The models choose the colours of new strokes")

    def _change_tool(self, change: int) -> str:
        """Take the tool above or below. The palette has to show which one it is."""
        if not self.ui.shows(AUTO.action):
            return "There is no palette"
        tools = self.ui.tools
        place = tools.index(self.brush.tool) + change
        return self._take_tool(tools[max(0, min(place, len(tools) - 1))])

    # -- sliders ----------------------------------------------------------------

    def _slider_range(self) -> Tuple[int, int, int]:
        """The least and the most that the open slider can set, and what is set now."""
        if self.open_slider == BRUSH_SIZE:
            ui = self.cfg.ui
            return ui.min_brush_thickness, ui.max_brush_thickness, self.brush.size
        inference = self.cfg.inference
        return (inference.min_inference_steps, inference.runtime_step_cap,
                self.engine.status.max_steps)

    # Most of what one wants is near the lower end, so that gets more of the track.

    def _slider_value(self) -> float:
        least, most, now = self._slider_range()
        return ((now - least) / max(1, most - least)) ** 0.5

    def slide_to(self, x: int):
        """Set what the open slider is for from a window position."""
        least, most, before = self._slider_range()
        wanted = least + round((most - least) * self.ui.slider_value(self.open_slider, x) ** 2)
        if wanted == before:
            return
        if self.open_slider == BRUSH_SIZE:
            self.brush.size = wanted
        else:
            steps = self.engine.set_max_steps(wanted)
            self.notify(f"Pictures are finished at {steps} steps")

    # -- strokes and prompt ---------------------------------------------------

    def begin_stroke(self, x: int, y: int):
        """Start a stroke at canvas position (x, y)."""
        self.end_stroke()  # if the end of the last one was missed
        self._stroke_begins = True
        self._before_stroke = self.engine.drawing
        self.brush.begin(x, y)

    def continue_stroke(self, x: int, y: int):
        """Draw on to canvas position (x, y)."""
        self.brush.move(x, y)

    def end_stroke(self):
        """Finish the stroke."""
        if not self.brush.drawing:
            return
        self._hand_over_ink()
        self.brush.drop()
        if not self.brush.tool.erases:
            return
        if self._stroke_begins:
            self.notify("Nothing to erase here. To draw, take a colour on the left")
        elif not self.engine.drawing.has_strokes:
            self.keeper.cleared(self._before_stroke)
            self.notify("Nothing is left. Undo brings it back")

    def _hand_over_ink(self):
        """Give the engine what was drawn or erased since the last time."""
        ink, tool = self.brush.take_ink(), self.brush.tool
        if ink is None:
            return
        # An eraser can move for a while before it meets a stroke. Only then does the step
        # begin that an undo takes back.
        continues = not self._stroke_begins
        if not tool.erases:
            self.animator.add_ink(ink, tool.colour, self.brush.width_in_picture)
            self.engine.add_strokes(ink, tool.colour, continues)
            self._stroke_begins = False
        elif self.engine.erase(ink, continues):
            self._stroke_begins = False

    def _use_prompt(self, prompt: str):
        self.engine.set_prompt(prompt)
        logger.info("[Prompt] Changed to: %s", prompt)
        self.notify(f"Prompt updated ({len(prompt)}/{self.cfg.ui.prompt_max_chars})")

    # -- exit -----------------------------------------------------------------

    def trigger_exit(self):
        """End the display loop and the engine."""
        self.exit_triggered = True
        self.engine.request_stop()

    def _request_exit(self, source: str):
        """Exit on the second request in a row. An open slider is closed first."""
        if self.open_slider is not None:
            self.open_slider = None
            return
        if self._exit_armed:
            logger.info("[%s] Exit", source)
            self.trigger_exit()
            return
        self._exit_armed_until = time.monotonic() + _EXIT_CONFIRM_SECONDS
        self.notify("Press Esc again to quit. Your drawing is kept",
                    duration_s=_EXIT_CONFIRM_SECONDS)

    @property
    def _exit_armed(self) -> bool:
        return time.monotonic() < self._exit_armed_until

    def disarm_exit(self):
        """Forget a first exit request, because the user went on working."""
        self._exit_armed_until = 0.0

    # -- messages -------------------------------------------------------------

    def notify(self, message: str, duration_s: float = 3.0):
        """Display a short-lived message on the canvas."""
        self._notice = message
        self._notice_until = time.monotonic() + duration_s

    def _tell(self, message: str) -> str:
        """Display a message about an action, which also goes to the log."""
        self.notify(message)
        return message

    def _cannot_keep(self):
        self.notify("Your drawing cannot be kept for later. The log says why", duration_s=6.0)

    @property
    def notice(self) -> Optional[str]:
        """The message, while it lasts."""
        return self._notice if time.monotonic() < self._notice_until else None

    # -- display loop ---------------------------------------------------------

    def _visible_strokes(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """The strokes to show on top of the picture and their colours, at display size."""
        brush, size = self.brush, self.cfg.present_size
        if self.mask_visible or brush.tool.erases:  # nobody can erase what does not show
            drawing = self.engine.drawing
            return resize_strokes(drawing.strokes, size), resize_colours(drawing.colours, size)
        if not brush.drawing:
            return None, None
        colours = None
        if brush.tool.colour:
            colours = np.full((*brush.stroke.shape, 4), (*brush.tool.colour, 255), np.uint8)
        return brush.stroke, colours

    def _eraser(self) -> Optional[Tuple[int, int, int]]:
        """Where the eraser is over the canvas, and its radius."""
        if not self.brush.tool.erases or not self.ui.on_canvas(*self.mouse_at):
            return None
        return (*self.ui.canvas_position(*self.mouse_at), self.brush.radius)

    def _welcome(self, can_undo: bool) -> Tuple[List[str], float]:
        """What to do with an empty canvas, and how strongly to show it.

        It makes way for a mouse on the canvas, whose user is about to draw.
        """
        is_empty = not (self.engine.drawing.has_strokes or self.brush.drawing)
        if is_empty:  # or else the words would change while they fade away
            self._welcome_lines = ["Draw something", "A picture follows your strokes"]
            if can_undo:
                self._welcome_lines.append("Undo brings back your last drawing")
        return self._welcome_lines, self._welcome_fade.towards(
            is_empty and not self.ui.on_canvas(*self.mouse_at))

    def _controls(self, engine: EngineStatus) -> Controls:
        """How the controls look now."""
        lit, off = set(), set()
        if engine.mode is Mode.VARY:
            lit.add("vary")
        if self.mask_visible:
            lit.add("mask")
        if not engine.can_undo:
            off.add("undo")
        if not engine.can_redo:
            off.add("redo")
        if not self.engine.drawing.has_strokes:
            off.update(("new", "clear"))
        if not self.engine.drawing.has_picture:
            off.add("save")
        return Controls(
            tool=self.brush.tool.action,
            dot_radius=self.brush.dot_radius,
            lit=lit,
            off=off,
            hovered=self.button_help.pointed_at,
            strength=self._calm.strength(self.brush.drawing, self.ui.on_canvas(*self.mouse_at)),
        )

    def _compose_frame(self, banner: Optional[str] = None) -> np.ndarray:
        """Draw the window as it is now."""
        engine = self.engine.status
        # After Clear, the engine needs a moment to stop.
        idle = engine.phase is Phase.IDLE or not self.engine.drawing.has_strokes
        ink, colours = self._visible_strokes()
        welcome, welcome_strength = self._welcome(engine.can_undo)
        return self.ui.compose_frame(
            picture=self.animator.current_frame(),
            ink=ink,
            colours=colours,
            # The line keeps its length between two pictures so it does not
            # flicker, but is gone when no picture is wanted.
            progress=0.0 if idle else self.animator.progress,
            status=StatusInfo(
                painting=not idle,
                varying=engine.mode is Mode.VARY,
                has_picture=engine.steps is not None,
                notice=self.notice,
                error=engine.error,
            ),
            prompt=self.prompt.info(),
            controls=self._controls(engine),
            eraser=self._eraser(),
            welcome=welcome,
            welcome_strength=welcome_strength,
            help_for=self.button_help.action,
            slider=(self.open_slider, self._slider_value()) if self.open_slider else None,
            banner=banner,
        )

    def _notice_mouse_leaving(self):
        """Forget where the mouse was once it has left the window."""
        if self._sees_mouse_leave and self.mouse_at != _NOWHERE and mouse_left(self._window):
            self.mouse_at = _NOWHERE
            self.button_help.point_at(None)

    def _handle_input_until(self, frame_end: float):
        """Follow the mouse and keyboard until it is time for the next frame.

        Looking often keeps strokes smooth at a low frame rate: the window
        system only reports where the mouse is, not where it has been.
        """
        while True:
            self.input.handle_key(cv2.pollKey())
            left = frame_end - time.perf_counter()
            if left <= 0 or self.exit_triggered:
                return
            time.sleep(min(left, _INPUT_INTERVAL))

    def run(self):
        """Start the engine and show the window until the user leaves."""
        close_watch = CloseWatch(self._window)
        self.engine.start()
        self.keeper.start()
        try:
            while not self.exit_triggered:
                frame_end = time.perf_counter() + 1.0 / self.cfg.ui.display_fps
                self._hand_over_ink()
                self._notice_mouse_leaving()
                cv2.imshow(self._window, self._compose_frame())
                self._handle_input_until(frame_end)

                if close_watch.closed():
                    self.trigger_exit()  # showing another frame would reopen the window
                elif self.exit_triggered:
                    # Waiting for the models can take a while, so say what happens.
                    cv2.imshow(self._window, self._compose_frame(banner=_CLOSING_NOTICE))
                    cv2.pollKey()
        finally:
            self.keeper.stop()
            self.engine.stop()
            cv2.destroyAllWindows()
        logger.info("Closed")

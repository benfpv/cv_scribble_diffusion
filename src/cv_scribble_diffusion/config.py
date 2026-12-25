"""All settings, with their defaults.

To change a setting, put it into ``config.toml`` (see ``config.example.toml``);
this file only needs an edit when a setting is added or removed.
"""

import os
import re
from dataclasses import dataclass, field
from typing import Optional, Tuple

Size = Tuple[int, int]  # width, height

# The models work on latents that are 8 times smaller than the picture.
SIZE_MULTIPLE = 8


def _require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def is_online_model(source: str) -> bool:
    """Whether a model setting names a Hugging Face id rather than a folder.

    Both can look like ``some/name``. A folder that is there comes first, and
    ``models/`` is always this project's own folder.
    """
    return (not os.path.isdir(source) and not source.startswith("models/")
            and re.fullmatch(r"[\w.-]+/[\w.-]+", source) is not None)


@dataclass
class ModelConfig:
    """Which models to use, and how to run them.

    A model is a folder, or a Hugging Face id such as ``madebyollin/taesd``,
    which is downloaded on first use. Setup downloads the default ones.
    """
    base_model: str = "models/stable-diffusion-v1-5"
    controlnet: str = "models/sd-controlnet-scribble"
    preview_decoder: str = "models/taesd"
    scheduler: str = "UniPCMultistepScheduler"  # empty for the one that comes with the model
    use_gpu: bool = True
    precision: str = "float16"  # on the GPU; a CPU always runs at float32
    offload: str = "auto"
    enable_safety_checker: bool = False

    def __post_init__(self):
        precisions = ("float16", "bfloat16", "float32")
        _require(self.precision in precisions, f"precision must be one of {precisions}")
        offloads = ("auto", "none", "model", "sequential")
        _require(self.offload in offloads, f"offload must be one of {offloads}")


@dataclass
class InferenceConfig:
    """What is generated, and how the quality rises from picture to picture."""
    mode: str = "refine"  # what happens while nothing is drawn
    prompt: str = "colourful beautiful anime manga"
    guidance_scale: float = 3.5
    controlnet_conditioning_scale: float = 1.0
    colour_strength: float = 0.5  # how closely the picture follows the colours of the strokes
    image_size: Size = (512, 512)
    min_image_size: int = 360
    min_inference_steps: int = 2
    max_inference_steps: int = 18
    inference_steps_change: int = 8
    max_runtime_inference_steps: int = 86
    area: str = "band"  # which part of the canvas the picture fills
    mask_dilate: int = 48
    crop_pad: int = 64
    crop_area_threshold: float = 0.7
    crop_min_dim: int = 64

    def __post_init__(self):
        modes = ("refine", "vary")
        _require(self.mode in modes, f"mode must be one of {modes}")
        areas = ("band", "outlines", "canvas")
        _require(self.area in areas, f"area must be one of {areas}")
        _require(all(side > 0 and side % SIZE_MULTIPLE == 0 for side in self.image_size),
                 f"image_size must be two multiples of {SIZE_MULTIPLE}")
        _require(self.min_image_size >= SIZE_MULTIPLE,
                 f"min_image_size must be at least {SIZE_MULTIPLE}")
        _require(1 <= self.min_inference_steps <= self.max_inference_steps,
                 "min_inference_steps must be between 1 and max_inference_steps")
        _require(self.inference_steps_change >= 1, "inference_steps_change must be at least 1")
        _require(0 <= self.colour_strength <= 1, "colour_strength must be between 0 and 1")
        _require(self.mask_dilate >= 0, "mask_dilate must not be below 0")
        _require(self.crop_pad >= 0, "crop_pad must not be below 0")

    @property
    def runtime_step_cap(self) -> int:
        """Highest max-step value reachable through runtime controls."""
        return max(self.max_inference_steps, self.max_runtime_inference_steps)

    def scaled_size(self, share: float) -> Size:
        """The size of a picture of the same shape whose sides are *share* as long."""
        width, height = (
            max(1, round(side * min(share, 1.0) / SIZE_MULTIPLE)) * SIZE_MULTIPLE
            for side in self.image_size)
        return width, height

    @property
    def quickest_size(self) -> Size:
        """The size of the first picture, whose shorter side is ``min_image_size``."""
        return self.scaled_size(self.min_image_size / min(self.image_size))


@dataclass
class RevealConfig:
    """How strokes spread on the canvas, and how their picture appears there."""
    style: str = "watercolour"
    fade_seconds: float = 0.9  # 0 for pictures that are there at once
    start_threshold: float = 0.9

    def __post_init__(self):
        styles = ("watercolour", "ink", "light")
        _require(self.style in styles, f"style must be one of {styles}")
        _require(self.fade_seconds >= 0, "fade_seconds must not be below 0")


@dataclass
class UIConfig:
    """Brush and window settings."""
    present_size: Optional[Size] = None  # as large as the picture
    app_title: str = "Scribble Diffusion"
    look: str = "afterglow"
    glow: float = 1.0
    fade_controls: bool = True
    show_palette: bool = True
    brush_colours: Tuple[str, ...] = (
        "#d8352b", "#f08a24", "#f5d33c", "#3fa34d", "#35b8c4", "#2f62d9", "#8a4bc4", "#f08cb4",
        "#8a5a34", "#f5f5f5")
    brush_thickness: int = 2
    brush_stroke_multiplier: float = 1.4
    min_brush_thickness: int = 1
    max_brush_thickness: int = 20
    show_toolbar: bool = True
    show_prompt_box: bool = True
    prompt_max_chars: int = 160
    display_fps: int = 60
    window_scale: float = 0.0  # 0 for the one that is set for the screen
    save_dir: str = "saved"
    drawings_dir: str = "drawings"  # empty to keep none

    def __post_init__(self):
        _require(self.present_size is None or min(self.present_size) > 0,
                 "present_size must be two numbers above 0")
        _require(bool(self.app_title), "app_title must not be empty")
        _require(all(re.fullmatch("#[0-9a-fA-F]{6}", colour) for colour in self.brush_colours),
                 'brush_colours must look like "#d8352b"')
        looks = ("afterglow",)
        _require(self.look in looks, f"look must be one of {looks}")
        _require(self.glow >= 0, "glow must not be below 0")
        _require(1 <= self.min_brush_thickness <= self.max_brush_thickness,
                 "min_brush_thickness must be between 1 and max_brush_thickness")
        _require(self.prompt_max_chars > 0, "prompt_max_chars must be above 0")
        _require(self.display_fps > 0, "display_fps must be above 0")
        _require(self.window_scale >= 0, "window_scale must not be below 0")


@dataclass
class DebugConfig:
    """Controls optional debug image output."""
    enabled: bool = False
    dir: str = "debug_output"


@dataclass
class LoggingConfig:
    """Controls the log file and what the terminal shows."""
    enabled: bool = True
    dir: str = "logs"
    file_name: str = "app.log"
    level: str = "DEBUG"
    console_level: str = "INFO"
    max_bytes: int = 1_048_576
    backup_count: int = 5

    def __post_init__(self):
        levels = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
        _require(self.level in levels, f"level must be one of {levels}")
        _require(self.console_level in levels, f"console_level must be one of {levels}")


@dataclass
class AppConfig:
    """Top-level configuration composed of grouped sub-configs."""
    model: ModelConfig = field(default_factory=ModelConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    reveal: RevealConfig = field(default_factory=RevealConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @property
    def present_size(self) -> Size:
        """Size at which the picture is shown."""
        return self.ui.present_size or self.inference.image_size

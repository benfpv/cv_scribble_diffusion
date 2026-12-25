"""Tests for the settings and the file they are read from."""

import dataclasses
import re
from pathlib import Path

import pytest

from cv_scribble_diffusion.config import (
    AppConfig,
    InferenceConfig,
    LoggingConfig,
    ModelConfig,
    RevealConfig,
    UIConfig,
)
from cv_scribble_diffusion.config_file import ConfigError, load_config
from cv_scribble_diffusion.generation.areas import KINDS
from cv_scribble_diffusion.generation.state import Mode
from cv_scribble_diffusion.ui.look import LOOKS
from cv_scribble_diffusion.ui.reveal.styles import STYLES

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.toml"


@pytest.fixture
def load(tmp_path):
    """Load settings from the given text."""
    def from_text(text):
        path = tmp_path / "config.toml"
        path.write_text(text, encoding="utf-8")
        return load_config(str(path))
    return from_text


# -- values that cannot work ------------------------------------------------------

@pytest.mark.parametrize("group, settings, told", [
    (ModelConfig, {"precision": "float8"}, "precision"),
    (ModelConfig, {"offload": "some"}, "offload"),
    (InferenceConfig, {"image_size": (510, 512)}, "multiples of 8"),
    (InferenceConfig, {"image_size": (0, 512)}, "image_size"),
    (InferenceConfig, {"min_image_size": 4}, "min_image_size"),
    (InferenceConfig, {"mode": "both"}, "mode must be one of"),
    (InferenceConfig, {"area": "circle"}, "area must be one of"),
    (InferenceConfig, {"min_inference_steps": 0}, "min_inference_steps"),
    (InferenceConfig, {"min_inference_steps": 9, "max_inference_steps": 8}, "max_inference_steps"),
    (InferenceConfig, {"inference_steps_change": 0}, "inference_steps_change"),  # never finished
    (InferenceConfig, {"mask_dilate": -1}, "mask_dilate"),
    (InferenceConfig, {"crop_pad": -1}, "crop_pad"),
    (InferenceConfig, {"colour_strength": 1.1}, "colour_strength"),
    (InferenceConfig, {"colour_strength": -0.1}, "colour_strength"),
    (UIConfig, {"brush_colours": ("#d8352b", "red")}, "brush_colours"),
    (UIConfig, {"brush_colours": ("d8352b",)}, "brush_colours"),
    (UIConfig, {"look": "neon"}, "look must be one of"),
    (UIConfig, {"glow": -0.1}, "glow"),
    (RevealConfig, {"style": "explosion"}, "style"),
    (RevealConfig, {"fade_seconds": -0.1}, "fade_seconds"),
    (UIConfig, {"present_size": (0, 10)}, "present_size"),
    (UIConfig, {"app_title": ""}, "app_title"),
    (UIConfig, {"min_brush_thickness": 5, "max_brush_thickness": 4}, "max_brush_thickness"),
    (UIConfig, {"prompt_max_chars": 0}, "prompt_max_chars"),
    (UIConfig, {"display_fps": 0}, "display_fps"),
    (LoggingConfig, {"level": "LOUD"}, "level"),
    (LoggingConfig, {"console_level": "LOUD"}, "console_level"),
])
def test_value_that_cannot_work_is_refused(group, settings, told):
    with pytest.raises(ValueError, match=told):
        group(**settings)


# -- sizes and steps ----------------------------------------------------------------

@pytest.mark.parametrize("settings, size", [
    ({}, (360, 360)),
    ({"image_size": (768, 512), "min_image_size": 256}, (384, 256)),
    ({"image_size": (64, 64)}, (64, 64)),  # smaller than the smallest size
])
def test_quickest_picture_has_the_shape_of_the_others(settings, size):
    assert InferenceConfig(**settings).quickest_size == size


def test_every_smaller_size_suits_the_models():
    cfg = InferenceConfig(image_size=(520, 384))
    for percent in range(101):
        assert all(side > 0 and side % 8 == 0 for side in cfg.scaled_size(percent / 100))
    assert cfg.scaled_size(1.0) == cfg.scaled_size(3.0) == (520, 384)


def test_every_mode_can_be_set():
    for mode in Mode:
        assert InferenceConfig(mode=mode.value).mode == mode.value
    assert Mode(InferenceConfig().mode) is Mode.REFINE


@pytest.mark.parametrize("most, at_runtime, cap", [(18, 86, 86), (100, 86, 100)])
def test_runtime_step_cap_is_never_below_the_configured_steps(most, at_runtime, cap):
    cfg = InferenceConfig(max_inference_steps=most, max_runtime_inference_steps=at_runtime)
    assert cfg.runtime_step_cap == cap


def test_picture_is_shown_in_its_own_size_unless_set():
    inference = InferenceConfig(image_size=(768, 512))
    assert AppConfig(inference=inference).present_size == (768, 512)
    ui = UIConfig(present_size=(300, 200))
    assert AppConfig(inference=inference, ui=ui).present_size == (300, 200)


# -- the settings file ----------------------------------------------------------------

def test_without_a_file_the_defaults_are_used(tmp_path):
    assert load_config(str(tmp_path / "config.toml")) == AppConfig()


def test_byte_order_mark_is_accepted(load):
    """Some Windows editors put one at the start of a file."""
    assert load('\ufeff[ui]\napp_title = "Sketch"\n').ui.app_title == "Sketch"


@pytest.mark.parametrize("colours", [(), ("#102030",), ("#102030", "#FFffFF", "#000000")])
def test_there_can_be_any_number_of_colours(load, colours):
    quoted = ", ".join(f'"{colour}"' for colour in colours)
    assert load(f"[ui]\nbrush_colours = [{quoted}]").ui.brush_colours == colours


def test_settings_in_the_file_replace_the_defaults(load):
    cfg = load('[model]\nbase_model = "my/model"\n'
               "[inference]\nimage_size = [768, 512]\nguidance_scale = 4\n"
               "[ui]\npresent_size = [384, 256]\ndisplay_fps = 30\n")
    assert cfg.model == ModelConfig(base_model="my/model")
    assert cfg.inference == InferenceConfig(image_size=(768, 512), guidance_scale=4.0)
    assert cfg.ui == UIConfig(present_size=(384, 256), display_fps=30)
    assert cfg.reveal == RevealConfig()


@pytest.mark.parametrize("text, told", [
    ("[inference", ["cannot be read"]),
    ('prompt = "sky"', ["prompt must stand below the name of a section", "[inference]"]),
    ("[inferrence]\n", ["no section [inferrence]", "Did you mean inference?"]),
    ('[inference]\npromt = "sky"', ["[inference]", "no setting promt", "Did you mean prompt?"]),
    ("[inference]\nzzz = 1", ["no setting zzz"]),
    ("[inference]\nprompt = 5", ["prompt must be text in quotes"]),
    ("[inference]\nmask_dilate = 1.5", ["mask_dilate must be a whole number"]),
    ("[inference]\nmask_dilate = true", ["mask_dilate must be a whole number"]),
    ('[inference]\nguidance_scale = "3"', ["guidance_scale must be a number"]),
    ("[model]\nuse_gpu = 1", ["use_gpu must be true or false"]),
    ("[inference]\nimage_size = 512", ["image_size must be a list of 2 whole numbers"]),
    ("[inference]\nimage_size = [512]", ["image_size must be a list of 2 whole numbers"]),
    ('[inference]\nimage_size = ["512", 512]', ["image_size must be a whole number"]),
    ("[inference]\nimage_size = [510, 512]", ["[inference]", "multiples of 8"]),
    ('[ui]\nbrush_colours = "#d8352b"', ["brush_colours must be a list"]),
    ("[ui]\nbrush_colours = [1]", ["brush_colours must be text in quotes"]),
    ('[ui]\nbrush_colours = ["red"]', ["[ui]", "must look like", "#d8352b"]),
])
def test_mistake_in_the_file_is_explained(load, text, told):
    with pytest.raises(ConfigError) as raised:
        load(text)
    for words in ("config.toml", *told):
        assert words in str(raised.value)


# -- the example ----------------------------------------------------------------------

def test_example_holds_the_defaults():
    assert load_config(str(EXAMPLE)) == AppConfig()


def test_example_names_every_setting():
    named, section = set(), None
    for line in EXAMPLE.read_text(encoding="utf-8").splitlines():
        if heading := re.fullmatch(r"\[(\w+)\]", line):
            section = heading[1]
        elif setting := re.match(r"(?:# )?(\w+) = ", line):
            named.add((section, setting[1]))
    assert named == {(group.name, setting.name) for group in dataclasses.fields(AppConfig)
                     for setting in dataclasses.fields(group.default_factory)}


def test_readme_lists_every_choice_and_what_the_app_starts_with():
    """In one table, so that a new one cannot be forgotten there."""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    cfg = AppConfig()
    for section, setting, names in (
            ("inference", "mode", [mode.value for mode in Mode]), ("inference", "area", KINDS),
            ("reveal", "style", STYLES), ("ui", "look", LOOKS)):
        choices = ", ".join(f'`"{name}"`' for name in names)
        start = getattr(getattr(cfg, section), setting)
        assert f'| `{setting}` in `[{section}]` | {choices} | `"{start}"` |' in readme

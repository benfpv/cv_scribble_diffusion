"""Tests for the optional debug images."""

from dataclasses import replace

import numpy as np
from PIL import Image

from cv_scribble_diffusion.config import DebugConfig
from cv_scribble_diffusion.generation.inputs import CanvasNoise, InpaintInputs
from cv_scribble_diffusion.infra.debug import DebugWriter

PICTURE = Image.new("RGB", (32, 32))
INPUTS = InpaintInputs(
    Image.new("RGB", (16, 16), (10, 20, 30)), Image.new("L", (16, 16)),
    Image.new("RGB", (16, 16)), CanvasNoise(1, (32, 32), (0, 0, 32, 32)))


def test_nothing_is_written_unless_enabled(tmp_path):
    folder = tmp_path / "debug"
    writer = DebugWriter(DebugConfig(enabled=False, dir=str(folder)))
    writer.save("result", PICTURE)
    writer.save_cycle(PICTURE, (8, 8, 24, 24), INPUTS, steps=2)
    assert not folder.exists()


def test_images_are_numbered_in_order(tmp_path):
    writer = DebugWriter(DebugConfig(enabled=True, dir=str(tmp_path / "debug")))
    writer.save_cycle(PICTURE, None, INPUTS, steps=2)
    writer.save("result", PICTURE)

    names = sorted(path.name for path in (tmp_path / "debug").iterdir())
    assert [name[:4] for name in names] == ["0001", "0002", "0003", "0004", "0005"]
    assert [name.split("_", 2)[2] for name in names] == [
        "picture_2steps_16x16.png", "init.png", "mask.png", "control.png", "result.png"]
    init = tmp_path / "debug" / names[1]
    with Image.open(init) as image:
        assert image.getpixel((0, 0)) == (10, 20, 30)


def test_colours_are_saved_if_there_are_any(tmp_path):
    writer = DebugWriter(DebugConfig(enabled=True, dir=str(tmp_path)))
    colours = Image.new("RGBA", (16, 16), (200, 40, 30, 255))
    writer.save_cycle(PICTURE, None, replace(INPUTS, colours=colours), steps=2)
    with Image.open(next(tmp_path.glob("0005_*_colours.png"))) as image:
        assert image.getpixel((0, 0)) == (200, 40, 30, 255)


def test_images_that_cannot_be_written_do_not_stop_the_app(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr("cv_scribble_diffusion.infra.debug.logger.warning",
                        lambda message, *values: warnings.append(message % values))
    file = tmp_path / "debug"
    file.write_text("in the way")
    writer = DebugWriter(DebugConfig(enabled=True, dir=str(file)))
    writer.save_cycle(PICTURE, None, INPUTS, steps=2)
    writer.save("result", PICTURE)
    assert len(warnings) == 1 and "cannot be written" in warnings[0]


def test_crop_is_marked_on_a_copy_of_the_picture(tmp_path):
    writer = DebugWriter(DebugConfig(enabled=True, dir=str(tmp_path)))
    writer.save_cycle(PICTURE, (8, 8, 24, 24), INPUTS, steps=2)

    with Image.open(next(tmp_path.glob("0001_*.png"))) as image:
        marked = np.array(image)
    assert tuple(marked[8, 8]) == tuple(marked[23, 23]) == (0, 255, 0)
    assert not marked[7].any() and not marked[24].any()  # not around it
    assert tuple(marked[16, 16]) == (0, 0, 0)
    assert not np.asarray(PICTURE).any()

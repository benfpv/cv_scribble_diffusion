"""Drawings as files, with all that is needed to go on with them."""

import json
import os
import zipfile
import zlib

import numpy as np
from PIL import Image

from cv_scribble_diffusion.config import Size
from cv_scribble_diffusion.generation.drawing import Drawing, Quality

_VERSION = 3
_PICTURES = ("base", "picture", "scene")
_CHANNELS = {  # of every array, whose first two sides are the height and the width
    "strokes": (), "unfinished": (), "base_strokes": (), "generated_strokes": (),
    "colours": (4,), "base": (3,), "picture": (3,),
    "base_cover": (), "cover": (), "scene": (3,),
}


def save_drawing(drawing: Drawing, path: str):
    """Write *drawing* to *path*. Raises OSError if that fails.

    The file is there completely or not at all, also if the computer stops.
    """
    about = {
        "version": _VERSION, "prompt": drawing.prompt, "seed": drawing.seed,
        "quality": drawing.quality and [drawing.quality.steps, drawing.quality.full_size],
        "finished": drawing.finished,
    }
    arrays = {name: np.asarray(getattr(drawing, name)) for name in _CHANNELS}
    unfinished_file = path + ".part"
    with open(unfinished_file, "wb") as file:
        np.savez_compressed(file, about=np.array(json.dumps(about)), **arrays)
        file.flush()
        os.fsync(file.fileno())
    os.replace(unfinished_file, path)


def load_drawing(path: str, size: Size) -> Drawing:
    """Read a drawing of *size* (w, h). Raises ValueError if *path* holds none."""
    width, height = size
    try:
        # Without pickle, such a file is only data and cannot run anything.
        with np.load(path, allow_pickle=False) as file:
            about = json.loads(str(file["about"]))
            if about["version"] not in (1, 2, _VERSION):
                raise ValueError("it was written by another version of the app")
            arrays = {name: file[name] for name in file if name != "about"}
        if about["version"] == 1:  # when everything that was painted showed
            arrays["scene"] = arrays["picture"]
            arrays["cover"] = arrays["base_cover"] = np.full_like(arrays["strokes"], 255)
        if about["version"] < 3:  # when it said instead what was erased from the base
            finished = np.where(arrays["unfinished"] > 0, np.uint8(0), arrays["strokes"])
            arrays["base_strokes"] = np.maximum(finished, arrays.pop("erased"))
        if missing := _CHANNELS.keys() - arrays.keys():
            raise ValueError(f"it has no {', '.join(sorted(missing))}")
        for name, array in arrays.items():
            if array.shape != (height, width, *_CHANNELS[name]) or array.dtype != np.uint8:
                raise ValueError(f"it is not {width}x{height} pixels large")
        quality = about["quality"]
        return Drawing(
            prompt=str(about["prompt"]), seed=int(about["seed"]),
            quality=quality and Quality(int(quality[0]), bool(quality[1])),
            finished=bool(about["finished"]),
            **{name: Image.fromarray(array) if name in _PICTURES else array
               for name, array in arrays.items()})
    except (OSError, EOFError, KeyError, IndexError, TypeError, zipfile.BadZipFile,
            zlib.error) as exc:
        raise ValueError(f"it cannot be read: {exc!r}") from exc

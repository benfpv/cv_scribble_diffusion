"""Loads the libraries, and runs a small calculation where the app will run the models.

Setup starts this with the project's own Python. A GPU can be found and still not work,
for example if PyTorch has no code for its generation. The last line that is printed says
what works: "float16" or "float32" and the name of the GPU, if it has one, or "cpu".
"""

import cv2  # noqa: F401  (the app cannot start without any of these)
import diffusers  # noqa: F401
import torch
import transformers  # noqa: F401


def calculates(device: str, dtype) -> bool:
    """Whether the kind of calculation the models consist of gives usable numbers."""
    layer = torch.nn.Conv2d(4, 8, 3).to(device, dtype)
    result = layer(torch.ones(1, 4, 16, 16, device=device, dtype=dtype))
    return bool(torch.isfinite(result).all())


def main():
    if not torch.accelerator.is_available():
        print("cpu")
        return
    device = torch.accelerator.current_accelerator().type
    get_name = getattr(getattr(torch, device), "get_device_name", None)
    name = get_name() if get_name else ""
    for precision in ("float16", "float32"):
        if calculates(device, getattr(torch, precision)):
            print(precision, name)
            return
    raise SystemExit("its results are not numbers")


if __name__ == "__main__":
    main()

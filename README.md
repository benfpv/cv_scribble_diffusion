# cv_scribble_diffusion

Real-time scribble-to-image generation with OpenCV, ControlNet scribble guidance, and Stable Diffusion inpainting.

Draw on the canvas, [in colour](#colours-and-eraser) if you like, and the app generates imagery around your strokes. The first picture is quick and rough. While you leave the drawing alone, it either gets better until it is finished or is followed by other pictures of the same strokes, [as you like](#refine-or-vary). Each stroke [spreads like wet paint](#how-strokes-spread) at once, and the picture grows out of it, so the output feels live and iterative.

https://github.com/user-attachments/assets/48eec732-5f17-479e-97df-87e2e0bcec09

Inspired in part by projects such as [krita-ai-diffusion](https://github.com/Acly/krita-ai-diffusion/releases/tag/v1.9.0).

What the project aims for is written down in [GOALS.md](GOALS.md).

## Quick Start

1. Install [Python](https://www.python.org/downloads/) 3.11, 3.12, 3.13, or 3.14, unless you have one of them.
2. Download or clone this repository, and open a terminal in its folder.
3. Start the app. On Windows, a double-click on `run.bat` does the same:

     ```powershell
     .\run.bat
     ```

     On Linux and macOS:

     ```bash
     ./run.sh
     ```

The first time, this sets the app up: it finds out which graphics card you have, tells you what it would download, from where, and how much, and asks before it does. Press Enter to agree. The libraries are up to 4 GB, or 7 GB for an AMD graphics card, and the models another 7 GB, so the first start needs a while; every later one goes straight to the app.

### Commands

`run.bat` and `run.sh` take the same ones:

| Command | What it does |
|---|---|
| `.\run.bat` | Starts the app, and sets it up first if necessary |
| `.\run.bat setup` | Installs and downloads what is missing. `--force` installs and checks everything again, `--yes` does not ask, and `--backend` chooses the [build of PyTorch](#graphics-cards) |
| `.\run.bat info` | Shows what setup finds on this computer, without changing anything |
| `.\run.bat test` | Runs the tests |
| `.\run.bat help` | Lists the commands and their options |

### Where everything is

The app keeps to its own folder. To remove it with all it has downloaded, delete the folder.

| Folder | Contents |
|---|---|
| `.venv/` | The Python libraries |
| `models/` | The models |
| `saved/` | The pictures you save |
| `drawings/` | Your [last drawings](#nothing-is-lost-by-accident), for the next start |
| `logs/` | `app.log`, and `setup.log` of the last installation |
| `.runtime/` | Caches, also of models that are downloaded on first use. You can delete it at any time |

### Where the downloads come from

- **Libraries** come from [PyPI](https://pypi.org/) and from [PyTorch's own server](https://download.pytorch.org/whl/). The lists in `requirements/` name every single version with its checksum, and setup refuses a file that does not match.
- **Models** come from [Hugging Face](https://huggingface.co/). `tools/models.py` names the exact revision and files, and the SHA-256 of all weights. Only safetensors files are used, a format that cannot contain code.

Once the models are there, the app works without an internet connection. It only goes online if you name a model of Hugging Face in `config.toml`.

## Graphics cards

Setup chooses the build of PyTorch that fits your computer:

| Hardware | System | `--backend` |
|---|---|---|
| NVIDIA GeForce GTX 16 series, RTX 20 series, and newer, with driver 580 or newer | Windows, Linux | `cuda` |
| NVIDIA GeForce GTX 9 and 10 series, or a driver from 560 on | Windows, Linux | `cuda-older` |
| AMD Radeon that [ROCm 7.2 supports](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.1/reference/system-requirements.html), mostly the RX 7000 and 9000 series | Linux | `rocm` |
| Intel Arc, also the ones in Core Ultra processors | Windows, Linux | `xpu` |
| Mac with Apple silicon | macOS 14 or newer | `cpu`, which uses the Mac's GPU |
| Any other computer with a 64-bit processor | Windows, Linux | `cpu`, which is much slower |

- PyTorch has no build for AMD graphics cards on Windows, so the app uses the CPU there.
- Macs with an Intel processor are not supported, because there are no new versions of PyTorch for them.
- If a graphics card only lacks a driver, setup says which one instead of installing the slow build.

The table follows PyTorch's documentation. Most of it has not been tried on real hardware yet, so reports are welcome.

### GPU memory

The app keeps the models on the GPU if they fit, and otherwise moves them there when they are needed, which is several times slower. With the default settings they fit into about 3.5 GB of free GPU memory. The `offload` setting overrides this choice. If a picture is too large for the memory that is left, the app goes on with smaller ones.

## Models

Model weights are not included in this repository. Setup downloads these to `models/`:

| Model | Size | License |
|---|---|---|
| [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | 5.5 GB | [CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license), which includes use restrictions |
| [Scribble ControlNet](https://huggingface.co/lllyasviel/sd-controlnet-scribble) | 1.4 GB | The same |
| [TAESD](https://huggingface.co/madebyollin/taesd), for the live previews and the colours of the brush | 10 MB | MIT |

This repository's `LICENSE` covers its code only. The models are separate works with their own terms; check those of any other model on its page before you use it.

If you have `stable-diffusion-v1-5/` and `sd-controlnet-scribble/` in the project's folder from an earlier version, setup moves them to `models/` and downloads only what they lack.

### Other models

The models are [settings](#configuration). Each one is a folder, or a Hugging Face id that is downloaded on first use. The base model, the ControlNet, and the preview decoder have to belong to the same kind of model. For Stable Diffusion XL, for example, `config.toml` could contain:

```toml
[model]
base_model = "stabilityai/stable-diffusion-xl-base-1.0"
controlnet = "xinsir/controlnet-scribble-sdxl-1.0"
preview_decoder = "madebyollin/taesdxl"

[inference]
image_size = [1024, 1024]
min_image_size = 512

[ui]
present_size = [768, 768]
```

The first start then downloads 9.4 GB: of a base model that has files at half precision, only those are taken, unless you set another `precision`.

The app is developed with Stable Diffusion 1.5. The set above has not been tried yet, and other models may need other steps and another `guidance_scale` to look good. If you only use your own models, answer setup's question about the models with `N`.

### Safety checker

The Stable Diffusion safety checker is **off by default**, so generated images are not filtered. To turn it on, set `enable_safety_checker = true` in the `[model]` section of `config.toml`. An image it flags comes back black. It checks finished images only: the live previews shown while an image is being generated are never filtered. Some models, such as Stable Diffusion XL, come without a checker; the app then says so when it starts.

## Controls

### Refine or vary

- **Refine** is how the app starts. The picture gets better step by step until it is finished. A stroke you add then is painted into it, and everything farther away stays exactly as it is. While a picture is not finished yet, a new stroke still changes all of it. `New picture` paints another one of the same strokes.
- **Vary** shows one finished picture after another, and each one grows out of your strokes. When you see one you like, press `Vary` again to keep it and return to refine. `Undo` goes back to the one before and keeps that.

`mode` in the `[inference]` section of `config.toml` sets how the app starts.

### The shape of the picture

`area` in the `[inference]` section of `config.toml` sets which part of the canvas the picture fills:

- **`"band"`** is how the app starts: an even band around every stroke, on black.
- **`"outlines"`**: what you drew, cut out along the outlines it has in the picture, on black. A house ends at its roof, a flower at its petals. That works best for things that stand out from what is around them, and less well if the prompt asks for a picture full of patterns.
- **`"canvas"`**: the whole canvas, with a background that the models choose.

With the last two, the models paint the whole canvas for a first picture, so a small drawing takes longer than with `"band"`. A stroke you add to a finished picture still leaves everything farther away as it is. Where you erase something, `"canvas"` paints that place again, which does not always match what is around it, and the other two leave it black.

How much a stroke changes in a finished picture depends on its width. A thin line only changes what is close to it and what it goes around, such as the panes of a window, so you can work out details without losing what is next to them. Take a wider brush to have more of the picture painted anew. Where nothing is yet, and inside an outline that is still empty in its middle, every line gets the same room. The quick first picture of a stroke is rough, so it only shows close to the stroke and where nothing is finished yet; what is finished farther away stays sharp until a better picture is there.

### How strokes spread

Until their picture is there, your strokes spread on the canvas, in one of these styles:

- **`"watercolour"`** seeps into paper and has a darker edge. This is how the app starts.
- **`"ink"`** curls through water, which keeps moving for a moment.
- **`"light"`** is a soft glow, the calmest of the three.

The button `How strokes spread` or `Ctrl+T` goes from one to the next at any time, also in the middle of a stroke. `style` in the `[reveal]` section of `config.toml` sets how the app starts.

All of them stay close to a thin line, so a detailed drawing remains clear, and on a picture that is already there they only show faintly.

### Colours and eraser

The strip on the left holds what you draw with:

- **Auto** is how the app starts. The models choose all colours.
- **A colour** is what the picture gets around the strokes you draw with it. Strokes of all kinds can be next to each other: around those of `Auto`, the models stay free to choose. The picture follows a colour roughly, with light and shadow of its own. `colour_strength` in the `[inference]` section of `config.toml` sets how closely.
- **Eraser** removes strokes, and what was painted for them. Around strokes that are close by, the picture is painted again; everything farther away stays as it is. A detail of thin lines among other strokes, such as a window in a house, only takes along what is close to it, while a thing that stands alone goes completely. If you erase strokes before their picture is finished, the finished one from before is back at once. A ring shows what the eraser reaches. It is wider than the brush and grows with it.

`brush_colours` in the `[ui]` section of `config.toml` sets which colours there are, as many as you like.

### Nothing is lost by accident

Strokes, erasing, `New picture`, `Clear`, and a changed prompt are all steps that `Undo` takes back, at once and with the very same picture. `Redo` takes back an undo, until you change something else. The app remembers the last 30 steps, and of the pictures that followed each other in vary the last 10, until you close it.

Your drawing itself outlives that. While you work, the app writes it to `drawings/` within about a second of every change, so it is still there after you close the window, by accident or not, and after a crash. The next start begins with an empty canvas, and `Undo` brings the drawing back, with its strokes, colours, prompt, and picture. Going on with it leaves the old file as it is. The last 10 drawings are kept; each start and each canvas that was cleared or erased completely begins another one. If the app cannot write them, it says so.

The files hold everything you drew. Delete the folder to remove them, or set `drawings_dir = ""` in the `[ui]` section of `config.toml` to keep none.

### The window

The room around the canvas is dark, and the picture lights it up. What you draw with is on the left, what you do with the picture on the right, and the words for it are below. While you draw, all of that steps back.

An empty canvas names every control, and makes way when the mouse is on it. Later, rest the mouse on a control to read what it does and which key does the same. A line below the canvas shows how far the picture is, in the colour of your brush.

These settings in the `[ui]` section of `config.toml` change the window:

- `look`: how it looks. So far there is one look, `afterglow`.
- `glow`: how strongly the picture lights it up, or `0` for not at all.
- `fade_controls`: whether the controls step back while you draw.
- `window_scale`: how large everything is. Unless you set it, the window on Windows takes the same share of every screen, with room on all sides. On a small screen it takes more, so that it can be read, but it is never larger than the screen. On Linux and macOS, OpenCV does not tell how large the screen is, so everything has its normal size there until you set another, such as `1.5`.

### Mouse

- Canvas: drag to draw or erase; a single click places a point as wide as the brush.
- Strip on the left: click `Auto`, a colour, or the eraser to take it. The dot at its end shows the size of the brush; click it to open a slider.
- Prompt field: click to edit, drag to select text, or double-click to select all of it. A click on the canvas applies the prompt and starts to draw at once.
- Strip on the right, from top to bottom:
    - `Undo` / `Redo`: go back and forth between your steps
    - `New picture`: paint another picture of the same strokes
    - `Vary`: switch between refine and vary; it is lit while the app varies
    - `Faster or finer`: open a slider for the number of diffusion steps at which a picture is finished
    - `How strokes spread`: take the next [style](#how-strokes-spread)
    - `Show strokes`: show or hide the strokes
    - `Save`: save the picture, without the strokes, to a timestamped `saved_image_*.png` in `saved/`
    - `Clear`: empty the canvas

To leave, close the window. Your drawing [is kept](#nothing-is-lost-by-accident).

### Keyboard

| Key | Action |
|---|---|
| `Ctrl+Z` | Undo |
| `Ctrl+Y` | Redo |
| `Ctrl+N` | Paint another picture of the same strokes |
| `Ctrl+R` | Switch between refine and vary |
| `Ctrl+T` | Change how strokes spread |
| `Ctrl+L` | Clear the canvas |
| `Enter` | Save the picture |
| `Tab` | Show or hide the strokes |
| `Left Arrow` | Make the brush thinner |
| `Right Arrow` | Make the brush thicker |
| `Up Arrow` / `Down Arrow` | Take the colour or the eraser above or below the current one |
| `Esc` | Close an open slider, or exit (press twice) |

When the prompt field is active, text input edits the prompt instead of triggering shortcuts. `Enter` applies the prompt, `Esc` cancels the edit, `Ctrl+A` selects all prompt text, `Backspace` / `Delete` remove a character or the selected text, and `Left` / `Right` / `Home` / `End` move the prompt cursor. The prompt is a single line of unaccented Latin letters, digits, and punctuation, because the font of the window has no others.

On Linux, some builds of OpenCV do not pass on `Ctrl` shortcuts. On Linux and macOS, `Z` and `Y` alone therefore undo and redo as well. Use the buttons for the rest; a double-click selects the whole prompt.

## Configuration

Copy `config.example.toml` to `config.toml` and change what you like. The example lists every setting with its default and says what it does; settings you leave out keep their default. A mistake in the file is reported when the app starts.

| Section | What it is for |
|---|---|
| `[model]` | The models, GPU use, precision, offloading, and the safety checker |
| `[inference]` | Refine or vary, the prompt at startup, guidance, how closely colours are followed, which part of the canvas is painted, picture size, and how the quality rises |
| `[reveal]` | How strokes spread on the canvas, and how pictures fade into each other |
| `[ui]` | Look and size of the window, brush and its colours, prompt field, frame rate, and where pictures and drawings are kept |
| `[debug]` | Saves the inputs and the result of every generation as images |
| `[logging]` | Log folder, levels, and size limits |

The settings that choose how the app works and looks, at a glance:

| Setting | Choices | The app starts with | More |
|---|---|---|---|
| `mode` in `[inference]` | `"refine"`, `"vary"` | `"refine"` | [Refine or vary](#refine-or-vary) |
| `area` in `[inference]` | `"band"`, `"outlines"`, `"canvas"` | `"band"` | [The shape of the picture](#the-shape-of-the-picture) |
| `style` in `[reveal]` | `"watercolour"`, `"ink"`, `"light"` | `"watercolour"` | [How strokes spread](#how-strokes-spread) |
| `look` in `[ui]` | `"afterglow"` | `"afterglow"` | [The window](#the-window) |

## Troubleshooting

- Setup fails:
    - The last lines say why and what to do. The details are in `logs/setup.log`. Running it again goes on where it stopped.
- Very slow generation:
    - `.\run.bat info` shows whether the GPU is used, and if not, why.
    - Look for `Model offload` in `logs/app.log`. Anything but `none` means that the models do not fit into the GPU memory together; closing other programs that use the GPU can help.
- "No picture at float16", mostly on the NVIDIA GeForce GTX 16 series:
    - These cards fail at half precision. Set `precision = "float32"` in the `[model]` section of `config.toml`; it takes twice the memory.
- A message with a red dot on the canvas:
    - The last generation failed and is tried again automatically. The message goes away with the next picture; the details are in `logs/app.log`.
- The app keeps running after its window is closed on macOS:
    - OpenCV cannot tell a closed window from a minimized one there. Press `Esc` twice instead.

## Installing by hand

Setup does nothing that you cannot do yourself. Take the list of your [`--backend`](#graphics-cards) from `requirements/`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements/cuda.txt
python tools/models.py
python main.py
```

On Windows, the second line is `.venv\Scripts\activate`. An environment made this way is also what `run.bat` and `run.sh` use from then on. To use other versions than the ones in the lists, `pip install -e .` accepts everything that `pyproject.toml` allows.

## Using the engine without the window

The part that turns strokes into pictures knows nothing about the window, so a script or another front end can use it. After `pip install -e .`:

```python
import time

import cv2
import numpy as np

from cv_scribble_diffusion.config_file import load_config
from cv_scribble_diffusion.generation.engine import Engine
from cv_scribble_diffusion.generation.pipeline import DiffusionPipeline

cfg = load_config()
engine = Engine(cfg, DiffusionPipeline(cfg.model, cfg.inference))
engine.start()

width, height = cfg.inference.image_size
strokes = np.zeros((height, width), dtype=np.uint8)
cv2.circle(strokes, (width // 2, height // 2), 120, 255, 3)
engine.add_strokes(strokes)

while not engine.drawing.finished and engine.status.error is None:
    time.sleep(0.1)
engine.stop()
engine.drawing.picture.save("circle.png")
```

`engine.add_strokes(strokes, (47, 98, 217))` asks for a colour around the strokes, here a blue, and `engine.erase(mask)` removes strokes. To follow the pictures as they are generated, pass the engine an `EngineView` from `src/cv_scribble_diffusion/generation/interfaces.py`.

## Repository Overview

- `run.bat`, `run.sh`: find Python and start `tools/bootstrap.py`
- `main.py`: starts the app itself
- `config.example.toml`: every setting with its default
- `src/cv_scribble_diffusion/generation/`: the engine: what is drawn, its history and files, the background worker, which part of the canvas is painted and shows, the inputs of the models, and loading and running them
- `src/cv_scribble_diffusion/ui/`: the window: its look and layout, the strips of controls, prompt field, and brush. `reveal/` in it holds the animation: the styles, the paints, and the ways they spread
- `src/cv_scribble_diffusion/app/`: connects the two: display loop, mouse and keyboard, prompt editing, keeping the drawings, and startup
- `src/cv_scribble_diffusion/infra/`: logging and optional debug images
- `src/cv_scribble_diffusion/utils/`: small shared helpers for colour, geometry, and strokes
- `src/cv_scribble_diffusion/config.py`: the settings and their defaults; `config_file.py` next to it reads `config.toml`
- `tools/`: setup: the commands, finding the graphics card, checking the libraries, and downloading the models; and `write_requirements.py`, which only developers need
- `requirements/`: the exact versions and checksums that setup installs, one list for each build of PyTorch
- `tests/`: unit tests, and tests that run the whole app with stand-ins for the models and the window
- `pyproject.toml`: package metadata, the versions the app accepts, and tool settings

## Development

Setup also installs what the tests need. With the virtual environment activated:

```bash
python -m pytest
ruff check .
```

The tests need no models, GPU, display, or internet connection.

### Adding a choice

A shape of the picture, a style in which strokes spread, and a look of the window are each a small part of their own, and the rest of the app does not know which one is chosen. Another one takes three things, all below `src/cv_scribble_diffusion/`:

- the part itself: a class in `generation/areas.py`, a paint and a way to spread in `ui/reveal/`, or a `Look` in `ui/look.py`
- its name in the table of them: `KINDS` in `generation/areas.py`, `STYLES` in `ui/reveal/styles.py`, or `LOOKS` in `ui/look.py`
- the same name in the list of the setting in `config.py`

The tests that hold for every shape, style, or look then run for the new one by themselves. Describe it in `config.example.toml` and in the table under [Configuration](#configuration), which a test compares with the code. A name is added once it works, and only if it is seen or measured to be better at something than what is there; see the [goals](GOALS.md).

The lists in `requirements/` are not edited by hand. After a change of the dependencies in `pyproject.toml`, write them again:

```bash
python tools/write_requirements.py
```

With `--upgrade`, it takes newer versions that `pyproject.toml` allows, but none that is younger than a week. It needs [uv](https://docs.astral.sh/uv/) and says how to get it into this folder. Using the app never does.

## Licenses

Everything the app needs is free to download and use, without an account. Nothing you draw or type leaves your computer.

- **This repository**, with the icons of the window, is under the MIT license in [LICENSE](LICENSE).
- **The Python libraries** that setup installs are open source, under licenses such as Apache 2.0, BSD, MIT, and MPL 2.0. The exceptions belong to the builds of PyTorch for some graphics cards: NVIDIA's libraries (`nvidia-*`) in `cuda` and `cuda-older`, and Intel's in `xpu`, are free to use under the terms of their makers, but not open source. The `cpu` build has none of these.
- **The models** have licenses of their own, which are listed [above](#models). The one of Stable Diffusion 1.5 and the ControlNet allows free use, but rules out some purposes, so it is not an open source license in the strict sense.

## Future Directions

- Add a Gradio demo for browser-based interaction and easier sharing.
- Add camera/photo import as a source for initial edge guidance.
- Add image tracing overlays.
- Explore lower-power runtime modes (smaller models or reduced generation frequency).

"""Loads the models named in the settings and runs them.

This is the only module that knows PyTorch and diffusers.
"""

import logging
import os
import re

import diffusers
import numpy as np
import torch
from diffusers.utils import logging as diffusers_logging
from PIL import Image, ImageFilter
from transformers.utils import logging as transformers_logging

from cv_scribble_diffusion.config import (
    SIZE_MULTIPLE,
    InferenceConfig,
    ModelConfig,
    is_online_model,
)
from cv_scribble_diffusion.generation.inputs import InpaintInputs
from cv_scribble_diffusion.generation.interfaces import (
    ModelError,
    PictureTooLargeError,
    StepCallback,
)
from cv_scribble_diffusion.infra.runtime_logging import get_logger

logger = get_logger(__name__)

SETUP_COMMAND = r".\run.bat setup" if os.name == "nt" else "./run.sh setup"

# Bytes that the models need besides their weights for each pixel, at half precision. Stable
# Diffusion 1.5 took 2.5 KB when it was measured. If another model takes more, its pictures
# get a little smaller, which is better than moving models that would have fitted.
_WORKING_MEMORY_PER_PIXEL = 3 * 1024


def send_library_messages_to(handler: logging.Handler):
    """Keep what the model libraries say off the terminal, which an application may need."""
    for library in (diffusers_logging, transformers_logging):
        library.disable_default_handler()
        library.add_handler(handler)
    diffusers_logging.disable_progress_bar()


class DiffusionPipeline:
    """A Stable Diffusion model with a ControlNet, and a small one for previews and colours."""

    def __init__(self, model: ModelConfig, inference: InferenceConfig):
        self._inference = inference
        self._device = _find_device() if model.use_gpu else "cpu"
        if self._device != "cpu":
            logger.info("Using the GPU: %s", _device_name(self._device))
            dtype = getattr(torch, model.precision)
        else:
            if model.use_gpu:
                logger.warning("PyTorch found no GPU it can use; generating on the CPU, "
                               "which is much slower")
            dtype = torch.float32  # half precision is slow or unsupported on a CPU
        self._dtype = dtype

        controlnet = _load("controlnet", model.controlnet, diffusers.ControlNetModel, dtype)
        # A checker that is not wanted is not even loaded.
        options = {} if model.enable_safety_checker else {"safety_checker": None}
        self._pipe = _load_base_model(model.base_model, dtype, controlnet=controlnet, **options)
        if model.enable_safety_checker and getattr(self._pipe, "safety_checker", None) is None:
            logger.warning("%s has no safety checker: pictures are not filtered",
                           model.base_model)
        if model.scheduler:
            self._pipe.scheduler = _scheduler_class(model.scheduler).from_config(
                self._pipe.scheduler.config)
        self._pipe.set_progress_bar_config(disable=True)  # the app shows the progress itself
        if self._device != "cpu":
            self._place_on_gpu(model.offload)

        self._preview_decoder = _load("preview_decoder", model.preview_decoder,
                                      diffusers.AutoencoderTiny, dtype).to(self._device)
        logger.info("Models ready")

    # -- memory ---------------------------------------------------------------

    def _place_on_gpu(self, offload: str):
        """Keep as much on the GPU as fits, because moving models costs time."""
        if offload == "auto":
            offload = self._fitting_offload()
        logger.info("Model offload: %s", offload)
        if offload == "none":
            self._pipe.to(self._device)
        elif offload == "model":
            self._pipe.enable_model_cpu_offload(device=self._device)
        else:
            self._pipe.enable_sequential_cpu_offload(device=self._device)
        if self._device == "mps":
            # What diffusers recommends for Macs, whose memory everything shares.
            self._pipe.enable_attention_slicing()

    def _fitting_offload(self) -> str:
        """The fastest way to run the models that the free GPU memory allows."""
        if self._device == "mps":
            return "none"  # a Mac has one memory: moving the models would free nothing
        try:
            free, _total = getattr(torch, self._device).mem_get_info()
        except RuntimeError as exc:  # some drivers for Intel GPUs do not tell
            logger.warning("The free GPU memory is not known: %s", exc)
            return "model"
        width, height = self._inference.image_size
        free -= width * height * _WORKING_MEMORY_PER_PIXEL * self._dtype.itemsize // 2

        weights = {name: _weight_bytes(part) for name, part in self._pipe.components.items()}
        if sum(weights.values()) <= free:
            return "none"
        if weights["unet"] + weights["controlnet"] <= free:  # these two run together
            return "model"
        return "sequential"

    # -- running --------------------------------------------------------------

    def generate(self, inputs: InpaintInputs, prompt: str, steps: int,
                 on_step: StepCallback) -> Image.Image:
        """Run the models once; see :class:`PicturePipeline`."""
        width, height = inputs.size
        noise = torch.from_numpy(
            inputs.noise.values(self._pipe.vae.config.latent_channels, inputs.size))[None]
        colours = inputs.colours and self._encode_colours(inputs.colours)

        def on_step_end(pipe, step, timestep, values):
            latents = values["latents"]
            if step == pipe.num_timesteps - 1 and not bool(torch.isfinite(latents).all()):
                # Some GPUs, such as the GeForce GTX 16 series, cannot run the models at
                # half precision. The picture would just be black.
                precision = str(self._dtype).removeprefix("torch.")
                raise ModelError(f"No picture at {precision}: set precision to float32")
            on_step(step, pipe.num_timesteps, lambda: self._decode_preview(latents))
            if colours and step < pipe.num_timesteps - 1 and self._sets_colours(timestep):
                values["latents"] = self._with_colours(latents, noise, step + 1, *colours)
            return values

        try:
            return self._pipe(
                prompt=prompt,
                image=inputs.init_image,
                mask_image=inputs.inpaint_mask,
                control_image=inputs.control_image,
                width=width,
                height=height,
                strength=1.0,  # some models default to a little less, which costs a step
                num_inference_steps=steps,
                guidance_scale=self._inference.guidance_scale,
                controlnet_conditioning_scale=self._inference.controlnet_conditioning_scale,
                latents=noise.to(self._dtype),
                # For what else is random: encoding the picture, and some schedulers.
                generator=torch.Generator().manual_seed(inputs.noise.seed),
                callback_on_step_end=on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
            ).images[0]
        except RuntimeError as exc:
            if not _is_out_of_memory(exc):
                raise
            if self._device != "cpu":
                getattr(torch, self._device).empty_cache()
            raise PictureTooLargeError(f"Not enough memory for {width}x{height}") from exc

    # -- colours --------------------------------------------------------------
    #
    # While there is much noise, the models settle what is where and in which colour. During
    # those steps, the latents around coloured strokes are replaced by the wanted colour under
    # as much noise as there should be. All others are left alone, so next to a colour the
    # models are as free as without it. Starting from a picture with the colours, the usual
    # way, would need some colour for the other places too, and make them gray or black.

    def _encode_colours(self, colours: Image.Image):
        """The latents of the wanted colours, and from 0 to 1 how much each of them counts."""
        weights = next(self._preview_decoder.parameters())
        pixels = torch.from_numpy(np.array(colours.convert("RGB"))).permute(2, 0, 1)[None]
        with torch.no_grad():
            latents = self._preview_decoder.encode(
                pixels.to(device=weights.device, dtype=weights.dtype) / 127.5 - 1).latents
        # One place shades into the next, or there would be an edge in the picture.
        share = colours.getchannel("A").filter(ImageFilter.GaussianBlur(SIZE_MULTIPLE)).resize(
            (latents.shape[3], latents.shape[2]), Image.Resampling.BOX)
        return latents, torch.from_numpy(np.array(share)).to(latents)[None, None] / 255

    def _sets_colours(self, timestep) -> bool:
        """Whether there is still so much noise at *timestep* that the colours are set."""
        most = self._pipe.scheduler.config.num_train_timesteps
        return float(timestep) > (1 - self._inference.colour_strength) * most

    def _with_colours(self, latents, noise, step: int, colours, share):
        """The *latents* for *step* with the *colours*, as far as their *share* says."""
        scheduler = self._pipe.scheduler
        colours, share = colours.to(latents), share.to(latents)
        wanted = scheduler.add_noise(
            colours, noise.to(latents), scheduler.timesteps[step:step + 1])
        return share * wanted.to(latents) + (1 - share) * latents

    # -- previews -------------------------------------------------------------

    def _decode_preview(self, latents) -> np.ndarray:
        """Turn latents into a small uint8 RGB picture."""
        weights = next(self._preview_decoder.parameters())
        latents = latents.to(device=weights.device, dtype=weights.dtype)
        with torch.no_grad():
            decoded = self._preview_decoder.decode(latents).sample
        # The decoder returns -1..1, as every diffusers autoencoder does.
        decoded = (decoded / 2 + 0.5).clamp(0, 1)
        picture = decoded.cpu().permute(0, 2, 3, 1).float().numpy()[0]
        return (picture * 255).astype(np.uint8)


def _find_device() -> str:
    """The GPU as PyTorch calls it, or "cpu" if there is none it can use.

    "cuda" is an NVIDIA GPU, or an AMD one on Linux; "xpu" is one of Intel's, and
    "mps" the one of a Mac.
    """
    if not torch.accelerator.is_available():
        return "cpu"
    return torch.accelerator.current_accelerator().type


def _device_name(device: str) -> str:
    get_name = getattr(getattr(torch, device), "get_device_name", None)
    return get_name() if get_name else device  # a Mac's has no name


def _is_out_of_memory(error: RuntimeError) -> bool:
    """Not every device has an error of its own for this."""
    return isinstance(error, torch.OutOfMemoryError) or bool(
        re.search("out of memory|not enough memory", str(error), re.IGNORECASE))


def _load_base_model(source: str, dtype, **options):
    """Load the model with the pipeline class that fits it."""
    options = {"model_class": diffusers.AutoPipelineForInpainting, "dtype": dtype, **options}
    if dtype is torch.float16:
        # Many models have files at half precision as well, which are half as large to download.
        try:
            return _load("base_model", source, variant="fp16", **options)
        except ModelError as exc:
            # Only this says that there are none. After a lost connection, for example, the
            # large files must not be next.
            if not isinstance(exc.__cause__, ValueError):
                raise
    return _load("base_model", source, **options)


def _load(setting: str, source: str, model_class, dtype, **options):
    """Load a model from a folder or a Hugging Face id."""
    if not os.path.isdir(source) and not is_online_model(source):
        raise ModelError(
            f"The model folder {os.path.abspath(source)} does not exist.\n"
            f"To download the default models, run {SETUP_COMMAND}. To use another model, set\n"
            f"{setting} in the [model] section of config.toml.")
    try:
        # A safetensors file holds numbers only; the older formats can run code when loaded.
        return model_class.from_pretrained(
            source, dtype=dtype, use_safetensors=True, **options)
    except (OSError, ValueError) as exc:
        raise ModelError(
            f"The model {source} could not be loaded ({setting} in the [model] section of\n"
            f"config.toml): {exc}") from exc


def _scheduler_class(name: str):
    scheduler = getattr(diffusers, name, None)
    if not hasattr(scheduler, "from_config"):
        raise ModelError(f"diffusers has no scheduler {name} (scheduler in the [model] section\n"
                         "of config.toml).")
    return scheduler


def _weight_bytes(part) -> int:
    """Size of a model's weights; other parts of a pipeline have none."""
    if not isinstance(part, torch.nn.Module):
        return 0
    return sum(weight.numel() * weight.element_size() for weight in part.parameters())

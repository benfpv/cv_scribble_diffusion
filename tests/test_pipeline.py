"""Tests for DiffusionPipeline with stand-ins for the diffusers classes."""

import inspect
import json
import types

import diffusers
import numpy as np
import pytest
import torch
from PIL import Image

from cv_scribble_diffusion.config import InferenceConfig, ModelConfig
from cv_scribble_diffusion.generation.inputs import CanvasNoise, InpaintInputs
from cv_scribble_diffusion.generation.interfaces import ModelError, PictureTooLargeError
from cv_scribble_diffusion.generation.pipeline import DiffusionPipeline

GB = 1024 ** 3


class FakeWeights(torch.nn.Module):
    """A part of a pipeline with weights of a certain size."""

    def __init__(self, gigabytes):
        super().__init__()
        weight = types.SimpleNamespace(
            numel=lambda: int(gigabytes * GB) // 2, element_size=lambda: 2)
        self.parameters = lambda: iter([weight])


class FakeModel:
    """Records how a model was loaded and what was switched on."""

    def __init__(self, source, **options):
        self.source = source
        self.dtype = options.pop("dtype")
        assert options.pop("use_safetensors") is True  # other formats can run code when loaded
        self.options = options
        self.calls = []

    @classmethod
    def from_pretrained(cls, source, **options):
        if "missing" in source:
            raise OSError(f"{source} is not on the server")
        if "variant" in options and "full" in source:
            raise ValueError("no such modeling files are available")
        return cls(source, **options)

    def to(self, device):
        self.calls.append(f"to {device}")
        return self


class FakeDecoder(FakeModel):
    """Stands in for AutoencoderTiny: latents are decoded to themselves."""

    def parameters(self):
        return iter([torch.tensor([1.0], dtype=self.dtype)])

    def decode(self, latents):
        self.seen = latents.dtype
        return types.SimpleNamespace(sample=latents.float())

    def encode(self, pixels):
        """The mean red, green, and blue of every 8x8 pixels, and nothing in a fourth channel."""
        assert pixels.dtype is self.dtype
        latents = torch.nn.functional.avg_pool2d(pixels.float(), 8)
        return types.SimpleNamespace(
            latents=torch.cat([latents, latents[:, :1] * 0], 1).to(self.dtype))


class FakePipe(FakeModel):
    """Stands in for the pipeline that AutoPipelineForInpainting returns."""

    @staticmethod
    def runs_for(steps):
        """How often the models run; this depends on the scheduler."""
        return steps

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self.scheduler = types.SimpleNamespace(config={"x": 1})
        self.vae = types.SimpleNamespace(config=types.SimpleNamespace(latent_channels=4))
        self.safety_checker = self.options.get("safety_checker", "enabled")
        self.components = {
            "unet": FakeWeights(2), "controlnet": FakeWeights(1), "vae": FakeWeights(1),
            "text_encoder": FakeWeights(1), "tokenizer": object(), "safety_checker": None}

    def set_progress_bar_config(self, disable):
        assert disable

    def enable_model_cpu_offload(self, device):
        self.calls.append(f"model offload, {device}")

    def enable_sequential_cpu_offload(self, device):
        self.calls.append(f"sequential offload, {device}")

    def enable_attention_slicing(self):
        self.calls.append("slicing")

    # The arguments that the inpainting pipelines with a ControlNet take, for
    # Stable Diffusion and for Stable Diffusion XL alike, with the defaults of XL.
    def __call__(self, prompt=None, image=None, mask_image=None, control_image=None,
                 height=None, width=None, strength=0.9999, num_inference_steps=50,
                 guidance_scale=7.5, controlnet_conditioning_scale=0.5,
                 generator=None, latents=None,
                 callback_on_step_end=None, callback_on_step_end_tensor_inputs=("latents",)):
        frame = inspect.currentframe()
        self.last = {name: frame.f_locals[name] for name in inspect.getargvalues(frame).args[1:]}
        decodable = torch.full((1, 3, 8, 8), 0.0, dtype=torch.float32)
        self.num_timesteps = self.runs_for(num_inference_steps)
        for step in range(self.num_timesteps):
            values = callback_on_step_end(self, step, None, {"latents": decodable})
            assert values["latents"] is decodable
        return types.SimpleNamespace(images=[Image.new("RGB", (width, height), (1, 2, 3))])


@pytest.fixture
def load(monkeypatch, tmp_path):
    """Build a DiffusionPipeline from stand-ins, with some free GPU memory or without a GPU."""
    monkeypatch.chdir(tmp_path)  # away from models/, which setup may have filled
    monkeypatch.setattr("diffusers.ControlNetModel", FakeModel)
    monkeypatch.setattr("diffusers.AutoPipelineForInpainting", FakePipe)
    monkeypatch.setattr("diffusers.AutoencoderTiny", FakeDecoder)
    for name in ("UniPCMultistepScheduler", "OtherScheduler"):
        monkeypatch.setattr(
            f"diffusers.{name}",
            types.SimpleNamespace(from_config=lambda config, name=name: (name, config)),
            raising=False)
    for device in ("cuda", "xpu"):
        monkeypatch.setattr(f"torch.{device}.get_device_name", lambda: "Fake GPU")
        monkeypatch.setattr(f"torch.{device}.empty_cache", lambda: None)

    def build(gpu_memory=None, image_size=(512, 512), device="cuda", tells_memory=True, **model):
        def mem_get_info():
            if not tells_memory:
                raise RuntimeError("The device doesn't support querying the free memory")
            return gpu_memory * GB, 99 * GB

        monkeypatch.setattr("torch.accelerator.is_available", lambda: gpu_memory is not None)
        monkeypatch.setattr("torch.accelerator.current_accelerator",
                            lambda: types.SimpleNamespace(type=device))
        if device != "mps":  # it has no such function
            monkeypatch.setattr(f"torch.{device}.mem_get_info", mem_get_info)
        settings = {"base_model": "some/model", "controlnet": "some/controlnet",
                    "preview_decoder": "some/decoder", **model}
        return DiffusionPipeline(ModelConfig(**settings), InferenceConfig(image_size=image_size))

    return build


def _run(pipe, on_step=lambda step, total, preview: None, steps=3):
    inputs = InpaintInputs(Image.new("RGB", (16, 8), (9, 9, 9)), Image.new("L", (16, 8)),
                           Image.new("RGB", (16, 8)), CanvasNoise(3, (16, 8), (0, 0, 16, 8)))
    return inputs, pipe.generate(inputs, "a prompt", steps, on_step)


# -- loading ------------------------------------------------------------------

def test_models_come_from_the_settings(load, tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    pipe = load(base_model=str(folder), controlnet="a/scribble", preview_decoder="a/decoder")
    assert pipe._pipe.source == str(folder)
    assert pipe._pipe.options["controlnet"].source == "a/scribble"
    assert pipe._preview_decoder.source == "a/decoder"


@pytest.mark.parametrize("scheduler, used", [
    ("UniPCMultistepScheduler", ("UniPCMultistepScheduler", {"x": 1})),
    ("OtherScheduler", ("OtherScheduler", {"x": 1})),
])
def test_scheduler_comes_from_the_settings(load, scheduler, used):
    assert load(scheduler=scheduler)._pipe.scheduler == used


def test_scheduler_of_the_model_can_be_kept(load):
    assert load(scheduler="")._pipe.scheduler.config == {"x": 1}


@pytest.mark.parametrize("gpu_memory, model, dtype", [
    (24, {}, torch.float16),
    (24, {"precision": "bfloat16"}, torch.bfloat16),
    (24, {"precision": "float32"}, torch.float32),
    (24, {"use_gpu": False}, torch.float32),
    (None, {}, torch.float32),
])
def test_lower_precision_is_used_on_the_gpu_only(load, gpu_memory, model, dtype):
    pipe = load(gpu_memory, **model)
    for part in (pipe._pipe, pipe._pipe.options["controlnet"], pipe._preview_decoder):
        assert part.dtype is dtype


@pytest.mark.parametrize("source, precision, variant", [
    ("some/model", "float16", "fp16"),
    ("some/full-model", "float16", None),
    ("some/model", "bfloat16", None),
    ("some/model", "float32", None),
])
def test_smaller_files_are_used_if_the_base_model_has_them(load, source, precision, variant):
    pipe = load(24, base_model=source, precision=precision)
    assert pipe._pipe.source == source
    assert pipe._pipe.options.get("variant") == variant
    assert pipe._pipe.dtype is getattr(torch, precision)


def test_large_files_are_not_tried_after_a_lost_connection(load, monkeypatch):
    tried = []

    def lose_connection(_source, **options):
        tried.append(options.get("variant"))
        raise OSError("connection lost")

    monkeypatch.setattr(FakePipe, "from_pretrained", lose_connection)
    with pytest.raises(ModelError, match="connection lost"):
        load(24)
    assert tried == ["fp16"]


def test_diffusers_says_that_way_that_there_are_no_smaller_files(tmp_path):
    """The real library, on which the app relies here."""
    (tmp_path / "unet").mkdir()
    (tmp_path / "unet" / "diffusion_pytorch_model.safetensors").write_bytes(b"")
    (tmp_path / "model_index.json").write_text(json.dumps({
        "_class_name": "StableDiffusionPipeline", "unet": ["diffusers", "UNet2DConditionModel"]}))
    with pytest.raises(ValueError, match="variant=fp16"):
        diffusers.AutoPipelineForInpainting.from_pretrained(str(tmp_path), variant="fp16")


@pytest.mark.parametrize("model, options", [
    ({}, {"safety_checker": None}), ({"enable_safety_checker": True}, {}),
])
def test_safety_checker_is_loaded_only_if_it_is_wanted(load, model, options):
    pipe = load(**model)._pipe
    pipe.options.pop("controlnet")
    assert pipe.options == options


@pytest.mark.parametrize("wanted, warned", [(True, True), (False, False)])
def test_wanted_safety_checker_that_the_model_lacks_is_reported(
        load, monkeypatch, wanted, warned):
    warnings = []
    monkeypatch.setattr(
        "cv_scribble_diffusion.generation.pipeline.logger.warning",
        lambda message, *values: warnings.append(message % values))
    monkeypatch.setattr(FakePipe, "from_pretrained", classmethod(
        lambda cls, source, **options: cls(source, **{**options, "safety_checker": None})))
    load(use_gpu=False, enable_safety_checker=wanted)
    assert any("no safety checker" in warning for warning in warnings) is warned


# -- where the models are kept --------------------------------------------------

@pytest.mark.parametrize("gpu_memory, size, precision, calls", [
    (6, 512, "float16", ["to cuda"]),                 # 5 GB of weights and 0.75 GB to work with
    (5, 512, "float16", ["model offload, cuda"]),     # 3 GB of them are needed at the same time
    (3, 512, "float16", ["sequential offload, cuda"]),
    (6, 1024, "float16", ["model offload, cuda"]),    # needs 3 GB to work with
    (5, 1024, "float16", ["sequential offload, cuda"]),
    (6, 512, "float32", ["model offload, cuda"]),     # needs twice as much to work with
])
def test_offload_follows_the_free_memory(load, gpu_memory, size, precision, calls):
    pipe = load(gpu_memory, (size, size), precision=precision)
    assert pipe._pipe.calls == calls
    assert pipe._preview_decoder.calls == ["to cuda"]


@pytest.mark.parametrize("offload, calls", [
    ("none", ["to cuda"]), ("model", ["model offload, cuda"]),
    ("sequential", ["sequential offload, cuda"]),
])
def test_offload_can_be_set(load, offload, calls):
    assert load(1, offload=offload)._pipe.calls == calls


@pytest.mark.parametrize("device, calls", [
    ("xpu", ["model offload, xpu"]),
    ("mps", ["to mps", "slicing"]),  # a Mac has one memory, so nothing is gained by moving
])
def test_gpus_of_other_makers_are_used(load, device, calls):
    pipe = load(5, device=device)
    assert pipe._pipe.calls == calls
    assert pipe._pipe.dtype is torch.float16
    assert pipe._preview_decoder.calls == [f"to {device}"]


def test_gpu_that_does_not_tell_its_free_memory_is_used_with_care(load):
    pipe = load(24, device="xpu", tells_memory=False)
    assert pipe._pipe.calls == ["model offload, xpu"]


def test_nothing_is_moved_without_a_gpu(load):
    pipe = load()
    assert pipe._pipe.calls == []
    assert pipe._preview_decoder.calls == ["to cpu"]


# -- models that cannot be loaded -------------------------------------------------

@pytest.mark.parametrize("model, told", [
    ({"base_model": "no-such-folder"}, ["no-such-folder does not exist", "base_model", " setup."]),
    ({"controlnet": "models/no/such"}, ["does not exist", "controlnet"]),
    ({"controlnet": "models/taesd"}, ["does not exist"]),  # not a model on the internet
    ({"controlnet": "some/missing"}, ["not on the server", "controlnet", "config.toml"]),
    ({"scheduler": "NoSuchScheduler"}, ["no scheduler NoSuchScheduler", "config.toml"]),
])
def test_wrong_model_setting_is_explained(load, model, told):
    with pytest.raises(ModelError) as raised:
        load(**model)
    for words in told:
        assert words in str(raised.value)


# -- colours ------------------------------------------------------------------

class FakeScheduler:
    """Counts down from 999. What it adds noise to can be told from the noise."""

    config = types.SimpleNamespace(num_train_timesteps=1000)

    def __init__(self, steps):
        self.timesteps = torch.linspace(999, 0, steps + 1)[:-1]

    def add_noise(self, latents, noise, timesteps):
        assert latents.dtype is noise.dtype and timesteps.shape == (1,)
        return latents + timesteps[0] / 1000


def _colour_run(load, monkeypatch, steps=6, colours=None, gpu_memory=None, strength=0.5):
    """The latents that each step of a run is left with. They are 0 unless something sets them."""
    pipe = load(gpu_memory)
    pipe._inference.colour_strength = strength
    left = []

    def run(self, *, num_inference_steps, callback_on_step_end, latents, width, height, **_rest):
        self.scheduler = FakeScheduler(num_inference_steps)
        self.num_timesteps = num_inference_steps
        for step, timestep in enumerate(self.scheduler.timesteps):
            values = callback_on_step_end(
                self, step, timestep, {"latents": torch.zeros_like(latents)})
            assert values["latents"].dtype is latents.dtype
            left.append(values["latents"][0].float().numpy())
        return types.SimpleNamespace(images=[Image.new("RGB", (width, height))])

    monkeypatch.setattr(FakePipe, "__call__", run)
    size = (64, 32)
    inputs = InpaintInputs(Image.new("RGB", size), Image.new("L", size), Image.new("RGB", size),
                           CanvasNoise(3, size, (0, 0, *size)), colours)
    pipe.generate(inputs, "a prompt", steps, lambda *_: None)
    return left


def _left_half_red():
    colours = Image.new("RGBA", (64, 32), (0, 0, 255, 0))
    colours.paste((255, 0, 0, 255), (0, 0, 32, 32))
    return colours


@pytest.mark.parametrize("gpu_memory", [None, 24])
def test_colours_are_set_while_there_is_much_noise(load, monkeypatch, gpu_memory):
    left = _colour_run(load, monkeypatch, colours=_left_half_red(), gpu_memory=gpu_memory)
    # The steps start at 999, 832, 666, 500, 333, and 166 of 1000. The colour gets as much
    # noise as the step after it starts with.
    for latents, noise in zip(left[:3], (832.5, 666, 499.5), strict=True):
        assert np.allclose(latents[:3, 1, 0], np.array([1, -1, -1]) + noise / 1000, atol=0.01)
    assert not np.any(left[3:])


def test_plain_strokes_are_left_alone_next_to_a_colour(load, monkeypatch):
    """Any value there would be a colour as well, such as gray."""
    left = _colour_run(load, monkeypatch, colours=_left_half_red())
    assert not left[0][:, :, 7].any()
    share = left[0][3, 1] / left[0][3, 1, 0]
    assert np.all(np.diff(share) <= 0) and 0.2 < share[3] < 0.95  # without an edge between them


@pytest.mark.parametrize("strength, steps", [(0.0, 0), (0.2, 2), (0.5, 3), (1.0, 5)])
def test_strength_says_for_how_long_the_colours_are_set(load, monkeypatch, strength, steps):
    """Never after the last step: the picture would be nothing but the colours."""
    left = _colour_run(load, monkeypatch, colours=_left_half_red(), strength=strength)
    assert [bool(np.any(latents)) for latents in left] == [True] * steps + [False] * (6 - steps)


def test_quickest_picture_has_the_colours_too(load, monkeypatch):
    left = _colour_run(load, monkeypatch, steps=2, colours=_left_half_red())
    assert np.any(left[0]) and not np.any(left[1])


def test_nothing_is_set_without_colours(load, monkeypatch):
    monkeypatch.setattr(FakeDecoder, "encode", lambda *_args: pytest.fail("encoded"))
    assert not np.any(_colour_run(load, monkeypatch))


# -- running ------------------------------------------------------------------

def test_inputs_and_settings_reach_the_models(load):
    pipe = load()
    inputs, picture = _run(pipe)
    assert picture.size == (16, 8)
    seen = pipe._pipe.last
    assert seen["image"] is inputs.init_image
    assert seen["mask_image"] is inputs.inpaint_mask
    assert seen["control_image"] is inputs.control_image
    assert (seen["prompt"], seen["width"], seen["height"]) == ("a prompt", 16, 8)
    assert (seen["num_inference_steps"], seen["strength"]) == (3, 1.0)
    assert (seen["guidance_scale"], seen["controlnet_conditioning_scale"]) == (3.5, 1.0)


@pytest.mark.parametrize("gpu_memory, dtype", [(24, torch.float16), (None, torch.float32)])
def test_nothing_is_random_but_the_seed(load, gpu_memory, dtype):
    """Or a better picture would not look like the one before."""
    pipe = load(gpu_memory)
    inputs, _picture = _run(pipe)
    noise = pipe._pipe.last["latents"]
    assert (tuple(noise.shape), noise.dtype) == ((1, 4, 1, 2), dtype)
    assert np.allclose(noise[0].numpy(), inputs.noise.values(4, (16, 8)), atol=1e-3)
    assert pipe._pipe.last["generator"].initial_seed() == inputs.noise.seed


@pytest.mark.parametrize("gpu_memory, dtype", [(24, torch.float16), (None, torch.float32)])
def test_previews_are_decoded_at_the_precision_of_the_decoder(load, gpu_memory, dtype):
    pipe = load(gpu_memory)
    previews = []
    _run(pipe, lambda step, total, preview: previews.append(preview()))
    assert len(previews) == 3
    assert pipe._preview_decoder.seen is dtype
    for preview in previews:
        assert (preview.shape, preview.dtype) == ((8, 8, 3), np.uint8)


@pytest.mark.parametrize("runs_for", [lambda steps: steps, lambda steps: 2 * steps - 1],
                         ids=["once per step", "twice, as for Heun"])
def test_steps_are_counted_as_the_scheduler_runs_them(load, monkeypatch, runs_for):
    monkeypatch.setattr(FakePipe, "runs_for", staticmethod(runs_for))
    seen = []
    _run(load(), lambda step, total, _preview: seen.append((step, total)))
    total = runs_for(3)
    assert seen == [(step, total) for step in range(total)]


@pytest.mark.parametrize("value, brightness", [(-1.0, 0), (0.0, 127), (1.0, 255), (3.0, 255)])
def test_previews_use_the_full_brightness_range(load, value, brightness):
    """The decoder returns -1..1; taken for 0..1, its dark half would be black."""
    latents = torch.full((1, 3, 8, 8), value, dtype=torch.float32)
    assert np.all(load()._decode_preview(latents) == brightness)


def test_step_callback_can_end_the_run(load):
    """This is how a clear stops a picture: no other error handling may catch it."""
    steps = []

    def stop(step, _total, _preview):
        steps.append(step)
        raise TypeError("stop here")

    with pytest.raises(TypeError, match="stop here"):
        _run(load(), stop)
    assert steps == [0]


@pytest.mark.parametrize("gpu_memory, device, error", [
    (24, "cuda", torch.OutOfMemoryError("CUDA ran full")),
    (24, "xpu", torch.OutOfMemoryError("XPU ran full")),
    (24, "mps", RuntimeError("MPS backend out of memory")),
    (None, "cpu", RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate")),
])
def test_full_memory_is_freed_and_told_apart_from_other_errors(
        load, monkeypatch, gpu_memory, device, error):
    def fill_the_memory(_step, _total, _preview):
        raise error

    pipe, freed = load(gpu_memory, device=device if gpu_memory else "cuda"), []
    for name in ("cuda", "xpu", "mps"):
        monkeypatch.setattr(f"torch.{name}.empty_cache", lambda name=name: freed.append(name))
    with pytest.raises(PictureTooLargeError, match="Not enough memory for 16x8"):
        _run(pipe, fill_the_memory)
    assert freed == ([device] if gpu_memory else [])


def test_other_errors_of_pytorch_are_not_taken_for_a_full_memory(load):
    def fail(_step, _total, _preview):
        raise RuntimeError("shapes do not match")

    with pytest.raises(RuntimeError, match="shapes do not match"):
        _run(load(24), fail)


def test_gpu_that_fails_at_half_precision_is_reported(load, monkeypatch):
    """The GeForce GTX 16 series does; without this, all its pictures are black."""
    monkeypatch.setattr("torch.isfinite", lambda _values: np.array([True, False]))
    with pytest.raises(ModelError, match="set precision to float32"):
        _run(load(24))

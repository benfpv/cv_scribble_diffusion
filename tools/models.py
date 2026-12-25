"""The default models: which files, from where, and how each is checked.

Setup runs this file with the project's own Python to download what is missing. Every
model is pinned to one commit, only the files listed here are downloaded, and the weights
are checked against their SHA-256.
"""

import hashlib
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import setup_console as console

ROOT = Path(__file__).resolve().parents[1]
_CHUNK = 8 * 1024 * 1024


@dataclass(frozen=True)
class Model:
    title: str
    folder: str  # in models/
    repo: str
    commit: str
    licence: str
    sizes: Dict[str, int]  # of every file, in bytes
    weights: Dict[str, str]  # SHA-256 of the large files

    @property
    def page(self) -> str:
        return f"https://huggingface.co/{self.repo}"

    @property
    def size(self) -> int:
        return sum(self.sizes.values())


MODELS = (
    Model(
        title="Stable Diffusion 1.5",
        folder="stable-diffusion-v1-5",
        repo="stable-diffusion-v1-5/stable-diffusion-v1-5",
        commit="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        licence="CreativeML OpenRAIL-M, with use restrictions",
        sizes={
            "model_index.json": 541,
            "feature_extractor/preprocessor_config.json": 342,
            "safety_checker/config.json": 4723,
            "safety_checker/model.safetensors": 1215981830,
            "scheduler/scheduler_config.json": 308,
            "text_encoder/config.json": 617,
            "text_encoder/model.safetensors": 492265874,
            "tokenizer/merges.txt": 524619,
            "tokenizer/special_tokens_map.json": 472,
            "tokenizer/tokenizer_config.json": 806,
            "tokenizer/vocab.json": 1059962,
            "unet/config.json": 743,
            "unet/diffusion_pytorch_model.safetensors": 3438167540,
            "vae/config.json": 547,
            "vae/diffusion_pytorch_model.safetensors": 334643276,
        },
        weights={
            "safety_checker/model.safetensors":
                "9d6a233ff6fd5ccb9f76fd99618d73369c52dd3d8222376384d0e601911089e8",
            "text_encoder/model.safetensors":
                "d008943c017f0092921106440254dbbe00b6a285f7883ec8ba160c3faad88334",
            "unet/diffusion_pytorch_model.safetensors":
                "19da7aaa4b880e59d56843f1fcb4dd9b599c28a1d9d9af7c1143057c8ffae9f1",
            "vae/diffusion_pytorch_model.safetensors":
                "a2b5134f4dbc140d9c11f11cba3233099e00af40f262f136c691fb7d38d2194c",
        },
    ),
    Model(
        title="Scribble ControlNet",
        folder="sd-controlnet-scribble",
        repo="lllyasviel/sd-controlnet-scribble",
        commit="864edcd5ccc6ee2695eeebea5b4512100c83e7b3",
        licence="CreativeML OpenRAIL-M, with use restrictions",
        sizes={
            "config.json": 920,
            "diffusion_pytorch_model.safetensors": 1445157124,
        },
        weights={
            "diffusion_pytorch_model.safetensors":
                "7cd97de1d493067965a77197d935ac38ead6af9d8174e0012f78de8d534a7762",
        },
    ),
    Model(
        title="TAESD preview decoder",
        folder="taesd",
        repo="madebyollin/taesd",
        commit="614f76814bbe30edbe2e627ace1c2234c81a2c0e",
        licence="MIT",
        sizes={
            "config.json": 597,
            "diffusion_pytorch_model.safetensors": 9793292,
        },
        weights={
            "diffusion_pytorch_model.safetensors":
                "db169d69145ec4ff064e49d99c95fa05d3eb04ee453de35824a6d0f325513549",
        },
    ),
)


def missing_files(model: Model, root: Path = ROOT) -> List[str]:
    """The files that are not there, or not in full."""
    folder = root / "models" / model.folder
    return [name for name, size in model.sizes.items() if _size(folder / name) != size]


def missing_models(root: Path = ROOT) -> List[Tuple[Model, int]]:
    """The models that are not complete, with how many bytes each one lacks."""
    missing = []
    for model in MODELS:
        if files := missing_files(model, root):
            missing.append((model, sum(model.sizes[name] for name in files)))
    return missing


def _size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else -1


def use_folders_of_earlier_versions(root: Path = ROOT):
    """Move models that are still in the project's own folder to models/."""
    for model in MODELS:
        old, new = root / model.folder, root / "models" / model.folder
        if old.is_dir() and not new.exists():
            new.parent.mkdir(exist_ok=True)
            os.replace(old, new)
            console.ok(f"{model.title}: moved from {model.folder} to models")


def _set_aside(path: Path):
    """Make room for the expected file. The one that is there may be the user's own."""
    if path.exists():
        kept = path.with_name(path.name + ".old")
        os.replace(path, kept)
        console.warn(f"{path.name} is not the expected file. It is now {kept}")


def is_intact(path: Path, sha256: str) -> bool:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest() == sha256


def download(model: Model, fetch: Callable, root: Path = ROOT, check_all: bool = False) -> bool:
    """Download what *model* lacks, and check it. *fetch* is Hugging Face's own function."""
    folder = root / "models" / model.folder
    wanted = missing_files(model, root)
    if wanted:
        console.doing(f"{model.title}: downloading")
    for name in wanted:
        _set_aside(folder / name)
        fetch(model.repo, name, revision=model.commit, local_dir=folder)

    to_check = [name for name in model.weights if check_all or name in wanted]
    if to_check:
        console.doing(f"{model.title}: checking")  # reading gigabytes takes a while as well
    for name in to_check:
        if not is_intact(folder / name, model.weights[name]):
            _set_aside(folder / name)
            console.fail(f"{model.title}: {name} is damaged or not the expected file. "
                         "Run setup again to download it.")
            return False
    if left := missing_files(model, root):
        console.fail(f"{model.title}: {left[0]} is not the expected file. "
                     "Run setup again to download it.")
        return False
    console.ok(f"{model.title}: complete" + (", checksums match" if to_check else ""))
    return True


def main(check_all: bool) -> int:
    console.use_utf8()
    # Read when the library is imported, and set by setup already unless this is run by hand.
    os.environ.setdefault("HF_HOME", str(ROOT / ".runtime" / "huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from huggingface_hub import hf_hub_download

    # Their server recommends an account for faster downloads. These models need none.
    logging.getLogger("huggingface_hub.utils._http").addFilter(
        lambda message: "HF_TOKEN" not in message.getMessage())
    try:
        return 0 if all(download(model, hf_hub_download, check_all=check_all)
                        for model in MODELS) else 1
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # whatever the network or the disk comes up with
        console.fail(f"The download stopped: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main("--check-all" in sys.argv[1:]))

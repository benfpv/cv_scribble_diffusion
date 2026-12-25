"""Finds this computer's GPUs, and the build of PyTorch that can use them.

A new kind of hardware is one more entry in BUILDS, with its list in requirements/, and
its case in choose_build(). Only the standard library is used: setup runs this before
anything is installed.
"""

import platform
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

Version = Tuple[int, ...]


@dataclass(frozen=True)
class Build:
    """A build of PyTorch. Its list of packages is requirements/<name>.txt."""
    name: str  # what --backend takes
    title: str
    colour: str  # of the line that says what makes the pictures
    pytorch: str  # its folder on download.pytorch.org/whl/
    systems: Tuple[str, ...]
    # In GB, with the other libraries, on the system where it is the most:
    download: float
    room: int  # on the disk while it is installed: the files twice, and what is in them
    arm: bool = False  # whether it is also for Linux on 64-bit ARM processors


BUILDS = {build.name: build for build in (
    Build("cuda", "PyTorch for NVIDIA GPUs", "green", "cu132", ("Windows", "Linux"),
          3.5, 14, arm=True),
    # The newest build has left out the GeForce GTX 9 and 10 series and older drivers.
    Build("cuda-older", "PyTorch for older NVIDIA GPUs and drivers", "green", "cu126",
          ("Windows", "Linux"), 3.8, 16),
    # Builds for newer versions of ROCm exist, but parts of them have no published checksums.
    Build("rocm", "PyTorch for AMD GPUs", "red", "rocm7.2", ("Linux",), 6.8, 32),
    Build("xpu", "PyTorch for Intel Arc GPUs", "blue", "xpu", ("Windows", "Linux"), 2.7, 15),
    # On a Mac, this is also the build that uses its GPU.
    Build("cpu", "PyTorch", "yellow", "cpu", ("Windows", "Linux", "Darwin"), 0.4, 3, arm=True),
)}

# What the builds need: the driver, and the generation of the GPU.
_CUDA_DRIVER, _CUDA_GENERATION = (580,), (7, 5)
_OLDER_CUDA_DRIVER, _OLDER_CUDA_GENERATIONS = (560,), ((5, 0), (9, 0))
_MACOS = (14,)

SYSTEMS = (("Windows", "AMD64"), ("Linux", "x86_64"), ("Linux", "aarch64"), ("Darwin", "arm64"))

_MAKERS = {0x10DE: "NVIDIA", 0x1002: "AMD", 0x8086: "Intel"}
_TOOL_SECONDS = 20  # the first start of a driver's tool can be slow


@dataclass(frozen=True)
class Gpu:
    maker: str
    name: str
    # What only NVIDIA's own tool tells.
    driver: Optional[Version] = None
    generation: Optional[Version] = None


@dataclass
class Choice:
    """Which build to install, for which GPU, and what the user should know about it."""
    build: Build
    gpu: Optional[Gpu] = None
    notes: List[str] = field(default_factory=list)  # why no GPU can be used
    to_do: List[str] = field(default_factory=list)  # and what would change that
    unused: List[Gpu] = field(default_factory=list)


class NotUsable(Exception):
    """Why a GPU cannot be used. If there is something the user can do, *to_do* says it."""

    def __init__(self, reason: str, to_do: str = ""):
        super().__init__(reason)
        self.to_do = to_do


# -- choosing -------------------------------------------------------------------

def why_unsupported(system: str, machine: str, mac_version: str = "") -> str:
    """Why there is no build at all for this computer, or nothing if there is one."""
    if (system, machine) == ("Darwin", "x86_64"):
        return ("This Python is for Macs with an Intel processor, and PyTorch has no current "
                "build for those.\nIf this Mac has Apple silicon, install the Python for it from "
                "https://www.python.org/downloads/.")
    if (system, machine) not in SYSTEMS:
        return (f"This is {system} on {machine}. The app needs Windows or Linux on a 64-bit Intel "
                "or AMD processor, Linux on a 64-bit ARM processor, or a Mac with Apple silicon.")
    if system == "Darwin" and () < _version(mac_version) < _MACOS:
        return f"This is macOS {mac_version}, and PyTorch needs macOS {_MACOS[0]} or newer."
    return ""


def choose_build(system: str, machine: str, gpus: List[Gpu], has_rocm_driver: bool) -> Choice:
    """The build for the best of the *gpus*, or the one for the CPU."""
    if system == "Darwin":
        return Choice(BUILDS["cpu"], Gpu("Apple", "The GPU of this Mac"))

    choice = Choice(BUILDS["cpu"])
    for gpu in sorted(gpus, key=lambda gpu: ("NVIDIA", "AMD", "Intel").index(gpu.maker)):
        try:
            if gpu.maker == "NVIDIA":
                name = _build_for_nvidia(gpu, machine)
            elif gpu.maker == "AMD":
                name = _build_for_amd(system, machine, has_rocm_driver)
            else:
                name = _build_for_intel(gpu, machine)
        except NotUsable as problem:
            choice.notes.append(f"{gpu.name}: {problem}")
            if problem.to_do:
                choice.to_do.append(problem.to_do)
            continue
        # Why another GPU cannot be used does not matter any more.
        return Choice(BUILDS[name], gpu)
    return choice


def _build_for_nvidia(gpu: Gpu, machine: str) -> str:
    if gpu.driver is None or gpu.generation is None:
        raise NotUsable("its driver does not answer.",
                        "Install the newest driver from https://www.nvidia.com/drivers.")
    if gpu.driver >= _CUDA_DRIVER and gpu.generation >= _CUDA_GENERATION:
        return "cuda"

    oldest, newest = _OLDER_CUDA_GENERATIONS
    has_older_build = machine in ("AMD64", "x86_64") and oldest <= gpu.generation <= newest
    if has_older_build and gpu.driver >= _OLDER_CUDA_DRIVER:
        return "cuda-older"
    if has_older_build or gpu.generation >= _CUDA_GENERATION:
        raise NotUsable(f"its driver {'.'.join(map(str, gpu.driver))} is too old.",
                        "Update the driver from https://www.nvidia.com/drivers.")
    raise NotUsable("PyTorch no longer supports this GPU.")


def _build_for_amd(system: str, machine: str, has_rocm_driver: bool) -> str:
    if system == "Windows":
        raise NotUsable("PyTorch has no build for AMD GPUs on Windows. On Linux, the app can "
                        "use many of them.")
    if machine != "x86_64":
        raise NotUsable("PyTorch has no build for AMD GPUs on this kind of computer.")
    if not has_rocm_driver:
        raise NotUsable("Linux does not offer it for computing: there is no /dev/kfd.",
                        "Load the amdgpu driver, which most distributions do by themselves.")
    return "rocm"


def _build_for_intel(gpu: Gpu, machine: str) -> str:
    if machine not in ("AMD64", "x86_64"):
        raise NotUsable("PyTorch has no build for Intel GPUs on this kind of computer.")
    if not re.search(r"\barc\b", gpu.name, re.IGNORECASE):
        raise NotUsable("PyTorch supports only Intel's Arc GPUs.")
    return "xpu"


# -- finding --------------------------------------------------------------------

def has_rocm_driver() -> bool:
    return Path("/dev/kfd").exists()


def find_gpus() -> List[Gpu]:
    """This computer's GPUs, as the operating system and NVIDIA's driver list them."""
    if sys.platform == "win32":
        listed = _windows_gpus()
    elif sys.platform.startswith("linux"):
        listed = linux_gpus(Path("/sys/class/drm"))
    else:
        return []
    # NVIDIA's tool knows more about its GPUs, and also finds them in WSL.
    nvidia = _nvidia_gpus()
    return nvidia + [gpu for gpu in listed if not (nvidia and gpu.maker == "NVIDIA")]


def _windows_gpus() -> List[Gpu]:
    import winreg

    gpus = []
    adapters = (r"SYSTEM\CurrentControlSet\Control\Class"
                r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, adapters) as folder:
            for index in range(winreg.QueryInfoKey(folder)[0]):
                name = winreg.EnumKey(folder, index)
                if not name.isdigit():
                    continue
                values = {}
                try:
                    with winreg.OpenKey(folder, name) as adapter:
                        for value in ("MatchingDeviceId", "DriverDesc"):
                            values[value] = str(winreg.QueryValueEx(adapter, value)[0])
                except OSError:
                    continue  # not an adapter that is in use
                gpus.append(windows_gpu(values))
    except OSError:
        pass
    return [gpu for gpu in gpus if gpu is not None]


def windows_gpu(values: Dict[str, str]) -> Optional[Gpu]:
    """A GPU from what the registry says; None for virtual and unknown ones."""
    maker = re.match(r"pci\\ven_([0-9a-f]{4})", values["MatchingDeviceId"], re.IGNORECASE)
    if maker is None or int(maker[1], 16) not in _MAKERS:
        return None
    return Gpu(_MAKERS[int(maker[1], 16)], values["DriverDesc"].strip())


def linux_gpus(folder: Path) -> List[Gpu]:
    """The GPUs in /sys/class/drm, where each one is a cardN."""
    gpus = []
    for card in sorted(folder.glob("card*")):
        try:
            maker = _MAKERS.get(int((card / "device" / "vendor").read_text(), 16))
            model = (card / "device" / "device").read_text().strip()
        except (OSError, ValueError):
            continue  # a connector such as card0-DP-1, or not a PCI device
        if maker:
            slot = (card / "device").resolve().name
            gpus.append(Gpu(maker, _lspci_name(slot) or f"{maker} GPU {model}"))
    return gpus


def _lspci_name(slot: str) -> str:
    """The name of the PCI device in *slot*; Linux itself only knows its number."""
    fields = shlex.split(_output_of("lspci", "-mm", "-s", slot))
    # Slot, class, maker, and then the model: "Navi 31 [Radeon RX 7900 XTX]"
    return re.sub(r".*\[(.+)\]", r"\1", fields[3]) if len(fields) > 3 else ""


def _nvidia_gpus() -> List[Gpu]:
    # In WSL, the tool is often not on PATH.
    for tool in ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"):
        answer = _output_of(tool, "--query-gpu=name,driver_version,compute_cap",
                            "--format=csv,noheader")
        if answer:
            return nvidia_gpus(answer)
    return []


def nvidia_gpus(answer: str) -> List[Gpu]:
    """The GPUs in nvidia-smi's answer, the newest generation first."""
    gpus = []
    for line in answer.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) == 3 and _version(fields[1]) and _version(fields[2]):
            gpus.append(Gpu("NVIDIA", fields[0], _version(fields[1]), _version(fields[2])))
    return sorted(gpus, key=lambda gpu: gpu.generation or (), reverse=True)


def _version(text: str) -> Version:
    return tuple(map(int, text.split("."))) if re.fullmatch(r"\d+(\.\d+)*", text) else ()


def _output_of(tool: str, *arguments: str) -> str:
    """What a tool prints, or nothing if it is missing or fails."""
    found = shutil.which(tool)
    if not found:
        return ""
    try:
        done = subprocess.run([found, *arguments], stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, errors="replace", timeout=_TOOL_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def this_system() -> Tuple[str, str]:
    """The operating system and the kind of processor, as in SYSTEMS."""
    return platform.system(), platform.machine()

"""Tests for finding the GPU and choosing the build of PyTorch for it."""

import sys

import pytest

import hardware
from hardware import Gpu, choose_build

RTX = Gpu("NVIDIA", "GeForce RTX 3060", (590, 10), (8, 6))
RTX_50 = Gpu("NVIDIA", "GeForce RTX 5080", (595, 10), (12, 0))
GTX_16 = Gpu("NVIDIA", "GeForce GTX 1660", (581, 0), (7, 5))
GTX_10 = Gpu("NVIDIA", "GeForce GTX 1080", (581, 0), (6, 1))
RADEON = Gpu("AMD", "Radeon RX 7900 XTX")
ARC = Gpu("Intel", "Intel(R) Arc(TM) B580 Graphics")
UHD = Gpu("Intel", "Intel(R) UHD Graphics 770")


def _with_driver(gpu, *driver):
    return Gpu(gpu.maker, gpu.name, driver, gpu.generation)


# -- choosing -------------------------------------------------------------------

@pytest.mark.parametrize("system, machine, gpus, build", [
    ("Windows", "AMD64", [RTX], "cuda"),
    ("Linux", "x86_64", [RTX], "cuda"),
    ("Linux", "aarch64", [RTX_50], "cuda"),
    ("Windows", "AMD64", [GTX_16], "cuda"),
    ("Windows", "AMD64", [GTX_10], "cuda-older"),
    ("Linux", "x86_64", [_with_driver(RTX, 565, 1)], "cuda-older"),
    ("Linux", "x86_64", [RADEON], "rocm"),
    ("Windows", "AMD64", [ARC], "xpu"),
    ("Linux", "x86_64", [ARC], "xpu"),
    ("Windows", "AMD64", [], "cpu"),
    ("Linux", "aarch64", [], "cpu"),
])
def test_every_kind_of_gpu_gets_its_build(system, machine, gpus, build):
    choice = choose_build(system, machine, gpus, has_rocm_driver=True)
    assert choice.build.name == build
    assert choice.gpu == (gpus[0] if gpus else None)
    assert system in choice.build.systems
    assert choice.notes == []


def test_mac_uses_its_own_gpu():
    choice = choose_build("Darwin", "arm64", [], has_rocm_driver=False)
    assert (choice.build.name, choice.gpu.maker) == ("cpu", "Apple")


@pytest.mark.parametrize("system, machine, gpu, told, to_do", [
    ("Windows", "AMD64", Gpu("NVIDIA", "GeForce RTX 3060"), "does not answer", "Install the"),
    ("Windows", "AMD64", _with_driver(GTX_10, 552, 12), "552.12 is too old", "Update the driver"),
    # The older build has nothing for this new GPU, so its driver has to be updated.
    ("Windows", "AMD64", _with_driver(RTX_50, 572, 16), "572.16 is too old", "Update the driver"),
    ("Linux", "x86_64", RADEON, "/dev/kfd", "amdgpu driver"),
    # Nothing can be done about these.
    ("Linux", "x86_64", Gpu("NVIDIA", "GeForce GT 710", (470, 1), (3, 5)), "no longer", None),
    ("Linux", "aarch64", GTX_10, "no longer supports", None),
    ("Windows", "AMD64", RADEON, "no build for AMD GPUs on Windows", None),
    ("Linux", "aarch64", RADEON, "no build for AMD", None),
    ("Linux", "aarch64", ARC, "no build for Intel", None),
    ("Windows", "AMD64", UHD, "only Intel's Arc", None),
])
def test_gpu_that_cannot_be_used_is_explained(system, machine, gpu, told, to_do):
    choice = choose_build(system, machine, [gpu], has_rocm_driver=False)
    assert (choice.build.name, choice.gpu) == ("cpu", None)
    note, = choice.notes
    assert gpu.name in note
    assert told in note
    assert bool(choice.to_do) is bool(to_do)
    if to_do:
        assert to_do in choice.to_do[0]


@pytest.mark.parametrize("gpus, chosen", [
    ([RADEON, RTX], RTX),
    ([UHD, ARC], ARC),
    ([_with_driver(GTX_10, 400, 0), ARC], ARC),
])
def test_best_gpu_is_chosen_without_words_about_the_others(gpus, chosen):
    choice = choose_build("Windows", "AMD64", gpus, has_rocm_driver=False)
    assert choice.gpu == chosen
    assert (choice.notes, choice.to_do) == ([], [])


@pytest.mark.parametrize("computer", [
    *hardware.SYSTEMS, ("Darwin", "arm64", "14.0"), ("Darwin", "arm64", "26.1"),
])
def test_supported_computers_are_known(computer):
    assert hardware.why_unsupported(*computer) == ""


@pytest.mark.parametrize("computer, told", [
    (("Darwin", "x86_64", "13.6"), "Macs with an Intel processor"),
    (("Darwin", "arm64", "13.6"), "macOS 13.6, and PyTorch needs macOS 14"),
    (("Windows", "ARM64"), "Windows on ARM64"),
    (("Linux", "riscv64"), "Linux on riscv64"),
])
def test_unsupported_computers_are_told_why(computer, told):
    assert told in hardware.why_unsupported(*computer)


# -- finding --------------------------------------------------------------------

def test_answer_of_the_nvidia_driver_is_read():
    answer = ("NVIDIA GeForce GTX 1080, 581.29, 6.1\n"
              "NVIDIA GeForce RTX 3060, 581.29, 8.6\n"
              "Some GPU, 581.29, [N/A]\n")
    assert hardware.nvidia_gpus(answer) == [
        Gpu("NVIDIA", "NVIDIA GeForce RTX 3060", (581, 29), (8, 6)),
        Gpu("NVIDIA", "NVIDIA GeForce GTX 1080", (581, 29), (6, 1)),
    ]


@pytest.mark.parametrize("answer", ["", "No devices were found"])
def test_nvidia_driver_without_a_gpu_is_no_error(answer):
    assert hardware.nvidia_gpus(answer) == []


@pytest.mark.parametrize("device, gpu", [
    (r"pci\ven_10de&dev_1234&subsys_12345678", Gpu("NVIDIA", "A GPU")),
    (r"PCI\VEN_1002&DEV_1234&REV_00", Gpu("AMD", "A GPU")),
    (r"PCI\VEN_8086&DEV_E20B", Gpu("Intel", "A GPU")),
    (r"PCI\VEN_1234&DEV_1111", None),
    (r"ROOT\BasicDisplay", None),
])
def test_windows_adapters_are_told_apart(device, gpu):
    assert hardware.windows_gpu({"MatchingDeviceId": device, "DriverDesc": "A GPU "}) == gpu


@pytest.fixture
def linux_card(tmp_path):
    def add(card, vendor, device):
        folder = tmp_path / card / "device"
        folder.mkdir(parents=True)
        (folder / "vendor").write_text(vendor + "\n")
        (folder / "device").write_text(device + "\n")
        return tmp_path
    return add


def test_linux_gpus_are_named_by_lspci(linux_card, monkeypatch):
    answers = ['c1:00.0 "VGA compatible controller" "Advanced Micro Devices, Inc. [AMD/ATI]" '
               '"Navi 31 [Radeon RX 7900 XTX]" -rc8 "Sapphire" "Device e471"', ""]
    monkeypatch.setattr(hardware, "_output_of", lambda *_: answers.pop(0))
    linux_card("card0", "0x1002", "0x744c")
    linux_card("card1", "0x8086", "0xe20b")
    folder = linux_card("card2", "0x1234", "0x1111")
    (folder / "card0-DP-1").mkdir()
    assert hardware.linux_gpus(folder) == [
        Gpu("AMD", "Radeon RX 7900 XTX"), Gpu("Intel", "Intel GPU 0xe20b")]


def test_missing_and_failing_tools_are_no_error():
    assert hardware._output_of("no-such-tool-here") == ""
    assert hardware._output_of(sys.executable, "-c", "print('x'); raise SystemExit(1)") == ""
    assert hardware._output_of(sys.executable, "-c", "print('x')") == "x"


def test_this_computer_can_be_looked_at():
    for gpu in hardware.find_gpus():
        assert gpu.maker in ("NVIDIA", "AMD", "Intel")
        assert gpu.name

"""Tests for the lists in requirements/: they fit pyproject.toml, and pip can trust them.

If one fails after a change of pyproject.toml, tools/write_requirements.py writes the lists
again.
"""

import re
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

import hardware
from bootstrap import PYTHONS
from hardware import BUILDS

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {"Windows": "win32", "Linux": "linux", "Darwin": "darwin"}


def _text(build):
    return (ROOT / "requirements" / f"{build.name}.txt").read_text(encoding="utf-8")


def _entries(build):
    """Every package of a list, with its lines."""
    blocks = re.split(r"\n(?=[a-z0-9])", _text(build))[1:]
    return [(Requirement(block.split("\\\n")[0]), block) for block in blocks]


def _wanted():
    with open(ROOT / "pyproject.toml", "rb") as file:
        project = tomllib.load(file)["project"]
    return [Requirement(line) for line in
            project["dependencies"] + project["optional-dependencies"]["dev"]]


def _places(build):
    for system, machine in hardware.SYSTEMS:
        if system in build.systems and (machine != "aarch64" or build.arm):
            for major, minor in PYTHONS:
                yield {"platform_system": system, "sys_platform": SYSTEMS[system],
                       "platform_machine": machine, "python_version": f"{major}.{minor}",
                       "python_full_version": f"{major}.{minor}.0",
                       "implementation_name": "cpython",
                       "platform_python_implementation": "CPython"}


@pytest.mark.parametrize("build", BUILDS.values(), ids=BUILDS)
def test_list_has_everything_the_app_needs_on_every_system(build):
    entries = _entries(build)
    for place in _places(build):
        listed = {canonicalize_name(entry.name): Version(str(entry.specifier).removeprefix("=="))
                  for entry, _ in entries if entry.marker is None or entry.marker.evaluate(place)}
        for wanted in _wanted():
            version = listed.get(canonicalize_name(wanted.name))
            assert version is not None, f"{wanted.name} is missing for {place}"
            assert wanted.specifier.contains(version), f"{wanted} is {version} for {place}"
        # PyTorch's version names its build, except on a Mac, where there is only one.
        assert listed["torch"].local == (
            None if place["platform_system"] == "Darwin" else build.pytorch)


@pytest.mark.parametrize("build", BUILDS.values(), ids=BUILDS)
def test_every_package_has_one_version_and_checksums(build):
    entries = _entries(build)
    assert len(entries) > 30
    for entry, lines in entries:
        assert re.fullmatch(r"==[^,*]+", str(entry.specifier)), entry
        assert re.search(r"--hash=sha256:[0-9a-f]{64}\b", lines), entry


@pytest.mark.parametrize("build", BUILDS.values(), ids=BUILDS)
def test_packages_come_from_the_two_servers_that_setup_names(build):
    options = [line for line in _text(build).splitlines() if line.startswith("-")]
    # PyPI has to be the last one: for some packages, PyTorch's server sends pip elsewhere.
    assert options == [
        f"--index-url https://download.pytorch.org/whl/{build.pytorch}",
        "--extra-index-url https://pypi.org/simple"]


@pytest.mark.parametrize("build", BUILDS.values(), ids=BUILDS)
def test_list_says_nothing_about_the_computer_it_was_written_on(build):
    without_servers = _text(build).replace("https://", "")
    assert not re.search(r"[A-Za-z]:[\\/]|file:|\\\\|/(home|Users)/", without_servers)

"""Writes the lists in requirements/ that setup installs from. Users never need this.

    python tools/write_requirements.py             after a change of pyproject.toml
    python tools/write_requirements.py --upgrade   to take newer versions that it accepts

A list has the exact version and the checksums of every package that the app needs with one
build of PyTorch. Versions younger than a week are left out: a harmful one is usually found
by then. Afterwards, every list is tried for each system and Python it is for, without
downloading the packages.

The list for AMD can take some minutes after PyTorch has a new version. Its description is
not published separately, so uv has to look for it in a file of 6 GB.

This needs uv. To get it into this folder, where Git ignores it:

    python -m pip install --target .runtime/uv uv
"""

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator, List, Tuple

from bootstrap import PYTHONS, ROOT, package_list
from hardware import BUILDS, Build

RUNTIME = ROOT / ".runtime"
PYPI = "https://pypi.org/simple"
PYTORCH = "https://download.pytorch.org/whl/"

# uv's names for the systems. Linux is the oldest one that PyTorch's files are made for.
PLATFORMS = {
    "Windows": ("x86_64-pc-windows-msvc",),
    "Linux": ("x86_64-manylinux_2_28", "aarch64-manylinux_2_28"),
    "Darwin": ("aarch64-apple-darwin",),
}

HEADER = """\
# The libraries of the app, with {title}.
# Written by tools/write_requirements.py from pyproject.toml; do not edit.
# If both servers have a file, pip takes it from the last one.
--index-url {pytorch}
--extra-index-url {pypi}

"""


def uv(*arguments) -> str:
    """Run uv with nothing but these settings. Returns what went wrong, or nothing."""
    found = shutil.which("uv", path=RUNTIME / "uv" / "bin") or shutil.which("uv")
    if found is None:
        sys.exit("This needs uv: python -m pip install --target .runtime/uv uv")
    environment = {name: value for name, value in os.environ.items() if not name.startswith("UV_")}
    done = subprocess.run(
        [found, "--no-config", "--no-python-downloads", "--cache-dir", RUNTIME / "uv-cache",
         "--quiet", "pip", *arguments, "--python", sys.executable, "--only-binary", ":all:"],
        cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
        env={**environment, "MACOSX_DEPLOYMENT_TARGET": "14.0",
             # Otherwise it makes a folder in the user's profile, even without any.
             "UV_CREDENTIALS_DIR": str(RUNTIME / "uv-credentials")})
    return "" if done.returncode == 0 else done.stderr.strip() or f"exit code {done.returncode}"


def write(build: Build, upgrade: bool) -> str:
    path = package_list(build)
    path.parent.mkdir(exist_ok=True)
    # The paths are relative because uv repeats them in its comments.
    problem = uv("compile", "pyproject.toml", "--extra", "dev", "--universal",
                 "--python-version", "{}.{}".format(*PYTHONS[0]), "--generate-hashes",
                 "--torch-backend", build.pytorch, "--exclude-newer", "1 week", "--no-header",
                 *["--upgrade"] * upgrade, "--output-file", path.relative_to(ROOT).as_posix())
    if not problem:
        header = HEADER.format(title=build.title, pypi=PYPI, pytorch=PYTORCH + build.pytorch)
        path.write_bytes((header + path.read_text(encoding="utf-8")).encode())
    return problem


def places(build: Build) -> Iterator[Tuple[str, str]]:
    """Every system and Python that the list of *build* is for."""
    for system in build.systems:
        for platform in PLATFORMS[system]:
            if platform.startswith("aarch64-manylinux") and not build.arm:
                continue
            for major, minor in PYTHONS:
                yield platform, f"{major}.{minor}"


def check(build: Build, platform: str, python: str) -> str:
    """Whether there is a file of every package for this system and Python."""
    return uv("install", "--dry-run", "--requirement", package_list(build),
              "--python-platform", platform, "--python-version", python,
              # As pip does it: a package may come from either server.
              "--index-strategy", "unsafe-best-match",
              # uv would download the packages to look into them or to check them.
              "--no-deps", "--no-verify-hashes", "--target", RUNTIME / "temp")


def main(options: List[str]) -> int:
    if options not in ([], ["--upgrade"]):
        sys.exit(__doc__)
    failed = False
    with ThreadPoolExecutor(5) as pool:
        for build, problem in zip(BUILDS.values(), pool.map(
                lambda build: write(build, bool(options)), BUILDS.values()), strict=True):
            print(f"{package_list(build).name}: {problem or 'written'}", flush=True)
            failed |= bool(problem)
        if failed:
            return 1
        tries = [(build, *place) for build in BUILDS.values() for place in places(build)]
        for (build, *place), problem in zip(
                tries, pool.map(lambda place: check(*place), tries), strict=True):
            if problem:
                print(f"{package_list(build).name} cannot be installed on {place}: {problem}")
                failed = True
    print("Some lists do not work." if failed else
          f"All lists can be installed, in {len(tries)} combinations of system and Python.")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""What run.bat and run.sh do: set up the project, start the app, and run the tests.

This runs with any Python 3.11 to 3.14 and only the standard library. Everything it
installs or downloads stays in this folder:

    .venv/      Python and the libraries, from the list in requirements/
    models/     the models, see tools/models.py
    .runtime/   temporary files and caches; can be deleted at any time
    logs/       setup.log, and the app's own log
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tomllib
from contextlib import suppress
from pathlib import Path
from typing import Dict, List, Optional

import hardware
import models
import setup_console as console

ROOT = Path(__file__).resolve().parents[1]
PYTHONS = ((3, 11), (3, 12), (3, 13), (3, 14))
RUN = r".\run.bat" if os.name == "nt" else "./run.sh"

CANCELLED = 4  # exit code of a setup that was not agreed to
STOPPED = 130  # and of one that was stopped with Ctrl+C

_GB = 1000 ** 3


class SetupError(Exception):
    """Setup cannot go on. The message tells the user what to do."""


# -- where things are -------------------------------------------------------------

def venv_python() -> Path:
    return ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _marker() -> Path:
    """Records what setup has installed. A .venv made by hand has none."""
    return ROOT / ".venv" / "setup.json"


def package_list(build: hardware.Build) -> Path:
    return ROOT / "requirements" / f"{build.name}.txt"


def _environment() -> Dict[str, str]:
    """The environment of everything setup starts: all files here, no settings from elsewhere."""
    runtime = ROOT / ".runtime"
    temp = str(runtime / "temp")
    return {
        **os.environ,
        "PIP_CONFIG_FILE": os.devnull,
        "TEMP": temp, "TMP": temp, "TMPDIR": temp,
        "HF_HOME": str(runtime / "huggingface"),
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYTHONIOENCODING": "utf-8",
    }


def _run(*command, **options) -> int:
    """Run a program in this folder and wait for it. Its output goes to the terminal."""
    process = subprocess.Popen([str(part) for part in command], cwd=ROOT, **options)
    stopped = False
    while True:
        try:
            code = process.wait()
            return STOPPED if stopped and code else code
        except KeyboardInterrupt:
            stopped = True  # the program got the Ctrl+C as well and is about to end


def _run_for_setup(*command) -> int:
    """Run a part of setup. Ctrl+C is not taken for a failure of it."""
    code = _run(*command, env=_environment())
    if code == STOPPED:
        raise KeyboardInterrupt
    return code


# -- what is installed --------------------------------------------------------------

def _read_marker() -> Optional[dict]:
    try:
        marker = json.loads(_marker().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return marker if isinstance(marker, dict) else None


def _write_marker(**values):
    _marker().write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def _list_hash(build: hardware.Build) -> str:
    try:
        # Git may give the same file other line endings on another computer.
        text = package_list(build).read_bytes().replace(b"\r\n", b"\n")
    except OSError:
        return ""
    return hashlib.sha256(text).hexdigest()


def is_installed(build: hardware.Build) -> bool:
    """Whether setup has installed this build, from the list as it is now."""
    marker = _read_marker() or {}
    return (venv_python().is_file() and marker.get("complete") is True
            and marker.get("build") == build.name and marker.get("list") == _list_hash(build))


def can_start() -> bool:
    """Whether the libraries are ready, without looking at the hardware again."""
    if not venv_python().is_file():
        return False
    if not _marker().exists():
        return _has_libraries()  # made by hand, as the README describes
    build = hardware.BUILDS.get((_read_marker() or {}).get("build", ""))
    return build is not None and is_installed(build)


def _has_libraries() -> bool:
    """Whether .venv has everything that pyproject.toml asks for, in a version it accepts."""
    with open(ROOT / "pyproject.toml", "rb") as file:
        wanted = tomllib.load(file)["project"]["dependencies"]
    # Without an index and without installing, pip only succeeds if all of it is there.
    return _succeeds("-m", "pip", "--isolated", "--disable-pip-version-check", "install",
                     "--no-index", "--no-deps", "--dry-run", *wanted)


def _succeeds(*arguments: str) -> bool:
    """Run .venv's Python without showing anything."""
    try:
        return subprocess.run([venv_python(), *arguments], cwd=ROOT, stdin=subprocess.DEVNULL,
                              capture_output=True).returncode == 0
    except OSError:
        return False


def _backend_of_last_time() -> str:
    backend = (_read_marker() or {}).get("backend")
    return backend if backend in hardware.BUILDS else "auto"


# -- setup --------------------------------------------------------------------------

def setup(assume_yes: bool = False, force: bool = False, backend: Optional[str] = None,
          before_start: bool = False) -> int:
    """Install and download what is missing, after asking."""
    console.banner("Scribble Diffusion setup")
    _check_computer()
    backend = backend or _backend_of_last_time()
    choice = _choose(backend)
    _say_choice(choice, backend)
    if choice.to_do:
        # Going on would install the slow way for a GPU that only lacks a driver.
        raise SetupError(f"{' '.join(choice.to_do)} Then run {RUN} setup again.\n"
                         f"To use the CPU instead, run {RUN} setup --backend cpu.")
    models.use_folders_of_earlier_versions(ROOT)

    libraries = force or not is_installed(choice.build)
    missing = models.missing_models(ROOT)
    if not (libraries or missing):
        console.ok(f"Everything is already set up. {RUN} setup --force checks and installs "
                   "it all again.")
        return 0

    # Both questions come first: nobody has to wait here for the second one.
    _say_room((choice.build.room * _GB if libraries else 0) + sum(size for _, size in missing))
    if libraries:
        console.info(
            f"Libraries: {choice.build.title} and what the app needs besides it, "
            f"up to {choice.build.download} GB from pypi.org and download.pytorch.org, into "
            ".venv/. Every file has to match its checksum in "
            f"requirements/{choice.build.name}.txt.")
        if not _agreed("Install the libraries?", assume_yes):
            return CANCELLED
    if missing:
        console.info(f"Models: {_size(sum(size for _, size in missing))} from huggingface.co, "
                     "into models/. Each has its own license:")
        for model, size in missing:
            console.detail(f"- {model.title}, {_size(size)}, {model.licence}\n  {model.page}")
        get_models = _agreed("Download the models?", assume_yes)
        if not (libraries or get_models):
            return CANCELLED
    else:
        get_models = force  # this only checks the ones that are here

    for folder in (ROOT / ".runtime" / "temp", ROOT / "logs"):
        folder.mkdir(parents=True, exist_ok=True)
    steps = 2 * libraries + get_models
    if libraries:
        console.step(1, steps, "Libraries")
        _install(choice.build, backend)
        console.step(2, steps, "Check")
        _check_libraries(choice)
        _write_marker(complete=True, build=choice.build.name, backend=backend,
                      list=_list_hash(choice.build))
    if get_models:
        console.step(steps, steps, "Models")
        _download_models(check_all=force)
    _remove_caches()

    if models.missing_models(ROOT):
        console.info(f"The models are not here yet. {RUN} setup downloads them; to use your own, "
                     "name them in config.toml.")
    console.done(None if before_start else f"{RUN} to start drawing")
    return 0


def _check_computer():
    version = ".".join(map(str, sys.version_info[:3]))
    if sys.version_info[:2] not in PYTHONS:
        raise SetupError(f"This is Python {version}, and the app needs {_pythons()}.\n"
                         "Install one from https://www.python.org/downloads/. It can stay next "
                         "to the one you have.")
    if sys.maxsize < 2 ** 32:
        raise SetupError("This is a 32-bit Python, and PyTorch needs a 64-bit one.\n"
                         "Install it from https://www.python.org/downloads/.")
    if reason := hardware.why_unsupported(*hardware.this_system(), platform.mac_ver()[0]):
        raise SetupError(reason)
    console.ok(f"Python {version} on {platform.system()}")


def _pythons() -> str:
    return "Python " + ", ".join(f"{major}.{minor}" for major, minor in PYTHONS[:-1]) + \
        " or {}.{}".format(*PYTHONS[-1])


def _choose(backend: str) -> hardware.Choice:
    system, machine = hardware.this_system()
    gpus = hardware.find_gpus()
    choice = hardware.choose_build(system, machine, gpus, hardware.has_rocm_driver())
    if backend != "auto" and (backend != choice.build.name or choice.gpu is None):
        build = hardware.BUILDS[backend]
        if system not in build.systems:
            raise SetupError(f"{build.title} is only for {' and '.join(build.systems)}.")
        choice = hardware.Choice(build)  # it was chosen, so it needs no reasons
    choice.unused = [gpu for gpu in gpus if gpu != choice.gpu]
    return choice


def _say_choice(choice: hardware.Choice, backend: str):
    if choice.gpu:
        console.highlight("[GPU]", f"{choice.gpu.name} will make the pictures.",
                          "green" if choice.gpu.maker == "Apple" else choice.build.colour)
    elif choice.to_do:
        console.highlight("[GPU]", "The GPU cannot be used yet.", "yellow")
    elif choice.build.name == "cpu":
        console.highlight("[CPU]", "The CPU will make the pictures, which is much slower than "
                          "a GPU.", choice.build.colour)
    else:
        console.highlight("[GPU]", f"{choice.build.title}, as chosen.", choice.build.colour)
    for note in choice.notes:
        console.detail(note)
    # With a build that the user chose, only PyTorch knows which GPU it takes.
    if choice.unused and not choice.notes and (choice.gpu or choice.build.name == "cpu"):
        console.detail("Not used: " + ", ".join(gpu.name for gpu in choice.unused))
    if backend != "auto":
        console.detail(f"Chosen with --backend {backend}; --backend auto lets setup choose again.")


def _agreed(question: str, assume_yes: bool) -> bool:
    answer = True if assume_yes else console.ask(question)
    if answer is None:
        console.info(f"Nobody answered, so this is not downloaded. Run {RUN} setup and answer, "
                     f"or {RUN} setup --yes.")
    elif not answer:
        console.info(f"Not downloaded. {RUN} setup asks again.")
    return bool(answer)


def _size(count: int) -> str:
    return f"{count / _GB:.1f} GB" if count >= _GB / 10 else f"{max(1, round(count / 1e6))} MB"


def _say_room(needed: int):
    free = shutil.disk_usage(ROOT).free
    if free < needed:
        console.warn(f"Only {_size(free)} are free on this disk, and setup may need up to "
                     f"{_size(needed)}.")


# -- the steps ----------------------------------------------------------------------

def _install(build: hardware.Build, backend: str):
    if not package_list(build).is_file():
        raise SetupError(f"{package_list(build)} is missing. Get the project's files again.")
    _make_venv(build)
    _write_marker(complete=False, build=build.name, backend=backend)

    console.doing(f"Installing {build.title} and the other libraries")
    log = ROOT / "logs" / "setup.log"
    log.unlink(missing_ok=True)
    if _run_for_setup(
            venv_python(), "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-input",
            "--cache-dir", ROOT / ".runtime" / "pip", "--log", log,
            "install",
            # Only files whose checksums are in the list, and none that have to be built here.
            "--require-hashes", "--only-binary", ":all:", "--requirement", package_list(build)):
        raise SetupError(f"The libraries could not be installed; the lines above say why, and "
                         f"{log} has the details.\nRun {RUN} setup to try again: it goes on "
                         "with what is already downloaded.")
    _shorten_log(log)
    console.ok("Libraries installed")


# How pip's log mentions each file that the servers have, also those for other systems. These
# lines are nearly all of the log, and only of use if pip did not find what it needs.
_SEARCHED = ("Skipping link: ", "Found link ")


def _shorten_log(log: Path):
    with suppress(OSError):  # a long log does no harm
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        log.write_text("".join(line for line in lines
                               if not any(words in line for words in _SEARCHED)), encoding="utf-8")


def _make_venv(build: hardware.Build):
    """Create .venv, or replace one that is broken or has another build of PyTorch."""
    marker = _read_marker()
    exists = (ROOT / ".venv").exists()
    if exists and (marker is None or marker.get("build") == build.name) and _has_pip():
        return
    console.doing("Creating .venv" if not exists else "Creating .venv again")
    if _run_for_setup(sys.executable, "-m", "venv", "--clear", ROOT / ".venv"):
        raise SetupError(".venv could not be created. Close the app if it is running. On Debian "
                         "and Ubuntu, install the package python3-venv.\n"
                         f"Then run {RUN} setup again.")


def _has_pip() -> bool:
    """Whether .venv runs, with a Python that the list is for."""
    return _succeeds("-c", f"import sys, pip; sys.exit(sys.version_info[:2] not in {PYTHONS})")


# What the system lacks if a library cannot be loaded, by a part of the error.
_HINTS = {
    "libgl.so": f"On Debian and Ubuntu, install the package libgl1. Then run {RUN} setup again.",
    "dll": "Install Microsoft's Visual C++ Redistributable from https://learn.microsoft.com/cpp/"
           f"windows/latest-supported-vc-redist. Then run {RUN} setup again.",
}


def _check_libraries(choice: hardware.Choice):
    """Load the libraries, and let PyTorch calculate something where the models will run."""
    console.doing("Starting the libraries for the first time, which can take a minute")
    done = subprocess.run([venv_python(), ROOT / "tools" / "check_libraries.py"], cwd=ROOT,
                          env=_environment(), stdin=subprocess.DEVNULL, capture_output=True,
                          encoding="utf-8", errors="replace")
    answer = (done.stdout.strip().splitlines() or [""])[-1]
    precision, _, name = answer.partition(" ")
    if done.returncode == 0 and precision in ("float16", "float32"):
        console.ok("PyTorch works on the GPU" + (f": {name}" if name else ""))
        if precision == "float32":
            console.warn('This GPU fails at half precision. Set precision = "float32" in the '
                         "[model] section of config.toml, or its pictures will be black.")
    elif done.returncode == 0 and choice.build.name == "cpu" and not choice.gpu:
        console.ok("PyTorch works on the CPU")
    elif done.returncode == 0:
        console.warn("PyTorch works, but only on the CPU, which is much slower: it cannot use "
                     "the GPU here. An update of the GPU's driver may help.")
    else:
        with open(ROOT / "logs" / "setup.log", "a", encoding="utf-8") as log:
            log.write(done.stderr)
        reason = (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1]
        cannot_load = reason.startswith(("ImportError", "ModuleNotFoundError", "OSError"))
        if cannot_load or choice.build.name == "cpu":
            hint = next((hint for part, hint in _HINTS.items() if part in reason.lower()),
                        f"The details are in {ROOT / 'logs' / 'setup.log'}.")
            raise SetupError(f"The libraries do not work here: {reason}\n{hint}")
        raise SetupError(f"PyTorch does not work on the GPU here: {reason}\n"
                         f"To use the CPU instead, run {RUN} setup --backend cpu.")


def _download_models(check_all: bool):
    options = ["--check-all"] if check_all else []
    if _run_for_setup(venv_python(), ROOT / "tools" / "models.py", *options):
        raise SetupError(f"The models are not complete. Run {RUN} setup to try again: files "
                         "that are complete are kept.")


def _remove_caches():
    """Setup is done, so what it kept for another try only takes up room."""
    for name in ("pip", "temp", "huggingface/xet"):
        shutil.rmtree(ROOT / ".runtime" / name, ignore_errors=True)


# -- the other commands --------------------------------------------------------------

def start() -> int:
    """Start the app, after setting it up if that is necessary."""
    if not can_start():
        marker = _read_marker()
        if marker is None and not venv_python().is_file():
            console.info("The app is not set up yet, so that comes first.")
        elif marker is None or marker.get("complete"):
            console.info("The app needs other versions of its libraries than .venv has.")
        else:
            console.info("The last setup did not finish.")
        if code := setup(before_start=True):
            return code
    return _run(venv_python(), "main.py")


def test(options: List[str]) -> int:
    if not can_start():
        raise SetupError(f"The tests need the libraries. Run {RUN} setup first.")
    return _run(venv_python(), "-m", "pytest", *options)


def info() -> int:
    """What setup finds, without changing anything."""
    console.banner("Scribble Diffusion info")
    _check_computer()
    backend = _backend_of_last_time()
    choice = _choose(backend)
    _say_choice(choice, backend)
    for line in choice.to_do:
        console.detail(line)
    if is_installed(choice.build):
        console.ok(f"Libraries: installed, with {choice.build.title}")
    elif can_start() and _read_marker() is None:
        console.ok("Libraries: .venv was made by hand")
    else:
        console.info(f"Libraries: {RUN} setup installs them, with {choice.build.title}")
    missing = {model.folder: size for model, size in models.missing_models(ROOT)}
    for model in models.MODELS:
        if model.folder in missing:
            console.info(f"{model.title}: {RUN} setup downloads it, "
                         f"{_size(missing[model.folder])}")
        else:
            console.ok(f"{model.title}: complete")
    return 0


HELP = f"""
Usage:
  {RUN}                  start the app; the first time, it is set up first
  {RUN} setup            install the libraries and download the models
      --yes                  without asking
      --force                install and check everything again
      --backend NAME         use this build of PyTorch: {", ".join(hardware.BUILDS)},
                             or auto to let setup choose, as it does by itself
  {RUN} info             show what setup finds, without changing anything
  {RUN} test [options]   run the tests; the options are those of pytest
  {RUN} help             show this message
"""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):
        print(HELP)
        raise SetupError(f"{message[0].upper()}{message[1:]}.")


def main(arguments: List[str]) -> int:
    command, options = (arguments[0].lower(), arguments[1:]) if arguments else ("", [])
    if command == "test":
        return test(options)
    if {"help", "--help", "-h", "/?"} & {command, *options}:
        print(HELP)
        return 0
    parser = _Parser(add_help=False, allow_abbrev=False)
    if command == "setup":
        parser.add_argument("--yes", action="store_true")
        parser.add_argument("--force", action="store_true")
        parser.add_argument("--backend", choices=("auto", *hardware.BUILDS))
    elif command not in ("", "info"):
        parser.error(f"there is no command {command}")
    chosen = parser.parse_args(options)
    if command == "setup":
        return setup(chosen.yes, chosen.force, chosen.backend)
    return info() if command else start()


if __name__ == "__main__":
    console.use_utf8()
    try:
        sys.exit(main(sys.argv[1:]))
    except SetupError as error:
        console.fail(str(error))
        sys.exit(1)
    except KeyboardInterrupt:
        print(flush=True)
        console.info(f"Stopped with Ctrl+C. {RUN} setup goes on where it was.")
        sys.exit(STOPPED)

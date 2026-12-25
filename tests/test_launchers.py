"""run.bat and run.sh: finding Python and passing on the arguments and the result."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import bootstrap

ROOT = Path(__file__).resolve().parents[1]
PYTHON_FOLDER = os.path.dirname(sys.executable)
WINDOWS = sys.platform == "win32"


def _shell():
    """A POSIX shell. On Windows this is Git's, if it is there."""
    if not WINDOWS:
        return "/bin/sh"
    # How deep git.exe lies in Git's folder depends on the terminal.
    for folder in Path(shutil.which("git") or "").parents:
        shell = folder / "bin" / "sh.exe"
        if shell.is_file():
            return str(shell)
    return None


@pytest.fixture(params=["run.bat", "run.sh"])
def run(request, tmp_path):
    """Run a copy of the launcher in its own folder, with only *path* and the system on PATH."""
    name = request.param
    if name == "run.bat" and not WINDOWS:
        pytest.skip("run.bat is for Windows")
    if name == "run.sh" and _shell() is None:
        pytest.skip("there is no POSIX shell")
    project = tmp_path / "a folder & more"
    (project / "tools").mkdir(parents=True)
    shutil.copy(ROOT / name, project)
    (project / "tools" / "bootstrap.py").write_text(
        "import os, sys\nprint(os.getcwd())\nprint(sys.argv[1:])\nraise SystemExit(3)\n")

    def start(*arguments, path=PYTHON_FOLDER):
        if name == "run.bat":
            system = os.path.join(os.environ["SystemRoot"], "System32")
            command = [str(project / name)]
        else:
            system = "/usr/bin" if not WINDOWS else str(Path(_shell()).parents[1] / "usr" / "bin")
            command = [_shell(), str(project / name)]
        environment = dict(os.environ, PATH=f"{path}{os.pathsep}{system}")
        return subprocess.run(
            [*command, *arguments], cwd=tmp_path, env=environment,
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=50)

    start.project = project
    return start


def test_arguments_and_result_are_passed_on(run):
    done = run("setup", "--backend", "cpu")
    folder, arguments = done.stdout.splitlines()
    assert Path(folder) == run.project
    assert arguments == "['setup', '--backend', 'cpu']"
    assert done.returncode == 3


def test_missing_python_is_explained(run):
    if not WINDOWS:
        pytest.skip("the system's own Python cannot be hidden")
    done = run("info", path="")
    assert done.returncode == 1
    assert "No Python 3.11, 3.12, 3.13 or 3.14 was found" in done.stdout
    assert "python.org" in done.stdout


@pytest.mark.parametrize("name", ["run.bat", "run.sh"])
def test_launchers_accept_the_versions_setup_accepts(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    first, last = bootstrap.PYTHONS[0], bootstrap.PYTHONS[-1]
    assert f"{first} <= sys.version_info < {(last[0], last[1] + 1)}" in text
    named = re.search(r"No Python (.+) was found", text)[1]
    assert re.findall(r"\d\.\d+", named) == ["{}.{}".format(*it) for it in bootstrap.PYTHONS]


def test_project_accepts_the_versions_setup_accepts():
    first, last = bootstrap.PYTHONS[0], bootstrap.PYTHONS[-1]
    wanted = f'requires-python = ">={first[0]}.{first[1]},<{last[0]}.{last[1] + 1}"'
    assert wanted in (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def test_launchers_have_the_line_endings_their_shells_need():
    assert b"\r" not in (ROOT / "run.sh").read_bytes()
    batch = (ROOT / "run.bat").read_bytes()
    assert batch.count(b"\r\n") == batch.count(b"\n")

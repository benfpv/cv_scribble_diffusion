"""Tests for starting the app: the progress line, the exit code, and what goes wrong."""

import importlib
import io
import logging
import os
import re
import runpy
from pathlib import Path

import pytest
from diffusers.utils import logging as diffusers_logging

from cv_scribble_diffusion.app import startup
from cv_scribble_diffusion.app.startup import StartupProgress
from cv_scribble_diffusion.generation.interfaces import ModelError
from cv_scribble_diffusion.infra.runtime_logging import PACKAGE

MAIN = Path(__file__).resolve().parents[1] / "main.py"
LIBRARIES = ("diffusers", "transformers")
VARIABLES = ("HF_HOME", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_OFFLINE",
             "HF_HUB_DISABLE_PROGRESS_BARS")


class _Terminal(io.StringIO):
    def isatty(self):
        return True

    def lines(self):
        """What a terminal would show: after a return the line is written over.

        Every time is given as 0.0s, however long the test took.
        """
        shown = []
        for line in self.getvalue().split("\n"):
            screen = ""
            for piece in line.split("\r"):
                screen = piece + screen[len(piece):]
            shown.append(re.sub(r"\d+\.\ds", "0.0s", screen.rstrip()))
        return shown


# -- progress line --------------------------------------------------------------

def test_progress_line_ends_with_the_result():
    stream = _Terminal()
    progress = StartupProgress("Loading", stream=stream, interval_s=10.0, width=12)
    progress.start()
    assert stream.lines()[0].startswith("Loading [")
    progress.stop()
    assert stream.lines() == ["Ready after 0.0s", ""]


def test_progress_line_reports_a_failure():
    stream = _Terminal()
    with pytest.raises(RuntimeError):
        with StartupProgress("Loading", stream=stream, interval_s=10.0):
            raise RuntimeError("boom")
    assert stream.lines() == ["Startup failed after 0.0s", ""]


def test_progress_is_not_written_to_a_file():
    stream = io.StringIO()
    with StartupProgress("Loading", stream=stream):
        pass
    assert stream.getvalue() == ""


def test_messages_do_not_run_into_the_progress_line(monkeypatch):
    stream = _Terminal()
    handler = logging.StreamHandler(stream)
    package = logging.getLogger(PACKAGE)
    monkeypatch.setattr(package, "handlers", [handler])
    monkeypatch.setattr(package, "level", logging.INFO)
    package.manager._clear_cache()

    with StartupProgress("Loading", stream=stream, interval_s=10.0):
        package.warning("No GPU")
    package.warning("later")

    assert stream.lines() == ["No GPU", "Ready after 0.0s", "later", ""]
    assert handler.filters == []


# -- main -----------------------------------------------------------------------

@pytest.fixture
def start(monkeypatch, tmp_path):
    """Run main() in an empty folder with stand-ins for the models and the app."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(logging.getLogger(PACKAGE), "handlers", [])
    for name in LIBRARIES:
        monkeypatch.setattr(logging.getLogger(name), "handlers",
                            list(logging.getLogger(name).handlers))
    for name in VARIABLES:
        monkeypatch.setenv(name, "")  # so that it is put back after the test
        monkeypatch.delenv(name)
    started = []

    class FakeApp:
        def __init__(self, cfg, pipeline):
            started.append((cfg, pipeline))

        def run(self):
            started.append("run")

    def run(config="[logging]\nenabled = false\n", pipeline=lambda *settings: settings):
        (tmp_path / "config.toml").write_text(config, encoding="utf-8")
        monkeypatch.setattr("cv_scribble_diffusion.app.app.App", FakeApp)
        monkeypatch.setattr(
            "cv_scribble_diffusion.generation.pipeline.DiffusionPipeline", pipeline)
        code = startup.main()
        for handler in logging.getLogger(PACKAGE).handlers:
            handler.close()
        return code, started

    return run


def test_main_runs_the_app_with_the_settings_of_the_user(start):
    code, started = start('[logging]\nenabled = false\n[model]\nbase_model = "my/model"\n')
    cfg, pipeline = started[0]
    assert cfg.model.base_model == "my/model"
    assert pipeline == (cfg.model, cfg.inference)
    assert started[1:] == ["run"]
    assert code == 0


def test_mistake_in_the_settings_ends_with_an_explanation(start, capsys):
    code, started = start("[inference]\nimage_size = 512\n")
    assert (code, started) == (1, [])
    assert "image_size must be a list" in capsys.readouterr().err


@pytest.mark.parametrize("error, told, traceback", [
    (ModelError("The model folder x does not exist"), "does not exist", False),
    (RuntimeError("a mistake"), "a mistake", True),
])
def test_failed_start_is_explained_and_logged(start, capsys, tmp_path, error, told, traceback):
    def fail(*_settings):
        raise error

    code, started = start("", pipeline=fail)

    assert (code, started) == (1, [])
    log = (tmp_path / "logs" / "app.log").read_text(encoding="utf-8")
    for text in (capsys.readouterr().err, log):
        assert told in text
        assert ("Traceback" in text) is traceback  # nobody needs one for a missing folder


@pytest.mark.parametrize("model, offline", [
    ("", True), ('[model]\npreview_decoder = "someone/decoder"\n', False),
])
def test_downloads_stay_in_the_folder_and_off_unless_a_model_needs_them(
        start, tmp_path, model, offline):
    seen = {}
    start("[logging]\nenabled = false\n" + model, lambda *_settings: seen.update(os.environ))
    assert seen["HF_HOME"] == str(tmp_path / ".runtime" / "huggingface")
    assert seen["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert ("HF_HUB_OFFLINE" in seen) is offline


@pytest.mark.parametrize("model, own_progress", [
    ("", True), ('[model]\npreview_decoder = "someone/decoder"\n', False),
])
def test_only_one_progress_is_shown(start, monkeypatch, model, own_progress):
    """That of the app, or that of a download."""
    terminal = _Terminal()
    monkeypatch.setattr("sys.stdout", terminal)
    seen = {}
    start("[logging]\nenabled = false\n" + model, lambda *_settings: seen.update(os.environ))
    assert ("Ready after" in terminal.getvalue()) is own_progress
    assert ("HF_HUB_DISABLE_PROGRESS_BARS" in seen) is own_progress
    assert not diffusers_logging.is_progress_bar_enabled()


@pytest.mark.parametrize("name", LIBRARIES)
@pytest.mark.parametrize("has_log", [True, False])
def test_libraries_write_to_the_log_and_not_to_the_terminal(start, tmp_path, name, has_log):
    def warn(*_settings):
        logging.getLogger(name).warning("something odd")

    # Theirs writes to the terminal. An earlier start in this process has taken it away.
    importlib.import_module(f"{name}.utils.logging").enable_default_handler()
    before = list(logging.getLogger(name).handlers)
    assert before
    start("" if has_log else "[logging]\nenabled = false\n", warn)

    assert not set(before) & set(logging.getLogger(name).handlers)
    log = tmp_path / "logs" / "app.log"
    assert log.is_file() is has_log
    assert not has_log or "something odd" in log.read_text(encoding="utf-8")


def test_download_folder_of_the_user_is_kept(start, monkeypatch):
    monkeypatch.setenv("HF_HOME", "elsewhere")
    seen = {}
    start(pipeline=lambda *_settings: seen.update(os.environ))
    assert seen["HF_HOME"] == "elsewhere"


# -- ways to start ----------------------------------------------------------------

def test_main_py_works_in_its_own_folder(monkeypatch, tmp_path):
    """Wherever it is started from, everything is read from and written to the project."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(startup, "main", os.getcwd)
    with pytest.raises(SystemExit) as ended:
        runpy.run_path(str(MAIN), run_name="__main__")
    assert Path(ended.value.code) == MAIN.parent


@pytest.mark.parametrize("run", [
    lambda: runpy.run_module("cv_scribble_diffusion", run_name="__main__"),
    lambda: runpy.run_path(str(MAIN), run_name="__main__"),
], ids=["python -m", "main.py"])
def test_every_entry_point_passes_on_the_exit_code(monkeypatch, tmp_path, run):
    monkeypatch.chdir(tmp_path)  # so that the folder is put back after the test
    monkeypatch.setattr(startup, "main", lambda: 3)
    with pytest.raises(SystemExit) as ended:
        run()
    assert ended.value.code == 3

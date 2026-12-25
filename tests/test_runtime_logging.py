"""Tests for the log file and the terminal output."""

import logging

import pytest

from cv_scribble_diffusion.config import LoggingConfig
from cv_scribble_diffusion.infra.runtime_logging import PACKAGE, configure_logging, get_logger


@pytest.fixture
def configure(tmp_path):
    """Configure logging for one test, with its file in a temporary folder."""
    package = logging.getLogger(PACKAGE)
    handlers, level = package.handlers, package.level

    def apply(**settings):
        configure_logging(LoggingConfig(**{"dir": str(tmp_path / "logs"), **settings}))
        return package

    yield apply
    for handler in package.handlers:
        if handler not in handlers:
            handler.close()
    package.handlers = handlers
    package.setLevel(level)


def test_nothing_happens_if_it_is_switched_off(configure, tmp_path):
    before = list(logging.getLogger(PACKAGE).handlers)
    assert configure(enabled=False).handlers == before
    assert not (tmp_path / "logs").exists()


def test_messages_go_to_the_file_and_the_terminal_by_level(configure, tmp_path, capsys):
    configure(level="DEBUG", console_level="WARNING", file_name="x.log")
    logger = get_logger(f"{PACKAGE}.some.module")
    logger.debug("a detail")
    logger.warning("a warning")

    log = (tmp_path / "logs" / "x.log").read_text(encoding="utf-8")
    assert "a detail" in log and "a warning" in log and "some.module" in log
    assert capsys.readouterr().err == "WARNING: a warning\n"


def test_old_log_files_are_kept_up_to_the_limit(configure, tmp_path):
    configure(max_bytes=200, backup_count=2)
    for number in range(50):
        get_logger(PACKAGE).info("message %s", number)
    names = sorted(path.name for path in (tmp_path / "logs").iterdir())
    assert names == ["app.log", "app.log.1", "app.log.2"]


@pytest.mark.parametrize("settings", [{"dir": ""}, {"dir": __file__}, {"file_name": ""}],
                         ids=["no folder", "a file in the way", "no file name"])
def test_log_file_that_cannot_be_written_is_reported(configure, capsys, settings):
    package = configure(**settings)
    assert "There will be no log file" in capsys.readouterr().err
    package.warning("still shown")
    assert capsys.readouterr().err == "WARNING: still shown\n"


def test_other_libraries_are_left_alone(configure):
    """A program that uses the engine has its own idea of logging."""
    root = logging.getLogger()
    before = list(root.handlers), root.level
    configure()
    assert (list(root.handlers), root.level) == before


def test_configuring_again_does_not_double_the_messages(configure):
    configure()
    first = list(logging.getLogger(PACKAGE).handlers)
    assert len(configure().handlers) == 2
    for handler in first:
        handler.close()

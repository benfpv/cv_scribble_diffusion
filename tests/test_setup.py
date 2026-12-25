"""Tests for setup: its questions, its steps, and what it says when something fails.

Nothing is installed or downloaded: stand-ins take the place of pip, of the project's own
Python, and of Hugging Face.
"""

import hashlib
import io
import json
import platform
import subprocess
import sys
import types

import pytest

import bootstrap
import hardware
import models
import setup_console
from bootstrap import CANCELLED, RUN, SetupError
from hardware import BUILDS, Choice, Gpu

GPU = Gpu("NVIDIA", "GeForce RTX 3060", (590, 10), (8, 6))
OTHER_GPU = Gpu("AMD", "Radeon RX 6600")
CONTENT = b"weights"
PIP_LOG = """\
2026-01-01T12:00:00,000 Getting page https://pypi.org/simple/torch/
2026-01-01T12:00:00,000   Skipping link: none of the wheel's tags are compatible: torch-1-linux.whl
2026-01-01T12:00:00,000   Found link https://pypi.org/torch-1-win_amd64.whl, version: 1
2026-01-01T12:00:00,000 Downloading https://pypi.org/torch-1-win_amd64.whl (2 kB)
"""


def _model(folder="painter", content=CONTENT):
    return models.Model(
        title=folder.title(), folder=folder, repo=f"someone/{folder}", commit="abc123",
        licence="MIT", sizes={"config.json": 2, "sub/weights.safetensors": len(content)},
        weights={"sub/weights.safetensors": hashlib.sha256(content).hexdigest()})


def _put(folder, name, content):
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(content)


class Computer:
    """A project folder with stand-ins for all that setup starts."""

    def __init__(self, root, monkeypatch):
        self.root = root
        self.answers = []
        self.asked = []
        self.started = []  # what was run, in short
        self.fails = set()
        self.stopped_at = None
        self.log = root / "logs" / "setup.log"
        self.pip_log = PIP_LOG
        self.check = "float16 GeForce RTX 3060"
        self.check_error = ""
        self.choice = Choice(BUILDS["cuda"], GPU)
        self.gpus = [GPU, OTHER_GPU]
        for name in BUILDS:
            _put(root / "requirements", f"{name}.txt", b"torch==1\n")
        _put(root, "pyproject.toml", b'[project]\ndependencies = ["torch>=1"]\n')
        monkeypatch.setattr(bootstrap, "ROOT", root)
        monkeypatch.setattr(models, "MODELS", (_model(),))
        monkeypatch.setattr(setup_console, "ask", self._ask)
        monkeypatch.setattr(bootstrap, "_run", self._run)
        # On a busy computer, Python runs a program to find out the version of Windows.
        # It asks only once, so it is done with that before there is a stand-in.
        platform.uname()
        monkeypatch.setattr(subprocess, "run", self._run_quietly)
        monkeypatch.setattr(hardware, "find_gpus", lambda: self.gpus)
        monkeypatch.setattr(hardware, "choose_build", lambda *_: self.choice)
        monkeypatch.setattr(hardware, "this_system", lambda: ("Windows", "AMD64"))
        monkeypatch.setattr(bootstrap, "PYTHONS", (sys.version_info[:2],))

    def _ask(self, question):
        self.asked.append(question)
        return self.answers.pop(0) if self.answers else True

    def _run(self, *command, env=None):
        command = [str(part) for part in command]
        if "venv" in command:
            _put(bootstrap.venv_python().parent, bootstrap.venv_python().name, b"")
            (self.root / ".venv" / "setup.json").unlink(missing_ok=True)
            what = "venv"
        elif "pip" in command:
            self.pip = command
            if self.pip_log:
                self.log.write_text(self.pip_log, encoding="utf-8")
            what = "pip"
        elif command[1].endswith("models.py"):
            what = "check models" if "--check-all" in command else "models"
            if what not in self.fails:
                folder = self.root / "models" / "painter"
                _put(folder, "config.json", b"{}")
                _put(folder, "sub/weights.safetensors", CONTENT)
        else:
            what = " ".join(command[1:])
        if env:
            assert str(self.root) in env["HF_HOME"] and str(self.root) in env["TEMP"]
        self.started.append(what)
        if self.stopped_at == what:
            return bootstrap.STOPPED
        return 1 if what in self.fails else 0

    def _run_quietly(self, command, **_options):
        if "check_libraries.py" in str(command[-1]):
            self.started.append("check")
            return types.SimpleNamespace(returncode=1 if self.check_error else 0,
                                         stdout=f"noise\n{self.check}\n", stderr=self.check_error)
        if "--dry-run" in command:
            assert command[-1] == "torch>=1" and "--no-index" in command
            return types.SimpleNamespace(returncode=int("old libraries" in self.fails))
        return types.SimpleNamespace(returncode=int("broken venv" in self.fails))

    @property
    def marker(self):
        return json.loads((self.root / ".venv" / "setup.json").read_text())


@pytest.fixture
def computer(tmp_path, monkeypatch):
    return Computer(tmp_path, monkeypatch)


# -- setting up -------------------------------------------------------------------

def test_new_computer_is_set_up_after_two_questions(computer, capsys):
    assert bootstrap.setup() == 0
    assert computer.asked == ["Install the libraries?", "Download the models?"]
    assert computer.started == ["venv", "pip", "check", "models"]
    said = " ".join(capsys.readouterr().out.split())
    for words in ("GeForce RTX 3060 will make the pictures", "Not used: Radeon RX 6600",
                  "up to 3.5 GB", "requirements/cuda.txt", "huggingface.co/someone/painter", "MIT",
                  "Step 1/3: Libraries", "Step 3/3: Models", "Setup complete",
                  f"Next: {RUN} to start drawing"):
        assert words in said


def test_only_listed_files_can_be_installed_and_nothing_leaves_the_folder(computer):
    bootstrap.setup()
    pip = computer.pip
    assert pip[-1] == str(computer.root / "requirements" / "cuda.txt")
    assert {"--require-hashes", "--isolated", "--no-input"} < set(pip)
    assert pip[pip.index("--only-binary") + 1] == ":all:"
    for option in ("--cache-dir", "--log"):
        assert pip[pip.index(option) + 1].startswith(str(computer.root))


def test_second_setup_has_nothing_to_do(computer, capsys):
    bootstrap.setup()
    computer.asked, computer.started = [], []
    assert bootstrap.setup() == 0
    assert (computer.asked, computer.started) == ([], [])
    assert "Everything is already set up" in capsys.readouterr().out


def test_force_installs_and_checks_everything_again(computer):
    bootstrap.setup()
    computer.asked, computer.started = [], []
    bootstrap.setup(force=True)
    assert computer.asked == ["Install the libraries?"]  # the models are only checked
    assert computer.started == ["pip", "check", "check models"]


def test_yes_answers_the_questions(computer):
    assert bootstrap.setup(assume_yes=True) == 0
    assert computer.asked == []
    assert "models" in computer.started


@pytest.mark.parametrize("answer, told", [(False, "Not downloaded"), (None, "Nobody answered")])
def test_nothing_is_done_without_a_yes(computer, capsys, answer, told):
    computer.answers = [answer]
    before = sorted(computer.root.rglob("*"))
    assert bootstrap.setup() == CANCELLED
    assert computer.started == []
    assert sorted(computer.root.rglob("*")) == before
    assert told in capsys.readouterr().out


@pytest.mark.parametrize("force", [False, True])
def test_models_can_be_left_out(computer, capsys, force):
    computer.answers = [True, False]
    assert bootstrap.setup(force=force) == 0
    assert computer.started == ["venv", "pip", "check"]
    assert "name them in config.toml" in capsys.readouterr().out


def test_missing_models_alone_need_one_question(computer):
    computer.answers = [True, False]
    bootstrap.setup()
    computer.asked, computer.started, computer.answers = [], [], [False]
    assert bootstrap.setup() == CANCELLED
    assert bootstrap.setup() == 0
    assert computer.asked == ["Download the models?"] * 2
    assert computer.started == ["models"]


def test_caches_are_removed_when_setup_is_done(computer):
    _put(computer.root / ".runtime" / "pip", "a.whl", b"x")
    _put(computer.root / ".runtime" / "huggingface" / "hub", "a_model", b"x")
    bootstrap.setup()
    assert not (computer.root / ".runtime" / "pip").exists()
    assert (computer.root / ".runtime" / "huggingface" / "hub" / "a_model").exists()


def test_full_disk_is_foreseen(computer, monkeypatch, capsys):
    monkeypatch.setattr(bootstrap.shutil, "disk_usage",
                        lambda _path: types.SimpleNamespace(free=3 * 10 ** 9))
    bootstrap.setup()
    assert "Only 3.0 GB are free" in capsys.readouterr().out


# -- which build --------------------------------------------------------------------

def test_chosen_backend_stays_until_another_is_chosen(computer, capsys):
    bootstrap.setup(backend="cpu")
    assert (computer.marker["build"], computer.marker["backend"]) == ("cpu", "cpu")
    assert "The CPU will make the pictures" in capsys.readouterr().out
    computer.started = []
    bootstrap.setup()
    assert computer.started == []
    bootstrap.setup(backend="auto")
    assert (computer.marker["build"], computer.marker["backend"]) == ("cuda", "auto")
    assert computer.started == ["venv", "pip", "check"]  # another build starts afresh


@pytest.mark.parametrize("backend, told, not_told", [
    ("cuda-older", "older NVIDIA GPUs and drivers, as chosen", "Not used"),
    ("cpu", "Not used: GeForce RTX 3060, Radeon RX 6600", "as chosen"),
])
def test_chosen_backend_says_nothing_untrue_about_the_gpus(
        computer, capsys, backend, told, not_told):
    bootstrap.setup(backend=backend)
    said = " ".join(capsys.readouterr().out.split())
    assert told in said
    assert not_told not in said


def test_backend_of_another_system_is_refused(computer):
    with pytest.raises(SetupError, match="only for Linux"):
        bootstrap.setup(backend="rocm")


def test_gpu_that_only_lacks_a_driver_is_not_given_up(computer, capsys):
    """The CPU would work as well, but nobody with a good GPU wants that by accident."""
    computer.choice = Choice(BUILDS["cpu"], None, ["RTX: driver too old."], ["Update the driver."])
    with pytest.raises(SetupError, match="Update the driver. Then run") as raised:
        bootstrap.setup(assume_yes=True)
    assert "--backend cpu" in str(raised.value)
    assert computer.started == []
    assert "RTX: driver too old." in capsys.readouterr().out
    assert bootstrap.main(["info"]) == 0
    computer.check = "cpu"
    assert bootstrap.setup(backend="cpu") == 0


def test_reasons_against_a_gpu_are_said(computer, capsys):
    computer.choice = Choice(BUILDS["cpu"], None, ["Radeon RX 6600: no build for it."])
    computer.check = "cpu"
    assert bootstrap.setup() == 0
    said = capsys.readouterr().out
    assert "much slower" in said and "Radeon RX 6600: no build for it." in said
    assert "PyTorch works on the CPU" in said


# -- what can go wrong ----------------------------------------------------------------

@pytest.mark.parametrize("step, told", [
    ("venv", "python3-venv"), ("pip", "setup.log"), ("models", "models are not complete"),
])
def test_failed_step_says_what_to_do_and_can_be_repeated(computer, step, told):
    computer.fails = {step}
    with pytest.raises(SetupError, match=told) as raised:
        bootstrap.setup()
    assert f"{RUN} setup" in str(raised.value)
    computer.fails = set()
    assert bootstrap.setup() == 0


@pytest.mark.parametrize("step", ["venv", "pip", "models"])
def test_stopped_setup_is_no_failure_and_goes_on_later(computer, step):
    computer.stopped_at = step
    computer.fails = {"old libraries"}  # what a half-made .venv has
    with pytest.raises(KeyboardInterrupt):
        bootstrap.setup()
    assert bootstrap.can_start() is (step == "models")
    computer.stopped_at = None
    assert bootstrap.setup() == 0


@pytest.mark.parametrize("code, seen", [(1, bootstrap.STOPPED), (0, 0)])
def test_ctrl_c_waits_for_the_program_to_end(monkeypatch, code, seen):
    waits = [KeyboardInterrupt, KeyboardInterrupt, code]

    def wait():
        if waits[0] is KeyboardInterrupt:
            raise waits.pop(0)
        return waits.pop(0)

    monkeypatch.setattr(subprocess, "Popen", lambda *_, **__: types.SimpleNamespace(wait=wait))
    assert bootstrap._run("program") == seen
    assert waits == []


@pytest.mark.parametrize("build, error, told, cpu_offered", [
    ("cuda", "Traceback\nRuntimeError: no kernel image", "no kernel image", True),
    ("cuda", "ImportError: libGL.so.1: cannot open", "libgl1", False),
    ("cuda", 'OSError: [WinError 126] Error loading "c10.dll"', "Visual C", False),
    ("cuda", "ModuleNotFoundError: No module named 'x'", "setup.log", False),
    ("cpu", "RuntimeError: boom", "boom", False),
])
def test_libraries_that_do_not_work_are_reported(computer, build, error, told, cpu_offered):
    computer.choice = Choice(BUILDS[build], GPU if build == "cuda" else None)
    computer.check_error = error
    with pytest.raises(SetupError, match=told) as raised:
        bootstrap.setup()
    assert ("--backend cpu" in str(raised.value)) is cpu_offered
    assert error in computer.log.read_text()
    assert not bootstrap.can_start()


def test_log_keeps_everything_only_if_the_installation_failed(computer):
    computer.fails = {"pip"}
    with pytest.raises(SetupError):
        bootstrap.setup()
    assert computer.log.read_text() == PIP_LOG
    computer.fails = set()
    bootstrap.setup()
    assert [line.split()[1] for line in computer.log.read_text().splitlines()] == [
        "Getting", "Downloading"]


def test_log_that_cannot_be_shortened_does_not_end_setup(computer):
    computer.pip_log = None  # pip could not write one
    assert bootstrap.setup() == 0


@pytest.mark.parametrize("answer, told, not_told", [
    ("float16 GeForce RTX 3060", "works on the GPU: GeForce RTX 3060\n", "precision"),
    ("float16", "works on the GPU\n", "precision"),  # a Mac's has no name
    ("float32 GeForce GTX 1660", 'Set precision = "float32"', "--backend cpu"),
])
def test_working_gpu_is_reported_with_the_precision_it_needs(
        computer, capsys, answer, told, not_told):
    computer.check = answer
    assert bootstrap.setup() == 0
    said = capsys.readouterr().out
    assert told in said
    assert not_told not in said


@pytest.mark.parametrize("working, answer", [
    (("float16", "float32"), "float16 Some GPU"), (("float32",), "float32 Some GPU"),
])
def test_check_finds_the_precision_that_works(monkeypatch, capsys, working, answer):
    import check_libraries  # loads PyTorch, which no other test here needs

    monkeypatch.setattr("torch.accelerator.is_available", lambda: True)
    monkeypatch.setattr("torch.accelerator.current_accelerator",
                        lambda: types.SimpleNamespace(type="cuda"))
    monkeypatch.setattr("torch.cuda.get_device_name", lambda: "Some GPU")
    monkeypatch.setattr(check_libraries, "calculates",
                        lambda _device, dtype: str(dtype).rpartition(".")[2] in working)
    check_libraries.main()
    assert capsys.readouterr().out.strip() == answer


def test_gpu_that_pytorch_does_not_see_is_reported(computer, capsys):
    computer.check = "cpu"
    assert bootstrap.setup() == 0
    assert "only on the CPU" in capsys.readouterr().out


def test_missing_list_is_explained(computer):
    (computer.root / "requirements" / "cuda.txt").unlink()
    with pytest.raises(SetupError, match="cuda.txt is missing"):
        bootstrap.setup()


@pytest.mark.parametrize("change, told", [
    (lambda patch: patch.setattr(bootstrap, "PYTHONS", ((3, 1), (3, 2))), "Python 3.1 or 3.2"),
    (lambda patch: patch.setattr(sys, "maxsize", 2 ** 31 - 1), "32-bit"),
    (lambda patch: patch.setattr(hardware, "this_system", lambda: ("Darwin", "x86_64")),
     "Macs with an Intel processor"),
])
def test_computer_that_cannot_run_the_app_is_told_first(computer, monkeypatch, change, told):
    with monkeypatch.context() as patch:
        change(patch)
        with pytest.raises(SetupError, match=told):
            bootstrap.setup()
    assert computer.asked == []


# -- starting -----------------------------------------------------------------------

def test_first_start_sets_up_and_goes_on(computer, capsys):
    assert bootstrap.main([]) == 0
    assert computer.started == ["venv", "pip", "check", "models", "main.py"]
    assert "Next:" not in capsys.readouterr().out


def test_start_that_is_not_agreed_to_ends(computer):
    computer.answers = [False]
    assert bootstrap.main([]) == CANCELLED
    assert computer.started == []


def test_later_starts_ask_nothing(computer):
    bootstrap.setup()
    computer.asked, computer.started = [], []
    bootstrap.main([])
    assert (computer.asked, computer.started) == ([], ["main.py"])


@pytest.mark.parametrize("change, told", [
    (lambda root: _put(root / "requirements", "cuda.txt", b"torch==2\n"), "needs other versions"),
    (lambda root: _put(root / ".venv", "setup.json", b'{"complete": false, "build": "cuda"}'),
     "did not finish"),
    (lambda root: _put(root / ".venv", "setup.json", b"{"), "needs other versions"),
])
def test_start_brings_the_libraries_up_to_date(computer, capsys, change, told):
    bootstrap.setup()
    computer.started = []
    change(computer.root)
    bootstrap.main([])
    assert computer.started == ["pip", "check", "main.py"]
    assert told in capsys.readouterr().out


def test_build_that_does_not_exist_any_more_is_replaced(computer):
    bootstrap.setup()
    computer.started = []
    _put(computer.root / ".venv", "setup.json",
         b'{"complete": true, "build": "gone", "backend": "gone"}')
    bootstrap.main([])
    assert computer.started == ["venv", "pip", "check", "main.py"]
    assert computer.marker["backend"] == "auto"


def test_other_line_endings_are_not_another_list(computer):
    bootstrap.setup()
    _put(computer.root / "requirements", "cuda.txt", b"torch==1\r\n")
    assert bootstrap.can_start()


def test_environment_made_by_hand_is_used_as_it_is(computer):
    _put(bootstrap.venv_python().parent, bootstrap.venv_python().name, b"")
    bootstrap.main([])
    assert computer.started == ["main.py"]


def test_environment_made_for_an_earlier_version_is_brought_up_to_date(computer, capsys):
    _put(bootstrap.venv_python().parent, bootstrap.venv_python().name, b"")
    computer.fails = {"old libraries"}
    bootstrap.main([])
    assert computer.started == ["pip", "check", "models", "main.py"]
    assert "needs other versions of its libraries" in capsys.readouterr().out


def test_environment_that_does_not_run_any_more_is_made_again(computer):
    _put(bootstrap.venv_python().parent, bootstrap.venv_python().name, b"")
    computer.fails = {"old libraries", "broken venv"}
    bootstrap.main([])
    assert computer.started[:2] == ["venv", "pip"]


# -- commands -------------------------------------------------------------------------

@pytest.mark.parametrize("arguments", [["help"], ["--help"], ["-h"], ["/?"], ["setup", "--help"]])
def test_help_lists_the_commands(capsys, arguments):
    assert bootstrap.main(arguments) == 0
    said = capsys.readouterr().out
    for word in ("setup", "--yes", "--force", "--backend", "info", "test", *BUILDS):
        assert word in said


@pytest.mark.parametrize("arguments", [
    ["setpu"], ["info", "--yes"], ["setup", "--yess"], ["setup", "--ye"],
    ["setup", "--backend", "gpu"],
])
def test_unknown_command_is_explained(computer, capsys, arguments):
    with pytest.raises(SetupError, match=arguments[-1]):
        bootstrap.main(arguments)
    assert "Usage:" in capsys.readouterr().out
    assert computer.started == []


def test_info_changes_nothing(computer, capsys):
    before = sorted(computer.root.rglob("*"))
    assert bootstrap.main(["info"]) == 0
    assert sorted(computer.root.rglob("*")) == before
    said = capsys.readouterr().out
    assert "setup installs them" in said and "setup downloads it" in said
    bootstrap.setup()
    capsys.readouterr()
    bootstrap.main(["info"])
    said = capsys.readouterr().out
    assert "Libraries: installed" in said and "Painter: complete" in said


def test_tests_run_in_the_environment_of_the_app(computer):
    with pytest.raises(SetupError, match="setup first"):
        bootstrap.main(["test"])
    bootstrap.setup()
    bootstrap.main(["test", "-k", "undo"])
    assert computer.started[-1] == "-m pytest -k undo"


# -- models -----------------------------------------------------------------------------

@pytest.fixture
def fetch(tmp_path):
    """Stands in for Hugging Face; the content can be spoiled."""
    def get(repo, name, revision, local_dir):
        get.asked.append((repo, name, revision))
        _put(local_dir, name, b"{}" if name.endswith(".json") else get.content)
    get.asked, get.content = [], CONTENT
    return get


def test_missing_files_are_downloaded_at_the_pinned_commit(tmp_path, fetch):
    model = _model()
    _put(tmp_path / "models" / "painter", "config.json", b"{}")
    assert models.download(model, fetch, tmp_path)
    assert fetch.asked == [("someone/painter", "sub/weights.safetensors", "abc123")]
    assert models.missing_files(model, tmp_path) == []
    fetch.asked.clear()
    assert models.download(model, fetch, tmp_path)
    assert fetch.asked == []


@pytest.mark.parametrize("content", [b"changed", b"too long for it"])
def test_file_that_was_tampered_with_is_refused(tmp_path, fetch, capsys, content):
    fetch.content = content
    assert not models.download(_model(), fetch, tmp_path)
    assert "not the expected file" in capsys.readouterr().out
    assert "sub/weights.safetensors" in models.missing_files(_model(), tmp_path)
    fetch.content = CONTENT
    assert models.download(_model(), fetch, tmp_path)


def test_small_file_of_another_size_is_refused(tmp_path, capsys):
    def fetch(_repo, name, revision, local_dir):
        _put(local_dir, name, b"{not it}" if name == "config.json" else CONTENT)

    assert not models.download(_model(), fetch, tmp_path)
    assert "config.json is not the expected file" in capsys.readouterr().out


def test_file_of_the_user_is_kept(tmp_path, fetch):
    weights = tmp_path / "models" / "painter" / "sub" / "weights.safetensors"
    _put(weights.parent, weights.name, b"my own")
    assert models.download(_model(), fetch, tmp_path)
    assert weights.with_name("weights.safetensors.old").read_bytes() == b"my own"


def test_all_files_can_be_checked_again(tmp_path, fetch):
    models.download(_model(), fetch, tmp_path)
    _put(tmp_path / "models" / "painter", "sub/weights.safetensors", b"WEIGHTS")
    assert models.download(_model(), fetch, tmp_path)  # it has the right size
    assert not models.download(_model(), fetch, tmp_path, check_all=True)


def test_nobody_is_told_to_get_an_account(monkeypatch, caplog):
    from huggingface_hub.utils import _http as hub

    monkeypatch.setattr(models, "MODELS", ())
    monkeypatch.setattr(hub.logger, "filters", [])
    assert models.main(check_all=False) == 0
    hub.logger.warning("Please set a HF_TOKEN to enable higher rate limits")
    hub.logger.warning("Trying again")
    assert caplog.messages == ["Trying again"]


def test_models_of_an_earlier_version_are_moved(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "MODELS", (_model(), _model("sketcher")))
    _put(tmp_path / "painter", "config.json", b"{}")
    _put(tmp_path / "sketcher", "config.json", b"old")
    _put(tmp_path / "models" / "sketcher", "config.json", b"new")
    models.use_folders_of_earlier_versions(tmp_path)
    assert (tmp_path / "models" / "painter" / "config.json").exists()
    assert not (tmp_path / "painter").exists()
    assert (tmp_path / "models" / "sketcher" / "config.json").read_bytes() == b"new"


def test_models_are_pinned_and_safe_to_load():
    from cv_scribble_diffusion.config import ModelConfig

    for model in models.MODELS:
        assert len(model.commit) == 40
        assert set(model.weights) <= set(model.sizes)
        for name in model.sizes:  # formats that hold data only
            assert name.endswith((".json", ".txt", ".safetensors"))
            assert name.endswith(".safetensors") == (name in model.weights)
        assert all(len(value) == 64 for value in model.weights.values())
    defaults = ModelConfig()
    assert [f"models/{model.folder}" for model in models.MODELS] == [
        defaults.base_model, defaults.controlnet, defaults.preview_decoder]


# -- the terminal --------------------------------------------------------------------------

@pytest.mark.parametrize("keys, answer", [
    ("\r", True), (" ", True), ("y", True), ("N", False), ("x\x1by", True), ("xq", None),
    ("", None),
])
def test_one_key_answers_and_only_a_yes_is_a_yes(monkeypatch, capsys, keys, answer):
    pressed = iter(keys)
    monkeypatch.setattr(setup_console, "_someone_can_answer", lambda: True)
    monkeypatch.setattr(setup_console, "_read_key", lambda _seconds: next(pressed, None))
    assert setup_console.ask("Download?") is answer
    shown = capsys.readouterr().out
    assert "Download? [Y/n]" in shown
    assert shown.rstrip().endswith({True: "Yes", False: "No", None: "[Y/n]"}[answer])


def test_question_without_a_terminal_is_not_a_yes(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    assert setup_console.ask("Download?") is None


@pytest.mark.parametrize("columns", [30, 50, 80, 300])
def test_lines_fit_the_terminal_and_keep_names_whole(monkeypatch, capsys, columns):
    monkeypatch.setattr(setup_console.shutil, "get_terminal_size",
                        lambda fallback: types.SimpleNamespace(columns=columns))
    address = "https://example.com/" + "long-name-" * 6
    setup_console.info("some words " * 20 + address + "\nsecond part")
    lines = capsys.readouterr().out.splitlines()
    assert any(address in line for line in lines)
    assert lines[0].startswith("  [INFO] some")
    assert all(line.startswith(" " * 9) and line[9] != " " for line in lines[1:])
    assert all(len(line) < max(columns, 89) for line in lines if address not in line)

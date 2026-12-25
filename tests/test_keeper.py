"""Drawings that outlive the app: the files, when they are written, and coming back to them."""

import json
import os
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from conftest import (
    GatedPipeline,
    MockPipeline,
    canvas_point,
    drag,
    draw,
    press,
    release,
    small_config,
    strokes,
    type_keys,
    wait_until,
)
from cv_scribble_diffusion.app import keeper as keeper_module
from cv_scribble_diffusion.app.app import App
from cv_scribble_diffusion.app.keeper import DrawingKeeper
from cv_scribble_diffusion.generation.drawing import Drawing, Quality
from cv_scribble_diffusion.generation.state import Mode, Phase
from cv_scribble_diffusion.generation.storage import load_drawing, save_drawing

SIZE = (64, 48)


def some_drawing(x=10, **values) -> Drawing:
    """A drawing with a different content in each of its parts."""
    ink = np.zeros((48, 64), dtype=np.uint8)
    ink[20, x] = 150
    drawing = Drawing.blank(SIZE, "neon city", seed=2 ** 32 - 1).with_ink(ink, (210, 50, 40))
    return replace(drawing, base=Image.new("RGB", SIZE, (1, 2, 3)), base_cover=ink + 1,
                   picture=Image.new("RGB", SIZE, (4, 5, x)), generated_strokes=ink * 0,
                   scene=Image.new("RGB", SIZE, (6, 7, x)), cover=ink + 2,
                   base_strokes=np.roll(ink, 7),
                   quality=Quality(6, True), **values)


def assert_equal(one: Drawing, other: Drawing):
    for name in ("strokes", "colours", "unfinished", "base_strokes", "generated_strokes", "base",
                 "base_cover", "picture", "scene", "cover"):
        assert np.array_equal(getattr(one, name), getattr(other, name)), name
    for name in ("prompt", "seed", "quality", "finished"):
        assert getattr(one, name) == getattr(other, name), name


# -- the files ------------------------------------------------------------------

@pytest.mark.parametrize("values", [{}, {"finished": True}, {"prompt": "caf\u00e9 \U0001f600"}])
def test_drawing_comes_back_as_it_was(tmp_path, values):
    path = str(tmp_path / "drawing.npz")
    drawing = some_drawing(**values)
    save_drawing(drawing, path)
    assert_equal(load_drawing(path, SIZE), drawing)
    save_drawing(replace(drawing, quality=None), path)
    assert load_drawing(path, SIZE).quality is None


def test_file_is_never_half_written(tmp_path, monkeypatch):
    path = str(tmp_path / "drawing.npz")
    save_drawing(some_drawing(10), path)

    def stop_halfway(file, **_arrays):
        file.write(b"PK")
        raise OSError("No space left on device")

    monkeypatch.setattr(np, "savez_compressed", stop_halfway)
    with pytest.raises(OSError):
        save_drawing(some_drawing(30), path)
    assert_equal(load_drawing(path, SIZE), some_drawing(10))


def _damage(path, how):
    if how == "cut off":
        path.write_bytes(path.read_bytes()[:-200])
    elif how == "changed":
        content = bytearray(path.read_bytes())
        content[len(content) // 3:len(content) // 3 + 40] = bytes(40)
        path.write_bytes(content)
    elif how == "other file":
        path.write_text("not a drawing")
    elif how == "empty":
        path.write_bytes(b"")
    elif how == "missing":
        path.unlink()
    elif how == "no arrays":
        with path.open("wb") as file:
            np.savez(file, something=np.zeros(3))
    elif how == "code":  # what pickle would run
        with path.open("wb") as file:
            np.savez(file, about=np.array([print], dtype=object))


@pytest.mark.parametrize("how", ["cut off", "changed", "other file", "empty", "missing",
                                 "no arrays", "code"])
def test_damaged_file_is_told_from_a_drawing(tmp_path, how):
    path = tmp_path / "drawing.npz"
    save_drawing(some_drawing(), str(path))
    _damage(path, how)
    with pytest.raises(ValueError):
        load_drawing(str(path), SIZE)


def test_drawing_of_another_size_or_version_is_not_used(tmp_path, monkeypatch):
    path = str(tmp_path / "drawing.npz")
    save_drawing(some_drawing(), path)
    with pytest.raises(ValueError, match="48x64 pixels"):
        load_drawing(path, (48, 64))
    monkeypatch.setattr("cv_scribble_diffusion.generation.storage._VERSION", 4)
    with pytest.raises(ValueError, match="another version"):
        load_drawing(path, SIZE)


def _rewrite(path, version, without, **others):
    """Give the file at *path* another *version* and *others* of its arrays."""
    with np.load(path) as file:
        arrays = {name: file[name] for name in file if name not in without}
    about = {**json.loads(str(arrays.pop("about"))), "version": version}
    with open(path, "wb") as file:
        np.savez(file, about=np.array(json.dumps(about)), **arrays, **others)


@pytest.mark.parametrize("version", [1, 2])
def test_drawing_of_a_version_before_comes_back(tmp_path, version):
    """An update must not cost anyone a drawing.

    Those files say what was erased, not what the base was painted from. In the first
    ones, all that was painted showed.
    """
    path = str(tmp_path / "drawing.npz")
    ink = np.zeros((48, 64), dtype=np.uint8)
    ink[30, 40] = 150
    drawing = some_drawing(finished=True)
    drawing = replace(drawing, strokes=drawing.strokes + ink)  # so one of two is unfinished
    erased, base_strokes = np.roll(ink, 5), np.roll(ink, 5) + ink
    expected = replace(drawing, base_strokes=base_strokes)
    left_out = ["base_strokes"]
    if version == 1:
        everything = np.full((48, 64), 255, dtype=np.uint8)
        expected = replace(expected, scene=drawing.picture, cover=everything,
                           base_cover=everything)
        left_out += ["scene", "cover", "base_cover"]
    save_drawing(drawing, path)
    _rewrite(path, version, without=left_out, erased=erased)
    loaded = load_drawing(path, SIZE)
    assert_equal(loaded, expected)
    assert np.array_equal(loaded.erased, erased)


def test_file_without_a_part_of_the_drawing_says_which(tmp_path):
    path = str(tmp_path / "drawing.npz")
    save_drawing(some_drawing(), path)
    _rewrite(path, 3, without=("scene", "cover"))
    with pytest.raises(ValueError, match="no cover, scene"):
        load_drawing(path, SIZE)


# -- when they are written ------------------------------------------------------

class Desk:
    """A keeper whose thread is not running, and the drawing it looks at."""

    def __init__(self, folder):
        self.folder = folder
        self.drawing = Drawing.blank(SIZE, "", seed=1)
        self.failures = 0
        self.keeper = DrawingKeeper(str(folder), lambda: self.drawing, self._fail)

    def _fail(self):
        self.failures += 1

    def keep(self, drawing):
        self.drawing = drawing
        self.keeper._keep_all()

    def clear(self):
        before, self.drawing = self.drawing, Drawing.blank(SIZE, "", seed=2)
        self.keeper.cleared(before)

    def files(self):
        return sorted(self.folder.glob("*")) if self.folder.exists() else []

    def kept(self):
        """What the next start finds: where the dot of each drawing is."""
        return [int(np.argmax(drawing.strokes[20]))
                for drawing in Desk(self.folder).keeper.load(SIZE)]


@pytest.fixture
def desk(tmp_path):
    return Desk(tmp_path / "drawings")


def test_one_canvas_has_one_file(desk):
    desk.keep(some_drawing(10))
    desk.keep(some_drawing(20))
    assert desk.kept() == [20]
    assert len(desk.files()) == 1


def test_empty_canvas_is_not_written(desk):
    desk.keep(desk.drawing)
    assert desk.files() == []
    desk.keep(some_drawing(10))
    desk.keep(Drawing.blank(SIZE, "", seed=1))
    assert desk.kept() == [10]


def test_unchanged_drawing_is_not_written_again(desk, monkeypatch):
    drawing = some_drawing(10)
    desk.keep(drawing)
    monkeypatch.setattr(keeper_module, "save_drawing", lambda *_args: pytest.fail("written"))
    desk.keep(drawing)
    desk.keep(replace(drawing, edit=5, automatic=True))  # as an undo and a redo leave it


@pytest.mark.parametrize("change", [
    {"prompt": "blue lake"}, {"quality": Quality(18, True)},
    {"picture": Image.new("RGB", SIZE, (9, 9, 9))},
])
def test_every_change_is_written(desk, change):
    desk.keep(some_drawing(10))
    changed = replace(desk.drawing, **change)
    desk.keep(changed)
    assert_equal(Desk(desk.folder).keeper.load(SIZE)[-1], changed)


def test_drawing_after_a_clear_does_not_replace_the_one_before(desk):
    desk.keep(some_drawing(10))
    desk.clear()
    desk.keep(some_drawing(20))
    assert desk.kept() == [10, 20]


def test_drawing_that_is_cleared_at_once_is_kept_as_well(desk):
    """Between two looks of the keeper, a lot can be drawn, cleared, and drawn again."""
    for x in (10, 20, 30):
        desk.drawing = some_drawing(x)
        desk.clear()
    desk.keep(some_drawing(40))
    assert desk.kept() == [10, 20, 30, 40]


def test_drawing_that_is_cleared_during_a_look_keeps_its_file(desk):
    drawing = some_drawing(10)

    def current():
        if desk.drawing is not drawing:
            return desk.drawing
        desk.clear()
        return drawing

    desk.drawing = drawing
    desk.keeper._current = current
    desk.keeper._keep_all()
    desk.keep(some_drawing(20))
    assert desk.kept() == [10, 20]


def test_next_start_leaves_the_files_as_they_are(desk):
    desk.keep(some_drawing(10))
    later = Desk(desk.folder)
    loaded, = later.keeper.load(SIZE)
    later.keep(loaded)  # after an undo
    assert len(desk.files()) == 1
    later.keep(some_drawing(20))
    assert desk.kept() == [10, 20]


def test_only_the_last_drawings_are_kept(desk):
    desk.folder.mkdir()
    (desk.folder / "a note of mine.txt").write_text("keep me")
    for x in range(1, 14):
        desk.keep(some_drawing(x))
        desk.clear()
    assert desk.kept() == list(range(4, 14))
    assert (desk.folder / "a note of mine.txt").exists()


@pytest.mark.parametrize("how", ["cut off", "other file", "empty", "code"])
def test_damaged_file_does_not_hide_the_others(desk, how):
    for x in (10, 20, 30):
        desk.keep(some_drawing(x))
        desk.clear()
    _damage(desk.files()[1], how)
    assert desk.kept() == [10, 30]


def test_failure_is_told_once_and_tried_again(desk, monkeypatch):
    def fail(*_args):
        raise PermissionError("denied")

    with monkeypatch.context() as patch:
        patch.setattr(keeper_module, "save_drawing", fail)
        desk.keep(some_drawing(10))
        desk.keep(desk.drawing)
    assert desk.failures == 1
    desk.keep(desk.drawing)
    assert desk.kept() == [10]


def test_nothing_is_kept_without_a_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    failures = []
    keeper = DrawingKeeper("", lambda: some_drawing(10), lambda: failures.append(1))
    assert keeper.load(SIZE) == []
    keeper.start()
    keeper.cleared(some_drawing(10))
    keeper.stop()
    assert os.listdir(tmp_path) == [] == failures


# -- in the app -------------------------------------------------------------------

@pytest.fixture
def folder(tmp_path):
    return tmp_path / "drawings"


@pytest.fixture
def open_app(folder, patch_cv_window):
    """Start the app anew, without its display loop."""
    return lambda: App(small_config(drawings_dir=str(folder)), MockPipeline())


def _session(open_app, *points):
    app = open_app()
    for point in points:
        draw(app, point)
    app.keeper._keep_all()
    return app


def test_next_start_is_empty_and_undo_brings_the_drawing_back(open_app):
    before = _session(open_app, (8, 10), (40, 10))
    app = open_app()
    assert not strokes(app).any()
    assert "Undo brings back" in app._welcome(app.engine.status.can_undo)[0][-1]
    app.perform("undo", source="Test")
    assert np.array_equal(strokes(app), strokes(before))
    assert app.notice == "Your last drawing is back"
    assert app.engine.status.phase is Phase.READY  # it goes on where it was
    app.perform("redo", source="Test")
    assert not strokes(app).any()


def test_undo_goes_back_to_earlier_starts_as_well(open_app):
    for x in (8, 24, 40):
        _session(open_app, (x, 10))
    app = open_app()
    draw(app, (56, 10))
    for drawn_at in ([], [40], [24], [8]):
        app.perform("undo", source="Test")
        assert [x for x in (8, 24, 40, 56) if strokes(app)[10, x]] == drawn_at


def test_drawing_on_after_a_start_does_not_touch_the_earlier_drawing(open_app, folder):
    _session(open_app, (8, 10))
    first, = folder.iterdir()
    content = first.read_bytes()
    app = open_app()
    app.perform("undo", source="Test")
    draw(app, (40, 10))
    app.keeper._keep_all()
    assert first.read_bytes() == content
    assert len(list(folder.iterdir())) == 2


def test_clear_in_the_app_begins_another_drawing(open_app):
    app = _session(open_app, (8, 10))
    app.perform("clear", source="Test")
    draw(app, (40, 10))
    app.keeper._keep_all()
    app = open_app()
    for x in (40, 8):
        app.perform("undo", source="Test")
        assert strokes(app)[10, x]


def _erase(app, *points):
    app.perform("eraser", source="Test")
    draw(app, *points)


def test_erasing_everything_by_mistake_begins_another_drawing_like_clear(open_app):
    """Or what is drawn next would take the place of what was erased."""
    app = _session(open_app, (8, 10), (40, 10))
    _erase(app, (4, 10), (60, 10))
    assert not strokes(app).any()
    app.keeper._keep_all()
    app.perform("auto", source="Test")
    draw(app, (24, 40))
    app.keeper._keep_all()

    app = open_app()
    app.perform("undo", source="Test")
    assert strokes(app)[40, 24]
    app.perform("undo", source="Test")
    assert strokes(app)[10, 8] and strokes(app)[10, 40]


def test_drawing_is_kept_whole_although_the_keeper_saw_it_half_erased(open_app):
    app = _session(open_app, (8, 10), (40, 10))
    app.perform("eraser", source="Test")
    press(app, *canvas_point(app, 4, 10))
    for x in (12, 60):
        drag(app, *canvas_point(app, x, 10))
        app._hand_over_ink()
        app.keeper._keep_all()
    release(app, *canvas_point(app, 60, 10))
    app.keeper._keep_all()

    app = open_app()
    app.perform("undo", source="Test")
    assert strokes(app)[10, 8] and strokes(app)[10, 40]


def test_colours_come_back_with_the_strokes(open_app):
    app = open_app()
    app.perform("colour_1", source="Test")
    _session(lambda: app, (8, 10))
    later = open_app()
    later.perform("undo", source="Test")
    assert tuple(later.engine.drawing.colours[10, 8]) == (216, 53, 43, 255)


def test_prompt_and_picture_come_back_with_the_strokes(open_app, folder):
    folder.mkdir()
    picture = Image.new("RGB", (64, 64), (10, 200, 30))
    kept = replace(Drawing.blank((64, 64), "neon city", 5).with_ink(
        np.full((64, 64), 150, dtype=np.uint8)), picture=picture, quality=Quality(6, True),
        finished=True)
    save_drawing(kept, str(folder / "drawing_1.npz"))
    app = open_app()
    app.perform("undo", source="Test")
    assert app.prompt.text == "neon city"
    assert tuple(app.animator.current_frame()[5, 5]) == (30, 200, 10)
    assert app.engine.status.phase is Phase.IDLE  # it is finished and stays as it is


def test_start_in_vary_leaves_the_drawing_that_comes_back_alone(folder, patch_cv_window, open_app):
    _session(open_app, (8, 10))
    cfg = small_config(drawings_dir=str(folder))
    cfg.inference.mode = "vary"
    app = App(cfg, MockPipeline())
    app.perform("undo", source="Test")
    assert app.engine.status.mode is Mode.REFINE


@pytest.mark.threaded
@pytest.mark.parametrize("end", ["close button", "exit", "error"])
def test_work_is_kept_however_the_app_ends(start_app, folder, monkeypatch, end):
    monkeypatch.setattr(keeper_module, "_INTERVAL_SECONDS", 60)
    monkeypatch.setattr("threading.excepthook", lambda args: None)
    run = start_app(pipeline=MockPipeline(), cfg=small_config(drawings_dir=str(folder)))
    run.draw((40, 10))
    if end == "close button":
        run.do(lambda: setattr(run, "window_open", False))
    elif end == "exit":
        run.do(lambda: type_keys(run.app, 27, 27))
    else:
        run._actions.put((lambda: 1 / 0, None))
    run.loop.join(timeout=5)
    kept, = DrawingKeeper(str(folder), lambda: None, lambda: None).load((64, 64))
    assert kept.strokes[10, 40]


@pytest.mark.threaded
def test_work_is_on_disk_while_the_app_runs(start_app, folder, monkeypatch):
    """So that a crash, or a computer that is switched off, does not take it."""
    monkeypatch.setattr(keeper_module, "_INTERVAL_SECONDS", 0.05)
    run = start_app(pipeline=GatedPipeline(), cfg=small_config(drawings_dir=str(folder)))
    run.draw((40, 10))
    assert wait_until(lambda: folder.exists() and any(folder.glob("*.npz")))


@pytest.mark.threaded
def test_user_is_told_when_drawings_cannot_be_kept(start_app, folder, monkeypatch):
    monkeypatch.setattr(keeper_module, "_INTERVAL_SECONDS", 0.05)
    folder.write_text("a file where the folder should be")
    run = start_app(pipeline=GatedPipeline(), cfg=small_config(drawings_dir=str(folder)))
    run.draw((40, 10))
    assert wait_until(lambda: "cannot be kept" in (run.app.notice or ""))

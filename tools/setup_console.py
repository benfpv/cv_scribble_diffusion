"""What setup prints, and the questions it asks.

Every line starts with a tag that says how it went, and all text starts in the same
column. Only the standard library is used: setup runs before anything is installed.
"""

import os
import shutil
import sys
import textwrap
import time
from typing import Callable, Optional

RULE = "=" * 40
INDENT = " " * 9  # two spaces, a tag of six characters, and a space
QUESTION_SECONDS = 120

_NARROWEST = 40  # a narrower terminal is not wrapped for
_WIDEST = 88
_COLOURS = {"red": "31", "green": "32", "yellow": "33", "blue": "34"}


def use_utf8():
    """Print any path without an error, also into a file or a pipe on Windows."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


# -- lines ----------------------------------------------------------------------

def banner(title: str):
    print(f"\n{RULE}\n  {title}\n{RULE}", flush=True)


def step(number: int, total: int, title: str):
    print(f"\n--- Step {number}/{total}: {title} ---", flush=True)


def ok(text: str):
    _say("[OK]", text)


def doing(text: str):
    """Something that takes a while, said before it starts."""
    _say("[....]", text)


def info(text: str):
    _say("[INFO]", text)


def warn(text: str):
    _say("[WARN]", text, "yellow")


def fail(text: str):
    _say("[FAIL]", text, "red")


def detail(text: str):
    """More about the line before."""
    _say("", text)


def highlight(tag: str, text: str, colour: str):
    """The one line that nobody should miss."""
    _say(tag, text, colour)


def done(next_step: Optional[str]):
    print(f"\n{RULE}\n  Setup complete.", flush=True)
    if next_step:
        print(f"  Next: {next_step}", flush=True)
    print(RULE, flush=True)


def _say(tag: str, text: str, colour: Optional[str] = None):
    lines = []
    for part in text.split("\n"):
        # Paths and names stay in one piece, however long they are.
        lines += textwrap.wrap(part, _width(), initial_indent=INDENT, subsequent_indent=INDENT,
                               break_long_words=False, break_on_hyphens=False) or [""]
    lines[0] = f"  {tag:<6} {lines[0].strip()}".rstrip()
    if colour and _shows_colours():
        lines = [f"\x1b[1;{_COLOURS[colour]}m{line}\x1b[0m" for line in lines]
    print("\n".join(lines), flush=True)


def _width() -> int:
    columns = shutil.get_terminal_size(fallback=(_WIDEST + 1, 0)).columns
    # Some terminals wrap when the last column is used.
    return min(columns - 1, _WIDEST) if columns > _NARROWEST else _WIDEST


def _shows_colours() -> bool:
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return False
    if sys.platform != "win32":
        return True
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetStdHandle.restype = wintypes.HANDLE
    console = wintypes.HANDLE(kernel32.GetStdHandle(-11))  # the standard output
    mode = wintypes.DWORD()
    # Older consoles print colours as text until they are told to read them.
    return bool(kernel32.GetConsoleMode(console, ctypes.byref(mode))
                and kernel32.SetConsoleMode(console, mode.value | 0x0004))


# -- questions ------------------------------------------------------------------

def ask(question: str) -> Optional[bool]:
    """A yes/no question, answered with one key. Enter means yes.

    None means that nobody answered: that is never taken for a yes.
    """
    if not _someone_can_answer():
        return None
    print(f"\n  {question} [Y/n] ", end="", flush=True)
    deadline = time.monotonic() + QUESTION_SECONDS
    while (key := _read_key(deadline - time.monotonic())) is not None:
        if key.lower() in ("\r", "\n", " ", "y"):
            print("Yes", flush=True)
            return True
        if key.lower() == "n":
            print("No", flush=True)
            return False
    print(flush=True)
    return None


def _someone_can_answer() -> bool:
    if sys.stdin is None or not sys.stdin.isatty():
        return False
    if sys.platform != "win32":
        return True
    # Windows takes NUL for a terminal as well; only a real one has a mode.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    handle = wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno()))
    return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(wintypes.DWORD())))


def _read_key(seconds: float) -> Optional[str]:
    """One key without Enter, or None if none is pressed in time."""
    read: Callable[[float], Optional[str]]
    read = _read_key_windows if sys.platform == "win32" else _read_key_posix
    return read(max(0.0, seconds))


def _read_key_windows(seconds: float) -> Optional[str]:
    import msvcrt

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if msvcrt.kbhit():
            key = msvcrt.getwch()
            if key in ("\x00", "\xe0"):  # an arrow or function key; its code comes next
                msvcrt.getwch()
                return ""
            if key == "\x03":
                raise KeyboardInterrupt
            return key
        time.sleep(0.05)
    return None


def _read_key_posix(seconds: float) -> Optional[str]:
    import select
    import termios
    import tty

    terminal = sys.stdin.fileno()
    saved = termios.tcgetattr(terminal)
    try:
        tty.setcbreak(terminal)
        ready, _, _ = select.select([terminal], [], [], seconds)
        # Read past Python's own buffer, which select() does not see. The end of the
        # input counts as no answer.
        return os.read(terminal, 32).decode(errors="replace")[:1] or None if ready else None
    finally:
        termios.tcsetattr(terminal, termios.TCSADRAIN, saved)

"""Key codes from ``cv2.pollKey``, translated to one name per key.

OpenCV returns whatever its window system reports, so the same key has another
code on each platform:

- Windows: characters as they are, other keys as the virtual-key code << 16
- Linux: X11 key symbols; GTK builds add the held modifier keys above bit 16
- macOS: the character, with a private Unicode range for the other keys
"""
import enum
from typing import Optional, Union


class Key(enum.Enum):
    """Keys that are not a printable character."""
    ESCAPE = enum.auto()
    ENTER = enum.auto()
    TAB = enum.auto()
    BACKSPACE = enum.auto()
    DELETE = enum.auto()
    UP = enum.auto()
    DOWN = enum.auto()
    LEFT = enum.auto()
    RIGHT = enum.auto()
    HOME = enum.auto()
    END = enum.auto()
    SELECT_ALL = enum.auto()  # Ctrl+A
    CLEAR = enum.auto()       # Ctrl+L
    NEW = enum.auto()         # Ctrl+N
    VARY = enum.auto()        # Ctrl+R
    STYLE = enum.auto()       # Ctrl+T
    REDO = enum.auto()        # Ctrl+Y
    UNDO = enum.auto()        # Ctrl+Z


_CODES = {
    # Control characters, the same everywhere
    1: Key.SELECT_ALL,
    8: Key.BACKSPACE,
    9: Key.TAB,
    10: Key.ENTER,
    12: Key.CLEAR,
    13: Key.ENTER,
    14: Key.NEW,
    18: Key.VARY,
    20: Key.STYLE,
    25: Key.REDO,
    26: Key.UNDO,
    27: Key.ESCAPE,
    127: Key.BACKSPACE,  # macOS; Ctrl+Backspace on Windows
    # Windows
    0x230000: Key.END,
    0x240000: Key.HOME,
    0x250000: Key.LEFT,
    0x260000: Key.UP,
    0x270000: Key.RIGHT,
    0x280000: Key.DOWN,
    0x2E0000: Key.DELETE,
    # Linux
    0xFF08: Key.BACKSPACE,
    0xFF50: Key.HOME,
    0xFF51: Key.LEFT,
    0xFF52: Key.UP,
    0xFF53: Key.RIGHT,
    0xFF54: Key.DOWN,
    0xFF57: Key.END,
    0xFF8D: Key.ENTER,  # keypad
    0xFFFF: Key.DELETE,
    # macOS
    0xF700: Key.UP,
    0xF701: Key.DOWN,
    0xF702: Key.LEFT,
    0xF703: Key.RIGHT,
    0xF728: Key.DELETE,
    0xF729: Key.HOME,
    0xF72B: Key.END,
}

_GTK_CONTROL = 0x4


def decode_key(code: int) -> Optional[Union[Key, str]]:
    """Return the key behind *code*: a Key, a printable character, or None."""
    if code < 0:
        return None
    if code in _CODES:
        return _CODES[code]
    symbol, modifiers = code & 0xFFFF, code >> 16
    if modifiers & _GTK_CONTROL and chr(symbol).isalpha():
        symbol &= 0x1F  # the control character other platforms send for Ctrl+letter
    if symbol in _CODES:
        return _CODES[symbol]
    if 32 <= symbol <= 126:
        return chr(symbol)
    return None

"""Reads the user's settings from ``config.toml``."""

import difflib
import os
import tomllib
from typing import Any, Collection, Dict, Union, get_args, get_origin, get_type_hints

from cv_scribble_diffusion.config import AppConfig

CONFIG_FILE = "config.toml"

_DESCRIPTIONS = {
    bool: "true or false",
    int: "a whole number",
    float: "a number",
    str: "text in quotes",
}


class ConfigError(Exception):
    """The settings file is wrong. The message tells the user what to change."""


def load_config(path: str = CONFIG_FILE) -> AppConfig:
    """Read the settings from *path*. What is not in there keeps its default."""
    if not os.path.isfile(path):
        return AppConfig()
    try:
        # Some Windows editors put a byte order mark first, which TOML does not allow.
        with open(path, encoding="utf-8-sig") as file:
            sections = tomllib.loads(file.read())
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path} cannot be read: {exc}") from exc

    known = get_type_hints(AppConfig)
    groups = {}
    for name, values in sections.items():
        if not isinstance(values, dict):
            raise ConfigError(f"{path}: {name} must stand below the name of a section, "
                              f"which is one of [{'], ['.join(known)}]")
        if name not in known:
            raise ConfigError(f"{path}: there is no section [{name}]{_suggestion(name, known)}")
        groups[name] = _read_section(known[name], values, f"{path}, section [{name}]")
    return AppConfig(**groups)


def _read_section(section: type, values: Dict[str, Any], where: str):
    """Build one group of settings from the *values* in the file."""
    known = get_type_hints(section)
    settings = {}
    for name, value in values.items():
        if name not in known:
            raise ConfigError(f"{where}: there is no setting {name}{_suggestion(name, known)}")
        try:
            settings[name] = _convert(value, known[name])
        except TypeError as exc:
            raise ConfigError(f"{where}: {name} must be {exc}") from exc
    try:
        return section(**settings)
    except ValueError as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def _suggestion(name: str, known: Collection[str]) -> str:
    close = difflib.get_close_matches(name, known, n=1)
    return f". Did you mean {close[0]}?" if close else ""


def _convert(value: Any, wanted: Any):
    """Return *value* as the type of its setting. A TypeError says what would fit."""
    if get_origin(wanted) is Union:  # Optional: None is the setting left out
        wanted = get_args(wanted)[0]
    if get_origin(wanted) is tuple:
        kinds = get_args(wanted)
        if kinds[-1] is Ellipsis:  # any number of the same kind
            if not isinstance(value, list):
                raise TypeError("a list in square brackets")
            kinds = kinds[:1] * len(value)
        if not isinstance(value, list) or len(value) != len(kinds):
            raise TypeError(f"a list of {len(kinds)} whole numbers, such as [512, 512]")
        return tuple(_convert(item, kind) for item, kind in zip(value, kinds, strict=True))
    if wanted is float and type(value) is int:
        return float(value)
    if type(value) is not wanted:  # not isinstance(), for which true is a number
        raise TypeError(_DESCRIPTIONS[wanted])
    return value

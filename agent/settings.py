"""Run settings from a file, and the API key from the environment or ``.env``.

Two files, kept apart on purpose:

* ``settings.toml`` holds what a run is set to: the model, the budgets, the
  size of the shortlist and so on. It has no secrets and is in git. A flag on
  the command line wins over the file, and the file wins over the built-in
  defaults.
* ``.env`` holds the API key and nothing else the harness reads. It is not in
  git (``.gitignore`` lists it) and strategy code is not allowed to read it.
  A key already in the environment wins over the file.
"""

from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path
from typing import Any

from .config import COLUMN_GROUPS

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10 has no TOML reader of its own
    import tomli as tomllib

# Looked for in the directory the command is run from.
DEFAULT_SETTINGS_FILE = Path("settings.toml")
DEFAULT_ENV_FILE = Path(".env")

API_KEY_VAR = "ANTHROPIC_API_KEY"
# Where each setting lives in the file, and the AgentConfig field it sets.
# ``None`` is the top of the file, before the first [section].
# The second entry is the kind of value, worded as the error message words it.
_TEXT, _NUMBER, _COUNT, _SWITCH = "text in quotes", "a number", "a whole number", "true or false"
_NAMES = "a list of tickers"
LAYOUT: dict[str | None, dict[str, tuple[str, str]]] = {
    None: {
        "goal": ("goal", _TEXT),
        "workdir": ("workdir", _TEXT),
    },
    "researcher": {
        "model": ("model", _TEXT),
        "budget_usd": ("budget_usd", _NUMBER),
        "max_runs": ("max_runs", _COUNT),
        "max_turns": ("max_turns", _COUNT),
    },
    "search": {
        "horizon": ("horizon", _COUNT),
        "rank_by": ("rank_by", _TEXT),
        "shortlist": ("shortlist", _COUNT),
        "train_timeout_s": ("train_timeout_s", _COUNT),
        "baseline": ("baseline", _SWITCH),
    },
    "trading": {
        "book": ("book", _TEXT),
    },
    "data": {
        "universe": ("universe", _TEXT),
        "tickers": ("tickers", _NAMES),
        "start": ("start", _TEXT),
        # One switch per group of columns: fundamentals, events, announcements.
        **{key: (key, _SWITCH) for key in COLUMN_GROUPS},
    },
    "audit": {
        "enabled": ("audit", _SWITCH),
        "model": ("audit_model", _TEXT),
        "budget_usd": ("audit_budget_usd", _NUMBER),
    },
    "memory": {
        "dir": ("memory_dir", _TEXT),
        "recall": ("recall", _SWITCH),
        "references": ("references", _SWITCH),
    },
    "keep_going": {
        "enabled": ("keep_going", _SWITCH),
        "total_budget_usd": ("total_budget_usd", _NUMBER),
        "total_runs": ("total_runs", _COUNT),
        "max_hours": ("max_hours", _NUMBER),
        "min_free_gb": ("min_free_gb", _NUMBER),
    },
}


class SettingsError(ValueError):
    """The settings file cannot be used as it is. The message says what to change."""


def _checked(value: Any, kind: str, where: str) -> Any:
    """``value`` as the type the setting takes, or a SettingsError naming the place."""
    if kind == _TEXT and isinstance(value, str) and value.strip():
        return value.strip()
    if kind == _SWITCH and isinstance(value, bool):
        return value
    # bool is a kind of int in Python; "max_runs = true" is still a mistake.
    if kind == _COUNT and isinstance(value, int) and not isinstance(value, bool):
        return value
    # TOML has nan and inf. Neither is a cap, so neither is a number here.
    if (
        kind == _NUMBER
        and isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    ):
        return float(value)
    if kind == _NAMES:
        if isinstance(value, str):
            value = value.split(",")
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            names = [item.strip() for item in value if item.strip()]
            if names:
                return names
        raise SettingsError(f'{where} must be a list of tickers, such as ["AAPL", "MSFT"]')
    raise SettingsError(f"{where} must be {kind}, not {value!r}")


def _refuse_a_key(path: Path, name: str, value: Any) -> None:
    """Stop on anything that looks like an API key put in the settings file."""
    names = [name, *value] if isinstance(value, dict) else [name]
    for candidate in names:
        if any(word in candidate.lower() for word in ("key", "token", "secret")):
            raise SettingsError(
                f"{path}: '{candidate}' looks like an API key. The key does not go in the "
                "settings file, which is in git: take it out, and put it in .env "
                f"(copy .env.example) or export {API_KEY_VAR}."
            )


def load_settings(path: Path) -> dict[str, Any]:
    """Read a settings file into AgentConfig field names and values.

    Only what the file sets is returned. A name the harness does not know is an
    error, not something to skip: a typo that silently left a budget at its
    default would be worse than a refusal to start.
    """
    try:
        with open(path, "rb") as handle:
            raw = tomllib.load(handle)
    except FileNotFoundError:
        raise SettingsError(f"settings file not found: {path}") from None
    except tomllib.TOMLDecodeError as exc:
        raise SettingsError(f"{path} is not valid TOML: {exc}") from None

    found: dict[str, Any] = {}
    for name, value in raw.items():
        _refuse_a_key(path, name, value)
        if isinstance(value, dict):
            known = LAYOUT.get(name)
            if known is None:
                sections = ", ".join(f"[{s}]" for s in LAYOUT if s)
                raise SettingsError(f"{path}: unknown section [{name}]. The sections: {sections}")
            for key, item in value.items():
                if key not in known:
                    raise SettingsError(
                        f"{path}: unknown setting '{key}' in [{name}]. "
                        f"The settings there: {', '.join(known)}"
                    )
                field, kind = known[key]
                found[field] = _checked(item, kind, f"{path}: {key} in [{name}]")
        elif name in LAYOUT[None]:
            field, kind = LAYOUT[None][name]
            found[field] = _checked(value, kind, f"{path}: {name}")
        else:
            home = next((s for s, keys in LAYOUT.items() if s and name in keys), None)
            hint = (
                f"It belongs under [{home}]"
                if home
                else f"The settings there: {', '.join(LAYOUT[None])}"
            )
            raise SettingsError(f"{path}: unknown setting '{name}' at the top of the file. {hint}")
    for folder in ("workdir", "memory_dir"):
        if folder in found:
            found[folder] = Path(found[folder]).expanduser()
    return found


def find_settings(asked: Path | None) -> Path | None:
    """The settings file to use: the one asked for, or ``settings.toml`` here if there is one."""
    if asked is not None:
        return asked
    return DEFAULT_SETTINGS_FILE if DEFAULT_SETTINGS_FILE.is_file() else None


def _unquoted(value: str) -> str:
    """The value of a ``NAME=value`` line, without its quotes or a trailing comment."""
    value = value.strip()
    if value[:1] in ('"', "'"):
        # A quoted value ends at its closing quote; what follows is a comment.
        closing = value.find(value[0], 1)
        if closing != -1:
            return value[1:closing]
    # Unquoted: a # after white space starts a comment (KEY=value  # note).
    return re.split(r"\s#", value, maxsplit=1)[0].strip()


def _env_text(path: Path) -> str:
    """The text of a .env file, in whichever of the ways Windows writes one.

    ``echo NAME=value > .env`` in Windows PowerShell 5.1 writes UTF-16 with a
    byte order mark, and PowerShell 7 and some editors put a byte order mark
    in front of UTF-8. Read as plain UTF-8, the first cannot be read at all
    and the second hides the name on the first line, and either way the run
    would say that there is no key. ``data.sharadar.read_key`` reads its key
    the same way.
    """
    raw = path.read_bytes()
    # UTF-16 says so with its first two bytes, or (without them) shows by the
    # zero byte it puts next to every plain letter.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw:
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        # The machine's own code page (``Set-Content`` in PowerShell 5.1).
        # Letters, digits and signs, which is all a name or a key is made of,
        # are the same bytes in every one of them.
        return raw.decode("latin-1")


def read_env_file(path: Path) -> dict[str, str]:
    """``NAME=value`` lines of a .env file. Comments and blank lines are skipped."""
    found: dict[str, str] = {}
    for line in _env_text(path).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip().removeprefix("export ").strip()
        if name:
            found[name] = _unquoted(value)
    return found


def env_file() -> Path | None:
    """The .env file in the current directory, if there is one.

    Strategy code is kept from reading it whether or not the key was taken
    from it: with a key in the environment too, the file still holds one.
    """
    return DEFAULT_ENV_FILE.resolve() if DEFAULT_ENV_FILE.is_file() else None


def _is_placeholder(value: str) -> bool:
    """True for an empty value or the stand-in from .env.example."""
    return not value or value.endswith("...") or "your-key" in value.lower()


def load_api_key(path: Path | None = None) -> tuple[str, Path | None]:
    """Make the API key available to this process, and say where it came from.

    Returns ``(source, file)``. ``source`` is "environment" (the key was
    already set; the file is not consulted), "file" (taken from ``.env``, in
    which case ``file`` is that file's full path, so it can be kept from
    strategy code), or "none". The key itself is never returned or printed.
    """
    if os.environ.get(API_KEY_VAR):
        return "environment", None
    path = DEFAULT_ENV_FILE if path is None else path
    try:
        values = read_env_file(path)
    except (OSError, UnicodeDecodeError):
        return "none", None
    key = values.get(API_KEY_VAR, "")
    if _is_placeholder(key):
        return "none", None
    os.environ[API_KEY_VAR] = key
    return "file", path.resolve()


def describe_api_key(source: str, file: Path | None) -> str:
    """One console line on where the API key comes from. Never shows the key."""
    if source == "environment":
        return f"API key: from the {API_KEY_VAR} environment variable"
    if source == "file":
        return f"API key: from {file}"
    return (
        f"API key: none found. {API_KEY_VAR} is not set and there is no key in "
        f"{DEFAULT_ENV_FILE}. The session will use the login Claude Code has on this machine "
        "(with a Claude subscription that is how it is meant to be, and there is nothing to "
        "do), or fail at its first call if there is no login. To pay per token with an API "
        "key instead, copy .env.example to .env and put the key there."
    )

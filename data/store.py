"""Where the price cache lives on disk, and how it is written and read.

The cache is two parquet files so that the sealed test period is physically
separate from everything else:

    prices.parquet        dates before TEST_START (train and validation)
    prices_test.parquet   dates from TEST_START onward (sealed)

Both hold a long table indexed by (date, ticker) with adjusted
open/high/low/close and volume. Every read of the sealed file is recorded in
``test_access_log.jsonl``.

A cache whose stock list changes over time (see data/sharadar.py) has one more
column, ``in_universe``: True on the days a ticker may be traded. A cache
without that column has a fixed list, and every row counts as tradable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from data.seal import TEST_START, require_unsealed

DATA_DIR_ENV_VAR = "QUANT_DATA_DIR"

PRICES_FILE = "prices.parquet"
TEST_PRICES_FILE = "prices_test.parquet"
META_FILE = "meta.json"
TEST_ACCESS_LOG = "test_access_log.jsonl"
EVALUATION_LOG = "evaluation_log.jsonl"  # written by referee.evaluate

COLUMNS = ["open", "high", "low", "close", "volume"]
# Present only in a cache with a changing stock list: whether the ticker is in
# the tradable universe on that day, decided from data up to the day before.
UNIVERSE_COLUMN = "in_universe"
INDEX_NAMES = ["date", "ticker"]
# Everything a cache folder holds. A cache from another source is moved aside
# whole, with its logs, before a new one is written (see ``set_aside``).
CACHE_FILES = (PRICES_FILE, TEST_PRICES_FILE, META_FILE, TEST_ACCESS_LOG, EVALUATION_LOG)


def data_dir() -> Path:
    """Cache directory: ``$QUANT_DATA_DIR`` if set, else ``data/cache`` in the repo."""
    override = os.environ.get(DATA_DIR_ENV_VAR)
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "cache"


def validate_frame(prices: pd.DataFrame) -> pd.DataFrame:
    """Check that a frame has the cache's shape and return it sorted."""
    if list(prices.index.names) != INDEX_NAMES:
        raise ValueError(f"index must be {INDEX_NAMES}, got {list(prices.index.names)}")
    missing = [c for c in COLUMNS if c not in prices.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if prices.index.has_duplicates:
        raise ValueError("duplicate (date, ticker) rows")
    columns = list(COLUMNS)
    if UNIVERSE_COLUMN in prices.columns:
        if prices[UNIVERSE_COLUMN].dtype != bool:
            raise ValueError(f"the {UNIVERSE_COLUMN} column must be True or False in every row")
        columns.append(UNIVERSE_COLUMN)
    return prices[columns].sort_index()


def _write_atomic(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp)
    os.replace(tmp, path)


def save_prices(prices: pd.DataFrame, directory: Path | None = None) -> None:
    """Write the cache, splitting the frame at ``TEST_START`` into the two files."""
    prices = validate_frame(prices)
    directory = data_dir() if directory is None else Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dates = prices.index.get_level_values("date")
    _write_atomic(prices[dates < TEST_START], directory / PRICES_FILE)
    _write_atomic(prices[dates >= TEST_START], directory / TEST_PRICES_FILE)


def read_meta(directory: Path | None = None) -> dict:
    """What ``meta.json`` says about the cache, or an empty dict if it is missing or unreadable."""
    path = (data_dir() if directory is None else Path(directory)) / META_FILE
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def set_aside(directory: Path, source: str, *, when_unknown: bool) -> Path | None:
    """Move a cache that came from another source out of the way, and say where it went.

    A download replaces the cache. Replacing prices from the same source is
    the point of a download; replacing a cache built from a different source
    would silently change what every later command runs on, and lose the log
    of evaluations made on the old data. So such a cache is moved, files and
    logs together, into a ``replaced_<time>`` folder inside ``directory``.

    ``source`` is the first word of the new cache's ``source`` in meta.json
    ("Yahoo", "Sharadar"). A cache with no readable meta.json is of unknown
    origin: it is moved when ``when_unknown`` is true and left in place to be
    overwritten otherwise. Returns the folder the files went to, or None if
    nothing was moved.
    """
    directory = Path(directory)
    if not (directory / PRICES_FILE).exists() and not (directory / TEST_PRICES_FILE).exists():
        return None
    current = str(read_meta(directory).get("source", ""))
    if current.startswith(source) or (not current and not when_unknown):
        return None
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d_%H%M%S")
    target = directory / f"replaced_{stamp}"
    target.mkdir(parents=True, exist_ok=False)
    for name in CACHE_FILES:
        if (directory / name).exists():
            os.replace(directory / name, target / name)
    return target


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Price cache not found at {path}. Run `python -m data.download` first."
        )
    return pd.read_parquet(path)


def read_open_prices() -> pd.DataFrame:
    """Read the train and validation file. Never touches the sealed file."""
    return _read(data_dir() / PRICES_FILE)


def read_sealed_prices(purpose: str = "read test-period prices") -> pd.DataFrame:
    """Read the sealed test-period file.

    Refuses unless the test period is unsealed, and appends a line to the
    access log every time the file is read.
    """
    require_unsealed(purpose)
    prices = _read(data_dir() / TEST_PRICES_FILE)
    entry = {
        "time_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "purpose": purpose,
    }
    with (data_dir() / TEST_ACCESS_LOG).open("a") as handle:
        handle.write(json.dumps(entry) + "\n")
    return prices

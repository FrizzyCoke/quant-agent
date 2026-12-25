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
without that column has a fixed list, and every row counts as tradable. It
may have a second one, ``dollar_volume``: how much of the stock is traded, in
dollars a day, as known at the last month end. The referee's trading costs
depend on it; without it every trade costs the same.

A cache may also hold company financials (see data/fundamentals.py), in two
more files that are split at the same date and sealed the same way:

    fundamentals.parquet        rows dated before TEST_START
    fundamentals_test.parquet   rows dated from TEST_START onward (sealed)

They have one row per row of the prices, with what was known of the company on
that day. The prices do not change when they are added, and nothing reads them
unless it asks for them.

The same goes for company events and insider trades (see data/events.py):

    events.parquet        rows dated before TEST_START
    events_test.parquet   rows dated from TEST_START onward (sealed)

and for the scores of company announcements (see data/announcements.py):

    announcements.parquet        rows dated before TEST_START
    announcements_test.parquet   rows dated from TEST_START onward (sealed)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from data.seal import PREDICTION_INPUTS, TEST_START, require_unsealed

DATA_DIR_ENV_VAR = "QUANT_DATA_DIR"

PRICES_FILE = "prices.parquet"
TEST_PRICES_FILE = "prices_test.parquet"
META_FILE = "meta.json"
TEST_ACCESS_LOG = "test_access_log.jsonl"
EVALUATION_LOG = "evaluation_log.jsonl"  # written by referee.evaluate
# Company financials, present only when they were built (data/fundamentals.py).
FUNDAMENTALS_FILE = "fundamentals.parquet"
TEST_FUNDAMENTALS_FILE = "fundamentals_test.parquet"
# Company events and insider trades, likewise (data/events.py).
EVENTS_FILE = "events.parquet"
TEST_EVENTS_FILE = "events_test.parquet"
# Scores of company announcements, likewise (data/announcements.py, built by
# `python -m data.edgar --build`).
ANNOUNCEMENTS_FILE = "announcements.parquet"
TEST_ANNOUNCEMENTS_FILE = "announcements_test.parquet"

COLUMNS = ["open", "high", "low", "close", "volume"]
# Present only in a cache with a changing stock list: whether the ticker is in
# the tradable universe on that day, decided from data up to the day before.
UNIVERSE_COLUMN = "in_universe"
# Present only in a cache built with it (data/sharadar.py): how much of the
# stock was traded, as the median dollars a day over the year before the last
# month end. The stock list is ranked on it and the referee's trading costs
# depend on it (referee/costs.py). Fixed for the month, from earlier data only.
DOLLAR_VOLUME_COLUMN = "dollar_volume"
# What meta.json says under "volume" when the cached volume goes with the
# cached prices: both carry later dividends and splits, in opposite directions,
# so that close * volume is the dollars traded that day. A cache with
# ``dollar_volume`` always says so (see ``volume_matches_prices``).
VOLUME_BASIS = "close x volume is the dollars traded"
INDEX_NAMES = ["date", "ticker"]
# Everything a cache folder holds. A cache from another source is moved aside
# whole, with its logs, before a new one is written (see ``set_aside``).
CACHE_FILES = (
    PRICES_FILE,
    TEST_PRICES_FILE,
    META_FILE,
    TEST_ACCESS_LOG,
    EVALUATION_LOG,
    FUNDAMENTALS_FILE,
    TEST_FUNDAMENTALS_FILE,
    EVENTS_FILE,
    TEST_EVENTS_FILE,
    ANNOUNCEMENTS_FILE,
    TEST_ANNOUNCEMENTS_FILE,
)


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
    if DOLLAR_VOLUME_COLUMN in prices.columns:
        volume = prices[DOLLAR_VOLUME_COLUMN]
        if not pd.api.types.is_float_dtype(volume.dtype) or (volume < 0).any():
            raise ValueError(
                f"the {DOLLAR_VOLUME_COLUMN} column must hold numbers that are not negative "
                "(missing where it is not known)"
            )
        columns.append(DOLLAR_VOLUME_COLUMN)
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


def _save_beside_prices(
    table: pd.DataFrame, directory: Path | None, files: tuple[str, str], what: str
) -> None:
    """Write a table that has one row per price row, split at ``TEST_START`` like the prices."""
    if list(table.index.names) != INDEX_NAMES:
        raise ValueError(f"index must be {INDEX_NAMES}, got {list(table.index.names)}")
    if table.index.has_duplicates:
        raise ValueError("duplicate (date, ticker) rows")
    not_numbers = [
        str(name) for name, kind in table.dtypes.items() if not pd.api.types.is_float_dtype(kind)
    ]
    if not_numbers or not len(table.columns):
        raise ValueError(f"every column of the {what} must be a float, got {not_numbers}")
    table = table.sort_index()
    directory = data_dir() if directory is None else Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dates = table.index.get_level_values("date")
    _write_atomic(table[dates < TEST_START], directory / files[0])
    _write_atomic(table[dates >= TEST_START], directory / files[1])


def _remove(directory: Path | None, files: tuple[str, str]) -> bool:
    directory = data_dir() if directory is None else Path(directory)
    found = False
    for name in files:
        if (directory / name).exists():
            (directory / name).unlink()
            found = True
    return found


def save_fundamentals(fundamentals: pd.DataFrame, directory: Path | None = None) -> None:
    """Write the financials next to the prices, split at ``TEST_START`` like them.

    ``fundamentals`` is indexed by (date, ticker) like the prices it was built
    for, and every column is a number.
    """
    _save_beside_prices(
        fundamentals, directory, (FUNDAMENTALS_FILE, TEST_FUNDAMENTALS_FILE), "financials"
    )


def has_fundamentals(directory: Path | None = None) -> bool:
    """Whether the cache holds company financials."""
    directory = data_dir() if directory is None else Path(directory)
    return (directory / FUNDAMENTALS_FILE).is_file()


def remove_fundamentals(directory: Path | None = None) -> bool:
    """Delete the financials of a cache, and say whether there were any.

    They are built for one set of prices, row for row. When the prices are
    rebuilt without them, the old ones must not stay behind.
    """
    return _remove(directory, (FUNDAMENTALS_FILE, TEST_FUNDAMENTALS_FILE))


def save_events(events: pd.DataFrame, directory: Path | None = None) -> None:
    """Write the company events next to the prices, split at ``TEST_START`` like them.

    ``events`` is indexed by (date, ticker) like the prices it was built for,
    and every column is a number.
    """
    _save_beside_prices(events, directory, (EVENTS_FILE, TEST_EVENTS_FILE), "company events")


def has_events(directory: Path | None = None) -> bool:
    """Whether the cache holds company events."""
    directory = data_dir() if directory is None else Path(directory)
    return (directory / EVENTS_FILE).is_file()


def remove_events(directory: Path | None = None) -> bool:
    """Delete the company events of a cache, and say whether there were any.

    Like the financials, they are built for one set of prices, row for row.
    """
    return _remove(directory, (EVENTS_FILE, TEST_EVENTS_FILE))


def has_dollar_volume(directory: Path | None = None) -> bool:
    """Whether the cached prices say how much each stock is traded (``dollar_volume``).

    Reads the names of the columns only, not the prices.
    """
    import pyarrow.parquet as parquet

    path = (data_dir() if directory is None else Path(directory)) / PRICES_FILE
    try:
        return DOLLAR_VOLUME_COLUMN in parquet.read_schema(path).names
    except (OSError, ValueError):  # no cache, or a file that is not a parquet table
        return False


def volume_matches_prices(directory: Path | None = None) -> bool:
    """Whether the cache says its volume goes with its prices (``VOLUME_BASIS``).

    A cache that has ``dollar_volume`` and does not say so is not to be used:
    its ``close * volume`` is not the dollars traded, and set against
    ``dollar_volume`` it shows which stocks paid dividends later.
    """
    return read_meta(directory).get("volume") == VOLUME_BASIS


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


def _read_fundamentals(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"No company financials at {path}. They are built from Sharadar's fundamentals "
            "table: `python -m data.sharadar --add-fundamentals`."
        )
    return pd.read_parquet(path)


def read_open_fundamentals() -> pd.DataFrame:
    """Read the financials of the train and validation periods. Never touches the sealed file."""
    return _read_fundamentals(data_dir() / FUNDAMENTALS_FILE)


def _read_sealed(path: Path, purpose: str, read) -> pd.DataFrame:
    """Read a sealed test-period file, under the same gate and log as the prices."""
    require_unsealed(purpose)
    table = read(path)
    entry = {
        "time_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "purpose": purpose,
    }
    with (data_dir() / TEST_ACCESS_LOG).open("a") as handle:
        handle.write(json.dumps(entry) + "\n")
    return table


def read_sealed_fundamentals(purpose: str = "read test-period financials") -> pd.DataFrame:
    """Read the sealed test-period financials, under the same gate and log as the prices."""
    return _read_sealed(data_dir() / TEST_FUNDAMENTALS_FILE, purpose, _read_fundamentals)


def _read_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"No company events at {path}. They are built from Sharadar's events and insiders "
            "tables: `python -m data.sharadar --add-events`."
        )
    return pd.read_parquet(path)


def read_open_events() -> pd.DataFrame:
    """Read the company events of train and validation. Never touches the sealed file."""
    return _read_events(data_dir() / EVENTS_FILE)


def read_sealed_events(purpose: str = "read test-period company events") -> pd.DataFrame:
    """Read the sealed test-period company events, under the same gate and log as the prices."""
    return _read_sealed(data_dir() / TEST_EVENTS_FILE, purpose, _read_events)


# --- scores of company announcements ------------------------------------------
_ANNOUNCEMENTS_FILES = (ANNOUNCEMENTS_FILE, TEST_ANNOUNCEMENTS_FILE)


def save_announcements(announcements: pd.DataFrame, directory: Path | None = None) -> None:
    """Write the announcement scores next to the prices, split at ``TEST_START`` like them.

    ``announcements`` is indexed by (date, ticker) like the prices it was
    built for, and every column is a number.
    """
    _save_beside_prices(announcements, directory, _ANNOUNCEMENTS_FILES, "announcement scores")


def has_announcements(directory: Path | None = None) -> bool:
    """Whether the cache holds scores of company announcements."""
    directory = data_dir() if directory is None else Path(directory)
    return (directory / ANNOUNCEMENTS_FILE).is_file()


def remove_announcements(directory: Path | None = None) -> bool:
    """Delete the announcement scores of a cache, and say whether there were any.

    Only the daily table goes. The texts and their scores stay in the archive
    (data/raw/edgar), and `python -m data.edgar --build` makes the table again
    for the prices that are in the cache then.
    """
    return _remove(directory, _ANNOUNCEMENTS_FILES)


def _read_announcements(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"No announcement scores at {path}. They are made in three steps: `python -m "
            "data.edgar`, `python -m agent.text_scoring`, `python -m data.edgar --build`."
        )
    return pd.read_parquet(path)


def read_open_announcements() -> pd.DataFrame:
    """Read the announcement scores of train and validation. Never touches the sealed file."""
    return _read_announcements(data_dir() / ANNOUNCEMENTS_FILE)


def read_sealed_announcements(purpose: str = "read test-period announcements") -> pd.DataFrame:
    """Read the sealed test-period announcement scores, under the prices' gate and log."""
    return _read_sealed(data_dir() / TEST_ANNOUNCEMENTS_FILE, purpose, _read_announcements)


# --- the sealed files as inputs for predictions ---------------------------------
def read_sealed_inputs(table: str = "prices") -> pd.DataFrame:
    """Read a sealed test-period file to make predictions from, with the seal in place.

    ``table`` is ``"prices"``, ``"fundamentals"``, ``"events"`` or
    ``"announcements"``. This is the second door described in data/seal.py.
    A model that is followed day by day needs the latest rows as inputs: to
    build today's features, and to be fitted again when its turn comes. It
    does not need to be scored on them, and whoever calls this must not use
    what it returns as an outcome to measure a prediction against. That is
    what ``read_sealed_prices`` and the unseal variable are for.

    Nothing is asked of the environment, and every read is appended to the
    access log with ``seal.PREDICTION_INPUTS`` and the table as its purpose,
    so the log shows each day on which the sealed files were opened this way.
    """
    readers = {
        "prices": (TEST_PRICES_FILE, _read),
        "fundamentals": (TEST_FUNDAMENTALS_FILE, _read_fundamentals),
        "events": (TEST_EVENTS_FILE, _read_events),
        "announcements": (TEST_ANNOUNCEMENTS_FILE, _read_announcements),
    }
    if table not in readers:
        raise ValueError(f"table must be one of {tuple(readers)}, got {table!r}")
    name, read = readers[table]
    frame = read(data_dir() / name)
    entry = {
        "time_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "purpose": f"{PREDICTION_INPUTS} ({table})",
    }
    with (data_dir() / TEST_ACCESS_LOG).open("a") as handle:
        handle.write(json.dumps(entry) + "\n")
    return frame

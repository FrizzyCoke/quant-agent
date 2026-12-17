"""Where the price cache lives on disk, and how it is written and read.

The cache is two parquet files so that the sealed test period is physically
separate from everything else:

    prices.parquet        dates before TEST_START (train and validation)
    prices_test.parquet   dates from TEST_START onward (sealed)

Both hold a long table indexed by (date, ticker) with adjusted
open/high/low/close and volume.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from data.seal import TEST_START

DATA_DIR_ENV_VAR = "QUANT_DATA_DIR"

PRICES_FILE = "prices.parquet"
TEST_PRICES_FILE = "prices_test.parquet"
META_FILE = "meta.json"

COLUMNS = ["open", "high", "low", "close", "volume"]
INDEX_NAMES = ["date", "ticker"]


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
    return prices[COLUMNS].sort_index()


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


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Price cache not found at {path}. Run `python -m data.download` first."
        )
    return pd.read_parquet(path)


def read_open_prices() -> pd.DataFrame:
    """Read the train and validation file. Never touches the sealed file."""
    return _read(data_dir() / PRICES_FILE)


def read_sealed_prices() -> pd.DataFrame:
    """Read the sealed test-period file. Callers must check the seal first."""
    return _read(data_dir() / TEST_PRICES_FILE)

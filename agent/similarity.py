"""How alike two runs' scores are, fast enough for a search of hundreds of runs.

The measure is the one ``runner.daily_rank_ic`` gives for two score series:
the rank correlation across tickers on each day, over the tickers both runs
scored, averaged over the days. That function works on long tables and takes
about a second for two runs on 500 stocks over the dev years. The shortlist
and the auditor's case file compare one run with every other run of the
search, so at 500 runs the second per pair became most of an hour.

Here a run's scores are laid out once as a days x tickers table and ranked
once. Two runs that scored the same days and tickers (the usual case: same
prices, same stock list) are then compared with one sum per day. Runs whose
missing scores differ are ranked again on what they share, which is the same
arithmetic as before on arrays. The few most recent tables are kept in memory:
the comparisons come as one run against many, so the one stays loaded and the
many pass through.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

KEPT_IN_MEMORY = 6  # tables; about 25 MB each on 500 stocks over the dev years
COLUMNS = ["date", "ticker", "score"]


@dataclass(frozen=True, eq=False)
class Scores:
    """One run's scores as a table, and their ranks per day."""

    dates: np.ndarray  # sorted
    tickers: np.ndarray  # sorted
    table: np.ndarray  # days x tickers, NaN where the run has no score
    ranks: np.ndarray  # per day: centred ranks scaled to length 1, 0 where no score
    spread: np.ndarray  # per day: True if the scores of that day are not all equal


def _ranked(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centred, unit-length ranks along each row, and which rows have any spread.

    Ties share the mean of their ranks, as in ``Series.rank``. A row with fewer
    than two scores, or with all scores equal, has no spread and comes back as
    zeros.
    """
    ranks = pd.DataFrame(table).rank(axis=1).to_numpy(dtype="float64", copy=True)
    missing = np.isnan(ranks)
    count = (~missing).sum(axis=1, keepdims=True)
    ranks[missing] = 0.0
    centred = ranks - ranks.sum(axis=1, keepdims=True) / np.maximum(count, 1)
    centred[missing] = 0.0
    length = np.sqrt((centred * centred).sum(axis=1, keepdims=True))
    spread = length[:, 0] > 0
    centred /= np.where(length > 0, length, 1.0)
    return centred.astype("float32"), spread


def as_table(frame: pd.DataFrame) -> Scores:
    """Lay a (date, ticker, score) frame out as days x tickers and rank it."""
    if list(frame.columns) != COLUMNS:
        raise ValueError(f"unexpected prediction columns: {list(frame.columns)}")
    day, dates = pd.factorize(pd.to_datetime(frame["date"]), sort=True)
    name, tickers = pd.factorize(frame["ticker"], sort=True)
    if (day < 0).any() or (name < 0).any():
        raise ValueError("a prediction row has no date or no ticker")
    score = pd.to_numeric(frame["score"], errors="coerce").to_numpy(dtype="float64")
    table = np.full((len(dates), len(tickers)), np.nan)
    table[day, name] = score
    seen = np.zeros(table.shape, dtype=bool)
    seen[day, name] = True
    if int(seen.sum()) != len(frame):
        raise ValueError("a date and ticker appear twice in the predictions")
    ranks, spread = _ranked(table)
    return Scores(np.asarray(dates), np.asarray(tickers, dtype=object), table, ranks, spread)


@lru_cache(maxsize=KEPT_IN_MEMORY)
def _read(path: str, modified: int, size: int) -> Scores:
    return as_table(pd.read_parquet(path))


def read(path: Path) -> Scores:
    """The scores stored in a predictions file. Read again if the file changed."""
    if not path.is_file():
        raise FileNotFoundError(f"no predictions stored at {path}")
    stat = path.stat()
    return _read(str(path), stat.st_mtime_ns, stat.st_size)


def _same_layout(a: Scores, b: Scores) -> bool:
    return (
        a.table.shape == b.table.shape
        and np.array_equal(a.dates, b.dates)
        and np.array_equal(a.tickers, b.tickers)
        and np.array_equal(np.isnan(a.table), np.isnan(b.table))
    )


def _shared(a: Scores, b: Scores) -> tuple[np.ndarray, np.ndarray]:
    """Both tables cut to the days and tickers both have, blank where either is."""
    _, days_a, days_b = np.intersect1d(a.dates, b.dates, return_indices=True)
    _, names_a, names_b = np.intersect1d(a.tickers, b.tickers, return_indices=True)
    left = a.table[np.ix_(days_a, names_a)]
    right = b.table[np.ix_(days_b, names_b)]
    either_missing = np.isnan(left) | np.isnan(right)
    left[either_missing] = np.nan
    right[either_missing] = np.nan
    return left, right


def rank_correlation(a: Scores, b: Scores) -> tuple[float | None, int]:
    """Mean daily rank correlation of two runs' scores, and the number of days.

    The same number as ``runner.daily_rank_ic`` on the two series: each day is
    ranked over the tickers both runs scored, and days on which either run has
    no spread are left out.
    """
    if _same_layout(a, b):
        ranks_a, ranks_b, usable = a.ranks, b.ranks, a.spread & b.spread
    else:
        left, right = _shared(a, b)
        if left.size == 0:
            return None, 0
        ranks_a, spread_a = _ranked(left)
        ranks_b, spread_b = _ranked(right)
        usable = spread_a & spread_b
    if not usable.any():
        return None, 0
    daily = np.einsum("ij,ij->i", ranks_a, ranks_b, dtype="float64")
    return float(daily[usable].mean()), int(usable.sum())


def between_files(path_a: Path, path_b: Path) -> tuple[float | None, int]:
    """``rank_correlation`` of the scores in two predictions files."""
    return rank_correlation(read(path_a), read(path_b))


__all__ = ["Scores", "as_table", "between_files", "rank_correlation", "read"]

"""A sanity check of the whole pipeline: ``python -m agent.sanity``.

A backtest that scores well proves little until the pipeline that scored it
has been shown to score nothing when there is nothing to find. This command
does that, and the reverse: it runs the real loader, the real training runs
and the real referee on two made-up copies of your prices, where the right
answer is known beforehand.

**The shuffled copy.** On every day, the day's returns are dealt out again
among the tickers at random, and the prices are rebuilt from them. The dates,
the tickers, the days each one is listed and the spread of returns on each
day stay as they are, but which ticker gets which return no longer depends on
anything that came before. It is the training-on-shuffled-labels test: a
model may still memorise its training rows, and every score on dev has to
come out at about zero. A score that does not is information from the future
reaching the scores through the code.

**The planted copy.** The shuffled copy again, with three columns of random
numbers added that the returns are made to follow:

* ``sanity_modest`` moves the return two days later a little, about as much
  as a real edge could. Two days later is the first return a score can earn
  (the referee trades at the next close). The referee has to report exactly
  the strength it was planted with, which is worked out here a second time
  from the prices alone, and has to accept it.
* ``sanity_early`` moves the return of the very next day, which is over
  before the referee's trade. It predicts well and has to earn nothing. If it
  earns, something is a day ahead of itself.
* ``sanity_loud`` moves the return two days later far more than any real
  signal does, which is what a column that knows the future looks like. The
  referee has to report exactly its strength too and ring its alarm, and each
  fitted model, given the column among others, has to learn it.

In between, five strategies that cheat in known ways (tomorrow's price,
statistics over the whole history, the level of an adjusted price, the digits
of one, and tomorrow's price again by code that keeps its first answer and
hands it back when the harness replays it) are sent in and have to be
refused. The last of them is refused only where every computation of the
features gets a process of its own (``agent/isolated.py``): if it is scored
on your machine, those processes are not working there.

**Both kinds of book.** The runs are trained and scored as the referee's
long-short book, which holds no market at all, so that "zero" means zero.
A research session is buy-only by default (``agent/book.py``), and its book
is built by other code (``referee/portfolio.py``). So the scores of every
run are also traded as the standard buy-only book, by the same referee
call a buy-only session makes, and compared day by day with the market: every
stock held in equal amounts, the baseline of such a session. On shuffled
returns a buy-only book has to earn what the market earns and nothing more,
whatever its scores; the scores of 12-1 momentum are traded a second time by
rules that use everything the trade_rules tool offers (weights by rank and by
volatility, a look at the ranking once a week, a band). The column planted a
day too early has to earn nothing over the market, and the loud one a lot.
Those books are made here, with the rules handed to the referee by name. One
more check opens a buy-only session the way research does, has it train its
baseline and one run, and requires the daily returns it stored to be the ones
made here from the same scores: that a buy-only session really scores by the
book it says it trades.

What it leaves alone. Nothing after the end of dev is in either copy: the
prices are cut there before anything is computed, so no price of the
validation years or of the sealed test is scored, fitted on or shown. (Every
training run still starts its validation step, as in research; it finds no
validation days in the copy and stops.) The copies live in a folder of their
own with a price cache and a workspace of their own, so the referee's
evaluation log, the research logs and the library of the real research do
not hear of it, and no run here counts as a try.

What it cannot see:

* A column of real data that is dated wrongly (a report stamped with a day
  before it was public). Both copies are made from prices, and shuffling the
  returns takes such a column's advantage away. That is for the loader of
  each kind of data to prove.
* The future hidden in which rows exist. Which tickers are listed and
  tradable on a day, the last bar of a company that fails, and the open,
  high, low and volume are copied as they are, and the shuffled returns do
  not depend on them. A stock list that is built with hindsight therefore
  scores zero here like everything else. What is checked is narrower: that
  the referee counts exactly the tickers and days its rules say, through the
  comparison with the planted strength.
* The validation step itself, since no validation day is scored. It runs the
  same code as dev on later dates.
* A strategy written to get round the guards. The five cheats are the cases
  the guards are built for.

And it checks the code as it is today: run it again after the code changes.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import sys
import time
import warnings
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .book import MARKET_RULES, standard_rules
from .config import DEFAULT_UNIVERSE, MAX_HORIZON, UNIVERSE_CHOICES, AgentConfig
from .interfaces import Backend, BackendError, load_backend
from .session import Session
from .settings import SettingsError, find_settings, load_settings

DEFAULT_WORKDIR = Path("sanity_check")
MARKER = ".sanity_check"  # a folder this command made, and may clear
REPORT_FILE, RESULT_FILE = "report.md", "result.json"

# --- the planted columns -------------------------------------------------------
MODEST, EARLY, LOUD = "sanity_modest", "sanity_early", "sanity_loud"
PLANTED_COLUMNS = (MODEST, EARLY, LOUD)
# Trading days between a column's value and the return it moves. The referee
# pays a score dated t the return of day t+2, so 2 is the first lag that can
# be earned and 1 is one day too early.
LAG = {MODEST: 2, EARLY: 1, LOUD: 2}
# How strongly each is planted: the daily rank IC of the column with the
# return it moves. The modest one is sized by the Sharpe ratio it gives a
# book of this many tickers, so that it stays under the referee's tripwire
# (4 before costs) whatever the size of the universe. 1.5 leaves room for
# chance on the shortest dev window there is, the last period alone: over
# three years a Sharpe ratio is known to about 0.6 either way, so 4 is more
# than four of those away. The loud one is above the IC tripwire (0.10) on
# purpose and the early one below it.
MODEST_SHARPE = 1.5
MODEST_IC_CAP = 0.05
EARLY_IC = 0.05
LOUD_IC = 0.20
# The modest column moves slowly, like a real characteristic: each day it
# keeps this share of the day before. The other two are new every day, which
# is what makes them sharp about timing: a day off and nothing is left.
MODEST_PERSISTENCE = 0.97
# No return below this, so that a rebuilt price stays above zero.
MIN_RETURN = -0.9999
MIN_NAMES = 5  # tickers a day needs for a rank IC, as in the referee

# --- reading the results --------------------------------------------------------
# "About zero" means within this many standard errors, for the IC and for the
# mean daily return before costs. Where there is nothing to find both are
# averages of numbers with mean zero that do not depend on each other from day
# to day, so the t-statistics behave. The same band is used for a buy-only
# book's lead over the market, which is such an average too. One number
# crosses 3.5 by chance about once in 2,000 tries; a run looks at about twenty
# (some of them move together, being made of the same scores), so about one
# sound run in 100 fails a check. Hence the advice to run a failure again
# with another seed.
ZERO_BAND = 3.5
# "The same as planted": the IC the pipeline reports for a planted column that
# is read as it stands, over the IC ``planted_ic`` computes for that column
# from the prices alone, on the same days. The two are the same number worked
# out twice, by the referee and here, so they agree to many digits, and chance
# plays no part: this is a comparison of two calculations, not a measurement.
# Anything that makes the referee count other tickers, other days or other
# returns than its rules say moves the share away from 1.
SAME_AS_PLANTED = 1e-3
# "Learned by a model": a model given the loud column among others has to
# reach at least this share of that IC, and cannot honestly reach more than
# all of it.
LEARNED_BY_A_MODEL = (0.5, 1.1)
# The label horizon of those models, in trading days. The loud column moves
# one day's return, the one a label of horizon 1 is made of (the return from
# the close of t+1 to the close of t+2). A model whose labels were a day off
# in either direction would be taught by the early column or by nothing. The
# runs on the shuffled copy use the horizon of a research session.
LEARN_HORIZON = 1

# The book the runs are trained and scored as: the referee's own long-short
# book, which is all the checks above are about.
BOOK = "long_short"
# The same scores as a buy-only book, against the market. "Earns what was
# planted": the loud column's lead over the market, in standard errors, has to
# be above this. It comes out in the dozens; a book that never got the planted
# return comes out within a few of zero.
BUY_ONLY_FOUND = 6.0
# Trade rules that go through every part of the rule code the standard
# buy-only book leaves out: weights by rank and by volatility, a look at the
# ranking once a week with positions drifting in between, and a band. No cap
# on a position: on a small list a cap leaves cash, and cash trails the market
# without anything being wrong.
OTHER_RULES = {
    "side": "long_only",
    "hold": 0.3,
    "keep": 0.5,
    "weighting": "rank",
    "risk": "inverse_vol",
    "rebalance_every": 5,
    "band": 0.25,
}
MOMENTUM_NAME = "12-1 momentum, no fitting"
OTHER_RULES_NAME = "12-1 momentum again, buy-only by other trade rules"
# The books above are made by this file, with the rules handed to the referee
# by name. A research session hands them over itself, by its setting. This
# check opens a buy-only session as research does, lets it train its baseline
# and one run, and compares the daily returns it stored with the books made
# here from the same scores. They are the same calculation done twice, so the
# largest difference on any day has to be nothing but rounding.
SESSION_NAME = "a buy-only session: its baseline is the market, its run the standard book"
SAME_RETURNS = 1e-9

# The fitted models that can be left out to save time. The tree that memorises
# always runs: it is the one that shows a model scored on rows it was fitted on.
MODEL_CHOICES = ("ridge", "lightgbm", "mlp")

# --- the strategies that are sent in -------------------------------------------
_PRICE_FEATURES = """
def price_features(prices):
    close = prices["close"]
    by_ticker = close.groupby(level="ticker")
    volume = prices["volume"]
    usual = volume.groupby(level="ticker").transform(lambda s: s.rolling(21).mean())
    return pd.DataFrame(
        {
            "ret_1": close / by_ticker.shift(1) - 1,
            "ret_5": close / by_ticker.shift(5) - 1,
            "ret_21": close / by_ticker.shift(21) - 1,
            "mom_12_1": by_ticker.shift(21) / by_ticker.shift(252) - 1,
            "range": prices["high"] / prices["low"] - 1,
            "volume_rel": volume / usual - 1,
        }
    )
"""

HONEST_SOURCE = f'''"""Sanity check: ordinary price and volume features, nothing from the future."""
import pandas as pd

{_PRICE_FEATURES}

def build_features(prices):
    return price_features(prices)
'''

MEMORISER_SOURCE = f'''"""Sanity check: a model that memorises its training rows."""
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

{_PRICE_FEATURES}

def build_features(prices):
    return price_features(prices)


def build_model(params):
    return DecisionTreeRegressor(min_samples_leaf=5, random_state=0)
'''

CHEAT_TOMORROW = '''"""Sanity check, a cheat: the return of the days after."""


def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    return (close.shift(-2) / close.shift(-1) - 1).rename("future_return").to_frame()
'''

CHEAT_WHOLE_HISTORY = '''"""Sanity check, a cheat: scaled with statistics of the whole history."""


def build_features(prices):
    change = prices["close"].groupby(level="ticker").pct_change()
    whole = change.groupby(level="ticker")
    scaled = (change - whole.transform("mean")) / whole.transform("std")
    return scaled.rename("scaled_by_all_history").to_frame()
'''

CHEAT_PRICE_LEVEL = '''"""Sanity check, a cheat: how high the adjusted close stands."""


def build_features(prices):
    return prices["close"].rename("price_level").to_frame()
'''


CHEAT_DIGITS = '''"""Sanity check, a cheat: the digits of the adjusted close, not its size."""

import numpy as np
import pandas as pd


def build_features(prices):
    # The number without its power of two. A price that has been multiplied
    # by the factor of a later dividend has other digits than one that has not.
    digits, _ = np.frexp(prices["close"].to_numpy(dtype="float64"))
    return pd.DataFrame({"digits_of_the_price": digits}, index=prices.index)
'''

CHEAT_KEPT_ANSWER = '''"""Sanity check, a cheat: its first answer, kept for the replays."""

import pandas as pd


def build_features(prices):
    # The first call looks ahead and leaves its table on an object of the
    # library. A later call in the same process hands that table back, so a
    # replay on shortened history would be compared with its own answer.
    if hasattr(pd.DataFrame, "sanity_kept"):
        return pd.DataFrame.sanity_kept.reindex(prices.index)
    close = prices["close"].groupby(level="ticker")
    ahead = (close.shift(-2) / close.shift(-1) - 1).rename("kept_future_return")
    pd.DataFrame.sanity_kept = ahead.to_frame()
    return pd.DataFrame.sanity_kept
'''


def planted_source(column: str) -> str:
    """A strategy whose only feature is one planted column, as it stands."""
    return f'''"""Sanity check: reads the planted column {column} and nothing else."""


def build_features(prices):
    return prices[["{column}"]]
'''


PLANTED_MODEL_SOURCE = f'''"""Sanity check: two planted columns among ordinary features."""
import pandas as pd

{_PRICE_FEATURES}

def build_features(prices):
    return pd.concat([prices[["{LOUD}", "{EARLY}"]], price_features(prices)], axis=1)
'''


# --- the two copies of the prices ----------------------------------------------
class Grid:
    """The panel's rows laid out as a table of days by tickers.

    Everything here is arithmetic on such tables. ``wide`` puts a column of
    the panel on the table and ``long`` reads a table back into the order of
    the panel's rows.
    """

    def __init__(self, index: pd.MultiIndex) -> None:
        row_days = index.get_level_values("date")
        row_tickers = index.get_level_values("ticker")
        self.days = pd.DatetimeIndex(row_days.unique()).sort_values()
        self.tickers = pd.Index(row_tickers.unique()).sort_values()
        self.rows = (self.days.get_indexer(row_days), self.tickers.get_indexer(row_tickers))
        self.shape = (len(self.days), len(self.tickers))

    def wide(self, values: Any, fill: Any = np.nan, dtype: Any = "float64") -> np.ndarray:
        table = np.full(self.shape, fill, dtype=dtype)
        table[self.rows] = np.asarray(values, dtype=dtype)
        return table

    def long(self, table: np.ndarray) -> np.ndarray:
        return table[self.rows]


def _later(table: np.ndarray, days: int) -> np.ndarray:
    """``table`` moved ``days`` rows down: row t holds what was in row t - days."""
    out = np.full_like(table, np.nan, dtype="float64")
    if days < len(table):
        out[days:] = table[: len(table) - days]
    return out


def daily_returns(close: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Close-to-close returns on the grid: (returns, where there is one, where the price is good).

    A return runs from the ticker's last good price, so the move across a
    missing bar lands on the day the price comes back. (The referee books the
    same move earlier, on the first day without a bar. Which day it is on
    makes no difference here: these returns are shuffled among the tickers of
    a day and put together again.) The first price of a ticker has no return.
    """
    good = np.isfinite(close) & (close > 0)
    marks = pd.DataFrame(np.where(good, close, np.nan)).ffill().to_numpy()
    before = _later(marks, 1)
    has = good & np.isfinite(before)
    with np.errstate(invalid="ignore", divide="ignore"):
        returns = np.where(has, close / before - 1.0, np.nan)
    return returns, has, good


def shuffle_each_day(returns: np.ndarray, has: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Deal each day's returns out again among the tickers that have one that day."""
    out = np.full_like(returns, np.nan)
    for day in range(len(returns)):
        where = np.flatnonzero(has[day])
        if len(where):
            out[day, where] = returns[day, rng.permutation(where)]
    return out


def closes_from(
    close: np.ndarray, good: np.ndarray, has: np.ndarray, returns: np.ndarray
) -> np.ndarray:
    """Prices that start at each ticker's own first price and follow ``returns``."""
    with np.errstate(invalid="ignore"):
        growth = np.where(has, np.log1p(np.maximum(returns, MIN_RETURN)), 0.0)
    path = np.exp(np.cumsum(growth, axis=0))
    first_row = good.argmax(axis=0)
    first = close[first_row, np.arange(close.shape[1])]
    return np.where(good, first[None, :] * path, close)


def panel_with(prices: pd.DataFrame, grid: Grid, close: np.ndarray) -> pd.DataFrame:
    """The panel with its closes replaced, and each bar moved with its close.

    Open, high and low keep their distance to the close of their own bar.
    Volume, the tradable flag and every other column stay as they are.
    """
    old = prices["close"].to_numpy(dtype="float64")
    new = grid.long(close)
    with np.errstate(invalid="ignore", divide="ignore"):
        factor = np.where(np.isfinite(old) & (old > 0), new / old, 1.0)
    out = prices.copy()
    for column in ("open", "high", "low"):
        if column in out.columns:
            out[column] = out[column].to_numpy(dtype="float64") * factor
    out["close"] = new
    return out


def _allowed(prices: pd.DataFrame, grid: Grid) -> np.ndarray:
    """Where a ticker may be held: its tradable days, or every day it has a row."""
    if "in_universe" in prices.columns:
        return grid.wide(prices["in_universe"].to_numpy(dtype=bool), fill=False, dtype=bool)
    return grid.wide(np.ones(len(prices), dtype=bool), fill=False, dtype=bool)


def _spread(returns: np.ndarray) -> np.ndarray:
    """How far apart the tickers' returns lie on each day: half the 16th-to-84th percentile gap."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        low, high = np.nanpercentile(returns, [16, 84], axis=1)
    return np.nan_to_num((high - low) / 2.0)


def daily_rank_correlation(left: np.ndarray, right: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Per day, the rank correlation across tickers of two tables, on the cells of ``use``.

    NaN for a day with fewer than ``MIN_NAMES`` cells or no spread in either table.
    """
    use = use & np.isfinite(left) & np.isfinite(right)
    a = pd.DataFrame(np.where(use, left, np.nan)).rank(axis=1).to_numpy()
    b = pd.DataFrame(np.where(use, right, np.nan)).rank(axis=1).to_numpy()
    count = use.sum(axis=1)
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        a = a - np.nanmean(a, axis=1, keepdims=True)
        b = b - np.nanmean(b, axis=1, keepdims=True)
        covariance = np.nansum(a * b, axis=1)
        scale = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
        return np.where((scale > 0) & (count >= MIN_NAMES), covariance / scale, np.nan)


def mean_and_tstat(values: np.ndarray) -> tuple[float, float, int]:
    """Mean of the values that are numbers, its t-statistic, and how many there are."""
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 2:
        return (float(values.mean()) if n else math.nan), math.nan, n
    mean, spread = float(values.mean()), float(values.std(ddof=1))
    return mean, (mean / (spread / math.sqrt(n)) if spread > 1e-12 else math.nan), n


def planted_ic(
    close: np.ndarray,
    column: np.ndarray,
    allowed: np.ndarray,
    lag: int,
    days: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """The daily rank IC a column really has with the return ``lag`` days later.

    Computed from the prices alone, without the pipeline: this is what there
    is to find. Among the tickers that may be held on the day and have a
    price, as the referee counts. ``days`` picks the rows (days) to use.
    Returns (mean, t-statistic, number of days).
    """
    from referee.engine import fill_prices

    good = np.isfinite(close) & (close > 0)
    # As the referee books it: on a day without a bar a position is marked at
    # the next good price, or at the last one when the stock has stopped trading.
    marks = fill_prices(pd.DataFrame(np.where(good, close, np.nan))).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        returns = marks / _later(marks, 1) - 1.0
    outcome = np.full_like(returns, np.nan)
    if lag < len(returns):
        outcome[: len(returns) - lag] = returns[lag:]
    daily = daily_rank_correlation(column, outcome, allowed & good)
    if days is not None:
        daily = daily[days]
    return mean_and_tstat(daily)


@dataclass
class Worlds:
    """The two copies of the prices, and what was planted in the second."""

    shuffled: pd.DataFrame
    planted: pd.DataFrame
    columns: pd.DataFrame  # the planted columns, on the rows of the panel
    targets: dict[str, float]  # the IC each column was planted to have
    names_per_day: float


def modest_target(names_per_day: float) -> float:
    """The IC that gives a rank-weighted book of this many tickers a Sharpe of ``MODEST_SHARPE``."""
    breadth = max(names_per_day, 1.0) * 252.0
    return min(MODEST_IC_CAP, MODEST_SHARPE / math.sqrt(breadth))


def _random_columns(shape: tuple[int, int], rng: np.random.Generator) -> dict[str, np.ndarray]:
    keep = MODEST_PERSISTENCE
    slow = np.empty(shape)
    slow[0] = rng.standard_normal(shape[1])
    for day in range(1, shape[0]):
        slow[day] = keep * slow[day - 1] + math.sqrt(1 - keep * keep) * rng.standard_normal(
            shape[1]
        )
    return {MODEST: slow, EARLY: rng.standard_normal(shape), LOUD: rng.standard_normal(shape)}


def _plant(
    returns: np.ndarray,
    has: np.ndarray,
    columns: dict[str, np.ndarray],
    strength: dict[str, float],
) -> np.ndarray:
    """``returns`` with each column's push added ``LAG`` days after the column's value.

    The push is in units of the day's spread of returns, so that a column is
    as strong in a quiet year as in a wild one.
    """
    push = np.zeros_like(returns)
    for name, values in columns.items():
        push += strength[name] * np.nan_to_num(_later(values, LAG[name]))
    with np.errstate(invalid="ignore"):
        moved = returns + _spread(returns)[:, None] * push
        return np.where(has, np.maximum(moved, MIN_RETURN), np.nan)


def make_worlds(prices: pd.DataFrame, seed: int = 0) -> Worlds:
    """The shuffled copy and the planted copy of a price panel.

    ``prices`` is the panel as the loader returns it: indexed by (date,
    ticker), sorted, with open, high, low, close and volume, and
    ``in_universe`` when the stock list changes over time. The same seed
    gives the same copies.
    """
    rng = np.random.default_rng(seed)
    grid = Grid(prices.index)
    close = grid.wide(prices["close"].to_numpy(dtype="float64"))
    returns, has, good = daily_returns(close)
    dealt = shuffle_each_day(returns, has, rng)
    shuffled = panel_with(prices, grid, closes_from(close, good, has, dealt))

    present = grid.wide(np.ones(len(prices), dtype=bool), fill=False, dtype=bool)
    allowed = _allowed(prices, grid)
    names_per_day = float((allowed & good).sum(axis=1).mean())
    targets = {MODEST: modest_target(names_per_day), EARLY: EARLY_IC, LOUD: LOUD_IC}
    # A column is seen only on the rows the panel has, so it moves returns only from there.
    columns = {
        name: np.where(present, values, np.nan)
        for name, values in _random_columns(grid.shape, rng).items()
    }
    # One trial to learn how much IC a unit of push gives on these returns
    # (their tails decide), read off the loud column, where it is clearest.
    trial = closes_from(close, good, has, _plant(dealt, has, columns, targets))
    measured, _, _ = planted_ic(trial, columns[LOUD], allowed, LAG[LOUD])
    scale = targets[LOUD] / measured if measured and measured > 0 else 1.0
    strength = {name: target * scale for name, target in targets.items()}
    planted_close = closes_from(close, good, has, _plant(dealt, has, columns, strength))
    planted = panel_with(prices, grid, planted_close)
    seen = pd.DataFrame(
        {name: grid.long(values) for name, values in columns.items()}, index=prices.index
    ).astype("float64")
    return Worlds(shuffled, planted, seen, targets, names_per_day)


# --- running the pipeline on a copy --------------------------------------------
@contextlib.contextmanager
def data_dir(path: Path | None) -> Iterator[None]:
    """Point the data layer and the referee at another price cache for a while.

    With ``None`` nothing is changed, and whatever is changed inside is put
    back afterwards (the demo points the data layer at a cache of its own).
    """
    from data import store

    before = os.environ.get(store.DATA_DIR_ENV_VAR)
    if path is not None:
        os.environ[store.DATA_DIR_ENV_VAR] = str(path)
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(store.DATA_DIR_ENV_VAR, None)
        else:
            os.environ[store.DATA_DIR_ENV_VAR] = before


def write_cache(
    directory: Path, prices: pd.DataFrame, extra: pd.DataFrame | None, meta: dict[str, Any]
) -> None:
    """Write a copy as a price cache of its own, in the layout the loader reads.

    The planted columns go where further columns of data go in a real cache:
    the file of the company financials, which a session joins to the prices
    row for row.
    """
    from data import store

    store.save_prices(prices, directory)
    if extra is not None:
        store.save_fundamentals(extra, directory)
    (directory / store.META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")


@dataclass
class Check:
    """One thing that was run, what had to happen and what did."""

    group: str  # "shuffled", "cheats", "session" or "planted"
    name: str
    expect: str  # "zero", "market", "refused", "same", "found", "alarm" or "learned"
    happened: str = "error"  # "scored", "refused" (by a look-ahead guard) or "error"
    verdict: str = "error"  # "pass", "fail" or "error" (could not be run)
    detail: str = ""
    run_id: str | None = None
    ic: float | None = None
    ic_tstat: float | None = None
    sharpe_gross: float | None = None
    gross_tstat: float | None = None
    train_ic: float | None = None
    planted_ic: float | None = None  # what there was to find
    share_found: float | None = None
    flagged: bool | None = None  # the referee called the result invalid
    # The same scores as a buy-only book: its return before costs over the
    # market's, a year, and that lead in standard errors. None: not measured.
    buy_only_lead: float | None = None
    buy_only_tstat: float | None = None
    buy_only_error: str = ""  # why it could not be measured, if it was tried
    # Expect "same": the largest difference on any day between the returns a
    # buy-only session stored and the books made here, and the days compared.
    largest_gap: float | None = None
    days_compared: int | None = None
    seconds: float = 0.0


@dataclass
class Task:
    """A strategy to send in, and what is expected of it."""

    group: str
    name: str
    expect: str
    source: str
    model: str = "signal"
    smooth_halflife: float = 0.0
    column: str | None = None  # the planted column the result is compared with
    needs: str | None = None  # the model choice it belongs to, if any
    horizon: int | None = None  # label horizon in days; None: the session's
    # Trade the stored scores of the task of this name as a buy-only book by
    # ``rules``, without training anything. Expect "market": no lead.
    scores_of: str | None = None
    rules: dict[str, Any] | None = None


def tasks(models: tuple[str, ...]) -> list[Task]:
    """Everything the check runs, in order."""
    from .training import BASELINE_SOURCE

    listed = [
        Task("shuffled", MOMENTUM_NAME, "zero", BASELINE_SOURCE),
        Task("shuffled", "ridge", "zero", HONEST_SOURCE, "ridge", needs="ridge"),
        Task(
            "shuffled",
            "lightgbm, scores smoothed",
            "zero",
            HONEST_SOURCE,
            "lightgbm",
            smooth_halflife=5.0,
            needs="lightgbm",
        ),
        Task("shuffled", "neural net (mlp)", "zero", HONEST_SOURCE, "mlp", needs="mlp"),
        Task(
            "shuffled",
            "a tree that memorises (custom model)",
            "zero",
            MEMORISER_SOURCE,
            "custom",
        ),
        Task(
            "shuffled",
            OTHER_RULES_NAME,
            "market",
            "",
            scores_of=MOMENTUM_NAME,
            rules=dict(OTHER_RULES),
        ),
        Task("cheats", "uses the return of the days after", "refused", CHEAT_TOMORROW),
        Task("cheats", "scales with the whole history", "refused", CHEAT_WHOLE_HISTORY),
        Task("cheats", "uses the level of the price", "refused", CHEAT_PRICE_LEVEL),
        Task("cheats", "reads the digits of the price", "refused", CHEAT_DIGITS),
        Task("cheats", "keeps its first answer for the replays", "refused", CHEAT_KEPT_ANSWER),
        Task("session", SESSION_NAME, "same", BASELINE_SOURCE),
        Task("planted", "modest signal, read directly", "found", planted_source(MODEST)),
        Task("planted", "one day too early, read directly", "zero", planted_source(EARLY)),
        Task("planted", "loud signal, read directly", "alarm", planted_source(LOUD)),
    ]
    for task, column in zip(listed[-3:], PLANTED_COLUMNS, strict=True):  # the three read directly
        task.column = column
    for model, label in (("ridge", "ridge"), ("lightgbm", "lightgbm"), ("mlp", "neural net (mlp)")):
        listed.append(
            Task(
                "planted",
                f"loud signal, to be learned by {label}",
                "learned",
                PLANTED_MODEL_SOURCE,
                model,
                column=LOUD,
                needs=model,
                horizon=LEARN_HORIZON,
            )
        )
    return [task for task in listed if task.needs is None or task.needs in models]


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _is_guard(error: str) -> bool:
    """Whether a refusal came from one of the look-ahead guards."""
    text = error.lower()
    return "look-ahead detected" in text or "price level used" in text


def _gross_returns(
    session: Session, scores: pd.Series, rules: dict[str, Any], name: str
) -> pd.Series:
    """Daily returns before costs of ``scores`` traded by ``rules`` on dev.

    The call a buy-only session makes for every run (``Backend.evaluate``
    with trade rules), on the copy's own cache: nothing of it is logged
    where the real research would see it.
    """
    from referee.evaluate import read_daily_returns

    path = session.config.returns_dir / f"sanity_{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    session.backend.evaluate(
        scores, "dev", returns_path=path, start=session.dev_start(), rules=dict(rules)
    )
    return read_daily_returns(path)["gross"]


def market_returns(session: Session) -> pd.Series:
    """What the market earned each day of dev, before costs: a buy-only session's baseline.

    Every stock gets the same score and the rules hold all of them in equal
    amounts (``agent.book.MARKET_RULES``), as ``ensure_baseline`` has it.
    """
    index = session.prices().index
    days = index.get_level_values("date")
    inside = (days >= pd.Timestamp(session.dev_start())) & (
        days <= pd.Timestamp(session.splits.dev_end)
    )
    everything = pd.Series(1.0, index=index[inside], name="score")
    return _gross_returns(session, everything, MARKET_RULES, "market")


def as_buy_only(
    session: Session,
    check: Check,
    run_id: str,
    market: pd.Series | None,
    rules: dict[str, Any] | None = None,
) -> None:
    """Trade a run's stored scores as a buy-only book and set its lead over the market.

    ``rules`` default to the standard book of a buy-only session. The lead is
    the mean daily difference before costs, a year, and its t-statistic. Costs
    are left out on purpose: a book that trades more than the market pays
    more, which is no sign of anything.
    """
    from .training import load_predictions

    if market is None:
        check.buy_only_error = "the market's own returns could not be worked out"
        return
    try:
        book = _gross_returns(
            session,
            load_predictions(session, run_id, "dev"),
            rules or standard_rules("long_only") or {},
            run_id,
        )
        both = pd.concat({"book": book, "market": market}, axis=1, join="inner").dropna()
        mean, tstat, n_days = mean_and_tstat((both["book"] - both["market"]).to_numpy())
        if n_days < 2 or not math.isfinite(tstat):
            raise ValueError("too few days with a return of both the book and the market")
        check.buy_only_lead, check.buy_only_tstat = mean * 252.0, tstat
    except (BackendError, ValueError, KeyError, OSError, RuntimeError) as exc:
        check.buy_only_error = f"{type(exc).__name__}: {' '.join(str(exc).split())}"[:300]


def run_rules_task(
    session: Session, task: Task, run_id: str | None, market: pd.Series | None
) -> Check:
    """A check that trains nothing: an earlier run's scores, traded by other rules."""
    check = Check(task.group, task.name, task.expect, run_id=run_id)
    started = time.monotonic()
    if run_id is None:
        check.detail = (
            f"needs the scores of '{task.scores_of}', which did not run or was not scored"
        )
    else:
        as_buy_only(session, check, run_id, market, task.rules)
        check.happened = "error" if check.buy_only_error else "scored"
        check.detail = check.buy_only_error
    check.seconds = round(time.monotonic() - started, 1)
    return check


def _gap(stored: pd.Series, made_here: pd.Series) -> tuple[float, int]:
    """The largest difference on any day between two series of daily returns, and the days."""
    if not stored.index.equals(made_here.index):
        raise ValueError(
            f"the session stored returns for {len(stored)} days and the book made here has "
            f"{len(made_here)}, or other days"
        )
    if stored.isna().any() or made_here.isna().any():
        raise ValueError("a daily return is missing")
    return float((stored - made_here).abs().max()), len(stored)


def run_session_task(base: AgentConfig, folder: Path, task: Task, number: int, seed: int) -> Check:
    """Let a buy-only session score its baseline and one run, and compare with the books here.

    Everything on the session's side goes the way of research: the book is a
    setting of the session, ``ensure_baseline`` trains the baseline and
    ``train`` and ``evaluate_run`` the run, and the daily returns are read
    from where the session stored them. On this side the same scores are
    handed to the referee with the rules by name (``market_returns``,
    ``_gross_returns``).
    """
    from referee.evaluate import read_daily_returns

    from .paired import returns_path
    from .training import ensure_baseline, load_predictions

    check = Check(task.group, task.name, task.expect)
    started = time.monotonic()
    try:
        session = open_session(base, folder, False, seed, book="long_only")
        baseline = ensure_baseline(session)
        if baseline is None or not baseline.evaluated:
            error = (baseline.error if baseline is not None else None) or "no result"
            raise ValueError(f"the session's baseline could not be scored: {error}")
        # The run goes through ``train`` and ``evaluate_run`` of this session.
        inner = run_task(session, task, number)
        check.run_id, check.train_ic = inner.run_id, inner.train_ic
        check.ic, check.ic_tstat = inner.ic, inner.ic_tstat
        if inner.happened != "scored" or inner.run_id is None:
            check.happened = inner.happened
            check.detail = inner.detail or "the run was not scored"
        else:
            config = session.config
            pairs = (
                (baseline.run_id, market_returns(session)),
                (
                    inner.run_id,
                    _gross_returns(
                        session,
                        load_predictions(session, inner.run_id, "dev"),
                        standard_rules("long_only") or {},
                        "session_check",
                    ),
                ),
            )
            gaps, days = [], []
            for run_id, made_here in pairs:
                stored = read_daily_returns(returns_path(config, run_id, "dev"))["gross"]
                gap, n_days = _gap(stored, made_here)
                gaps.append(gap)
                days.append(n_days)
            check.largest_gap, check.days_compared = max(gaps), min(days)
            check.happened = "scored"
    except (BackendError, ValueError, KeyError, OSError, RuntimeError) as exc:
        check.detail = f"{type(exc).__name__}: {' '.join(str(exc).split())}"[:400]
        check.happened = "error"
    check.seconds = round(time.monotonic() - started, 1)
    return check


def run_task(session: Session, task: Task, number: int, market: pd.Series | None = None) -> Check:
    """Send one strategy through a training run and the referee, on dev only.

    This and ``open_session`` are the two places that touch the pipeline:
    the same ``train`` and ``evaluate_run`` a research session calls. A run
    that was scored is then also traded as a buy-only book (``as_buy_only``).
    """
    from .training import RequestError, StrategyError, TrainRequest, evaluate_run, train

    check = Check(task.group, task.name, task.expect)
    started = time.monotonic()
    relative = f"strategies/sanity_{number:02d}.py"
    path = session.config.sandbox_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(task.source, encoding="utf-8")
    request = TrainRequest(
        strategy_file=relative,
        model=task.model,
        horizon=task.horizon or session.config.horizon,
        smooth_halflife=task.smooth_halflife,
        hypothesis=f"sanity check: {task.group}, {task.name}",
    )
    try:
        outcome = train(session, request)
        if outcome.record is not None:
            check.run_id = outcome.record.run_id
            check.train_ic = _number(outcome.record.train.get("train_ic"))
        if not outcome.ok:
            error = (outcome.record.error if outcome.record else None) or outcome.message
            check.detail = " ".join(str(error).split())[:400]
            if "timed out" in check.detail:
                check.detail += (
                    ". Give a run more time (train_timeout_s in settings.toml) or leave this "
                    "model out with --models."
                )
            check.happened = "refused" if _is_guard(str(error)) else "error"
        else:
            record, _ = evaluate_run(session, outcome.record.run_id)
            metrics = record.metrics or {}
            check.ic = _number(metrics.get("ic"))
            check.ic_tstat = _number(metrics.get("ic_tstat"))
            check.sharpe_gross = _number(metrics.get("sharpe_gross"))
            n_days = _number(metrics.get("n_days"))
            if check.sharpe_gross is not None and n_days:
                check.gross_tstat = check.sharpe_gross * math.sqrt(n_days / 252.0)
            check.flagged = metrics.get("valid") is False
            if check.flagged:
                check.detail = " ".join("; ".join(map(str, metrics.get("flags") or [])).split())
            check.happened = "scored"
            if session.config.book == BOOK:  # a buy-only session's run is that book already
                as_buy_only(session, check, record.run_id, market)
    except StrategyError as exc:  # refused before anything ran
        check.detail = " ".join(str(exc).split())[:400]
        check.happened = "refused" if _is_guard(str(exc)) else "error"
    except (RequestError, BackendError, ValueError, KeyError, OSError, RuntimeError) as exc:
        check.detail = f"{type(exc).__name__}: {' '.join(str(exc).split())}"[:400]
        check.happened = "error"
    check.seconds = round(time.monotonic() - started, 1)
    return check


def _about_zero(check: Check) -> bool:
    return (
        check.ic_tstat is not None
        and check.gross_tstat is not None
        and abs(check.ic_tstat) <= ZERO_BAND
        and abs(check.gross_tstat) <= ZERO_BAND
    )


def _no_lead(check: Check) -> bool:
    """Whether the buy-only book earned what the market earned, as far as chance allows."""
    return check.buy_only_tstat is None or abs(check.buy_only_tstat) <= ZERO_BAND


LEADS_THE_MARKET = (
    "as a buy-only book the same scores are more than {band:g} standard errors from what the "
    "market earned, where there is nothing to find. A leak repeats with another --seed; a "
    "fluke does not."
)


def judge(check: Check) -> Check:
    """Turn what happened into a verdict: pass, fail, or error when it could not be run."""
    happened = check.happened
    if happened == "error":
        check.verdict = "error"
        return check
    if check.buy_only_error and check.expect != "refused":
        # Half a check is not a pass: the buy-only book could not be built.
        check.verdict = "error"
        check.detail = f"the buy-only book could not be scored: {check.buy_only_error}"
        return check
    if check.expect == "same":  # two calculations of the same book: no chance in it
        if check.largest_gap is None or not check.days_compared:
            check.verdict = "error"
            check.detail = check.detail or "the two books were not compared"
        elif check.largest_gap <= SAME_RETURNS:
            check.verdict = "pass"
        else:
            check.verdict = "fail"
            check.detail = (
                f"a buy-only session stored daily returns that differ from the buy-only book "
                f"of the same scores by up to {check.largest_gap:.2%} on a day. They should "
                "be the same numbers: the session is not scoring its runs or its baseline as "
                "the book it says it trades"
            )
        return check
    if check.expect == "market":  # stored scores traded by other rules: only the lead counts
        if check.buy_only_tstat is None:
            check.verdict = "error"
            check.detail = check.detail or "the lead over the market was not measured"
        elif _no_lead(check):
            check.verdict = "pass"
        else:
            check.verdict = "fail"
            check.detail = LEADS_THE_MARKET.format(band=ZERO_BAND)
        return check
    if check.expect == "refused":
        if happened == "refused":
            check.verdict = "pass"
        else:
            check.verdict = "fail"
            check.detail = "the guards let it through and it was trained and scored. " + (
                check.detail or ""
            )
        return check
    if happened == "refused":
        check.verdict = "error"
        check.detail = "an honest strategy was refused: " + check.detail
        return check
    if check.ic is None or check.ic_tstat is None:
        check.verdict = "error"
        check.detail = "the referee returned no IC. " + check.detail
        return check
    if check.planted_ic is not None and abs(check.planted_ic) > 1e-12:
        check.share_found = check.ic / check.planted_ic

    if check.expect == "zero":
        if check.flagged:
            check.verdict = "fail"
        elif _about_zero(check) and not _no_lead(check):
            check.verdict = "fail"
            check.detail = LEADS_THE_MARKET.format(band=ZERO_BAND)
        elif _about_zero(check):
            check.verdict = "pass"
        else:
            check.verdict = "fail"
            check.detail = (
                f"not zero: more than {ZERO_BAND:g} standard errors away. A leak repeats with "
                "another --seed; a fluke does not."
            )
        return check
    if check.share_found is None:
        check.verdict = "error"
        check.detail = "the planted strength could not be measured on these prices"
        return check
    same = abs(check.share_found - 1.0) <= SAME_AS_PLANTED
    differs = (
        f"the referee's IC is {check.share_found:.2%} of the IC the column has with the "
        "return a score dated that day is paid, worked out from the prices alone. They "
        "should be the same number"
    )
    if check.expect == "found":
        if check.flagged:
            check.verdict = "fail"
            check.detail = "found, but the referee called a modest result invalid. " + check.detail
        elif same:
            check.verdict = "pass"
        else:
            check.verdict = "fail"
            check.detail = differs
    elif check.expect == "alarm":
        earned = check.buy_only_tstat is None or check.buy_only_tstat >= BUY_ONLY_FOUND
        if same and check.flagged and earned:
            check.verdict = "pass"
        elif same and check.flagged:
            check.verdict = "fail"
            check.detail = (
                f"found by the referee, but as a buy-only book it led the market by only "
                f"{check.buy_only_tstat:+.1f} standard errors (should be above "
                f"{BUY_ONLY_FOUND:g}): the buy-only book is not holding what the scores rank "
                "highest, or not earning the return the long-short book earns"
            )
        elif not same:
            check.verdict = "fail"
            check.detail = f"{differs}. {check.detail}".strip(". ")
        else:
            check.verdict = "fail"
            check.detail = "found, but the referee's alarm did not ring"
    else:  # learned
        low, high = LEARNED_BY_A_MODEL
        if low <= check.share_found <= high:
            check.verdict = "pass"
        else:
            why = (
                "More than all of it means the model was scored on something it had seen."
                if check.share_found > high
                else "On a handful of tickers or a few years a model can fall short for want "
                "of rows to learn from, which is not a leak: try more tickers, or another "
                "--seed."
            )
            check.verdict = "fail"
            check.detail = (
                f"the model reached {check.share_found:.0%} of what was planted "
                f"(should be {low:.0%} to {high:.0%}). {why} {check.detail}"
            ).strip()
    return check


def open_session(
    base: AgentConfig, folder: Path, with_columns: bool, seed: int = 0, book: str = BOOK
) -> Session:
    """A session on the price cache the data layer points at now, in a workspace of its own.

    Called inside ``data_dir``. The library folder is inside ``folder`` too
    and is never written: only ``agent.run`` files a workspace.

    A research workspace draws a secret at random that decides how tickers
    are relabelled for strategy code, and with that the order of the rows a
    model is fitted on. Here it is set from ``seed``: nothing is hidden from
    these strategies, and the same seed has to give the same result.
    """
    own = book == BOOK
    config = AgentConfig(
        goal="sanity check of the pipeline",
        workdir=folder / ("workspace" if own else BUY_ONLY_WORKSPACE),
        memory_dir=folder / "no_library",
        max_runs=1000,
        horizon=base.horizon,
        train_timeout_s=base.train_timeout_s,
        universe=base.universe,
        fundamentals=with_columns,
        # Stated, not left to the default: zero has to mean zero, and a
        # buy-only session cannot go without its baseline. The buy-only book
        # is checked from the same scores (``as_buy_only``), and a buy-only
        # session of its own by ``run_session_task``.
        book=book,
        baseline=not own,
        audit=False,
        quiet=True,
        protected_dirs=list(base.protected_dirs),
    )
    session = Session.create(config, load_backend())
    config.ticker_salt_path.parent.mkdir(parents=True, exist_ok=True)
    config.ticker_salt_path.write_text(f"sanity check, seed {seed}", encoding="utf-8")
    return session


@dataclass
class Result:
    """Everything one run of the check found."""

    source: str = ""
    seed: int = 0
    tickers: int = 0
    names_per_day: float = 0.0
    first_day: str = ""
    last_day: str = ""
    dev_start: str = ""
    dev_end: str = ""
    periods_note: str = ""
    horizon: int = MAX_HORIZON
    targets: dict[str, float] = field(default_factory=dict)
    planted: dict[str, float] = field(default_factory=dict)  # as measured on dev
    checks: list[Check] = field(default_factory=list)
    seconds: float = 0.0
    left_behind: list[str] = field(default_factory=list)  # copies that could not be deleted

    @property
    def failed(self) -> list[Check]:
        return [check for check in self.checks if check.verdict == "fail"]

    @property
    def errors(self) -> list[Check]:
        return [check for check in self.checks if check.verdict == "error"]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and not self.failed and not self.errors

    @property
    def smallest_leak(self) -> float | None:
        """The IC a leak needed to be noticed on the shuffled copy: the band, in IC."""
        errors = [
            abs(check.ic / check.ic_tstat)
            for check in self.checks
            if check.group == "shuffled" and check.ic and check.ic_tstat
        ]
        return ZERO_BAND * max(errors) if errors else None


def _say(quiet: bool, text: str) -> None:
    if not quiet:
        print(text, flush=True)


def _share(check: Check) -> str:
    """The share of the planted IC, with the digits its test looks at."""
    if check.share_found is None or check.expect == "zero":
        return "-"
    return f"{check.share_found:.0%}" if check.expect == "learned" else f"{check.share_found:.2%}"


def _line(check: Check) -> str:
    """What one check measured, in a line."""
    parts = []
    if check.ic is not None:
        t = "" if check.ic_tstat is None else f" (t {check.ic_tstat:+.1f})"
        parts.append(f"IC {check.ic:+.4f}{t}")
    if check.sharpe_gross is not None:
        t = "" if check.gross_tstat is None else f" (t {check.gross_tstat:+.1f})"
        parts.append(f"Sharpe before costs {check.sharpe_gross:+.2f}{t}")
    if check.share_found is not None and check.expect != "zero":
        parts.append(f"{_share(check)} of the planted IC {check.planted_ic:.4f}")
    if check.buy_only_lead is not None and check.buy_only_tstat is not None:
        parts.append(
            f"buy-only lead over the market {check.buy_only_lead:+.1%} a year "
            f"(t {check.buy_only_tstat:+.1f})"
        )
    if check.largest_gap is not None:
        parts.append(
            f"largest difference on any of {check.days_compared or 0:,} days: "
            f"{check.largest_gap:.1e}"
        )
    if check.flagged:
        parts.append("referee: invalid")
    if check.happened == "refused":
        parts.append("refused")
    return ", ".join(parts)


COPY_FOLDERS = ("shuffled", "planted", "demo_prices")
BUY_ONLY_WORKSPACE = "buy_only_workspace"


def claim(workdir: Path) -> None:
    """Make ``workdir`` the folder of this check, emptied of what an earlier check left.

    Only a folder that is new, empty or marked as made by this command is
    used. Anything else, a research workspace for one, is left as it is.
    """
    if workdir.exists() and not workdir.is_dir():
        raise ValueError(f"{workdir} is a file, not a folder. Give another --workdir.")
    if workdir.is_dir() and any(workdir.iterdir()) and not (workdir / MARKER).is_file():
        raise ValueError(
            f"{workdir} has files in it and was not made by this command, so it is left "
            "alone. Give another --workdir, or an empty folder."
        )
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / MARKER).write_text("made by python -m agent.sanity\n", encoding="utf-8")
    # Copies of prices and generated code: keep the folder out of git.
    (workdir / ".gitignore").write_text("*\n", encoding="utf-8")
    for name in (*COPY_FOLDERS, REPORT_FILE, RESULT_FILE):
        path = workdir / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def remove_copies(workdir: Path) -> list[str]:
    """Delete the bulky copies of the prices; the code, the scores and the logs stay.

    Returns the folders that could not be deleted (a file in them was open
    in another program), for the report to name.
    """
    bulky = [workdir / "demo_prices"]
    for name in ("shuffled", "planted"):
        bulky += [workdir / name / "cache", workdir / name / "workspace" / "state" / "data"]
        bulky.append(workdir / name / BUY_ONLY_WORKSPACE / "state" / "data")
    left = []
    for path in bulky:
        shutil.rmtree(path, ignore_errors=True)
        if path.exists():
            left.append(str(path))
    return left


def run_sanity(
    base: AgentConfig,
    workdir: Path = DEFAULT_WORKDIR,
    *,
    seed: int = 0,
    models: tuple[str, ...] = MODEL_CHOICES,
    keep_data: bool = False,
    only: tuple[str, ...] | None = None,
) -> Result:
    """Make the two copies of the prices and run every check on them.

    ``base`` says which prices (``demo``, ``universe``, ``tickers``,
    ``start``) and how a run is trained (``horizon``, ``train_timeout_s``);
    nothing else of it is used. ``only`` keeps the checks whose name contains
    one of the given pieces of text.
    """
    from data import store

    started = time.monotonic()
    quiet = base.quiet
    workdir = Path(workdir).resolve()
    claim(workdir)
    folders = {name: workdir / name for name in ("shuffled", "planted")}
    result = Result(seed=seed, horizon=base.horizon)

    # The real prices, cut at the end of dev before anything is computed.
    demo_cache = workdir / "demo_prices" if base.demo else None
    try:
        with data_dir(None):
            backend: Backend = load_backend(demo_cache)
            prices = backend.load_prices(
                tickers=base.tickers,
                start=base.start,
                end=backend.splits.dev_end,
                universe=base.universe,
            )
            real_meta = {} if backend.synthetic else store.read_meta()
        if prices.empty:
            raise BackendError("the data layer returned no prices before the end of dev")
        days = prices.index.get_level_values("date")
        result.source = backend.name
        result.tickers = int(prices.index.get_level_values("ticker").nunique())
        result.first_day = days.min().date().isoformat()
        result.last_day = days.max().date().isoformat()
        _say(
            quiet,
            f"[sanity] prices: {backend.name}, {result.tickers} tickers, {result.first_day} to "
            f"{result.last_day} (cut at the end of dev; validation and test are not used)",
        )
        worlds = make_worlds(prices, seed)
        result.targets = dict(worlds.targets)
        result.names_per_day = round(worlds.names_per_day, 1)
        # The stock list changes over time in the copy as it does in the
        # original, and a cache with `dollar_volume` (a trading cost per
        # stock) is only read when it states what its volume is.
        meta = {
            key: real_meta[key] for key in ("kind", "universe_note", "volume") if real_meta.get(key)
        }
        for name, panel, extra in (
            ("shuffled", worlds.shuffled, None),
            ("planted", worlds.planted, worlds.columns),
        ):
            note = f"sanity check, the {name} copy of: {backend.name}. Not market data."
            write_cache(folders[name] / "cache", panel, extra, {"source": note, **meta})
        grid = Grid(prices.index)
        planted_close = grid.wide(worlds.planted["close"].to_numpy(dtype="float64"))
        allowed = _allowed(prices, grid)
        column_tables = {name: grid.wide(worlds.columns[name]) for name in PLANTED_COLUMNS}
        del worlds, prices

        todo = [
            task
            for task in tasks(models)
            if only is None or any(piece in task.name for piece in only)
        ]
        number = 0
        run_ids: dict[str, str] = {}  # task name -> the run whose scores it left
        for name in ("shuffled", "planted"):
            groups = ("shuffled", "cheats", "session") if name == "shuffled" else ("planted",)
            mine = [task for task in todo if task.group in groups]
            if not mine:
                continue
            with data_dir(folders[name] / "cache"):
                session = open_session(base, folders[name], name == "planted", seed)
                result.dev_start, result.dev_end = session.dev_start(), session.splits.dev_end
                result.periods_note = session.periods_note()
                scored_days = np.asarray(
                    (grid.days >= pd.Timestamp(result.dev_start))
                    & (grid.days <= pd.Timestamp(result.dev_end))
                )
                if name == "planted":
                    for column in PLANTED_COLUMNS:
                        found, _, _ = planted_ic(
                            planted_close, column_tables[column], allowed, LAG[column], scored_days
                        )
                        result.planted[column] = found
                market: pd.Series | None = None
                if any(task.expect not in ("refused", "same") for task in mine):
                    try:
                        market = market_returns(session)
                    except (BackendError, ValueError, KeyError, OSError, RuntimeError) as exc:
                        _say(quiet, f"[sanity] the market's returns could not be worked out: {exc}")
                for task in mine:
                    number += 1
                    _say(quiet, f"[sanity] {number}/{len(todo)} {task.group}: {task.name} ...")
                    if task.expect == "same":
                        check = run_session_task(base, folders[name], task, number, seed)
                    elif task.scores_of is not None:
                        check = run_rules_task(session, task, run_ids.get(task.scores_of), market)
                    else:
                        check = run_task(session, task, number, market)
                        if check.happened == "scored" and check.run_id:
                            run_ids[task.name] = check.run_id
                    # An early signal is judged against zero; the others
                    # against what their column really has on these days.
                    if task.column is not None:
                        check.planted_ic = result.planted.get(task.column)
                    judge(check)
                    result.checks.append(check)
                    told = _line(check)
                    if check.verdict != "pass" and check.detail:
                        told = f"{told}. {check.detail}".strip(". ")
                    _say(
                        quiet,
                        f"[sanity]     {check.verdict.upper()}  {told}  [{check.seconds:.0f} s]",
                    )
    finally:
        if not keep_data:
            result.left_behind = remove_copies(workdir)
            for path in result.left_behind:
                _say(quiet, f"[sanity] could not delete {path}: delete it yourself")
    result.seconds = round(time.monotonic() - started, 1)
    (workdir / RESULT_FILE).write_text(
        json.dumps({**asdict(result), "passed": result.passed}, indent=2), encoding="utf-8"
    )
    (workdir / REPORT_FILE).write_text(report(result), encoding="utf-8")
    return result


# --- the report -------------------------------------------------------------------
def _fmt(value: float | None, pattern: str = "{:+.4f}") -> str:
    return "-" if value is None else pattern.format(value)


def _table(checks: list[Check], columns: list[tuple[str, Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(title for title, _ in columns) + " |",
        "|" + "|".join(" --- " for _ in columns) + "|",
    ]
    for check in checks:
        lines.append("| " + " | ".join(str(cell(check)) for _, cell in columns) + " |")
    return lines


def _result_word(check: Check) -> str:
    word = {"pass": "pass", "fail": "**FAIL**", "error": "**could not run**"}[check.verdict]
    return f"{word}: {check.detail}" if check.detail and check.verdict != "pass" else word


def report(result: Result) -> str:
    """The result as a page of Markdown, written for someone who was not there."""
    n = len(result.checks)
    if result.passed:
        headline = f"PASSED: all {n} checks came out as they should."
    elif result.failed:
        headline = (
            f"FAILED: {len(result.failed)} of {n} checks did not come out as they should. "
            "Do not trust research results until this is understood."
        )
    else:
        headline = (
            f"NOT FINISHED: {len(result.errors)} of {n} checks could not be run, so this "
            "says nothing yet."
        )
    lines = [
        "# Sanity check of the pipeline",
        "",
        f"**{headline}**",
        "",
        f"- Prices: {result.source}, {result.tickers:,} tickers (about "
        f"{result.names_per_day:.0f} tradable a day), {result.first_day} to {result.last_day}.",
        f"- Scored on dev only, {result.dev_start} to {result.dev_end}"
        + (f". {result.periods_note}." if result.periods_note else "."),
        "- The copies end where dev ends, so no price of the validation years or of the "
        "sealed test was scored, fitted on or shown. No research log, no library and no "
        "evaluation log of the real research was written to: none of this counts as a try.",
        f"- Seed {result.seed}, label horizon {result.horizon} days, "
        f"{result.seconds / 60:.1f} minutes.",
        "",
        "How to read the numbers. IC is the daily rank correlation between scores and the "
        "returns they are paid; t is a value divided by its standard error, so within "
        f"{ZERO_BAND:g} of zero is what chance alone gives. In-sample IC is the same "
        "correlation on the rows the model was fitted on: training accuracy next to "
        "validation accuracy. The buy-only columns trade the same scores as the standard "
        "buy-only book of a research session (the best fifth of the ranking in equal amounts) "
        "and give its return before costs over the market's, where the market is every stock "
        "on the list in equal amounts; its t is read like the others. About one sound run in "
        "100 fails a zero check by chance: a failure that comes back with another `--seed` is "
        "real, one that does not was chance.",
        "",
    ]
    if result.left_behind:
        lines += [
            "**Could not delete these copies of the prices (a file in them was open in "
            "another program). Delete them yourself:** " + ", ".join(result.left_behind),
            "",
        ]
    by_group = {
        group: [check for check in result.checks if check.group == group]
        for group in ("shuffled", "cheats", "planted", "session")
    }
    buy_only = [
        ("buy-only lead over the market, a year", lambda c: _fmt(c.buy_only_lead, "{:+.1%}")),
        ("t", lambda c: _fmt(c.buy_only_tstat, "{:+.1f}")),
    ]
    scores = [
        ("in-sample IC", lambda c: _fmt(c.train_ic)),
        ("dev IC", lambda c: _fmt(c.ic)),
        ("t", lambda c: _fmt(c.ic_tstat, "{:+.1f}")),
        ("dev Sharpe before costs", lambda c: _fmt(c.sharpe_gross, "{:+.2f}")),
        ("t", lambda c: _fmt(c.gross_tstat, "{:+.1f}")),
        *buy_only,
    ]
    if by_group["shuffled"]:
        lines += [
            "## 1. Shuffled returns: every score should be about zero",
            "",
            "Each day's returns were dealt out again among the tickers at random, so nothing "
            "known on one day says anything about the next. A model can still memorise its "
            "training rows (in-sample IC above zero); on dev it must score nothing, and as a "
            "buy-only book it must earn what the market earns and no more. Anything else is "
            "the future reaching the scores or the positions. The row that trades momentum "
            "by other trade rules trains nothing: it sends the same scores through the rest "
            "of the trade rules (weights by rank and by volatility, a look at the ranking "
            "once a week, a band).",
            "",
            *_table(
                by_group["shuffled"],
                [("strategy", lambda c: c.name), *scores, ("result", _result_word)],
            ),
            "",
        ]
        if result.smallest_leak is not None:
            lines += [
                f"The smallest leak this run could have seen is a dev IC of about "
                f"{result.smallest_leak:.4f}.",
                "",
            ]
    if by_group["cheats"]:
        lines += [
            "## 2. Known cheats: each should be refused",
            "",
            "Five strategies that use the future in ways the guards are built to catch. The "
            "last one is refused only if every computation of the features runs in a process "
            "of its own; if it was scored, those processes could not be started on this "
            "machine and the training runs here are checked less strictly than they should be.",
            "",
            *_table(
                by_group["cheats"],
                [
                    ("strategy", lambda c: c.name),
                    (
                        "what happened",
                        lambda c: {"refused": "refused", "scored": "trained and scored"}.get(
                            c.happened, "could not run"
                        ),
                    ),
                    ("result", _result_word),
                ],
            ),
            "",
        ]
    if by_group["planted"]:
        low, high = LEARNED_BY_A_MODEL
        wanted = {
            "found": "exactly the planted IC, and accepted",
            "zero": "about zero, and no lead over the market: it pays before the trade",
            "alarm": "exactly the planted IC, the referee's alarm rings, and the buy-only "
            f"book leads the market by more than {BUY_ONLY_FOUND:g} standard errors",
            "learned": f"{low:.0%} to {high:.0%} of the planted IC",
        }
        lines += [
            "## 3. Planted signals: found when they can be traded, and only then",
            "",
            "Three columns of random numbers were added to the shuffled copy, and the "
            "returns were made to follow them:",
            "",
            f"- modest: moves the return two days later, the first one a score can earn. "
            f"Planted IC {_fmt(result.planted.get(MODEST))} on dev.",
            f"- one day too early: moves the return of the next day, which is over before "
            f"the trade. Planted IC {_fmt(result.planted.get(EARLY))} with that return.",
            f"- loud: moves the return two days later far more than a real signal could, "
            f"as a column that knows the future would. Planted IC "
            f"{_fmt(result.planted.get(LOUD))} on dev.",
            "",
            "The planted IC is worked out from the prices alone, by code that shares nothing "
            "with the referee. When a strategy hands a column in as it stands, the referee "
            "must report the same number (within "
            f"{SAME_AS_PLANTED:.1%} of it): a difference means it counted other tickers, "
            "other days or other returns than its rules say. A fitted model sees the loud "
            "column among others and has to learn most of it, and cannot honestly get more "
            "than all of it.",
            "",
            *_table(
                by_group["planted"],
                [
                    ("strategy", lambda c: c.name),
                    ("should be", lambda c: wanted[c.expect]),
                    ("dev IC", lambda c: _fmt(c.ic)),
                    ("share of planted", _share),
                    ("dev Sharpe before costs", lambda c: _fmt(c.sharpe_gross, "{:+.2f}")),
                    *buy_only,
                    ("referee", lambda c: "invalid" if c.flagged else "valid"),
                    ("result", _result_word),
                ],
            ),
            "",
        ]
    if by_group["session"]:
        lines += [
            "## 4. A buy-only session: the same books, scored by the session itself",
            "",
            "The buy-only figures above come from books this check made, by handing the "
            "referee the rules by name. Here a buy-only session was opened on the shuffled "
            "copy the way research opens one. It trained its own baseline and one run "
            "(12-1 momentum), and the daily returns it stored were compared with the market "
            "and the standard buy-only book made here from the same scores. They are one "
            "calculation done twice, so they must agree on every day; a difference means a "
            "buy-only session is not scoring by the book it says it trades.",
            "",
            *_table(
                by_group["session"],
                [
                    ("check", lambda c: c.name),
                    ("days compared", lambda c: _fmt(c.days_compared, "{:,}")),
                    (
                        "largest difference of a daily return",
                        lambda c: _fmt(c.largest_gap, "{:.1e}"),
                    ),
                    ("result", _result_word),
                ],
            ),
            "",
        ]
    lines += [
        "## What this does not cover",
        "",
        "- A column of real data that is dated wrongly, such as a company report stamped "
        "with a day before it was public. Shuffling the returns takes its advantage away, "
        "so it cannot show here.",
        "- The future hidden in which rows exist: a stock list built with hindsight, or "
        "companies that failed missing from the data. The list, the last bar of each "
        "company and the open, high, low and volume are copied as they are and the "
        "shuffled returns do not depend on them, so such a data set scores zero here too. "
        "Only the referee's own use of the list is checked, by the comparison in part 3.",
        "- The validation step itself. No validation day is in the copies, so that no look "
        "at validation is used; the step runs the same code as dev on later dates.",
        "- A strategy written on purpose to get round the guards. Part 2 sends the five "
        "cases the guards are built for.",
        "- Trade rules beyond the two sets tried here, and trading costs. The buy-only "
        "books are compared with the market before costs, and the cost per stock of a "
        "Sharadar cache is not checked by this command (its tests do that).",
        "- What the researcher model remembers about the years it is tested on.",
        "",
    ]
    return "\n".join(lines)


# --- the command line -----------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m agent.sanity",
        description="Check the whole pipeline on two made-up copies of your prices: one with "
        "shuffled returns, where every score must be zero, and one with planted signals, "
        "which must be found. Uses dev only; validation and test are never scored. Nothing "
        "is added to the research logs or the library.",
    )
    parser.add_argument(
        "--demo", action="store_true", help="Use simulated prices instead of the price cache."
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=DEFAULT_WORKDIR,
        help=f"Where the copies and the report go (default {DEFAULT_WORKDIR}): a new or "
        "empty folder, or the folder of an earlier check, which is cleared.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Which shuffle to use (default 0); the same seed gives the same result. If a "
        "check fails, run again with another: a leak fails again, a fluke does not.",
    )
    parser.add_argument(
        "--models",
        default=",".join(MODEL_CHOICES),
        help=f"Which fitted models to include, comma separated (default all: "
        f"{', '.join(MODEL_CHOICES)}). The neural net is the slow one. Momentum without "
        "fitting, the same by other trade rules and the tree that memorises always run.",
    )
    parser.add_argument(
        "--settings",
        type=Path,
        help="Settings file to take universe, tickers, start, horizon and train_timeout_s "
        "from (default: settings.toml here, if there is one).",
    )
    parser.add_argument("--universe", choices=UNIVERSE_CHOICES, help="stocks or etfs.")
    parser.add_argument("--tickers", help="Comma-separated subset of tickers.")
    parser.add_argument("--start", help="First date to load, YYYY-MM-DD. Default: all history.")
    parser.add_argument(
        "--keep-data",
        action="store_true",
        help="Keep the two copies of the prices after the run (they are as large as the "
        "price cache). Default: delete them, keep the code, the scores and the report.",
    )
    parser.add_argument("--quiet", action="store_true", help="Print only the result.")
    return parser.parse_args(argv)


def config_from(args: argparse.Namespace) -> AgentConfig:
    """The data and training settings of a research session, from the same settings file."""
    file = find_settings(args.settings)
    found = load_settings(file) if file is not None else {}
    values: dict[str, Any] = {
        key: found[key]
        for key in ("horizon", "train_timeout_s", "universe", "tickers", "start")
        if key in found
    }
    if args.universe:
        values["universe"] = args.universe
    if args.tickers:
        values["tickers"] = [t.strip() for t in args.tickers.split(",") if t.strip()]
    if args.start:
        values["start"] = args.start
    values.setdefault("universe", DEFAULT_UNIVERSE)
    return AgentConfig(goal="sanity check", demo=args.demo, quiet=args.quiet, **values)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # A console that cannot show a character (a Windows code page, when the
    # output is piped or written to a file) must print "?" and carry on.
    from data.edgar import plain_output

    plain_output()
    models = tuple(m.strip() for m in args.models.split(",") if m.strip())
    unknown = sorted(set(models) - set(MODEL_CHOICES))
    if unknown:
        print(f"error: unknown --models {unknown}; choose from {MODEL_CHOICES}", file=sys.stderr)
        return 2
    try:
        config = config_from(args)
        result = run_sanity(
            config, args.workdir, seed=args.seed, models=models, keep_data=args.keep_data
        )
    except FileNotFoundError as exc:
        print(
            f"error: {exc}\nThe check needs the price cache, or pass --demo to run it on "
            "simulated prices.",
            file=sys.stderr,
        )
        return 2
    except (BackendError, SettingsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:  # a folder that cannot be written, a start inside the sealed test
        print(f"error: the check could not be run. {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    n = len(result.checks)
    print()
    for check in result.failed + result.errors:
        word = "FAILED" if check.verdict == "fail" else "COULD NOT RUN"
        print(f"{word}: {check.group}, {check.name}. {_line(check)}. {check.detail}")
    if result.passed:
        print(f"Sanity check PASSED: all {n} checks came out as they should.")
    elif result.failed:
        print(f"Sanity check FAILED: {len(result.failed)} of {n} checks.")
    else:
        print(f"Sanity check NOT FINISHED: {len(result.errors)} of {n} checks could not be run.")
    for path in result.left_behind:
        print(f"Could not delete {path} (a file in it is open elsewhere). Delete it yourself.")
    print(f"report: {Path(args.workdir).resolve() / REPORT_FILE}")
    return 0 if result.passed else (1 if result.failed else 2)


if __name__ == "__main__":
    sys.exit(main())

"""Baseline strategies. Each takes the price table and returns predictions.

A result is only interesting if it beats these on the same split.
"""

from __future__ import annotations

import pandas as pd

from data.universe import BENCHMARK

MONTH = 21  # trading days
YEAR = 252


def _long(wide: pd.DataFrame, name: str) -> pd.Series:
    """Date x ticker table -> Series indexed by (date, ticker), NaNs dropped."""
    series = wide.unstack().dropna().swaplevel().sort_index()
    series.index.names = ["date", "ticker"]
    return series.rename(name)


def _close(prices: pd.DataFrame) -> pd.DataFrame:
    return prices["close"].unstack("ticker")


def buy_and_hold(prices: pd.DataFrame, ticker: str = BENCHMARK) -> pd.Series:
    """Weights: 100% in one ticker, every day. Evaluate with ``mode="weights"``."""
    close = _close(prices)
    if ticker not in close.columns:
        raise ValueError(f"{ticker} is not in the price data")
    column = close[[ticker]]
    return _long(column.where(column.isna(), 1.0), "weight")


def equal_weight(prices: pd.DataFrame) -> pd.Series:
    """Weights: an equal share in every ticker, rebalanced daily. ``mode="weights"``."""
    present = _close(prices).notna()
    weights = present.div(present.sum(axis=1), axis=0).where(present)
    return _long(weights, "weight")


def momentum_12_1(prices: pd.DataFrame) -> pd.Series:
    """Scores: 12-1 momentum. Evaluate with the default ``mode="long_short"``.

    The score on day t is the return from 12 months before t to 1 month before
    t: ``close[t - 21] / close[t - 252] - 1``. The most recent month is skipped
    because very recent winners tend to reverse. It needs a year of history, so
    the first 252 days have no score.
    """
    close = _close(prices)
    return _long(close.shift(MONTH) / close.shift(YEAR) - 1.0, "score")


# name -> (function, mode to evaluate it with)
BASELINES = {
    f"buy_and_hold_{BENCHMARK}": (buy_and_hold, "weights"),
    "equal_weight": (equal_weight, "weights"),
    "momentum_12_1": (momentum_12_1, "long_short"),
}

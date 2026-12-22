"""Load cached prices. This is the only way research code should read prices."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data import store
from data.seal import TEST_START


def load_prices(tickers=None, start=None, end=None, *, include_test: bool = False) -> pd.DataFrame:
    """Return daily adjusted prices as a long table indexed by (date, ticker).

    Columns are ``open``, ``high``, ``low``, ``close`` (all adjusted for splits
    and dividends) and ``volume``. Rows are sorted by date, then ticker.

    A cache whose stock list changes over time (built by ``data.sharadar``)
    has one more column, ``in_universe``: True on the days the ticker is in
    the tradable universe. A ticker's rows begin on the day it first came
    into view, which is decided from data before that day, and they include
    days on which it may not be traded. Use ``tradable`` to get the flag as a
    table.

    Parameters
    ----------
    tickers : list of str, optional
        Subset of the universe. Default: every cached ticker.
    start, end : date-like, optional
        Inclusive date bounds.
    include_test : bool
        The test period (``TEST_START`` onward) is sealed. By default it is
        never read, and ``end=None`` means "up to the last pre-test day".
        Asking for it, either with ``include_test=True`` or with a ``start``
        or ``end`` on or after ``TEST_START``, raises ``SealedTestError``
        unless the human owner has unsealed it.
    """
    start = None if start is None else pd.Timestamp(start)
    end = None if end is None else pd.Timestamp(end)
    if start is not None and end is not None and start > end:
        raise ValueError(f"start ({start.date()}) is after end ({end.date()})")

    reaches_test = any(bound is not None and bound >= TEST_START for bound in (start, end))
    if include_test or reaches_test:
        sealed = store.read_sealed_prices("load test-period prices")  # refuses while sealed
        prices = pd.concat([store.read_open_prices(), sealed])
    else:
        prices = store.read_open_prices()
    prices = prices.sort_index()

    if tickers is not None:
        tickers = [tickers] if isinstance(tickers, str) else list(tickers)
        available = prices.index.get_level_values("ticker")
        unknown = sorted(set(tickers) - set(available))
        if unknown:
            raise ValueError(f"tickers not in the cache: {unknown}")
        prices = prices[available.isin(tickers)]

    dates = prices.index.get_level_values("date")
    keep = np.ones(len(prices), dtype=bool)
    if start is not None:
        keep &= dates >= start
    if end is not None:
        keep &= dates <= end
    return prices[keep]


def tradable(prices: pd.DataFrame) -> pd.DataFrame | None:
    """Which tickers may be traded on which days: a date x ticker table of True and False.

    None for a cache with a fixed stock list, where every row is tradable. In
    the table, a day on which a ticker has no row is False.
    """
    if store.UNIVERSE_COLUMN not in prices.columns:
        return None
    return prices[store.UNIVERSE_COLUMN].astype(bool).unstack("ticker", fill_value=False)

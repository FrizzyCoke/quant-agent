"""Load cached prices, and the financials, events and announcement scores a cache may hold.

This is the only way research code should read any of them.
"""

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

    Such a cache may also have a ``dollar_volume`` column: the median dollars
    of the stock traded per day over the year before the last month end. It
    is the number the stock list is ranked on, it is fixed for the month and
    it uses only earlier data. It is missing only in a month after the stock
    was suspended or hardly traded (a stock that is too new to be ranked has
    no rows yet). The referee's trading costs depend on it
    (referee/costs.py). In such a cache close x volume is the dollars traded
    on the day: volume is adjusted by the inverse of the price adjustment.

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
    return _select(
        store.read_open_prices,
        lambda: store.read_sealed_prices("load test-period prices"),
        tickers,
        start,
        end,
        include_test,
    )


def load_fundamentals(
    tickers=None, start=None, end=None, *, include_test: bool = False
) -> pd.DataFrame:
    """Return company financials as they were known on each day, indexed by (date, ticker).

    One row per row of ``load_prices``, with the columns described in
    ``data.fundamentals.COLUMNS``. A row dated t holds only what had been
    filed before t, as first reported, so it can be used like a price of
    that day. The arguments, and the seal on the test period, are those of
    ``load_prices``. Raises ``FileNotFoundError`` when the cache has no
    financials.
    """
    return _select(
        store.read_open_fundamentals,
        lambda: store.read_sealed_fundamentals("load test-period financials"),
        tickers,
        start,
        end,
        include_test,
    )


def load_events(tickers=None, start=None, end=None, *, include_test: bool = False) -> pd.DataFrame:
    """Return company events and insider trades as known on each day, indexed by (date, ticker).

    One row per row of ``load_prices``, with the columns described in
    ``data.events.COLUMNS``. A row dated t counts only filings made before
    t, so it can be used like a price of that day. The arguments, and the
    seal on the test period, are those of ``load_prices``. Raises
    ``FileNotFoundError`` when the cache has no company events.
    """
    return _select(
        store.read_open_events,
        lambda: store.read_sealed_events("load test-period company events"),
        tickers,
        start,
        end,
        include_test,
    )


def load_announcements(
    tickers=None, start=None, end=None, *, include_test: bool = False
) -> pd.DataFrame:
    """Return the scores of company announcements known on each day, indexed by (date, ticker).

    One row per row of ``load_prices``, with the columns of
    ``data.announcements.COLUMNS`` for the kinds that were scored. A row
    dated t knows only of announcements filed with the SEC before t. The
    scores were made by a language model that may know what happened later:
    read ``data.announcements`` on what that means for a backtest. The
    arguments, and the seal on the test period, are those of ``load_prices``.
    Raises ``FileNotFoundError`` when the cache has no announcement scores.
    """
    return _select(
        store.read_open_announcements,
        lambda: store.read_sealed_announcements("load test-period announcements"),
        tickers,
        start,
        end,
        include_test,
    )


# The tables ``load_recent`` can read, with the function that reads the open part of each.
_OPEN_READERS = {
    "prices": store.read_open_prices,
    "fundamentals": store.read_open_fundamentals,
    "events": store.read_open_events,
    "announcements": store.read_open_announcements,
}
RECENT_TABLES = tuple(_OPEN_READERS)


def load_recent(table: str = "prices", tickers=None, start=None) -> pd.DataFrame:
    """A cached table up to its latest day, test period included, as inputs for predictions.

    ``table`` is one of ``RECENT_TABLES``; the result has the shape the
    table's own loader returns (``load_prices`` and so on), and runs from
    ``start`` to the last day in the cache.

    This is not a way to score anything. It exists for one use: a model that
    is followed day by day (``agent/predict.py``) must see the latest prices
    to say what it would hold next, and they lie in the sealed test period.
    The rows of that period are read through ``store.read_sealed_inputs``,
    which leaves the seal in place and writes every read to the access log.
    Research code uses ``load_prices``, which never returns them.
    """
    if table not in _OPEN_READERS:
        raise ValueError(f"table must be one of {RECENT_TABLES}, got {table!r}")
    return _select(
        _OPEN_READERS[table], lambda: store.read_sealed_inputs(table), tickers, start, None, True
    )


def with_fundamentals(prices: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
    """The prices with the financials as further columns, row for row.

    The financials are built for one set of prices. If a row of ``prices``
    has no row in ``fundamentals``, the two do not belong together and a
    ``ValueError`` says so: joining them anyway would fill the gap with
    missing values and hide that the financials are stale.
    """
    clash = sorted(set(prices.columns) & set(fundamentals.columns))
    if clash:
        raise ValueError(f"the financials repeat columns of the prices: {clash}")
    if not prices.index.isin(fundamentals.index).all():
        raise ValueError(
            "the company financials in the cache were built for other prices than the ones "
            "in it now. Build them again: `python -m data.sharadar --add-fundamentals "
            "--skip-download`."
        )
    return prices.join(fundamentals.reindex(prices.index))


def _select(read_open, read_sealed, tickers, start, end, include_test: bool) -> pd.DataFrame:
    """Rows of a cached (date, ticker) table, with the test period behind its seal."""
    start = None if start is None else pd.Timestamp(start)
    end = None if end is None else pd.Timestamp(end)
    if start is not None and end is not None and start > end:
        raise ValueError(f"start ({start.date()}) is after end ({end.date()})")

    reaches_test = any(bound is not None and bound >= TEST_START for bound in (start, end))
    if include_test or reaches_test:
        sealed = read_sealed()  # refuses while sealed
        table = pd.concat([read_open(), sealed])
    else:
        table = read_open()
    table = table.sort_index()

    if tickers is not None:
        tickers = [tickers] if isinstance(tickers, str) else list(tickers)
        available = table.index.get_level_values("ticker")
        unknown = sorted(set(tickers) - set(available))
        if unknown:
            raise ValueError(f"tickers not in the cache: {unknown}")
        table = table[available.isin(tickers)]

    dates = table.index.get_level_values("date")
    keep = np.ones(len(table), dtype=bool)
    if start is not None:
        keep &= dates >= start
    if end is not None:
        keep &= dates <= end
    return table[keep]


def tradable(prices: pd.DataFrame) -> pd.DataFrame | None:
    """Which tickers may be traded on which days: a date x ticker table of True and False.

    None for a cache with a fixed stock list, where every row is tradable. In
    the table, a day on which a ticker has no row is False.
    """
    if store.UNIVERSE_COLUMN not in prices.columns:
        return None
    return prices[store.UNIVERSE_COLUMN].astype(bool).unstack("ticker", fill_value=False)

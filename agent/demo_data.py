"""Simulated prices, and simulated company reports, for ``--demo`` and for the tests.

The demo writes these into a price cache of its own and runs the real loader
and the real referee on it, so everything except the data is the real thing.
The numbers mean nothing about real markets: returns are random, with a weak
momentum effect planted so that there is something to find.

The company reports are made up too, and go through the real code that
decides which report is known on which day (``data.fundamentals``). A
company's profit follows the same slow drift that moves its price, so the
change in its profit says a little about its returns: something for a
strategy that reads the financials to find. Reports are filed weeks after the
quarter ends, one company never reports and one stops, as real ones do.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

N_TICKERS = 40
FIRST_DAY = "2010-01-01"
LAST_DAY = "2025-12-31"  # past the test start, so the seal has something to protect


def make_demo_prices(n_tickers: int = N_TICKERS, seed: int = 7) -> pd.DataFrame:
    """A (date, ticker) panel of open, high, low, close, volume on business days."""
    return _simulate(n_tickers, seed)[0]


def _simulate(n_tickers: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The price panel, and each ticker's hidden drift per day (dates x tickers)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(FIRST_DAY, LAST_DAY)
    tickers = [f"S{i:02d}" for i in range(n_tickers)]
    n_days, n = len(dates), len(tickers)

    market = rng.normal(0.0003, 0.009, n_days)
    beta = rng.uniform(0.6, 1.4, n)
    # A slow-moving expected return per stock is what makes momentum work here.
    drift = np.zeros((n_days, n))
    shocks = rng.normal(0.0, 0.00004, (n_days, n))
    for t in range(1, n_days):
        drift[t] = 0.994 * drift[t - 1] + shocks[t]
    noise = rng.normal(0.0, 0.016, (n_days, n))
    returns = market[:, None] * beta[None, :] + drift + noise
    # A touch of one-day reversal.
    returns[1:] -= 0.03 * noise[:-1]

    close = 50.0 * np.exp(np.cumsum(np.log1p(np.clip(returns, -0.5, 0.5)), axis=0))
    open_ = close * (1 + rng.normal(0, 0.003, (n_days, n)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, (n_days, n))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, (n_days, n))))
    volume = rng.lognormal(13.0, 0.6, (n_days, n)).round()

    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    prices = pd.DataFrame(
        {
            "open": open_.ravel(),
            "high": high.ravel(),
            "low": low.ravel(),
            "close": close.ravel(),
            "volume": volume.ravel(),
        },
        index=index,
    )
    return prices, pd.DataFrame(drift, index=dates, columns=tickers)


def make_demo_reports(n_tickers: int = N_TICKERS, seed: int = 7) -> pd.DataFrame:
    """Made-up quarterly reports for the demo tickers, one row per filing.

    The table has the layout ``data.fundamentals.point_in_time`` describes.
    Quarters end with the calendar quarters, from a year before the first
    price so that a year of history is there from the start, and each report
    is filed 20 to 60 days after its quarter ended.
    """
    from data.fundamentals import REPORT_VALUES

    _, drift = _simulate(n_tickers, seed)
    # A generator of its own: the prices above must not depend on any of this.
    rng = np.random.default_rng(seed + 1000)
    first_day, last_day = drift.index[0], drift.index[-1]
    quarters = pd.date_range(first_day - pd.DateOffset(years=1), last_day, freq="QE")
    # The mean drift of each quarter, as a number of its usual size. Before the
    # first price there is none, and profit is flat.
    typical = float(drift.to_numpy().std()) or 1.0
    strength = (drift.resample("QE").mean() / typical).reindex(quarters).fillna(0.0)

    pieces = []
    for number, ticker in enumerate(drift.columns):
        if number == n_tickers - 1 and n_tickers > 4:
            continue  # one company has no reports at all
        n = len(quarters)
        growth = rng.normal(0.015, 0.02, n).cumsum()
        season = 1 + 0.08 * np.sin(np.arange(n) * np.pi / 2 + rng.uniform(0, 6))
        revenue_q = rng.lognormal(20.0, 1.0) * np.exp(growth) * season
        # Profit as a share of sales moves with the drift behind the price.
        margin = rng.uniform(0.04, 0.16) + 0.03 * strength[ticker].to_numpy()
        netinc_q = revenue_q * (margin + rng.normal(0, 0.01, n))
        gross = revenue_q * rng.uniform(0.3, 0.6)
        operating = netinc_q * 1.3 + revenue_q * 0.01
        cash_flow = netinc_q * rng.uniform(0.9, 1.3) + revenue_q * rng.normal(0, 0.01, n)
        spending = -revenue_q * rng.uniform(0.02, 0.08)
        assets = revenue_q * 4 * rng.uniform(0.8, 2.5) * (1 + rng.normal(0, 0.01, n))
        shares = np.full(n, round(revenue_q[0] * 4 * rng.uniform(1, 4) / 50.0))
        # Companies issue and buy back a little every quarter. Drawn from a
        # generator of its own, so that the other numbers stay as they were.
        issued = np.random.default_rng(seed + 2000 + number).normal(0.002, 0.01, n)
        shares = np.round(shares * np.exp(issued.cumsum()))

        def year(values: np.ndarray) -> np.ndarray:
            """Sum over the last four quarters; missing until there are four."""
            return pd.Series(values).rolling(4).sum().to_numpy()

        filed = quarters + pd.to_timedelta(rng.integers(20, 61, n), unit="D")
        frame = pd.DataFrame(
            {
                "ticker": ticker,
                "filed": filed,
                "period": quarters,
                "quarter": quarters,
                "revenue": year(revenue_q),
                "gp": year(gross),
                "opinc": year(operating),
                "netinc": year(netinc_q),
                "ncfo": year(cash_flow),
                "capex": year(spending),
                "revenue_q": revenue_q,
                "netinc_q": netinc_q,
                "assets": assets,
                "equity": assets * rng.uniform(0.3, 0.7),
                "debt": assets * rng.uniform(0.0, 0.4),
                "cash": assets * rng.uniform(0.02, 0.2),
                "shares": shares,
            }
        )
        if number == 0 and n_tickers > 4:
            frame = frame[frame["period"] <= pd.Timestamp("2018-12-31")]  # stops reporting
        pieces.append(frame[["ticker", "filed", "period", "quarter", *REPORT_VALUES]])
    reports = pd.concat(pieces, ignore_index=True)
    return reports[reports["filed"] <= last_day]


def make_demo_fundamentals(prices: pd.DataFrame, n_tickers: int = N_TICKERS) -> pd.DataFrame:
    """The simulated reports as the daily table that goes next to ``prices``."""
    from data.fundamentals import build_panel

    return build_panel(prices, make_demo_reports(n_tickers))[0]


def write_demo_cache(directory: Path, n_tickers: int = N_TICKERS) -> Path:
    """Write the simulated panel as a price cache the data layer can read."""
    from data import store

    directory = Path(directory)
    if not (directory / store.PRICES_FILE).exists():
        store.save_prices(make_demo_prices(n_tickers), directory)
    # A demo cache written before the financials existed gets them added. Its
    # prices are the same simulation, so they line up row for row.
    if not store.has_fundamentals(directory):
        prices = make_demo_prices(n_tickers)
        store.save_fundamentals(make_demo_fundamentals(prices, n_tickers), directory)
    return directory

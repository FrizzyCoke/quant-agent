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

So are the company events and the insider trades (``data.events``). Results
are announced once a quarter, other events arrive at random, and directors
buy a little more often while the hidden drift of their company is up.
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


def make_demo_filings(n_tickers: int = N_TICKERS, seed: int = 7) -> pd.DataFrame:
    """Made-up reports of material events for the demo tickers: ticker, filed, kind.

    Every company but the last announces results once a quarter, 20 to 45
    days after the quarter ended; the other kinds of event arrive at random,
    a few a year.
    """
    from data.events import EARNINGS, EVENT_KINDS, FILING

    _, drift = _simulate(n_tickers, seed)
    rng = np.random.default_rng(seed + 3000)
    first_day, last_day = drift.index[0], drift.index[-1]
    quarters = pd.date_range(first_day - pd.DateOffset(months=3), last_day, freq="QE")
    others = [kind for kind in EVENT_KINDS if kind != EARNINGS]
    n_days = (last_day - first_day).days
    rows = []
    for number, ticker in enumerate(drift.columns):
        if number == n_tickers - 1 and n_tickers > 4:
            continue  # one company files nothing
        for filed in quarters + pd.to_timedelta(rng.integers(20, 46, len(quarters)), unit="D"):
            rows += [(ticker, filed, EARNINGS), (ticker, filed, FILING)]
        for _ in range(rng.poisson(3.0 * n_days / 365)):
            filed = first_day + pd.Timedelta(days=int(rng.integers(0, n_days)))
            rows += [(ticker, filed, str(rng.choice(others))), (ticker, filed, FILING)]
    filings = pd.DataFrame(rows, columns=["ticker", "filed", "kind"]).drop_duplicates()
    filings = filings[(filings["filed"] >= first_day) & (filings["filed"] <= last_day)]
    return filings.sort_values(["filed", "ticker", "kind"], ignore_index=True)


def make_demo_trades(n_tickers: int = N_TICKERS, seed: int = 7) -> pd.DataFrame:
    """Made-up open-market trades of directors: ticker, filed, person, side, usd.

    In a month in which a company's hidden drift is up, its directors are
    more likely to buy; sales come at random.
    """
    _, drift = _simulate(n_tickers, seed)
    rng = np.random.default_rng(seed + 4000)
    typical = float(drift.to_numpy().std()) or 1.0
    monthly = drift.resample("MS").mean() / typical
    rows = []
    for number, ticker in enumerate(drift.columns):
        if number == n_tickers - 1 and n_tickers > 4:
            continue  # the same company as above: nothing on record
        for month, strength in monthly[ticker].items():
            buys = rng.poisson(float(np.clip(0.15 + 0.25 * strength, 0.0, 1.5)))
            sells = rng.poisson(0.4)
            for side, count in ((1, buys), (-1, sells)):
                for _ in range(count):
                    filed = month + pd.Timedelta(days=int(rng.integers(0, 28)))
                    person = f"director {int(rng.integers(0, 6))}"
                    rows.append((ticker, filed, person, side, float(rng.lognormal(11.5, 1.0))))
    trades = pd.DataFrame(rows, columns=["ticker", "filed", "person", "side", "usd"])
    trades = trades[trades["filed"] <= drift.index[-1]]
    return trades.sort_values(["filed", "ticker", "person"], ignore_index=True)


def make_demo_groups(n_tickers: int = N_TICKERS) -> pd.DataFrame:
    """Made-up sectors and industries: ticker, since, sector, industry.

    Five sectors of two industries each. The first company changed its
    industry at the start of 2016.
    """
    tickers = [f"S{i:02d}" for i in range(n_tickers)]
    groups = pd.DataFrame(
        {
            "ticker": tickers,
            "since": pd.NaT,
            "sector": [float(i % 5) for i in range(n_tickers)],
            "industry": [float(i % 10) for i in range(n_tickers)],
        }
    )
    moved = pd.DataFrame(
        {"ticker": tickers[:1], "since": pd.Timestamp("2016-01-04"), "sector": 1.0, "industry": 6.0}
    )
    return pd.concat([groups, moved], ignore_index=True)


def make_demo_scores(n_tickers: int = N_TICKERS, seed: int = 7) -> pd.DataFrame:
    """Made-up scores of results announcements: ticker, filed, kind and the five numbers.

    One per simulated results filing (``make_demo_filings``). No text exists
    and no model was asked: the tone leans the way the company's hidden drift
    pointed in the quarter, so that the columns carry a little signal, and the
    rest is noise. About one announcement in twelve has no scores, as when a
    filing holds no press release.
    """
    from data import announcements as rules
    from data.events import EARNINGS

    _, drift = _simulate(n_tickers, seed)
    rng = np.random.default_rng(seed + 5000)
    typical = float(drift.to_numpy().std()) or 1.0
    filings = make_demo_filings(n_tickers, seed)
    filings = filings[filings["kind"] == EARNINGS]
    rows = []
    for ticker, filed in zip(filings["ticker"], filings["filed"], strict=True):
        if rng.random() < 1 / 12:
            rows.append((ticker, filed, rules.EARNINGS, *[np.nan] * len(rules.FIELDS)))
            continue
        quarter = drift[ticker].loc[filed - pd.Timedelta(days=90) : filed]
        lean = float(quarter.mean()) / typical if len(quarter) else 0.0
        tone = int(np.clip(np.round(1.2 * lean + rng.normal(0.3, 1.0)), -2, 2))
        surprise = int(np.clip(np.round(0.8 * lean + rng.normal(0.0, 1.0)), -2, 2))
        outlook = int(np.clip(np.round(0.5 * tone + rng.normal(0.0, 0.8)), -2, 2))
        hype = int(np.clip(np.round(rng.normal(0.8, 0.7)), 0, 2))
        risk = int(np.clip(np.round(rng.normal(0.5 - 0.3 * lean, 0.7)), 0, 2))
        rows.append((ticker, filed, rules.EARNINGS, tone, surprise, outlook, hype, risk))
    return pd.DataFrame(rows, columns=[*rules.SCORED_KEYS, *rules.FIELDS])


def make_demo_announcements(prices: pd.DataFrame, n_tickers: int = N_TICKERS) -> pd.DataFrame:
    """The simulated scores as the daily table that goes next to ``prices``."""
    from data import announcements as rules

    return rules.build_panel(prices, make_demo_scores(n_tickers), kinds=(rules.EARNINGS,))[0]


def make_demo_events(prices: pd.DataFrame, n_tickers: int = N_TICKERS) -> pd.DataFrame:
    """The simulated events and trades as the daily table that goes next to ``prices``."""
    from data.events import build_panel

    return build_panel(
        prices,
        make_demo_filings(n_tickers),
        make_demo_trades(n_tickers),
        make_demo_groups(n_tickers),
    )[0]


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
    # The same for the company events.
    if not store.has_events(directory):
        prices = make_demo_prices(n_tickers)
        store.save_events(make_demo_events(prices, n_tickers), directory)
    # And for the scores of the announcements.
    if not store.has_announcements(directory):
        prices = make_demo_prices(n_tickers)
        store.save_announcements(make_demo_announcements(prices, n_tickers), directory)
    return directory

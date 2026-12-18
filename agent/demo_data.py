"""Simulated prices for ``--demo`` and for the tests.

The demo writes these into a price cache of its own and runs the real loader
and the real referee on it, so everything except the data is the real thing.
The numbers mean nothing about real markets: returns are random, with a weak
momentum effect planted so that there is something to find.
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
    return pd.DataFrame(
        {
            "open": open_.ravel(),
            "high": high.ravel(),
            "low": low.ravel(),
            "close": close.ravel(),
            "volume": volume.ravel(),
        },
        index=index,
    )


def write_demo_cache(directory: Path, n_tickers: int = N_TICKERS) -> Path:
    """Write the simulated panel as a price cache the data layer can read."""
    from data import store

    directory = Path(directory)
    if not (directory / store.PRICES_FILE).exists():
        store.save_prices(make_demo_prices(n_tickers), directory)
    return directory

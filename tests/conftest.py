"""Shared fixtures: a small synthetic price cache, so tests never need the network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data import store
from data.seal import UNSEAL_ENV_VAR

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "SPY"]


def make_prices(start="2018-01-01", end="2024-06-28", tickers=TICKERS, seed=0) -> pd.DataFrame:
    """Random-walk daily prices on business days, in the cache's long format."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    returns = rng.normal(0.0004, 0.015, size=(len(dates), len(tickers)))
    close = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)), index=dates, columns=tickers)
    frames = {}
    for ticker in tickers:
        c = close[ticker]
        frames[ticker] = pd.DataFrame(
            {"open": c * 0.999, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}
        )
    prices = pd.concat(frames, names=["ticker", "date"]).swaplevel().sort_index()
    return prices


@pytest.fixture
def prices() -> pd.DataFrame:
    return make_prices()


@pytest.fixture
def cache(tmp_path, monkeypatch, prices) -> pd.DataFrame:
    """Write the synthetic prices to a temporary cache and point the code at it.

    The test period starts sealed. Returns the full price table (including the
    test period) for tests that need to compute expected values.
    """
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path))
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)
    store.save_prices(prices, tmp_path)
    return prices


@pytest.fixture
def unseal(monkeypatch):
    monkeypatch.setenv(UNSEAL_ENV_VAR, "1")

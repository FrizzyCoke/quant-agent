"""Cross-check the referee's numbers against mature open-source libraries.

The referee computes its metrics itself so the arithmetic stays short and
readable, but the definitions are the standard ones. These tests prove it by
comparing with quantstats (performance statistics) and scipy (Spearman rank
correlation, the same statistic alphalens reports as the IC). They are skipped
if the library is not installed (`pip install -e ".[dev]"` installs both).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from referee.engine import performance, rank_ic


@pytest.fixture
def daily_returns() -> pd.Series:
    rng = np.random.default_rng(7)
    index = pd.bdate_range("2020-01-01", periods=1000)
    return pd.Series(rng.normal(0.0005, 0.012, len(index)), index=index)


@pytest.mark.filterwarnings("ignore")
def test_performance_matches_quantstats(daily_returns):
    qs = pytest.importorskip("quantstats")
    ours = performance(daily_returns)
    assert ours["sharpe"] == pytest.approx(qs.stats.sharpe(daily_returns, rf=0.0, periods=252))
    assert ours["annual_vol"] == pytest.approx(qs.stats.volatility(daily_returns, periods=252))
    assert ours["max_drawdown"] == pytest.approx(qs.stats.max_drawdown(daily_returns))
    assert ours["cagr"] == pytest.approx(qs.stats.cagr(daily_returns, periods=252))


@pytest.mark.filterwarnings("ignore")
def test_max_drawdown_counts_a_loss_on_the_first_day_like_quantstats():
    qs = pytest.importorskip("quantstats")
    returns = pd.Series([-0.10, 0.02, 0.03, -0.01], index=pd.bdate_range("2021-03-01", periods=4))
    assert performance(returns)["max_drawdown"] == pytest.approx(-0.10)
    assert performance(returns)["max_drawdown"] == pytest.approx(qs.stats.max_drawdown(returns))


def test_rank_ic_matches_scipy_spearman():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    scores = pd.DataFrame(rng.normal(size=(60, 12)))
    returns = 0.3 * scores + pd.DataFrame(rng.normal(size=(60, 12)))
    # Make it awkward: missing values on either side, and a day full of ties.
    scores.iloc[3, 2] = np.nan
    returns.iloc[7, 5] = np.nan
    scores.iloc[10] = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]

    daily = []
    for day in range(len(scores)):
        paired = scores.iloc[day].notna() & returns.iloc[day].notna()
        daily.append(stats.spearmanr(scores.iloc[day][paired], returns.iloc[day][paired]).statistic)

    ic, tstat, n = rank_ic(scores, returns)
    assert n == 60
    assert ic == pytest.approx(np.mean(daily))
    assert tstat == pytest.approx(stats.ttest_1samp(daily, 0.0).statistic)

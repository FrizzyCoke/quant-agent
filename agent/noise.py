"""How much of a backtest score can be luck.

Two numbers, both for the annualised Sharpe ratio of daily returns:

* its standard error on a window of a given length, and
* how far above the typical try the best of N tries lands when none of them
  has any real edge.

They turn "the best of twenty is flattered by luck" into a figure to hold a
result against. The second assumes the tries are unrelated; tries that are
variations of one idea move together, which makes the true figure smaller.
It is a yardstick, not a test.

The tests are in ``referee.significance`` and need the strategies' daily
returns (``agent.paired`` runs them on what the referee saved). These rules of
thumb need only a day count, so they give the scale of the problem up front
and stand in for a run that has no returns stored.
"""

from __future__ import annotations

import math

import numpy as np

TRADING_DAYS_PER_YEAR = 252


def sharpe_standard_error(n_days: int, sharpe: float = 0.0) -> float | None:
    """Standard error of an annualised Sharpe ratio measured over ``n_days`` daily returns.

    For independent daily returns this is sqrt((1 + s^2 / 2) / n) per day, with
    ``s`` the daily Sharpe (Lo, 2002). Annualised, it is close to
    1 / sqrt(years): about 0.5 on four years, whatever the strategy.
    """
    if not n_days or n_days < 2:
        return None
    daily = sharpe / math.sqrt(TRADING_DAYS_PER_YEAR)
    return math.sqrt((1.0 + 0.5 * daily * daily) / n_days * TRADING_DAYS_PER_YEAR)


def expected_best_of(n_tries: int) -> float:
    """Expected maximum of ``n_tries`` independent standard normal draws.

    0 for a single try, about 1.16 for 5, 1.54 for 10, 1.87 for 20, 2.25 for
    50. Computed by integrating x times the density of the maximum.
    """
    if n_tries <= 1:
        return 0.0
    x = np.linspace(-9.0, 9.0, 18001)
    density = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    below = 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))
    integrand = x * n_tries * density * below ** (n_tries - 1)
    step = x[1] - x[0]
    return float((integrand[:-1] + integrand[1:]).sum() * step / 2.0)


def luck_allowance(n_tries: int, n_days: int | None, error: float | None = None) -> float | None:
    """Sharpe by which the best of ``n_tries`` no-edge strategies beats the typical one.

    A lead smaller than this, over the baseline or over the other tries, is
    what luck alone produces.

    ``error`` is the standard error of one try's lead, when it is known
    better than from the day count: buy-only books all move with the market,
    so their Sharpe ratios differ from the market's, and from each other's,
    by far less than the Sharpe ratios of unrelated strategies do. The paired
    test of a run against the baseline measures that error.
    """
    if error is None:
        error = sharpe_standard_error(n_days or 0)
    if error is None or not error > 0:
        return None
    return expected_best_of(n_tries) * error

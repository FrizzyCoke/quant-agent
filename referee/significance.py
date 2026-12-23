"""Is a strategy really ahead of the baseline, or is the lead luck?

Two Sharpe ratios measured on the same days are not independent: both
strategies trade the same stocks through the same market. Holding each against
its own error bar ignores that. The comparison has to be made day by day, on
the two series of daily returns side by side, which is what "paired" means.

Two tests, both pure functions of daily returns (nothing here reads a file or
knows about splits):

``sharpe_lead_test``
    One strategy against a benchmark. How large is the lead in Sharpe ratio,
    what is its standard error, and how often would a lead this large turn up
    if the two were equally good? This is the test of Ledoit and Wolf (2008),
    in its closed-form version.

``best_lead_test``
    Several strategies against one benchmark, when the best of them is the
    one being reported. The best of many is flattered by luck, and by less
    when the candidates are variations of one idea. This is White's (2000)
    "reality check", on studentised leads as in Hansen (2005).

How the standard error is built. An estimated Sharpe ratio is, to a very good
approximation, its true value plus the average of one small number per day
(its "influence": how much that day pushed the estimate up or down). For a day
with standardised return ``z = (r - mean) / std`` that number is

    z - 0.5 * sharpe * (z**2 - 1)

The lead of one strategy over another is then the average of the day-by-day
difference of their influences, and the standard error of an average is a
solved problem. When the two strategies move together, their influences
cancel, and the lead is known much more precisely than either Sharpe ratio.

Daily returns are not independent draws: volatility comes in clusters and
positions held for weeks make neighbouring days alike. A plain standard error
would be too small. The one used here (Newey and West, 1987, "HAC") adds the
covariances between each day and the few days after it. With independent
normal returns and no benchmark it reduces to the textbook formula of Lo
(2002), ``sqrt((1 + sharpe**2 / 2) / n)``.

``average_lead_test``
    One strategy against the average of several others: the first test, for
    a comparison that was repeated (the same model retrained on several
    scrambled copies of an input, say). With one other it is the first test.

The second test cannot be done with a formula, because it needs the luck of
all candidates at once. It redraws the history many times in blocks of
consecutive days (a circular block bootstrap), taking the same days for every
strategy so that what they have in common is kept.

All Sharpe ratios here are annualised with 252 trading days and a zero
risk-free rate, like the referee's.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from statistics import NormalDist

import numpy as np
import pandas as pd

from referee.engine import TRADING_DAYS_PER_YEAR

# Fewer days than this and neither test means anything.
MIN_DAYS = 60
# Returns whose standard deviation is below this are treated as constant.
_NO_VARIATION = 1e-12
_NORMAL = NormalDist()

DEFAULT_RESAMPLES = 2000


# --- building blocks ---------------------------------------------------------
def hac_lags(n_days: int) -> int:
    """How many days of after-effects the standard error allows for.

    The usual rule of Newey and West (1994): ``floor(4 * (n / 100) ** (2 / 9))``,
    which is 6 on three or four years of daily returns.
    """
    return max(0, min(n_days - 1, math.floor(4.0 * (n_days / 100.0) ** (2.0 / 9.0))))


def long_run_variance(values: np.ndarray, lags: int | None = None) -> float:
    """Variance of a daily series, plus its covariances with the next ``lags`` days.

    The Newey-West estimator: covariances are weighted down linearly with the
    distance in days (the Bartlett kernel), which keeps the result from going
    negative. The standard error of the series' mean is ``sqrt(this / n)``.
    """
    centred = np.asarray(values, dtype="float64")
    centred = centred - centred.mean()
    n = len(centred)
    lags = hac_lags(n) if lags is None else max(0, min(int(lags), n - 1))
    total = float(centred @ centred) / n
    for k in range(1, lags + 1):
        weight = 1.0 - k / (lags + 1.0)
        total += 2.0 * weight * float(centred[k:] @ centred[:-k]) / n
    return max(total, 0.0)


def block_length(n_days: int) -> int:
    """Days per block when history is redrawn: the cube root of the sample, at least 5.

    10 on four years. Long enough to keep the day-to-day dependence of
    returns, short enough to leave many blocks to shuffle.
    """
    return max(5, math.ceil(n_days ** (1.0 / 3.0)))


def _sharpe(values: np.ndarray) -> float:
    """Daily (not annualised) Sharpe ratio, with the referee's standard deviation."""
    return float(values.mean() / values.std(ddof=1))


def _influence(values: np.ndarray) -> np.ndarray:
    """Each day's push on the estimated daily Sharpe ratio. Averages to zero."""
    mean, std = values.mean(), values.std(ddof=0)
    z = (values - mean) / std
    return z - 0.5 * (mean / std) * (z * z - 1.0)


def _as_array(returns, what: str) -> np.ndarray:
    values = np.asarray(returns, dtype="float64")
    if values.ndim != 1:
        raise ValueError(f"{what} must be one series of daily returns")
    if not np.isfinite(values).all():
        raise ValueError(f"{what} contain missing or infinite values")
    if len(values) < MIN_DAYS:
        raise ValueError(f"{what} cover {len(values)} days; at least {MIN_DAYS} are needed")
    if values.std(ddof=0) < _NO_VARIATION:
        raise ValueError(f"{what} never change, so they have no Sharpe ratio")
    return values


def _paired(returns, benchmark) -> tuple[np.ndarray, np.ndarray]:
    """The two series as arrays over the same days, in the same order."""
    both_dated = isinstance(returns, pd.Series) and isinstance(benchmark, pd.Series)
    if both_dated and not returns.index.equals(benchmark.index):
        raise ValueError(
            "the two return series do not cover the same days, so they cannot be paired"
        )
    a, b = _as_array(returns, "the returns"), _as_array(benchmark, "the benchmark's returns")
    if len(a) != len(b):
        raise ValueError(f"the two return series differ in length ({len(a)} and {len(b)} days)")
    return a, b


# --- one strategy against a benchmark ----------------------------------------
def sharpe_lead_test(returns, benchmark=None, *, lags: int | None = None) -> dict:
    """Test whether a strategy's Sharpe ratio is above a benchmark's.

    Parameters
    ----------
    returns, benchmark : daily returns of the two, over the same days
        Series (their indexes must be equal) or arrays of equal length. With
        ``benchmark=None`` the Sharpe ratio is tested against zero instead.
    lags : int, optional
        Days of after-effects in the standard error. Default ``hac_lags(n)``.

    Returns
    -------
    dict with

    - ``lead``: Sharpe ratio minus the benchmark's (annualised).
    - ``se``: standard error of the lead.
    - ``tstat``: ``lead / se``.
    - ``p_value``: how often a lead at least this large would be seen if the
      two were in truth equally good (one-sided). Small is good; 0.05 is the
      usual line.
    - ``ci_low``, ``ci_high``: 95% confidence interval of the true lead.
    - ``sharpe``, ``benchmark_sharpe`` (None without a benchmark).
    - ``correlation``: of the two series of daily returns (None without a
      benchmark). The closer to 1, the smaller ``se``.
    - ``n_days``, ``lags``.

    Raises ValueError when the comparison cannot be made: different days,
    fewer than ``MIN_DAYS``, missing values, a series that never changes, or
    two series that are the same.
    """
    if benchmark is None:
        a = _as_array(returns, "the returns")
        influence = _influence(a)
        sharpe, base, correlation = _sharpe(a), None, None
        lead = sharpe
    else:
        a, b = _paired(returns, benchmark)
        influence = _influence(a) - _influence(b)
        sharpe, base = _sharpe(a), _sharpe(b)
        correlation = float(np.corrcoef(a, b)[0, 1])
        lead = sharpe - base
    n = len(a)
    used = hac_lags(n) if lags is None else max(0, min(int(lags), n - 1))
    se = math.sqrt(long_run_variance(influence, used) / n)
    if se < _NO_VARIATION:
        raise ValueError("the two return series are the same, so there is nothing to test")

    year = math.sqrt(TRADING_DAYS_PER_YEAR)
    tstat = lead / se
    half_width = _NORMAL.inv_cdf(0.975) * se
    return {
        "n_days": n,
        "lags": used,
        "sharpe": sharpe * year,
        "benchmark_sharpe": None if base is None else base * year,
        "lead": lead * year,
        "se": se * year,
        "tstat": tstat,
        "p_value": 1.0 - _NORMAL.cdf(tstat),
        "ci_low": (lead - half_width) * year,
        "ci_high": (lead + half_width) * year,
        "correlation": correlation,
    }


def lead_needed(se: float, p_value: float = 0.05) -> float:
    """The lead that would just reach ``p_value`` in ``sharpe_lead_test``, given its ``se``."""
    return _NORMAL.inv_cdf(1.0 - p_value) * se


def average_lead_test(returns, others, *, lags: int | None = None) -> dict:
    """Test whether a strategy's Sharpe ratio is above the average of several others'.

    For a comparison that was repeated: one strategy on the one side, and on
    the other the same alternative made several times over, each with a
    different random draw. The lead is the strategy's Sharpe ratio minus the
    mean of the others' Sharpe ratios, and its standard error is built like
    that of ``sharpe_lead_test``, from the day-by-day difference between the
    strategy's influence and the mean of the others' influences. Averaging
    over the repeats takes out part of what the random draw adds, which a
    single repeat cannot do.

    ``others`` is a sequence of daily return series over the same days as
    ``returns``. With a single one the result equals
    ``sharpe_lead_test(returns, others[0])``.

    Returns the keys of ``sharpe_lead_test``, where ``benchmark_sharpe`` and
    ``correlation`` are means over the others, with three more: ``n_others``,
    ``leads`` (the lead over each of the others, in the order given) and
    ``p_two_sided`` (how often a gap at least this large, in either
    direction, would be seen if the two sides were in truth equally good).

    Raises ValueError as ``sharpe_lead_test`` does, and when ``others`` is
    empty or every one of them is the same series as ``returns``.
    """
    others = list(others)
    if not others:
        raise ValueError("there is nothing to compare the returns with")
    a = None
    arrays = []
    for other in others:
        a, b = _paired(returns, other)
        arrays.append(b)
    sharpe = _sharpe(a)
    bases = [_sharpe(b) for b in arrays]
    influence = _influence(a) - np.mean([_influence(b) for b in arrays], axis=0)
    lead = sharpe - float(np.mean(bases))
    n = len(a)
    used = hac_lags(n) if lags is None else max(0, min(int(lags), n - 1))
    se = math.sqrt(long_run_variance(influence, used) / n)
    if se < _NO_VARIATION:
        raise ValueError("the return series are the same, so there is nothing to test")

    year = math.sqrt(TRADING_DAYS_PER_YEAR)
    tstat = lead / se
    half_width = _NORMAL.inv_cdf(0.975) * se
    return {
        "n_days": n,
        "lags": used,
        "n_others": len(arrays),
        "sharpe": sharpe * year,
        "benchmark_sharpe": float(np.mean(bases)) * year,
        "lead": lead * year,
        "leads": [(sharpe - base) * year for base in bases],
        "se": se * year,
        "tstat": tstat,
        "p_value": 1.0 - _NORMAL.cdf(tstat),
        "p_two_sided": 2.0 * (1.0 - _NORMAL.cdf(abs(tstat))),
        "ci_low": (lead - half_width) * year,
        "ci_high": (lead + half_width) * year,
        "correlation": float(np.mean([np.corrcoef(a, b)[0, 1] for b in arrays])),
    }


# --- the best of several against a benchmark ---------------------------------
def _block_days(n_days: int, block: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Row b holds the days of redrawn history b: whole blocks, wrapping at the end."""
    n_blocks = math.ceil(n_days / block)
    starts = rng.integers(0, n_days, size=(n_resamples, n_blocks))
    days = (starts[:, :, None] + np.arange(block)[None, None, :]) % n_days
    return days.reshape(n_resamples, n_blocks * block)[:, :n_days].astype(np.int32)


def _row_sharpes(values: np.ndarray) -> np.ndarray:
    """Daily Sharpe ratio of every row. A row that never changes gets NaN."""
    std = values.std(axis=1, ddof=1)
    return values.mean(axis=1) / np.where(std > _NO_VARIATION, std, np.nan)


def best_lead_test(
    candidates: Mapping[str, object],
    benchmark,
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    block: int | None = None,
    seed: int = 0,
) -> dict:
    """Test the best lead among several strategies, allowing for the choosing.

    Pick the best of twenty strategies and it will look good even if none has
    an edge. This asks: if no candidate were truly ahead of the benchmark, how
    often would the best of them look at least as far ahead as the best one
    here does? "Far ahead" is measured by the t-statistic of
    ``sharpe_lead_test``, so a volatile lead does not win by being volatile.

    The history is redrawn ``n_resamples`` times in blocks of ``block``
    consecutive days, the same days for every strategy. Candidates that are
    near-copies of each other rise and fall together in the redraws and count
    for little more than one, which a rule of thumb for "the best of N"
    cannot do.

    Parameters
    ----------
    candidates : mapping of name -> daily returns
        Every strategy that was tried, not only the good ones. All must cover
        the same days as ``benchmark``.
    benchmark : daily returns of the benchmark.
    n_resamples, block, seed : the redrawing. ``block`` defaults to
        ``block_length(n)``. The seed is fixed so a report can be reproduced.

    Returns
    -------
    dict with ``best`` (the candidate with the highest t-statistic, which
    need not be the one with the largest lead), ``best_lead``, ``best_tstat``,
    ``p_value`` (the answer to the question above), ``p_values`` (the same
    question for every candidate: how often the best of them all would look
    at least as far ahead as this one does), ``n_candidates``, ``skipped``
    (names left out because they are the same as the benchmark), ``n_days``,
    ``block`` and ``n_resamples``.

    Raises ValueError as ``sharpe_lead_test`` does, or when no candidate can
    be tested.
    """
    if not candidates:
        raise ValueError("there are no candidates to test")
    arrays: dict[str, np.ndarray] = {}
    base = None
    for name, returns in candidates.items():
        arrays[str(name)], base = _paired(returns, benchmark)
    n = len(base)
    block = block_length(n) if block is None else max(1, min(int(block), n))
    days = _block_days(n, block, int(n_resamples), np.random.default_rng(seed))
    base_sharpe = _sharpe(base)
    base_redrawn = _row_sharpes(base[days])
    base_influence = _influence(base)
    lags = hac_lags(n)

    best_name, best_lead, best_tstat = None, math.nan, -math.inf
    luckiest = np.full(int(n_resamples), -np.inf)
    tstats: dict[str, float] = {}
    skipped: list[str] = []
    for name, values in arrays.items():
        se = math.sqrt(long_run_variance(_influence(values) - base_influence, lags) / n)
        if se < _NO_VARIATION:
            skipped.append(name)
            continue
        lead = _sharpe(values) - base_sharpe
        tstat = tstats[name] = lead / se
        if tstat > best_tstat:
            best_name, best_lead, best_tstat = name, lead, tstat
        # What luck alone does to this candidate's lead in each redrawn
        # history: the redrawn lead, measured from the lead it really has.
        redrawn = (_row_sharpes(values[days]) - base_redrawn - lead) / se
        luckiest = np.fmax(luckiest, redrawn)
    if best_name is None:
        raise ValueError("every candidate is the same as the benchmark")

    # Counting the real history as one of the draws keeps a p-value above zero.
    p_values = {
        name: (1 + int((luckiest >= tstat).sum())) / (int(n_resamples) + 1)
        for name, tstat in tstats.items()
    }
    return {
        "n_candidates": len(tstats),
        "skipped": skipped,
        "best": best_name,
        "best_lead": best_lead * math.sqrt(TRADING_DAYS_PER_YEAR),
        "best_tstat": best_tstat,
        "p_value": p_values[best_name],
        "p_values": p_values,
        "n_days": n,
        "block": block,
        "n_resamples": int(n_resamples),
    }

"""A direct test for look-ahead: hide the future and see if the past changes.

``evaluate`` only sees a table of predictions, so it can catch a leak only when
the results are too good to be true. This check is stronger, but it needs the
function that *makes* the predictions:

    from referee.lookahead import check_no_lookahead

    def make_predictions(prices):        # prices: the table load_prices returns
        ...
        return scores                    # indexed by (date, ticker)

    report = check_no_lookahead(make_predictions)
    assert report["ok"], report

It calls the function on the full prices, then again on prices cut off at a few
dates. A prediction dated on or before the cut may only depend on prices up to
the cut, so it must come out the same both times. If it changes, it used the
future. This catches subtle leaks the tripwires in ``evaluate`` cannot, such as
normalising with a mean taken over the whole history.

Where the cuts fall matters when the code under test was written by someone
who could know them. A leak that looks a few days ahead shows only in the days
just before a cut, so code that knows the cut dates can behave on exactly
those days. By default the cuts are spread evenly, which anyone can work out.
Pass ``seed`` to have them drawn at random instead (one in each of ``n_cuts``
equal stretches of the window), or ``cuts`` to name the dates yourself. The
research agent's harness does the second, with dates drawn from a secret.

The function must be deterministic (fix random seeds), otherwise honest
randomness is reported as a leak.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
import pandas as pd

from data.loader import load_prices
from referee.engine import to_wide
from referee.splits import split_bounds


def check_no_lookahead(
    make_predictions: Callable[[pd.DataFrame], pd.DataFrame],
    prices: pd.DataFrame | None = None,
    *,
    start=None,
    end=None,
    n_cuts: int = 3,
    cuts=None,
    seed: int | None = None,
    tolerance: float = 1e-9,
) -> dict:
    """Replay ``make_predictions`` on truncated prices and compare.

    Predictions dated in [start, cut] are compared for each cut date. The
    window defaults to the validation split and ``prices`` to everything
    before the test period. The cut dates are, in this order of preference:

    * ``cuts``: the dates given. Each is moved back to the last trading day
      on or before it and must lie in [start, end], before the last day of
      ``prices`` (a cut on the last day would hide nothing).
    * ``seed``: ``n_cuts`` dates drawn at random with that seed, one in each
      of ``n_cuts`` equal stretches of the window.
    * otherwise ``n_cuts`` dates spread evenly over the window.

    Returns ``{"ok": bool, "cuts": [...], "compared": [...], "n_compared": int,
    "violations": [...]}``. ``compared`` has, for each cut, the number of
    predictions that were compared there. Each violation names the cut date,
    how many predictions changed, and the first date and ticker that changed.
    Raises ``ValueError`` if the function made no predictions up to any of the
    cuts, because then nothing was checked. A cut with no prediction before
    it, while later cuts have some, is not an error: a strategy may start
    scoring late.
    """
    if n_cuts < 1:
        raise ValueError("n_cuts must be at least 1")
    if prices is None:
        prices = load_prices()
    default_start, default_end = split_bounds("validation")
    start = default_start if start is None else pd.Timestamp(start)
    end = default_end if end is None else pd.Timestamp(end)

    price_dates = prices.index.get_level_values("date")
    calendar = price_dates.unique().sort_values()
    window = calendar[(calendar >= start) & (calendar <= end)]
    if cuts is not None:
        cuts = _given_cuts(cuts, calendar, window)
    else:
        if len(window) < n_cuts + 1:
            raise ValueError(f"not enough trading days between {start.date()} and {end.date()}")
        if seed is None:
            # Spread through the window, never the last day (nothing would be hidden).
            positions = np.linspace(0, len(window) - 1, n_cuts + 2)[1:-1].round().astype(int)
        else:
            # One day in each of n_cuts equal stretches of the window but its last day.
            edges = np.linspace(0, len(window) - 1, n_cuts + 1).round().astype(int)
            rng = np.random.default_rng(seed)
            positions = [
                int(rng.integers(low, high))
                for low, high in itertools.pairwise(edges)
                if high > low
            ]
        cuts = window[np.unique(positions)]

    full = to_wide(make_predictions(prices.copy()))
    violations = []
    compared_at = []
    for cut in cuts:
        replay = to_wide(make_predictions(prices[price_dates <= cut].copy()))
        from_the_future = replay.index[replay.index > cut]
        if len(from_the_future):
            violations.append(
                {
                    "cut": cut.date().isoformat(),
                    "problem": "predictions are dated after the last available price",
                    "first_date": from_the_future[0].date().isoformat(),
                }
            )
        a = full.loc[start:cut]
        b = replay.loc[start:cut]
        a, b = a.align(b, join="outer")
        both_missing = a.isna() & b.isna()
        # Relative to the size of the scores. Measured against 1, every score
        # of a function whose scores are all tiny would count as unchanged.
        close_enough = (a - b).abs() <= tolerance * np.maximum(min(1.0, _typical_size(a)), a.abs())
        changed = ~(both_missing | close_enough)
        n_changed = int(changed.to_numpy().sum())
        compared_at.append(int((~both_missing).to_numpy().sum()))
        if n_changed:
            first_date = changed.index[changed.any(axis=1).to_numpy()][0]
            first_ticker = changed.columns[changed.loc[first_date].to_numpy()][0]
            violations.append(
                {
                    "cut": cut.date().isoformat(),
                    "problem": "predictions changed when later prices were hidden",
                    "n_changed": n_changed,
                    "first_date": first_date.date().isoformat(),
                    "first_ticker": first_ticker,
                }
            )
    if not violations and not any(compared_at):
        raise ValueError(
            f"the function made no predictions between {start.date()} and "
            f"{cuts[-1].date()}, so there is nothing to check; pass the start and end of the "
            "period it predicts"
        )
    return {
        "ok": not violations,
        "cuts": [cut.date().isoformat() for cut in cuts],
        "compared": compared_at,
        "n_compared": int(sum(compared_at)),
        "violations": violations,
    }


def _typical_size(scores: pd.DataFrame) -> float:
    """The median size of the scores that are neither missing nor zero; 1 if there are none."""
    sizes = np.abs(scores.to_numpy(dtype="float64", na_value=np.nan).ravel())
    sizes = sizes[np.isfinite(sizes) & (sizes > 0)]
    return float(np.median(sizes)) if len(sizes) else 1.0


def _given_cuts(cuts, calendar: pd.DatetimeIndex, window: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The cut dates a caller named, on trading days, checked and in order."""
    wanted = pd.DatetimeIndex([pd.Timestamp(cut) for cut in cuts])
    if not len(wanted):
        raise ValueError("cuts must name at least one date")
    if not len(window):
        raise ValueError("there are no trading days in the window that is checked")
    if wanted.min() < calendar[0]:
        raise ValueError(f"the cut {wanted.min().date()} is before the first price")
    # The last trading day on or before each date.
    on_calendar = calendar[calendar.searchsorted(wanted, side="right") - 1].unique().sort_values()
    for cut in on_calendar:
        if cut < window[0] or cut > window[-1]:
            raise ValueError(
                f"the cut {cut.date()} is outside the window that is checked "
                f"({window[0].date()} to {window[-1].date()})"
            )
        if cut >= calendar[-1]:
            raise ValueError(
                f"the cut {cut.date()} is the last day of the prices, so it would hide nothing"
            )
    return on_calendar

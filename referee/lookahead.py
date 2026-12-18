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

The function must be deterministic (fix random seeds), otherwise honest
randomness is reported as a leak.
"""

from __future__ import annotations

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
    tolerance: float = 1e-9,
) -> dict:
    """Replay ``make_predictions`` on truncated prices and compare.

    Predictions dated in [start, cut] are compared for ``n_cuts`` cut dates
    spread over [start, end]. The window defaults to the validation split and
    ``prices`` to everything before the test period.

    Returns ``{"ok": bool, "cuts": [...], "n_compared": int, "violations": [...]}``.
    Each violation names the cut date, how many predictions changed, and the
    first date and ticker that changed. Raises ``ValueError`` if the function
    made no predictions in the window, because then nothing was checked.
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
    if len(window) < n_cuts + 1:
        raise ValueError(f"not enough trading days between {start.date()} and {end.date()}")
    # Cut dates spread through the window, never the last day (nothing would be hidden).
    positions = np.linspace(0, len(window) - 1, n_cuts + 2)[1:-1].round().astype(int)
    cuts = window[np.unique(positions)]

    full = to_wide(make_predictions(prices.copy()))
    violations = []
    n_compared = 0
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
        close_enough = (a - b).abs() <= tolerance * np.maximum(1.0, a.abs())
        changed = ~(both_missing | close_enough)
        n_changed = int(changed.to_numpy().sum())
        compared = int((~both_missing).to_numpy().sum())
        if compared == 0:
            raise ValueError(
                f"the function made no predictions between {start.date()} and {cut.date()}, "
                "so there is nothing to check; pass the start and end of the period it predicts"
            )
        n_compared += compared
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
    return {
        "ok": not violations,
        "cuts": [cut.date().isoformat() for cut in cuts],
        "n_compared": n_compared,
        "violations": violations,
    }

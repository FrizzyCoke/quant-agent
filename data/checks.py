"""Sanity checks on a price table: missing data and unadjusted splits.

``check_prices`` returns a plain dict. ``report["ok"]`` is False when anything
needs a human look. The checks are advisory: they never modify or block data.

A cache with a fixed list of tickers should be a full rectangle, so a ticker
that starts late or stops early is a problem there. A cache whose stock list
changes over time (it has an ``in_universe`` column, see data/sharadar.py) is
meant to hold tickers that come and go, and single stocks that halve in a day.
There those findings are listed but do not count as problems.

Run on the cache:  python -m data.checks
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from data import store
from data.loader import load_prices
from data.seal import SealedTestError
from data.universe import UNIVERSE

# Longest plausible closure between two sessions. Ordinary long weekends are
# 4 calendar days; anything above 5 means the calendar itself has a hole.
MAX_CALENDAR_GAP_DAYS = 5

# A close-to-close move beyond x1.4 (up) or /1.4 (down, about -29%) is flagged.
# Large liquid names almost never do this in a day, while an unadjusted split
# always does (the smallest common one, 3-for-2, is a -33% "move").
JUMP_RATIO = 1.4

# New-shares-per-old-share for common splits, used only to label a jump.
_SPLIT_FACTORS = [1.5, 2, 3, 4, 5, 7, 8, 10, 15, 20]
_SPLIT_LABEL_TOLERANCE = 0.06


def _nearest_split(ratio: float) -> str | None:
    """Name the split whose price ratio is within tolerance of ``ratio``, if any."""
    for factor in _SPLIT_FACTORS:
        if abs(ratio * factor - 1) <= _SPLIT_LABEL_TOLERANCE:
            return f"{factor:g}-for-1 split"
        if abs(ratio / factor - 1) <= _SPLIT_LABEL_TOLERANCE:
            return f"1-for-{factor:g} reverse split"
    return None


def _day(ts) -> str:
    return pd.Timestamp(ts).date().isoformat()


# Findings that are expected when tickers come and go, and so are not problems there.
EXPECTED_WITH_CHANGING_LIST = ("late_start", "early_end", "gaps", "jumps")


def check_prices(prices: pd.DataFrame, expected_tickers=None) -> dict:
    """Check a long (date, ticker) price table and return a report dict.

    Problems reported (each makes ``ok`` False, except that the keys in
    ``EXPECTED_WITH_CHANGING_LIST`` do not when the table has an
    ``in_universe`` column; ``report["not_counted"]`` names them):

    - ``missing_tickers``: expected but absent.
    - ``duplicates``: number of repeated (date, ticker) rows.
    - ``bad_values``: rows with a missing or non-positive price, high < low, or
      missing or negative volume.
    - ``thin_dates``: dates on which fewer than half the tickers have a row
      (a stray bar on a holiday, or a mostly failed download day). With a
      changing stock list: fewer than half the usual number of rows.
    - ``calendar_gaps``: more than 5 calendar days between two sessions.
    - ``late_start`` / ``early_end``: tickers that begin after, or stop before,
      the rest of the panel.
    - ``gaps``: sessions missing inside a ticker's own first-to-last span.
    - ``jumps``: one-day close moves beyond ``JUMP_RATIO``, labelled when they
      match a common split ratio (a sign the adjustment is missing).
    """
    if list(prices.index.names) != store.INDEX_NAMES:
        raise ValueError(f"index must be {store.INDEX_NAMES}, got {list(prices.index.names)}")

    report: dict = {}
    changing_list = store.UNIVERSE_COLUMN in prices.columns
    duplicates = int(prices.index.duplicated().sum())
    report["duplicates"] = duplicates
    if duplicates:
        prices = prices[~prices.index.duplicated()]
    prices = prices.sort_index()

    tickers = sorted(prices.index.get_level_values("ticker").unique())
    expected = tickers if expected_tickers is None else sorted(expected_tickers)
    report["missing_tickers"] = sorted(set(expected) - set(tickers))

    # --- bad values, row by row -------------------------------------------
    ohlc = prices[["open", "high", "low", "close"]]
    bad = (
        ohlc.isna().any(axis=1)
        | (ohlc <= 0).any(axis=1)
        | (prices["high"] < prices["low"])
        | prices["volume"].isna()
        | (prices["volume"] < 0)
    )
    report["bad_values"] = [
        {"date": _day(date), "ticker": ticker} for date, ticker in prices.index[bad.to_numpy()]
    ]

    # --- calendar ----------------------------------------------------------
    close = prices["close"].unstack("ticker")
    present = close.notna()
    per_day = present.sum(axis=1)
    full_enough = per_day >= (per_day.median() if changing_list else len(tickers)) / 2
    calendar = close.index[full_enough.to_numpy()]
    report["thin_dates"] = [_day(d) for d in close.index[~full_enough.to_numpy()]]

    spacing = pd.Series(calendar[1:] - calendar[:-1], index=calendar[1:]).dt.days
    report["calendar_gaps"] = [
        {"from": _day(date - pd.Timedelta(days=days)), "to": _day(date), "calendar_days": int(days)}
        for date, days in spacing[spacing > MAX_CALENDAR_GAP_DAYS].items()
    ]

    # --- per-ticker coverage -------------------------------------------------
    late_start, early_end, gaps = {}, {}, {}
    on_calendar = present.loc[calendar].to_numpy()
    for column, ticker in enumerate(present.columns):
        have = on_calendar[:, column]
        if not have.any():
            gaps[ticker] = [_day(d) for d in calendar]
            continue
        first = int(have.argmax())
        last = len(have) - 1 - int(have[::-1].argmax())
        if first > 0:
            late_start[ticker] = _day(calendar[first])
        if last < len(have) - 1:
            early_end[ticker] = _day(calendar[last])
        inside = have[first : last + 1]
        if not inside.all():
            gaps[ticker] = [_day(d) for d in calendar[first : last + 1][~inside]]
    report["late_start"] = late_start
    report["early_end"] = early_end
    report["gaps"] = gaps

    # --- jumps (possible unadjusted splits) -----------------------------------
    # Forward-fill so a jump right after a gap is still measured against the
    # last known price.
    filled = close.ffill()
    ratio = (filled / filled.shift(1)).where(present)
    with np.errstate(invalid="ignore", divide="ignore"):
        flagged = np.abs(np.log(ratio)) > np.log(JUMP_RATIO)
    jumps = []
    for row, column in np.argwhere(flagged.to_numpy()):
        date, ticker = ratio.index[row], ratio.columns[column]
        r = float(ratio.iat[row, column])
        jumps.append(
            {
                "date": _day(date),
                "ticker": ticker,
                "close_ratio": round(r, 4),
                "looks_like": _nearest_split(r),
            }
        )
    report["jumps"] = jumps

    report["summary"] = {
        "tickers": len(tickers),
        "sessions": len(calendar),
        "first_date": _day(calendar[0]) if len(calendar) else None,
        "last_date": _day(calendar[-1]) if len(calendar) else None,
        "rows": len(prices),
    }
    problem_keys = [
        "duplicates",
        "missing_tickers",
        "bad_values",
        "thin_dates",
        "calendar_gaps",
        "late_start",
        "early_end",
        "gaps",
        "jumps",
    ]
    report["not_counted"] = list(EXPECTED_WITH_CHANGING_LIST) if changing_list else []
    report["ok"] = not any(report[key] for key in problem_keys if key not in report["not_counted"])
    return report


def format_report(report: dict, max_items: int = 10) -> str:
    """Render a ``check_prices`` report as readable text."""
    s = report["summary"]
    headline = (
        f"{s['tickers']} tickers, {s['sessions']} sessions, "
        f"{s['first_date']} to {s['last_date']}, {s['rows']} rows"
    )
    lines = [headline]

    not_counted = report.get("not_counted", [])

    def section(title: str, key: str) -> None:
        items = report[key]
        if not items:
            return
        if isinstance(items, int):
            lines.append(f"  {title}: {items}")
            return
        entries = list(items.items()) if isinstance(items, dict) else list(items)
        if key in not_counted:
            # Expected in such a cache, and there can be thousands: a count is enough.
            lines.append(f"  {title}: {len(entries)} (expected with a changing stock list)")
            return
        lines.append(f"  {title}: {len(entries)}")
        for entry in entries[:max_items]:
            lines.append(f"    {entry}")
        if len(entries) > max_items:
            lines.append(f"    ... and {len(entries) - max_items} more")

    section("duplicate rows", "duplicates")
    section("missing tickers", "missing_tickers")
    section("rows with bad values", "bad_values")
    section("thin dates (under half the tickers present)", "thin_dates")
    section("calendar gaps", "calendar_gaps")
    section("tickers starting late", "late_start")
    section("tickers ending early", "early_end")
    section("tickers with missing sessions", "gaps")
    section("one-day jumps (possible unadjusted splits)", "jumps")
    lines.append("checks: OK" if report["ok"] else "checks: PROBLEMS FOUND (see above)")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check the cached prices for gaps and splits.")
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="also check the sealed test period (only works when unsealed)",
    )
    args = parser.parse_args(argv)
    try:
        prices = load_prices(include_test=args.include_test)
    except (SealedTestError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 2
    # Only the fixed Yahoo list has tickers that must all be there.
    expected = None if store.UNIVERSE_COLUMN in prices.columns else UNIVERSE
    report = check_prices(prices, expected_tickers=expected)
    print(format_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

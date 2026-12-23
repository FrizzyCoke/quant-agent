"""Company financials as they were known on each day.

Prices tell how a stock moved. Financials tell how the company is doing:
what it sold, what it earned, what it owns and owes. This module turns a
table of quarterly reports into a daily table with one row per row of the
prices, so that research code can use a company's numbers the same way it
uses a price of that day.

The rule that matters
---------------------
A number may be used only from the moment the public could have read it. A
company's third quarter ends in September, but the report is filed weeks
later, and sometimes the company corrects it a year after that. A backtest
that uses the September numbers in October, or the corrected ones at any
time, has seen the future. So here:

* **A report counts from the day after it was filed.** A row dated t holds
  the latest report filed *before* t. Filings can arrive after the market
  has closed, so the filing day itself is not used.
* **As first reported.** The reports table must hold the numbers of the
  original filing. A later correction (a restatement) is never applied to
  earlier days. The source decides this: see ``data.sharadar.read_reports``.
* **Never older news over newer.** When a company files a late report for a
  quarter that an earlier filing has already moved past, the row keeps the
  newer quarter.
* **Old reports expire.** After ``STALE_AFTER_DAYS`` without a new filing
  the columns go blank. A company that has stopped reporting should not
  look cheap forever on its last good year.

``check_point_in_time`` tests the first three on the finished table: it hides
every report filed on or after a date, builds the table again, and compares.

The columns
-----------
``COLUMNS`` lists them. All money is in US dollars. "Last four quarters"
numbers are sums over the year up to the latest report (trailing twelve
months), which removes the seasons. Every column except ``marketcap`` and
``days_since_report`` changes only on the days a new report becomes visible,
about four times a year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# A report's numbers are used for at most this many calendar days after it
# was filed. Quarterly filers file about every 91 days, so only a company
# that has stopped reporting gets this far.
STALE_AFTER_DAYS = 550

# What a reports table must have besides ``REPORT_VALUES``.
REPORT_KEYS = ("ticker", "filed", "period", "quarter")

# Numbers taken from each report as they are. ``shares`` is an input only: see
# ``SHARE_CHANGE``.
REPORT_VALUES = (
    "revenue",
    "gp",
    "opinc",
    "netinc",
    "ncfo",
    "capex",
    "revenue_q",
    "netinc_q",
    "assets",
    "equity",
    "debt",
    "cash",
    "shares",
)
# Columns of the same quarter one year earlier, added by ``point_in_time``.
YEAR_AGO = {
    "revenue_q_yago": "revenue_q",
    "netinc_q_yago": "netinc_q",
    "shares_yago": "shares",
}
# The share count itself is not a column of the daily table. Sources state it
# on today's split basis: a company that split four for one in 2022 has four
# times its real 2015 count in a 2015 row, so the level of the number tells
# which companies split later, and those are the ones whose price went up.
# Two things made from it do not depend on the basis and are columns: the
# market value (shares times a price on the same basis) and the change in the
# count over a year.
SHARE_CHANGE = "share_change"

# Every column of the daily table, with what it means. The research agent is
# shown this text, so it is written for someone who will write code from it.
COLUMNS: dict[str, str] = {
    "revenue": "sales, last four reported quarters",
    "gp": "gross profit (sales minus the direct cost of what was sold), last four quarters",
    "opinc": "operating income (profit before interest and tax), last four quarters",
    "netinc": "net income to common shareholders, last four quarters",
    "ncfo": "cash flow from operations, last four quarters",
    "capex": "capital expenditure, last four quarters; negative when the company spends",
    "revenue_q": "sales of the latest reported quarter alone",
    "netinc_q": "net income to common shareholders of the latest reported quarter alone",
    "revenue_q_yago": "revenue_q of the same quarter one year earlier, as first reported",
    "netinc_q_yago": "netinc_q of the same quarter one year earlier, as first reported",
    "assets": "total assets at the end of the latest reported quarter",
    "equity": "shareholders' equity (book value) at the end of the latest reported quarter",
    "debt": "total debt at the end of the latest reported quarter",
    "cash": "cash and equivalents at the end of the latest reported quarter",
    "share_change": (
        "shares outstanding on the latest report over those of the same quarter one year "
        "earlier, minus 1; positive when the company issued shares, negative when it bought back"
    ),
    "marketcap": (
        "market value of the company: shares outstanding x that day's traded price; "
        "changes every day"
    ),
    "days_since_report": "calendar days since the latest report was filed (1 or more)",
}

# How a row comes to hold a report, in one sentence, for prompts and reports.
RULE = (
    "A row dated t holds the latest report filed before t, with the numbers as first "
    "reported (later corrections are never applied to earlier days), and goes blank "
    f"{STALE_AFTER_DAYS} days after the last filing"
)


class FundamentalsError(ValueError):
    """The reports table is not as expected. The message is safe to show."""


def _quarter_number(quarter: pd.Series) -> pd.Series:
    """Calendar quarters counted from year 0, so that one year earlier is minus four."""
    return quarter.dt.year * 4 + (quarter.dt.month - 1) // 3


def point_in_time(reports: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Order the reports the way a reader of the time met them.

    ``reports`` has one row per filing: ``ticker``, ``filed`` (the day it was
    filed), ``period`` (the last day of the fiscal quarter it covers),
    ``quarter`` (the calendar quarter that quarter is counted as, as a date in
    it) and the columns in ``REPORT_VALUES``.

    Returns the filings that told a reader something new, sorted by ticker
    and filing day, with the year-ago columns and the change in the share
    count added, and counts of the rows that were left out:

    * ``filed_before_period_end``: a filing dated before the quarter it
      reports ended. The date is wrong, so the row is not used.
    * ``same_day``: several filings of one company on one day. The one for
      the latest quarter is kept.
    * ``older_than_known``: a filing for a quarter no later than one already
      filed, such as a late report or a second filing for the same quarter.
      The earlier filing stands: it is the first report.
    """
    missing = [name for name in (*REPORT_KEYS, *REPORT_VALUES) if name not in reports.columns]
    if missing:
        raise FundamentalsError(f"the reports table has no {missing} column")
    table = reports[[*REPORT_KEYS, *REPORT_VALUES]].copy()
    for name in ("filed", "period", "quarter"):
        table[name] = pd.to_datetime(table[name]).astype("datetime64[ns]")
    table = table.dropna(subset=list(REPORT_KEYS))
    table["ticker"] = table["ticker"].astype(str)
    notes = {"filed_before_period_end": int((table["filed"] < table["period"]).sum())}
    table = table[table["filed"] >= table["period"]]

    # The same quarter a year earlier, as it was first filed. Looked up among
    # all filings, before any is set aside as old news: a late report still
    # says what that quarter's numbers were.
    first = table.sort_values(["ticker", "filed", "period"], kind="stable")
    first = first.assign(number=_quarter_number(first["quarter"]))
    first = first.drop_duplicates(["ticker", "number"], keep="first")
    year_ago = first[["ticker", "number", "filed", *YEAR_AGO.values()]].rename(
        columns={"filed": "filed_yago", **{old: new for new, old in YEAR_AGO.items()}}
    )
    year_ago["number"] += 4

    table = table.sort_values(["ticker", "filed", "period"], kind="stable")
    before = len(table)
    table = table.drop_duplicates(["ticker", "filed"], keep="last")
    notes["same_day"] = before - len(table)
    newest = table.groupby("ticker", sort=False)["period"].cummax()
    newest_before = newest.groupby(table["ticker"], sort=False).shift()
    news = newest_before.isna() | (table["period"] > newest_before)
    notes["older_than_known"] = int((~news).sum())
    table = table[news]

    table = table.assign(number=_quarter_number(table["quarter"]))
    table = table.merge(year_ago, on=["ticker", "number"], how="left")
    # A year-ago quarter filed after this report was not known when it came out.
    unknown = ~(table["filed_yago"] <= table["filed"])
    for name in YEAR_AGO:
        table[name] = table[name].where(~unknown)
    table[SHARE_CHANGE] = table["shares"] / table["shares_yago"].where(table["shares_yago"] > 0) - 1
    table = table.drop(columns=["number", "filed_yago"])
    table = table.sort_values(["ticker", "filed"], kind="stable").reset_index(drop=True)
    return table, notes


def price_per_share(prices: pd.DataFrame, split_close: pd.Series | None) -> pd.Series:
    """The price to multiply shares by, per row of ``prices``.

    The cache holds total-return prices: past closes are scaled down for the
    dividends paid since. Shares times such a price is not what the company
    was worth. ``split_close`` is the close adjusted for splits only, on the
    same split basis as the share counts in the reports. Where it is missing
    (the bar that books a failed company's final loss has none), the last
    known ratio of the two prices is carried forward. Without ``split_close``
    the cache's close is used as it is, which is right when no dividends are
    in the prices.
    """
    close = prices["close"].astype("float64")
    if split_close is None:
        return close
    split_close = split_close.reindex(prices.index).astype("float64")
    ratio = (split_close / close).where(split_close > 0)
    # Carried forward in time within each ticker, whatever order the rows are in.
    in_time_order = prices.index.get_level_values("date").is_monotonic_increasing
    if not in_time_order:
        ratio = ratio.sort_index(level="date", sort_remaining=False, kind="stable")
    ratio = ratio.groupby(level="ticker", sort=False).ffill()
    return close * (ratio if in_time_order else ratio.reindex(prices.index))


def build_panel(
    prices: pd.DataFrame,
    reports: pd.DataFrame,
    split_close: pd.Series | None = None,
    *,
    stale_after: int = STALE_AFTER_DAYS,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The financials known on each day, one row per row of ``prices``.

    ``prices`` is the cache's (date, ticker) table; only its index and its
    ``close`` are used. ``reports`` is described in ``point_in_time`` and
    ``split_close`` in ``price_per_share``. Returns a float32 table with the
    columns of ``COLUMNS`` on the index of ``prices``, and the counts from
    ``point_in_time``. Rows of a ticker before its first report, and all rows
    of a ticker without reports, are missing values.
    """
    known, notes = point_in_time(reports)
    index = prices.index
    rows = pd.DataFrame(
        {
            "date": pd.DatetimeIndex(index.get_level_values("date")).as_unit("ns"),
            "ticker": index.get_level_values("ticker").astype(str),
            "order": np.arange(len(index)),
        }
    )
    known = known[known["ticker"].isin(set(rows["ticker"]))]
    notes["reports_used"] = len(known)
    # For each row, the last report filed strictly before the row's day.
    merged = pd.merge_asof(
        rows.sort_values("date", kind="stable"),
        known.sort_values("filed", kind="stable"),
        left_on="date",
        right_on="filed",
        by="ticker",
        allow_exact_matches=False,
    ).sort_values("order", kind="stable")

    age = (merged["date"] - merged["filed"]).dt.days.to_numpy(dtype="float64")
    fresh = age <= stale_after  # False where there is no report at all
    values = {
        name: np.where(fresh, merged[name].to_numpy(dtype="float64"), np.nan)
        for name in (*REPORT_VALUES, *YEAR_AGO, SHARE_CHANGE)
    }
    values["marketcap"] = values["shares"] * price_per_share(prices, split_close).to_numpy()
    values["days_since_report"] = np.where(fresh, age, np.nan)
    panel = pd.DataFrame(
        {name: values[name].astype("float32") for name in COLUMNS}, index=index, copy=False
    )
    return panel, notes


def check_point_in_time(
    prices: pd.DataFrame,
    reports: pd.DataFrame,
    panel: pd.DataFrame,
    split_close: pd.Series | None = None,
    *,
    n_cuts: int = 3,
    max_tickers: int | None = 200,
    stale_after: int = STALE_AFTER_DAYS,
) -> dict:
    """Hide the future and see whether the past of the financials changes.

    For ``n_cuts`` days spread over the calendar, every report filed on or
    after the day and every price after it are removed, the table is built
    again, and its rows up to that day are compared with the same rows of
    ``panel``. If a row dated t used anything filed on or after t, such as a
    report on its own filing day, a restated number that replaced the first
    one, or a year-ago figure filed later, the two differ.

    ``max_tickers`` limits the check to an evenly spread sample of the
    tickers, to keep it quick on a full cache; None checks all of them.
    Returns ``{"ok", "cuts", "tickers", "n_compared", "violations"}``.
    """
    dates = prices.index.get_level_values("date")
    calendar = dates.unique().sort_values()
    if len(calendar) < n_cuts + 2:
        raise ValueError("not enough days to check")
    positions = np.linspace(0, len(calendar) - 1, n_cuts + 2)[1:-1].round().astype(int)
    cuts = calendar[np.unique(positions)]
    tickers = prices.index.get_level_values("ticker")
    names = tickers.unique().sort_values()
    if max_tickers is not None and len(names) > max_tickers:
        names = names[np.linspace(0, len(names) - 1, max_tickers).round().astype(int)]
    chosen = tickers.isin(names)
    filed = pd.to_datetime(reports["filed"])
    if split_close is not None:
        split_close = split_close.reindex(prices.index)

    violations: list[dict] = []
    n_compared = 0
    for cut in cuts:
        keep = chosen & (dates <= cut)
        earlier = prices[keep]
        again, _ = build_panel(
            earlier,
            reports[(filed < cut).to_numpy()],
            None if split_close is None else split_close[keep],
            stale_after=stale_after,
        )
        was = panel[keep]
        a, b = was.to_numpy(dtype="float64"), again.to_numpy(dtype="float64")
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        n_compared += int((~np.isnan(a)).sum())
        if not same.all():
            row, column = np.argwhere(~same)[0]
            day, ticker = earlier.index[row]
            violations.append(
                {
                    "cut": pd.Timestamp(cut).date().isoformat(),
                    "n_changed": int((~same).sum()),
                    "first_date": pd.Timestamp(day).date().isoformat(),
                    "first_ticker": str(ticker),
                    "first_column": str(panel.columns[column]),
                }
            )
    return {
        "ok": not violations,
        "cuts": [pd.Timestamp(cut).date().isoformat() for cut in cuts],
        "tickers": len(names),
        "n_compared": n_compared,
        "violations": violations,
    }


def coverage(panel: pd.DataFrame, listed: pd.Series | None = None) -> dict[str, float]:
    """Share of rows that have a value, per column, among tradable rows if ``listed`` is given."""
    rows = panel if listed is None else panel[listed.reindex(panel.index).to_numpy(dtype=bool)]
    if rows.empty:
        return {str(name): 0.0 for name in panel.columns}
    return {str(name): round(float(share), 4) for name, share in rows.notna().mean().items()}


def describe_columns() -> str:
    """The columns and their meaning, one per line."""
    return "\n".join(f"- {name}: {meaning}" for name, meaning in COLUMNS.items())

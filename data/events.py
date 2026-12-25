"""Company events, insider trades and industry labels as they were known on each day.

Prices say how a stock moved and financials how the company is doing. This
module adds what happened at the company in between: the reports of material
events it had to file, what its own directors and officers did with their own
money, how the market took its latest results, and which industry it belongs
to. Like ``data.fundamentals`` it turns tables of dated records into a daily
table with one row per row of the prices.

What goes in
------------
* ``filings``: one row per company, filing day and kind of event (``ticker``,
  ``filed``, ``kind``). The kinds are the keys of ``EVENT_KINDS``, plus
  ``FILING`` for "the company filed a report of a material event that day",
  whatever was in it. There is no text and no detail: a record says that a
  company reported, say, a change among its officers, not who or why.
* ``trades``: one row per trade of a director or officer in the company's
  own shares on the open market (``ticker``, ``filed``, ``person``, ``side``
  +1 for a purchase and -1 for a sale, ``usd``). Grants, option exercises,
  gifts and shares withheld for tax are not trades in this sense and are left
  out by whoever reads the source.
* ``groups``: the sector and the industry of each company as codes
  (``ticker``, ``since``, ``sector``, ``industry``); ``since`` is empty for
  the label a company starts with and a date for a label it changed to.

The rule that matters
---------------------
A record may be used only from the moment the public could have read it.

* **A filing counts from the day after it was filed.** A row dated t counts
  filings made *before* t. Filings arrive after the market has closed as
  often as before, so the filing day itself is not used. The day of the event
  or of the trade, which is earlier, is never used for timing.
* **The reaction to results is known once it has happened.** It is the
  stock's return over the three trading days around the filing (the day
  before it, the day of it and the day after), minus the median stock's
  return over the same days. The day after is part of it, so a new
  announcement reaches the rows from that day on, and both columns about
  results change together.
* **Old events fade.** After ``EVENT_MEMORY_DAYS`` an event no longer shows.

``check_point_in_time`` tests this on the finished table: it hides every
filing made on or after a date and every price after it, builds the table
again and compares. The dates are chosen among days on which something was
filed, since only such a day can show a filing used a day early. The industry
labels are outside that check. They come
from a list of companies as it stands today, corrected for the changes the
source has on record, so a company whose business changed without such a
record carries today's label throughout.

The columns
-----------
``COLUMNS`` lists them. Counts and dollars are true zeros when nothing was
filed. They are missing where the source cannot say: before it begins, for a
company it has no record of at all, and on the rows that would need a day of
filings it ends before (``Coverage``). A zero there would claim "nothing was
filed" of a company nobody looked at.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

# An event shows in the ``days_since_`` columns for this many calendar days.
EVENT_MEMORY_DAYS = 365
# Windows, in calendar days, over which filings and insider trades are counted.
FILINGS_WINDOW = 90
INSIDER_WINDOWS = (90, 365)
# Trading days before the filing day, and after it, in the reaction to results.
REACTION_DAYS_BEFORE, REACTION_DAYS_AFTER = 1, 1

# The kind that marks "a report of a material event was filed", of any content.
FILING = "filing"
EARNINGS = "earnings"
# The kinds of event with a column of their own, and what each means. The text
# completes "calendar days since the company last ...".
EVENT_KINDS: dict[str, str] = {
    EARNINGS: "announced its quarterly or annual results",
    "officer_change": (
        "reported that a director or senior officer left, joined or got a new pay "
        "arrangement (the record does not say which, or who)"
    ),
    "agreement": (
        "signed a material agreement (of any kind: a merger, a loan, a large contract; the "
        "record does not say which)"
    ),
    "acquisition": "completed the purchase or the sale of a business or of large assets",
    "new_debt": "took on a material new debt or a similar obligation",
    "writeoff": "announced restructuring costs or wrote down the value of its assets",
    "equity_sale": "sold new shares privately, outside a public offering",
    "trouble": (
        "reported one of: bankruptcy, a debt called in early, a warning from its exchange "
        "that it may be delisted, a notice that a financial report will be late, earlier "
        "financial statements that can no longer be relied on, a change of auditor"
    ),
    "activist": (
        "had an investor disclose a stake of more than 5% together with possible plans to "
        "influence the company (Schedule 13D)"
    ),
    "takeover": "became the target of a tender offer for its shares, or changed hands",
}

# The two columns that label a company's line of business.
GROUP_COLUMNS = ("sector", "industry")

_GROUP_USE = (
    "The numbers are labels without meaning or order, reshuffled for every strategy file: "
    "group by them, never use one as a feature and never pick one out"
)


def _columns() -> dict[str, str]:
    columns = {
        f"days_since_{EARNINGS}": (
            f"calendar days since the company last {EVENT_KINDS[EARNINGS]}; changes on the "
            "trading day after the filing"
        ),
        "earnings_reaction": (
            "the stock's return over the three trading days around that announcement (the "
            "day before the filing, the day of it and the day after) minus the median stock's "
            "return over the same days; 0.05 is five percentage points better than the market"
        ),
    }
    for kind, meaning in EVENT_KINDS.items():
        if kind != EARNINGS:
            columns[f"days_since_{kind}"] = f"calendar days since the company last {meaning}"
    columns[f"filings_{FILINGS_WINDOW}d"] = (
        f"number of days in the last {FILINGS_WINDOW} on which the company filed a report of "
        "a material event (form 8-K), whatever it was about"
    )
    for window in INSIDER_WINDOWS:
        columns[f"insider_buyers_{window}d"] = (
            "number of different directors and officers who bought the company's shares on "
            f"the open market with their own money, in filings of the last {window} days"
        )
        columns[f"insider_sellers_{window}d"] = (
            "number of different directors and officers who sold shares on the open market, "
            f"in filings of the last {window} days"
        )
    short = INSIDER_WINDOWS[0]
    columns[f"insider_buy_usd_{short}d"] = (
        f"dollars those purchases came to, in filings of the last {short} days"
    )
    columns[f"insider_sell_usd_{short}d"] = (
        f"dollars those sales came to, in filings of the last {short} days"
    )
    columns["sector"] = f"the company's sector, as a code (about a dozen sectors). {_GROUP_USE}"
    columns["industry"] = (
        "the company's industry, as a code (about fifty industries, finer than the sector). "
        "Same rules as sector"
    )
    return columns


# Every column of the daily table, with what it means. The research agent is
# shown this text, so it is written for someone who will write code from it.
COLUMNS: dict[str, str] = _columns()
# The columns made from the insider trades, and those made from the filings.
# Each set comes from one source and is blank where that source cannot speak.
TRADE_COLUMNS = tuple(name for name in COLUMNS if name.startswith("insider_"))
FILING_COLUMNS = tuple(
    name for name in COLUMNS if name not in TRADE_COLUMNS and name not in GROUP_COLUMNS
)

# How a row comes to hold a record, in one sentence, for prompts and reports.
RULE = (
    "A row dated t counts only filings made before t (the filing day itself is not used, and "
    "neither is the earlier day of the event or the trade), and an event stops showing "
    f"{EVENT_MEMORY_DAYS} days after its filing"
)

# Tickers are packed into one sorted integer with the day, so that "the last
# record of this ticker up to this day" is one binary search over all tickers.
_DAY_BITS = 20  # days since 1970 stay below 2**20 until the year 4840


class EventsError(ValueError):
    """A table of records is not as expected. The message is safe to show."""


@dataclass(frozen=True)
class Coverage:
    """What a table of records covers, as far as whoever read it can say.

    ``tickers``: the companies the source has any record of, of whatever
    kind, also of kinds that are not read. None when that is not known, and
    every company is then taken as covered. ``until``: the last day the source
    has a record of, for any company. None when it has no end.

    A company outside ``tickers`` gets blanks, and so does every row that
    would need a day of filings the source does not have. A row dated t
    counts the filings made before t, and the source has those of every day
    up to ``until``. So the rows up to the first day after ``until`` on which
    companies can file (``next_filing_day``) are complete: over a weekend or
    a holiday nothing was filed that the source could lack, and the row of
    the Monday after a file that ends on Friday is as good as Friday's. The
    rows after that day would need its filings too, and "no filing since" is
    not something the source can say of a day it ends before.

    Both are facts about the source as a whole. They are given from outside
    and never worked out from the records passed to ``build_panel``, so that
    hiding later records (``check_point_in_time``) cannot change them.
    """

    tickers: frozenset[str] | None = None
    until: pd.Timestamp | None = None


def next_filing_day(day) -> pd.Timestamp:
    """The first day after ``day`` on which the SEC takes filings.

    Its filing system is open on weekdays that are not federal holidays, and
    a filing is dated by such a day. That is not the stock market's calendar:
    companies file on Good Friday, when the market is closed, and cannot on
    Columbus Day or Veterans Day, when it is open. A holiday this calendar
    does not know of (one declared for a single year) counts as a day with
    filings, which errs towards a blank.
    """
    day = pd.Timestamp(day).normalize()
    week = pd.Timedelta(days=7)
    closed = USFederalHolidayCalendar().holidays(day - week, day + 2 * week)
    # From the last open day up to ``day``, one open day on.
    following = np.busday_offset(
        day.to_numpy().astype("datetime64[D]"),
        1,
        roll="backward",
        holidays=closed.to_numpy(dtype="datetime64[D]"),
    )
    return pd.Timestamp(following)


def _day_numbers(values) -> np.ndarray:
    """Whole days since 1970 as int64; a missing date becomes 0."""
    days = pd.DatetimeIndex(pd.to_datetime(values)).to_numpy(dtype="datetime64[D]")
    numbers = days.astype("int64")
    numbers[np.isnat(days)] = 0
    return numbers


def _keys(code: np.ndarray, day: np.ndarray) -> np.ndarray:
    return (code.astype("int64") << _DAY_BITS) + day.astype("int64")


class _Rows:
    """The rows of the price panel as ticker codes and day numbers."""

    def __init__(self, index: pd.MultiIndex) -> None:
        position = list(index.names).index("ticker")
        self.names = index.levels[position].astype(str)
        self.code = np.asarray(index.codes[position], dtype="int64")
        self.day = _day_numbers(index.get_level_values("date"))
        self.key = _keys(self.code, self.day)

    def codes_of(self, tickers: pd.Series) -> np.ndarray:
        """The code of each ticker, -1 for one that has no row."""
        return self.names.get_indexer(tickers.astype(str))


class _Records:
    """Dated records of many tickers, sorted for lookups from the rows."""

    def __init__(self, code: np.ndarray, visible: np.ndarray, **values: np.ndarray) -> None:
        key = _keys(code, visible)
        order = np.argsort(key, kind="stable")
        self.key = key[order]
        self.code = code[order]
        self.values = {name: np.asarray(value)[order] for name, value in values.items()}

    def last(self, rows: _Rows, name: str) -> np.ndarray:
        """For each row, ``name`` of its ticker's last visible record; NaN where there is none."""
        if not len(self.key):
            return np.full(len(rows.key), np.nan)
        position = np.searchsorted(self.key, rows.key, side="right") - 1
        found = position >= 0
        found[found] = self.code[position[found]] == rows.code[found]
        taken = self.values[name][np.where(found, position, 0)].astype("float64")
        return np.where(found, taken, np.nan)

    def total(self, rows: _Rows, name: str, window: int | None = None) -> np.ndarray:
        """For each row, the sum of ``name`` over its ticker's visible records.

        With ``window``, over those that became visible in the last
        ``window`` days, the row's own day included. Without, over all of
        them, which is right only for values that sum to zero within every
        ticker (see ``_distinct``).
        """
        running = np.concatenate([[0], np.cumsum(self.values[name].astype("int64"))])
        upto = running[np.searchsorted(self.key, rows.key, side="right")]
        if window is None:
            return upto
        return upto - running[np.searchsorted(self.key, rows.key - window, side="right")]


def _distinct(code: np.ndarray, who: np.ndarray, filed: np.ndarray, window: int) -> _Records:
    """Records whose running total is the number of different people seen in a window.

    A person counts on the days t with a filing of theirs in [t - window,
    t - 1]: from the day after a filing for ``window`` days, and filings that
    follow each other within the window make one unbroken stretch. Each
    stretch becomes +1 on its first day and -1 on the day after its last, so
    the sum of everything up to a day is the number of people in a stretch.
    """
    order = np.lexsort((filed, who, code))
    code, who, filed = code[order], who[order], filed[order]
    new = np.ones(len(code), dtype=bool)
    new[1:] = (code[1:] != code[:-1]) | (who[1:] != who[:-1]) | (filed[1:] - filed[:-1] > window)
    last = np.ones(len(code), dtype=bool)
    last[:-1] = new[1:]
    return _Records(
        np.concatenate([code[new], code[last]]),
        np.concatenate([filed[new] + 1, filed[last] + window + 1]),
        change=np.concatenate([np.ones(new.sum(), "int64"), -np.ones(last.sum(), "int64")]),
    )


def market_returns(prices: pd.DataFrame) -> pd.Series:
    """The median stock's return on each trading day, over the tradable rows when they are marked.

    Indexed by every day of ``prices``, in order: it also serves as the
    trading calendar. A day with no return to take the median of is 0.
    """
    if not prices.index.is_monotonic_increasing:
        prices = prices.sort_index()  # "the row before" must be the day before
    close = prices["close"].astype("float64")
    change = close / close.groupby(level="ticker", sort=False).shift() - 1
    if "in_universe" in prices.columns:
        change = change[prices["in_universe"].to_numpy(dtype=bool)]
    calendar = prices.index.get_level_values("date").unique().sort_values()
    median = change.groupby(level="date").median()
    return median.reindex(calendar).fillna(0.0).rename("market")


def _clean(table: pd.DataFrame, columns: tuple[str, ...], what: str) -> pd.DataFrame:
    missing = [name for name in columns if name not in table.columns]
    if missing:
        raise EventsError(f"the {what} table has no {missing} column")
    table = table[list(columns)].copy()
    # Whole days: a time of day would make one day count as two.
    table["filed"] = pd.to_datetime(table["filed"]).astype("datetime64[ns]").dt.normalize()
    return table.dropna(subset=["ticker", "filed"])


def _earnings(
    filed: pd.DataFrame, rows: _Rows, close: np.ndarray, market: pd.Series
) -> tuple[_Records, int]:
    """The results announcements with the market's reaction, visible once it is complete."""
    calendar = _day_numbers(market.index)
    # In filing order, so that of two announcements that become visible on the
    # same day the later one is the last.
    filed = filed.sort_values("day", kind="stable")
    code, day = filed["code"].to_numpy(), filed["day"].to_numpy()
    # The first trading day on or after the filing day, and the day after it.
    at = np.searchsorted(calendar, day, side="left")
    complete = at + REACTION_DAYS_AFTER < len(calendar)
    code, day, at = code[complete], day[complete], at[complete]
    first, last = at - REACTION_DAYS_BEFORE - 1, at + REACTION_DAYS_AFTER

    order = np.argsort(rows.key, kind="stable")
    sorted_keys = rows.key[order]

    def close_on(position: np.ndarray) -> np.ndarray:
        wanted = _keys(code, calendar[np.clip(position, 0, len(calendar) - 1)])
        found = np.clip(np.searchsorted(sorted_keys, wanted), 0, len(sorted_keys) - 1)
        hit = (sorted_keys[found] == wanted) & (position >= 0)
        return np.where(hit, close[order[found]], np.nan)

    # Clipped so that a day on which the median stock lost everything (possible only in a
    # panel of one or two tickers) does not turn every later reaction into a blank.
    daily = np.clip(market.to_numpy(dtype="float64"), -0.99, None)
    growth = np.concatenate([[0.0], np.cumsum(np.log1p(daily))])
    with np.errstate(divide="ignore", invalid="ignore"):
        own = close_on(last) / close_on(first) - 1
    of_market = np.exp(growth[last + 1] - growth[np.clip(first + 1, 0, None)]) - 1
    reaction = np.where(np.isfinite(own), own - of_market, np.nan)
    return _Records(code, calendar[last], filed=day, reaction=reaction), int((~complete).sum())


def build_panel(
    prices: pd.DataFrame,
    filings: pd.DataFrame,
    trades: pd.DataFrame,
    groups: pd.DataFrame | None = None,
    *,
    market: pd.Series | None = None,
    filings_cover: Coverage | None = None,
    trades_cover: Coverage | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """What was known of each company's events on each day, one row per row of ``prices``.

    ``prices`` is the cache's (date, ticker) table; its index, its ``close``
    and, when it has one, its ``in_universe`` column are used. ``filings``,
    ``trades`` and ``groups`` are described at the top of this module.
    ``market`` is ``market_returns`` of the whole panel; it is given when
    ``prices`` holds only some of the tickers, so that the calendar and the
    market's return are still those of all of them. ``filings_cover`` and
    ``trades_cover`` say what each source covers (``Coverage``); the columns
    made from a source are blank outside it.

    Returns a float32 table with the columns of ``COLUMNS`` on the index of
    ``prices``, and counts of what was used and left out.
    """
    filings = _clean(filings, ("ticker", "filed", "kind"), "filings")
    trades = _clean(trades, ("ticker", "filed", "person", "side", "usd"), "trades")
    unknown = sorted(set(filings["kind"]) - set(EVENT_KINDS) - {FILING})
    if unknown:
        raise EventsError(f"the filings table has kinds that are not known: {unknown[:10]}")
    if market is None:
        market = market_returns(prices)
    rows = _Rows(prices.index)
    notes: dict[str, int] = {}
    values: dict[str, np.ndarray] = {}

    # Counts are zeros, not blanks, once the source has begun: no filing is
    # information too. Before its first record nothing is known either way.
    # The first record is that of the table as given, whatever tickers the
    # rows are of, so that a build for some of the tickers agrees with one for all.
    def once_begun(first_day: int | None, counted: np.ndarray) -> np.ndarray:
        begun = rows.day > first_day if first_day is not None else np.zeros(len(rows.day), bool)
        return np.where(begun, counted.astype("float64"), np.nan)

    def first_day_of(table: pd.DataFrame) -> int | None:
        return int(_day_numbers(table["filed"]).min()) if len(table) else None

    def outside(cover: Coverage | None) -> np.ndarray:
        """The rows the source cannot speak of."""
        out = np.zeros(len(rows.day), dtype=bool)
        if cover is None:
            return out
        if cover.tickers is not None:
            out |= ~rows.names.isin(list(cover.tickers))[rows.code]
        if cover.until is not None:
            # Not "more than a day after": that blanks every Monday after a
            # file that ends on Friday, and with it the row a prediction is
            # made from.
            out |= rows.day > int(_day_numbers([next_filing_day(cover.until)])[0])
        return out

    filings = filings.drop_duplicates()
    first_filing = first_day_of(filings)
    filings = filings.assign(
        code=rows.codes_of(filings["ticker"]), day=_day_numbers(filings["filed"])
    )
    filings = filings[filings["code"] >= 0]
    notes["filings_used"] = int((filings["kind"] == FILING).sum())

    def days_since(records: _Records) -> np.ndarray:
        age = rows.day - records.last(rows, "filed")
        return np.where(age <= EVENT_MEMORY_DAYS, age, np.nan)

    close = prices["close"].to_numpy(dtype="float64")
    announced, too_recent = _earnings(filings[filings["kind"] == EARNINGS], rows, close, market)
    notes["results_announcements"] = len(announced.key)
    notes["results_awaiting_the_next_day"] = too_recent
    age = days_since(announced)
    values[f"days_since_{EARNINGS}"] = age
    values["earnings_reaction"] = np.where(np.isnan(age), np.nan, announced.last(rows, "reaction"))
    for kind in EVENT_KINDS:
        if kind == EARNINGS:
            continue
        of_kind = filings[filings["kind"] == kind]
        day = of_kind["day"].to_numpy()
        values[f"days_since_{kind}"] = days_since(
            _Records(of_kind["code"].to_numpy(), day + 1, filed=day)
        )

    any_filing = filings[filings["kind"] == FILING]
    day = any_filing["day"].to_numpy()
    records = _Records(any_filing["code"].to_numpy(), day + 1, one=np.ones(len(day), "int64"))
    values[f"filings_{FILINGS_WINDOW}d"] = once_begun(
        first_filing, records.total(rows, "one", FILINGS_WINDOW)
    )

    from_filings = list(values)
    trades = trades.dropna(subset=["person", "side", "usd"])
    trades = trades[trades["side"].isin([1, -1]) & (trades["usd"] > 0)]
    first_trade = first_day_of(trades)
    trades = trades.assign(code=rows.codes_of(trades["ticker"]), day=_day_numbers(trades["filed"]))
    trades = trades[trades["code"] >= 0]
    notes["insider_trades_used"] = len(trades)
    # People are told apart by name within a company; the name itself is not kept.
    person = pd.factorize(trades["person"].astype(str))[0]
    for side, name in ((1, "buy"), (-1, "sell")):
        chosen = (trades["side"] == side).to_numpy()
        code, day = trades["code"].to_numpy()[chosen], trades["day"].to_numpy()[chosen]
        for window in INSIDER_WINDOWS:
            people = _distinct(code, person[chosen], day, window)
            values[f"insider_{name}ers_{window}d"] = once_begun(
                first_trade, people.total(rows, "change")
            )
        dollars = np.rint(trades["usd"].to_numpy(dtype="float64")[chosen]).astype("int64")
        short = INSIDER_WINDOWS[0]
        values[f"insider_{name}_usd_{short}d"] = once_begun(
            first_trade, _Records(code, day + 1, usd=dollars).total(rows, "usd", short)
        )

    for cover, names in (
        (filings_cover, from_filings),
        (trades_cover, [name for name in values if name not in from_filings]),
    ):
        blank = outside(cover)
        if blank.any():
            for name in names:
                values[name] = np.where(blank, np.nan, values[name])

    for name in GROUP_COLUMNS:
        values[name] = np.full(len(rows.day), np.nan)
    if groups is not None and len(groups):
        missing = [name for name in ("ticker", "since", *GROUP_COLUMNS) if name not in groups]
        if missing:
            raise EventsError(f"the groups table has no {missing} column")
        groups = groups.assign(code=rows.codes_of(groups["ticker"]))
        groups = groups[groups["code"] >= 0]
        since = pd.to_datetime(groups["since"])
        # A label a company starts with holds from the first day; one it
        # changed to holds from the day after the change.
        visible = np.where(since.isna(), 0, _day_numbers(since) + 1)
        records = _Records(
            groups["code"].to_numpy(),
            visible,
            **{name: groups[name].to_numpy(dtype="float64") for name in GROUP_COLUMNS},
        )
        for name in GROUP_COLUMNS:
            values[name] = records.last(rows, name)
        notes["tickers_with_a_sector"] = int(
            np.unique(rows.code[~np.isnan(values[GROUP_COLUMNS[0]])]).size
        )

    panel = pd.DataFrame(
        {name: values[name].astype("float32") for name in COLUMNS}, index=prices.index, copy=False
    )
    return panel, notes


def _cut_positions(calendar: np.ndarray, n_cuts: int, busy: list[np.ndarray]) -> np.ndarray:
    """Where to cut the calendar: ``n_cuts`` days spread over it, each moved to a telling day.

    A filing used on its own day shows only when the history is cut on a day
    with a filing, and a price used a day early only when results were filed
    the session before. ``busy`` holds, per such condition, the number of
    records that meet it on each day of the calendar. Around each evenly
    spaced day, up to half the way to the next one, the day that meets the
    most conditions is taken, then the one with the most records, then the
    nearest.
    """
    n = len(calendar)
    anchors = np.unique(np.linspace(0, n - 1, n_cuts + 2)[1:-1].round().astype(int))
    reach = max(0, (n - 1) // (2 * (n_cuts + 1)) - 1)
    chosen = []
    for anchor in anchors:
        window = np.arange(max(1, anchor - reach), min(n - 2, anchor + reach) + 1)
        if not len(window):
            chosen.append(anchor)
            continue
        met = sum((counts[window] > 0).astype(int) for counts in busy)
        records = sum(counts[window] for counts in busy)
        order = np.lexsort((np.abs(window - anchor), -records, -met))
        chosen.append(window[order[0]])
    return np.unique(np.array(chosen, dtype=int))


def check_point_in_time(
    prices: pd.DataFrame,
    filings: pd.DataFrame,
    trades: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    n_cuts: int = 3,
    max_tickers: int | None = 200,
    filings_cover: Coverage | None = None,
    trades_cover: Coverage | None = None,
) -> dict:
    """Hide the future and see whether the past of the table changes.

    For ``n_cuts`` days spread over the calendar, every filing made on or
    after the day and every price after it are removed, the table is built
    again, and its rows up to that day are compared with the same rows of
    ``panel``. If a row dated t used anything filed on or after t, or a price
    from after t, the two differ, provided something was filed on the day
    of the cut. So each cut is moved, within its stretch of the calendar, to a day on which
    the compared tickers have results, other filings and insider trades, and
    results from the session before (``_cut_positions``); the answer says how
    many records sat on those days. The industry labels are not compared: they
    do not come from dated filings (see the top of this module).

    ``max_tickers`` limits the comparison to an evenly spread sample of the
    tickers, to keep it quick on a full cache; None compares all of them. The
    market's return is that of all tickers, taken again from the prices up
    to each cut. ``filings_cover`` and ``trades_cover`` are those ``panel`` was
    built with.
    Returns ``{"ok", "cuts", "tickers", "n_compared", "records_on_cut_days", "violations"}``.
    """
    if not prices.index.is_monotonic_increasing:
        raise ValueError("the prices must be sorted by date and ticker")
    dates = prices.index.get_level_values("date")
    calendar = dates.unique().sort_values()
    if len(calendar) < n_cuts + 2:
        raise ValueError("not enough days to check")
    tickers = prices.index.get_level_values("ticker")
    names = tickers.unique().sort_values()
    if max_tickers is not None and len(names) > max_tickers:
        names = names[np.linspace(0, len(names) - 1, max_tickers).round().astype(int)]
    chosen = tickers.isin(names)
    compared = [name for name in panel.columns if name not in GROUP_COLUMNS]
    filing_day = pd.to_datetime(filings["filed"]).dt.normalize()
    trade_day = pd.to_datetime(trades["filed"]).dt.normalize()

    # Per day of the calendar, how many records of the compared tickers would
    # show a leak if the history were cut there.
    days = _day_numbers(calendar)

    def on_each_day(filed: pd.Series, shift: int = 0) -> np.ndarray:
        """Records per calendar day; with ``shift``, per day that many sessions later."""
        day = _day_numbers(filed.dropna())
        at = np.searchsorted(days, day, side="left")
        if shift == 0:  # filed on that very day
            at = at[(at < len(days)) & (days[np.clip(at, 0, len(days) - 1)] == day)]
        at = at + shift
        return np.bincount(at[at < len(days)], minlength=len(days))

    sampled = filings["ticker"].isin(names).to_numpy()
    results = sampled & (filings["kind"] == EARNINGS).to_numpy()
    busy = [
        on_each_day(filing_day[results]),
        on_each_day(filing_day[results], shift=REACTION_DAYS_AFTER),
        on_each_day(filing_day[sampled & ~results]),
        on_each_day(trade_day[trades["ticker"].isin(names).to_numpy()]),
    ]
    positions = _cut_positions(days, n_cuts, busy)
    cuts = calendar[positions]

    violations: list[dict] = []
    n_compared = 0
    for cut in cuts:
        before = dates <= cut
        keep = chosen & before
        earlier = prices[keep]
        again, _ = build_panel(
            earlier,
            filings[(filing_day < cut).to_numpy()],
            trades[(trade_day < cut).to_numpy()],
            market=market_returns(prices[before]),
            filings_cover=filings_cover,
            trades_cover=trades_cover,
        )
        a = panel.loc[keep, compared].to_numpy(dtype="float64")
        b = again[compared].to_numpy(dtype="float64")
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
                    "first_column": str(compared[column]),
                }
            )
    return {
        "ok": not violations,
        "cuts": [pd.Timestamp(cut).date().isoformat() for cut in cuts],
        "tickers": len(names),
        "n_compared": n_compared,
        "records_on_cut_days": int(sum(counts[positions].sum() for counts in busy)),
        "violations": violations,
    }


def describe_columns() -> str:
    """The columns and their meaning, one per line."""
    return "\n".join(f"- {name}: {meaning}" for name, meaning in COLUMNS.items())

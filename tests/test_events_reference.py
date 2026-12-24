"""``data.events.build_panel`` against a slow second implementation.

The reference below was written from the module's description alone, by a
reviewer who had not read the fast code: plain loops over rows and records,
no sorting tricks. Random tables are put through both. The tables are made
to be awkward: calendars with gaps, tickers that start late and stop early,
records before the first price and after the last, duplicates, days that
attract many records, the same person filing again exactly a window later.
"""

from __future__ import annotations

import datetime
import itertools
import math

import numpy as np
import pandas as pd
import pytest

from data import events as E

OTHER_KINDS = [kind for kind in E.EVENT_KINDS if kind != E.EARNINGS]
NAN = math.nan
# The federal holidays of the years the random tables lie in, on the days they were
# observed, copied from the government's own list: the SEC takes no filings on them.
FEDERAL_HOLIDAYS = {
    datetime.date.fromisoformat(day)
    for day in (
        "2020-01-01 2020-01-20 2020-02-17 2020-05-25 2020-07-03 2020-09-07 2020-10-12 "
        "2020-11-11 2020-11-26 2020-12-25 2021-01-01 2021-01-18 2021-02-15 2021-05-31 "
        "2021-06-18 2021-07-05 2021-09-06 2021-10-11 2021-11-11 2021-11-25 2021-12-24 "
        "2021-12-31"
    ).split()
}


def ordinal(stamp) -> int:
    return pd.Timestamp(stamp).normalize().toordinal()


def next_filing_day(day: int) -> int:
    """The first day after ``day`` that is neither a weekend nor a federal holiday."""
    while True:
        day += 1
        date = datetime.date.fromordinal(day)
        if date.weekday() < 5 and date not in FEDERAL_HOLIDAYS:
            return day


def reference(prices, filings, trades, groups=None, filings_cover=None, trades_cover=None):
    """Every column of the table as a list of floats, in the row order of ``prices``."""
    names = list(prices.index.names)
    date_at, ticker_at = names.index("date"), names.index("ticker")
    rows = [(ordinal(key[date_at]), str(key[ticker_at])) for key in prices.index]
    close = {
        (ticker, day): value
        for (day, ticker), value in zip(rows, prices["close"].to_numpy(float), strict=True)
    }
    if "in_universe" in prices.columns:
        tradable = list(prices["in_universe"].to_numpy(bool))
    else:
        tradable = [True] * len(rows)
    calendar = sorted({day for day, _ in rows})

    # The market: the median, over tradable rows, of close / the ticker's previous close - 1.
    by_ticker: dict[str, list] = {}
    for (day, ticker), flag in zip(rows, tradable, strict=True):
        by_ticker.setdefault(ticker, []).append((day, flag))
    returns: dict[int, list[float]] = {day: [] for day in calendar}
    for ticker, days in by_ticker.items():
        days.sort()
        for before, (day, flag) in itertools.pairwise(days):
            change = close[(ticker, day)] / close[(ticker, before[0])] - 1
            if flag and not math.isnan(change):
                returns[day].append(change)
    market = [float(np.median(returns[day])) if returns[day] else 0.0 for day in calendar]

    filed = set()
    for row in filings.itertuples(index=False):
        if not (pd.isna(row.ticker) or pd.isna(row.filed)):
            filed.add((str(row.ticker), ordinal(row.filed), row.kind))
    first_filing = min((day for _, day, _ in filed), default=None)
    traded = []
    for row in trades.itertuples(index=False):
        if any(pd.isna(value) for value in (row.ticker, row.filed, row.person, row.side, row.usd)):
            continue
        if row.side in (1, -1) and row.usd > 0:
            usd = float(np.rint(row.usd))
            traded.append((str(row.ticker), ordinal(row.filed), str(row.person), row.side, usd))
    first_trade = min((trade[1] for trade in traded), default=None)

    filings_of: dict[str, list] = {}
    for ticker, day, kind in filed:
        filings_of.setdefault(ticker, []).append((day, kind))
    trades_of: dict[str, list] = {}
    for ticker, day, person, side, usd in traded:
        trades_of.setdefault(ticker, []).append((day, person, side, usd))

    # Results: (the day they show from, the filing day, the reaction).
    results_of: dict[str, list] = {}
    for ticker, day, kind in filed:
        if kind != E.EARNINGS:
            continue
        at = next((i for i, session in enumerate(calendar) if session >= day), None)
        if at is None or at + 1 >= len(calendar):
            continue
        first, last = at - 2, at + 1
        reaction = NAN
        if first >= 0 and (ticker, calendar[first]) in close and (ticker, calendar[last]) in close:
            own = close[(ticker, calendar[last])] / close[(ticker, calendar[first])] - 1
            grown = 1.0
            for session in range(at - 1, at + 2):
                grown *= 1 + max(market[session], -0.99)
            if math.isfinite(own):
                reaction = own - (grown - 1)
        results_of.setdefault(ticker, []).append((calendar[last], day, reaction))

    labels_of: dict[str, list] = {}
    if groups is not None:
        for position, row in enumerate(groups.itertuples(index=False)):
            visible = 0 if pd.isna(row.since) else ordinal(row.since) + 1
            entry = (visible, position, row.sector, row.industry)
            labels_of.setdefault(str(row.ticker), []).append(entry)

    def outside(cover, day: int, ticker: str) -> bool:
        if cover is None:
            return False
        if cover.tickers is not None and ticker not in cover.tickers:
            return True
        # The source has every filing up to ``until``. A row counts the filings
        # made before its day, so it lacks none while no day with filings lies
        # between the two.
        return cover.until is not None and day > next_filing_day(ordinal(cover.until))

    out: dict[str, list[float]] = {name: [] for name in E.COLUMNS}
    for day, ticker in rows:
        mine = filings_of.get(ticker, [])
        no_filings = outside(filings_cover, day, ticker)
        seen = [entry for entry in results_of.get(ticker, []) if entry[0] <= day]
        age, reaction = NAN, NAN
        if seen and not no_filings:
            _, announced, reaction = max(seen, key=lambda entry: (entry[0], entry[1]))
            age = day - announced
            if age > E.EVENT_MEMORY_DAYS:
                age, reaction = NAN, NAN
        out["days_since_earnings"].append(age)
        out["earnings_reaction"].append(reaction)
        for kind in OTHER_KINDS:
            earlier = [when for when, what in mine if what == kind and when < day]
            age = day - max(earlier) if earlier else NAN
            shown = earlier and age <= E.EVENT_MEMORY_DAYS and not no_filings
            out[f"days_since_{kind}"].append(age if shown else NAN)
        if first_filing is None or day <= first_filing or no_filings:
            out["filings_90d"].append(NAN)
        else:
            days = {when for when, what in mine if what == E.FILING and day - 90 <= when < day}
            out["filings_90d"].append(len(days))

        theirs = trades_of.get(ticker, [])
        unknown = first_trade is None or day <= first_trade or outside(trades_cover, day, ticker)
        for side, name in ((1, "buy"), (-1, "sell")):
            for window in E.INSIDER_WINDOWS:
                people = {
                    person
                    for when, person, which, _ in theirs
                    if which == side and day - window <= when < day
                }
                out[f"insider_{name}ers_{window}d"].append(NAN if unknown else len(people))
            dollars = sum(
                usd for when, _, which, usd in theirs if which == side and day - 90 <= when < day
            )
            out[f"insider_{name}_usd_90d"].append(NAN if unknown else dollars)

        visible = [entry for entry in labels_of.get(ticker, []) if entry[0] <= day]
        label = max(visible, key=lambda entry: (entry[0], entry[1])) if visible else None
        out["sector"].append(label[2] if label else NAN)
        out["industry"].append(label[3] if label else NAN)
    return out


def mismatches(prices, filings, trades, groups=None, **covers) -> list:
    panel, _ = E.build_panel(prices, filings, trades, groups, **covers)
    expected = reference(prices, filings, trades, groups, **covers)
    found = []
    for name in E.COLUMNS:
        got = panel[name].to_numpy("float64")
        want = np.asarray(expected[name], "float64")
        both_blank = np.isnan(got) & np.isnan(want)
        if name == "earnings_reaction":
            same = both_blank | (np.abs(got - want) <= 2e-6 * (1 + np.abs(want)))
        else:
            same = both_blank | (got == want.astype("float32").astype("float64"))
        if not same.all():
            first = int(np.flatnonzero(~same)[0])
            found.append((name, int((~same).sum()), prices.index[first], got[first], want[first]))
    return found


def random_case(rng: np.random.Generator):
    """Prices, filings, trades, groups and coverage, made to be awkward."""
    tickers = [f"T{i}" for i in range(int(rng.integers(1, 7)))]
    start = pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(rng.integers(0, 7)))
    span = int(rng.integers(30, 500))
    days = pd.date_range(start, periods=span)
    days = days[rng.random(span) < rng.uniform(0.15, 0.8)]  # a calendar with gaps
    if len(days) < 3:
        days = pd.date_range(start, periods=5)
    rows = []
    for ticker in tickers:
        first, last = sorted(rng.integers(0, len(days), 2))
        if rng.random() < 0.5:
            first, last = 0, len(days) - 1
        own = days[first : last + 1]
        own = own[rng.random(len(own)) < rng.choice([1.0, 0.9, 0.6])]
        rows += [(day, ticker) for day in own]
    if not rows:
        rows = [(days[0], tickers[0])]
    index = pd.MultiIndex.from_tuples(rows, names=["date", "ticker"])
    prices = pd.DataFrame({"close": np.exp(rng.normal(3, 0.5, len(index)))}, index=index)
    prices = prices.sort_index()
    if rng.random() < 0.5:
        prices["in_universe"] = rng.random(len(prices)) < 0.7

    pool = pd.date_range(start - pd.Timedelta(days=420), start + pd.Timedelta(days=span + 40))
    hot = pool[rng.integers(0, len(pool), 12)]  # days that attract many records

    def some_days(n: int) -> pd.DatetimeIndex:
        return pd.to_datetime(
            np.where(rng.random(n) < 0.4, rng.choice(hot, n), rng.choice(pool, n))
        )

    n = int(rng.choice([0, 1, 5, 40, 200]))
    kinds = [*E.EVENT_KINDS, E.FILING, E.FILING, E.EARNINGS]
    filings = pd.DataFrame(
        {
            "ticker": rng.choice([*tickers, "ZZ"], n),
            "filed": some_days(n),
            "kind": rng.choice(kinds, n),
        }
    )
    if n > 3:
        filings = pd.concat([filings, filings.sample(3, random_state=1)], ignore_index=True)
    n = int(rng.choice([0, 1, 5, 40, 200]))
    trades = pd.DataFrame(
        {
            "ticker": rng.choice([*tickers, "ZZ"], n),
            "filed": some_days(n),
            "person": rng.choice(["ANN", "BOB", "CAT"], n),
            "side": rng.choice([1, -1, 1, -1, 0], n),
            "usd": np.where(rng.random(n) < 0.1, 0.0, rng.uniform(0.2, 1e6, n)),
        }
    )
    if n > 3:
        # The same person filing again exactly a window, and a window and a day, later.
        again = trades.sample(4, random_state=2).copy()
        later = rng.choice([90, 91, 365, 366, 1, 0], 4)
        again["filed"] = again["filed"] + pd.to_timedelta(later, unit="D")
        trades = pd.concat([trades, again], ignore_index=True)

    groups = None
    if rng.random() < 0.7:
        labels = [
            (ticker, pd.NaT, float(rng.integers(0, 5)), float(rng.integers(0, 9)))
            for ticker in tickers
            if rng.random() < 0.8
        ]
        for ticker in tickers:
            for _ in range(int(rng.integers(0, 3))):
                since = pd.Timestamp(rng.choice(pool))
                labels.append((ticker, since, float(rng.integers(0, 5)), float(rng.integers(0, 9))))
        groups = pd.DataFrame(labels, columns=["ticker", "since", "sector", "industry"])
        groups["since"] = pd.to_datetime(groups["since"])

    covers = {}
    for name in ("filings_cover", "trades_cover"):
        if rng.random() < 0.4:
            known = frozenset(t for t in tickers if rng.random() < 0.7)
            until = pd.Timestamp(rng.choice(days)) if rng.random() < 0.5 else None
            covers[name] = E.Coverage(tickers=known if rng.random() < 0.7 else None, until=until)
    return prices, filings, trades, groups, covers


@pytest.mark.parametrize("batch", range(4))
def test_the_table_agrees_with_a_slow_second_implementation(batch):
    for seed in range(batch * 15, batch * 15 + 15):
        prices, filings, trades, groups, covers = random_case(np.random.default_rng(seed))
        found = mismatches(prices, filings, trades, groups, **covers)
        assert not found, f"seed {seed}: {found[:3]}"


@pytest.mark.parametrize("gap", [0, 1, 89, 90, 91, 92, 364, 365, 366, 367])
def test_the_edges_of_the_windows_agree_too(gap):
    """A second filing exactly ``gap`` days after the first, read on every day around it."""
    days = pd.date_range("2020-01-01", "2021-06-30")
    index = pd.MultiIndex.from_product([days, ["T0", "T1"]], names=["date", "ticker"])
    rng = np.random.default_rng(gap)
    prices = pd.DataFrame({"close": np.exp(rng.normal(3, 0.1, len(index)))}, index=index)
    first = pd.Timestamp("2020-02-03")
    second = first + pd.Timedelta(days=gap)
    filings = pd.DataFrame(
        [("T1", "2019-12-01", E.FILING)]
        + [("T0", day, kind) for day in (first, second) for kind in [E.FILING, *E.EVENT_KINDS]],
        columns=["ticker", "filed", "kind"],
    )
    filings["filed"] = pd.to_datetime(filings["filed"])
    trades = pd.DataFrame(
        [("T1", pd.Timestamp("2019-12-01"), "ZED", -1, 1.0)]
        + [("T0", day, "ANN", side, 1000.0) for day in (first, second) for side in (1, -1)],
        columns=["ticker", "filed", "person", "side", "usd"],
    )
    assert not mismatches(prices, filings, trades)

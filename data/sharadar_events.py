"""Company events, insider trades and industries from Sharadar's tables.

``data.events`` has the rules that turn dated records into a daily table and
knows nothing of any vendor. This module reads the records from Sharadar's
files (the layouts were checked against Sharadar's free sample and its own
column descriptions) and is called by ``python -m data.sharadar --add-events``
and ``--events``.

The events table
----------------
One row per company and filing day: ``ticker``, ``date`` (the day the form was
filed with the SEC) and ``eventcodes``, a list of two-digit codes separated
by "|". Most codes are the item numbers of form 8-K, the report a company must
file within four business days of a material event: 22 is item 2.02, "Results
of Operations and Financial Condition", the announcement of quarterly results.
A few codes stand for other forms (34 to 37: Schedules 13G and 13D, the notice
of a late report, a tender offer). There is no text. ``CODE_KINDS`` says which
codes are read as which kind of event; the others (among them 71 "Regulation FD
disclosure", 81 "other events" and 91 "exhibits", which say nothing about
what happened) count only towards the number of filings.

The insiders table
------------------
One row per line of a form 3, 4 or 5: ``date`` is the filing day,
``transactiondate`` the day of the trade, up to two business days earlier by
rule and sometimes much more. Only open-market purchases and sales of shares
(``transactioncode`` P or S on a non-derivative security) by a director or
an officer are read. Grants, option exercises, shares withheld for tax and
gifts are not decisions to buy or sell, and holders of more than 10% who are
neither director nor officer are mostly funds. Amounts are in dollars: shares
times price, and ``transactionvalue`` (dollars in the data, although its
description says millions) only where one of the two is missing.
When a form is filed again with corrections, the table keeps both filings.
What a person did on one day on one side is counted from the first filing
that reports it, and later filings of the same are left out, corrected
numbers included: the first is what was known. A trade that several
owners report, such as a fund and its manager, counts for each of them.

What the tables cover
---------------------
The insiders table has no record of any kind for some companies, mostly ones
that stopped trading before about 2010. For those "no insider bought" is not
known, so their insider columns are blank instead of zero, and likewise the
event columns of a company the events table never mentions. A file that ends
before the prices do (downloaded earlier) leaves blank the rows that would
need a day of filings it does not have: those after the first day following
its last record on which companies can file, so not the Monday after a file
that ends on Friday (``data.events.Coverage``). The build warns whenever that
reaches the last day of the prices, the day a prediction is made from.

Industries
----------
The ticker list has each company's ``sector`` (about a dozen) and
``famaindustry`` (the 48 industries of Fama and French), as they stand today.
The actions table records changes of a company's SIC code with their dates.
For a company with such a record, the days before the change get the sector
and industry that most companies with the old SIC code have; everything else
keeps the label of the ticker list. Names become codes, since strategy code
must not know which sector is which.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data import events as rules
from data import sharadar as base
from data import store
from data.fundamentals import coverage
from data.seal import TEST_START

EVENTS_TABLE = "events"
INSIDERS_TABLE = "insiders"
# Downloaded whole for the company events, the small one first.
TABLES = (EVENTS_TABLE, INSIDERS_TABLE)

# Which codes of the events table are read as which kind of event
# (``data.events.EVENT_KINDS``). Titles as in Sharadar's own description.
CODE_KINDS: dict[int, str] = {
    22: rules.EARNINGS,  # Results of Operations and Financial Condition
    52: "officer_change",  # Departure, election or appointment of directors or officers; pay
    11: "agreement",  # Entry into a Material Definitive Agreement
    21: "acquisition",  # Completion of Acquisition or Disposition of Assets
    23: "new_debt",  # Creation of a Direct Financial Obligation
    25: "writeoff",  # Cost Associated with Exit or Disposal Activities
    26: "writeoff",  # Material Impairments
    32: "equity_sale",  # Unregistered Sales of Equity Securities
    13: "trouble",  # Bankruptcy or Receivership
    24: "trouble",  # Triggering Events That Accelerate a Direct Financial Obligation
    31: "trouble",  # Notice of Delisting or Failure to Satisfy a Listing Rule
    36: "trouble",  # Notice of inability to timely file a Form 10-K or 10-Q
    40: "trouble",  # Changes in Registrant's Certifying Accountant
    41: "trouble",  # Changes in Registrant's Certifying Accountant
    42: "trouble",  # Non-Reliance on Previously Issued Financial Statements
    35: "activist",  # Schedule 13D Filing
    37: "takeover",  # Tender Offer Statement
    51: "takeover",  # Changes in Control of Registrant
}
# Codes that stand for other forms than the 8-K. They are not counted as
# reports of a material event by the company.
OTHER_FORMS = frozenset({34, 35, 36, 37})

PURCHASE, SALE = "P", "S"
# A purchase adds to the holder's shares ("non-derivative acquisition"), a
# sale takes from them. A row that says otherwise is not read.
_SIDES = {(PURCHASE, "NA"): 1, (SALE, "ND"): -1}

_SIC_FROM, _SIC_TO = "sicchangefrom", "sicchangeto"
_LABELS = {"sector": "sector", "industry": "famaindustry"}  # our column: Sharadar's


# A file whose last record is this many days older than the last price is
# reported as out of date. Sharadar adds to both tables every business day.
STALE_AFTER_DAYS = 5


def _before_test(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["filed"] < TEST_START]


class _Seen:
    """Which tickers a file has any row of, and its last day, gathered chunk by chunk."""

    def __init__(self, chosen: set) -> None:
        self.chosen = chosen
        self.tickers: set[str] = set()
        self.last = ""

    def add(self, chunk: pd.DataFrame) -> None:
        self.tickers.update(set(chunk["ticker"].dropna().unique()) & self.chosen)
        # Days are written year first, so the latest is the largest text.
        days = chunk["date"].dropna().astype(str)
        days = days[days.str.match(r"\d{4}-\d{2}-\d{2}$")]
        if len(days):
            self.last = max(self.last, days.max())

    def coverage(self) -> rules.Coverage:
        until = pd.to_datetime(self.last, errors="coerce") if self.last else pd.NaT
        return rules.Coverage(
            tickers=frozenset(self.tickers), until=None if pd.isna(until) else until
        )


def read_filings(path: Path, tickers) -> tuple[pd.DataFrame, dict[str, int], rules.Coverage]:
    """The events table as ``data.events`` wants it: ticker, filed, kind.

    One row per filing and kind of event in it, and one of the kind
    ``FILING`` for every filing that holds an item of form 8-K. The counts
    are of the open period only. Also returns what the file covers: the
    tickers it has any row of, and its last day.
    """
    chosen = set(tickers)
    seen = _Seen(chosen)
    pieces = []
    for chunk in base._chunks(path, ("ticker", "date", "eventcodes")):
        seen.add(chunk)
        chunk = chunk[chunk["ticker"].isin(chosen)]
        if not chunk.empty:
            pieces.append(chunk)
    if not pieces:
        raise base.SharadarError(
            f"{path.name} has no rows for the stocks in the price cache, so there are no "
            "company events to use"
        )
    raw = pd.concat(pieces, ignore_index=True)
    raw = raw.assign(filed=pd.DatetimeIndex(base._days(raw["date"], path)).as_unit("ns"))
    raw = raw.dropna(subset=["filed"])
    coded = raw[["ticker", "filed"]].join(
        raw["eventcodes"].fillna("").str.split("|").explode().rename("code")
    )
    coded["code"] = pd.to_numeric(coded["code"], errors="coerce")
    unreadable = int(coded.loc[coded["filed"] < TEST_START, "code"].isna().sum())
    coded = coded.dropna(subset=["code"])
    coded["code"] = coded["code"].astype(int)

    of_kind = coded.assign(kind=coded["code"].map(CODE_KINDS)).dropna(subset=["kind"])
    report = coded[~coded["code"].isin(OTHER_FORMS)].assign(kind=rules.FILING)
    columns = ["ticker", "filed", "kind"]
    filings = pd.concat([of_kind[columns], report[columns]]).drop_duplicates()
    filings = filings.sort_values(["filed", "ticker", "kind"], ignore_index=True)
    open_filings = _before_test(filings)
    notes = {
        "reports_of_events": int((open_filings["kind"] == rules.FILING).sum()),
        "results_announcements": int((open_filings["kind"] == rules.EARNINGS).sum()),
        "codes_not_read": unreadable,
    }
    return filings, notes, seen.coverage()


def read_trades(path: Path, tickers) -> tuple[pd.DataFrame, dict[str, int], rules.Coverage]:
    """The insiders table as ``data.events`` wants it: ticker, filed, person, side, usd.

    Open-market purchases and sales of shares by directors and officers, each
    counted once, from its first filing. The counts are of the open period
    only. Also returns what the file covers: the tickers it has any row of,
    whatever the kind of transaction, and its last day.
    """
    chosen = set(tickers)
    seen = _Seen(chosen)
    wanted = (
        "ticker",
        "date",
        "ownername",
        "isdirector",
        "isofficer",
        "transactiondate",
        "securityadcode",
        "transactioncode",
        "transactionshares",
        "transactionpricepershare",
        "transactionvalue",
    )
    pieces = []
    for chunk in base._chunks(path, wanted):
        seen.add(chunk)
        keep = (
            chunk["ticker"].isin(chosen)
            & chunk["transactioncode"].isin([PURCHASE, SALE])
            & ((chunk["isdirector"] == "Y") | (chunk["isofficer"] == "Y"))
        )
        if keep.any():
            pieces.append(chunk[keep])
    if not pieces:
        raise base.SharadarError(
            f"{path.name} has no open-market trades of directors or officers for the stocks "
            "in the price cache, so there is no insider trading to use"
        )
    raw = pd.concat(pieces, ignore_index=True)
    side = pd.Series(
        [
            _SIDES.get(pair)
            for pair in zip(raw["transactioncode"], raw["securityadcode"], strict=True)
        ],
        index=raw.index,
        dtype="float64",
    )
    shares = np.abs(base._numbers(raw["transactionshares"]))
    price = base._numbers(raw["transactionpricepershare"])
    stated = base._numbers(raw["transactionvalue"])
    # Shares times price where the file has both: it does not depend on the
    # unit of the stated value, which the description gives as millions.
    counted = shares * price
    usd = np.where(counted > 0, counted, stated)
    trades = pd.DataFrame(
        {
            "ticker": raw["ticker"],
            "filed": pd.DatetimeIndex(base._days(raw["date"], path)).as_unit("ns"),
            "traded": pd.to_datetime(raw["transactiondate"], format="%Y-%m-%d", errors="coerce"),
            "person": raw["ownername"].fillna("").str.strip().str.upper(),
            "side": side,
            "usd": usd,
        }
    )
    trades = trades.dropna(subset=["filed"])
    open_period = (trades["filed"] < TEST_START).to_numpy()

    def left_out(mask) -> int:
        return int((np.asarray(mask) & open_period).sum())

    not_a_trade = trades["side"].isna()
    no_amount = ~(trades["usd"] > 0)
    no_name = trades["person"] == ""
    # A filing cannot come before the trade it reports: the date is wrong.
    too_early = trades["traded"].notna() & (trades["filed"] < trades["traded"])
    notes = {
        "other_than_open_market_shares": left_out(not_a_trade),
        "without_an_amount": left_out(~not_a_trade & no_amount),
        "filed_before_the_trade": left_out(~not_a_trade & ~no_amount & too_early),
    }
    trades = trades[~(not_a_trade | no_amount | no_name | too_early)]
    read_before = len(_before_test(trades))

    # A form filed again repeats its trades under a later filing day, with
    # the same numbers or corrected ones. What a person did on a day on one
    # side counts from the first filing that reports it; every line of that
    # filing is kept, and later filings of the same are left out. Without a
    # day of the trade there is nothing to match, and the line stands alone.
    same = ["ticker", "person", "day", "side"]
    trades = trades.assign(day=trades["traded"].fillna(trades["filed"]))
    first = trades.groupby(same, sort=False)["filed"].transform("min")
    trades = trades[trades["filed"] == first].sort_values(
        ["filed", "ticker", "person", "side"], kind="stable"
    )
    notes["filed_again_later"] = read_before - len(_before_test(trades))
    trades = trades[["ticker", "filed", "person", "side", "usd"]].reset_index(drop=True)
    open_trades = _before_test(trades)
    notes["purchases"] = int((open_trades["side"] > 0).sum())
    notes["sales"] = int((open_trades["side"] < 0).sum())
    return trades, notes, seen.coverage()


def _sic(values) -> np.ndarray:
    """SIC codes as numbers; NaN where the file has none."""
    return np.round(
        pd.to_numeric(pd.Series(np.asarray(values)), errors="coerce").to_numpy("float64")
    )


def read_groups(
    tickers_path: Path, actions_path: Path, tickers
) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, int]]:
    """Sector and industry of each ticker as codes: ticker, since, sector, industry.

    Also returns the names behind the codes (a code is the position of its
    name in the list) and counts of what was found.
    """
    wanted = ("table", "ticker", "siccode", *_LABELS.values())
    listed = pd.concat(list(base._chunks(tickers_path, wanted)), ignore_index=True)
    in_prices = listed["table"].str.strip().str.lower().isin({base.PRICE_TABLE, "sep"})
    listed = listed[in_prices].drop_duplicates("ticker", keep="last")
    listed = listed.assign(sic=_sic(listed["siccode"]))
    names: dict[str, list[str]] = {}
    for column, theirs in _LABELS.items():
        text = listed[theirs].fillna("").str.strip()
        names[column] = sorted(name for name in text.unique() if name)
        code = pd.Series(pd.Index(names[column]).get_indexer(text), index=listed.index)
        listed[column] = code.where(code >= 0).astype("float64")
    columns = list(_LABELS)
    # The label most companies with a SIC code have, for the days before a
    # company moved away from that code.
    usual = (
        listed.dropna(subset=["sic", *columns])
        .groupby("sic")[columns]
        .agg(lambda labels: labels.mode().iloc[0])
    )

    chosen = set(tickers)
    own = listed[listed["ticker"].isin(chosen)].set_index("ticker")[columns]
    groups = own.reset_index().assign(since=pd.NaT)

    changes = []
    for chunk in base._chunks(actions_path, ("date", "action", "ticker", "value")):
        chunk = chunk[chunk["action"].isin([_SIC_FROM, _SIC_TO]) & chunk["ticker"].isin(own.index)]
        if not chunk.empty:
            changes.append(chunk)
    notes = {"tickers_with_a_recorded_change_of_industry": 0, "earlier_industry_unknown": 0}
    if changes:
        moved = pd.concat(changes, ignore_index=True)
        moved = moved.assign(
            date=pd.DatetimeIndex(base._days(moved["date"], actions_path)).as_unit("ns"),
            sic=_sic(moved["value"]),
        ).dropna(subset=["date"])
        earlier = []
        for ticker, rows in moved.sort_values("date", kind="stable").groupby("ticker", sort=True):
            arrived = rows[rows["action"] == _SIC_TO]
            left = rows[rows["action"] == _SIC_FROM]
            # Each stretch of the company's history, oldest first, as (the
            # day it began, the SIC code it had). The last one is today's
            # and keeps the label of the ticker list.
            first_day = rows["date"].iloc[0]
            before = left.loc[left["date"] == first_day, "sic"]
            stretches = [(pd.NaT, before.iloc[0] if len(before) else np.nan)]
            stretches += list(zip(arrived["date"], arrived["sic"], strict=True))
            if len(stretches) < 2:
                continue  # a "from" without a "to": nothing is known of when
            # Counted for the open period only, like everything that is printed.
            notes["tickers_with_a_recorded_change_of_industry"] += int(stretches[1][0] < TEST_START)
            for since, sic in stretches[:-1]:
                if pd.isna(sic) or sic not in usual.index:
                    notes["earlier_industry_unknown"] += 1
                    label = own.loc[ticker]
                else:
                    label = usual.loc[sic]
                earlier.append({"ticker": ticker, "since": since, **label.to_dict()})
            today = own.loc[ticker].to_dict()
            earlier.append({"ticker": ticker, "since": stretches[-1][0], **today})
        if earlier:
            replaced = {row["ticker"] for row in earlier}
            groups = pd.concat(
                [groups[~groups["ticker"].isin(replaced)], pd.DataFrame(earlier)],
                ignore_index=True,
            )
    groups["since"] = pd.to_datetime(groups["since"])
    return groups[["ticker", "since", *columns]], names, notes


def build_events(directory: Path, prices: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Build the daily company events for ``prices`` from the files in ``directory``.

    ``prices`` is the panel ``data.sharadar.build`` returns. Returns the table
    for ``store.save_events`` and a summary. The finished table is put
    through ``data.events.check_point_in_time`` and is not returned if it
    fails.
    """
    tickers = prices.index.unique("ticker")
    print("reading the company events ...", flush=True)
    filings, filing_notes, filings_cover = read_filings(
        base.find_raw(directory, EVENTS_TABLE), tickers
    )
    print("reading the insider trades ...", flush=True)
    trades, trade_notes, trades_cover = read_trades(
        base.find_raw(directory, INSIDERS_TABLE), tickers
    )
    groups, names, group_notes = read_groups(
        base.find_raw(directory, "tickers"), base.find_raw(directory, "actions"), tickers
    )
    print("placing each filing on the days it was known ...", flush=True)
    covers = {"filings_cover": filings_cover, "trades_cover": trades_cover}
    panel, _ = rules.build_panel(prices, filings, trades, groups, **covers)
    check = rules.check_point_in_time(prices, filings, trades, panel, **covers)
    if not check["ok"]:
        raise base.SharadarError(
            "the company events failed the point-in-time check: rows change when later "
            f"filings are hidden ({check['violations'][:2]}). Nothing was written. This is a "
            "bug in the build, not in your files: please report it."
        )

    before_test = prices.index.get_level_values("date") < TEST_START
    open_panel = panel[before_test]
    if store.UNIVERSE_COLUMN in prices.columns:
        listed = prices.loc[before_test, store.UNIVERSE_COLUMN]
    else:
        listed = pd.Series(True, index=open_panel.index)
    open_filings, open_trades = _before_test(filings), _before_test(trades)

    def first(table: pd.DataFrame) -> str | None:
        return table["filed"].min().date().isoformat() if len(table) else None

    # A file that ends before the prices do leaves blank rows at the end.
    # Said out loud, because those rows are in the period nobody looks at.
    # A table that is blank throughout the last day of the prices is said
    # whatever the number of days: that is the row a prediction is made from,
    # and a model given blanks there still answers.
    days = prices.index.get_level_values("date")
    last_price = days.max()
    last_rows = panel[days == last_price]
    out_of_date, blank_on_the_last_day = {}, {}
    for table, cover, columns in (
        (EVENTS_TABLE, filings_cover, rules.FILING_COLUMNS),
        (INSIDERS_TABLE, trades_cover, rules.TRADE_COLUMNS),
    ):
        behind = (last_price - cover.until).days if cover.until is not None else 0
        if behind > STALE_AFTER_DAYS:
            out_of_date[table] = int(behind)
        if last_rows[list(columns)].isna().all().all():
            ends_early = cover.until is not None and last_price > rules.next_filing_day(cover.until)
            blank_on_the_last_day[table] = int(behind) if ends_early else 0
    n_tickers = len(tickers)

    summary = {
        "source": (
            f"{base.SOURCE} events table (SEC form 8-K items by filing day), insiders table "
            "(open-market trades of directors and officers, SEC forms 4 and 5, by filing "
            "day) and ticker list (sector and industry)"
        ),
        "rule": rules.RULE,
        "columns": list(panel.columns),
        "event_memory_days": rules.EVENT_MEMORY_DAYS,
        # Counts are for the open period only, as for the prices.
        "first_event_filing": first(open_filings),
        "first_insider_filing": first(open_trades),
        "tickers_with_events_before_test": int(open_filings["ticker"].nunique()),
        "tickers_with_insider_trades_before_test": int(open_trades["ticker"].nunique()),
        "coverage_of_tradable_rows": coverage(open_panel, listed),
        "point_in_time_check": (
            f"passed ({check['tickers']} tickers at {len(check['cuts'])} cut dates with "
            f"{check['records_on_cut_days']:,} filings on or just before them, "
            f"{check['n_compared']:,} values)"
        ),
        # Companies in the prices that a table has no row of: their columns are blank.
        "tickers_not_in_the_events_table": n_tickers - len(filings_cover.tickers),
        "tickers_not_in_the_insiders_table": n_tickers - len(trades_cover.tickers),
        # A table that ends before the prices do, with the days it is behind: its
        # columns are blank on the rows after its last record.
        "out_of_date": out_of_date,
        # A table without a single value on the last day of the prices, with the
        # days its file is behind (0 when that is not why: the file has no row
        # of any company that has a price that day).
        "blank_on_the_last_day": blank_on_the_last_day,
        # A code in the sector or industry column is the position of its name here.
        "sectors": names["sector"],
        "industries": names["industry"],
        "read": {**filing_notes, **trade_notes, **group_notes},
    }
    return panel, summary


def format_events_summary(summary: dict) -> str:
    read = summary["read"]
    share = summary["coverage_of_tradable_rows"]
    lines = [
        f"company events: {read['reports_of_events']:,} reports of material events before the "
        f"test period, the first filed {summary['first_event_filing']}, for "
        f"{summary['tickers_with_events_before_test']:,} tickers; "
        f"{read['results_announcements']:,} of them announce results",
        f"insider trades: {read['purchases']:,} purchases and {read['sales']:,} sales by "
        f"directors and officers, the first filed {summary['first_insider_filing']}, for "
        f"{summary['tickers_with_insider_trades_before_test']:,} tickers",
        "tradable rows with a results announcement in the last year: "
        f"{share.get('days_since_earnings', 0.0):.0%}; with its price reaction: "
        f"{share.get('earnings_reaction', 0.0):.0%}; with a sector: {share.get('sector', 0.0):.0%}",
        f"point-in-time check: {summary['point_in_time_check']}",
    ]
    left_out = {
        name: count
        for name, count in read.items()
        if count
        and name not in ("reports_of_events", "results_announcements", "purchases", "sales")
    }
    if left_out:
        lines.append(f"rows set aside, and industry changes on record: {left_out}")
    lines.append(
        "companies in the prices without any row in the events table: "
        f"{summary.get('tickers_not_in_the_events_table', 0):,}; in the insiders table: "
        f"{summary.get('tickers_not_in_the_insiders_table', 0):,}. Their columns are blank, "
        "not zero."
    )
    for table, behind in (summary.get("out_of_date") or {}).items():
        lines.append(
            f"WARNING: the '{table}' file ends {behind} days before the prices do, so its "
            "columns are blank on the last rows. Download the table again to fill them: "
            "python -m data.sharadar --add-events"
        )
    for table, behind in (summary.get("blank_on_the_last_day") or {}).items():
        if table in (summary.get("out_of_date") or {}):
            continue  # said above
        why = (
            f"the file ends {behind} days before the prices do, and companies could file on a "
            "day in between"
            if behind > 0
            else "the file has no row of any company with a price on that day"
        )
        lines.append(
            f"WARNING: every column made from the '{table}' file is blank on the last day of "
            f"the prices: {why}. A model that reads those columns sees only blanks on that day. "
            "Download the table again once Sharadar has the missing days: "
            "python -m data.sharadar --add-events (for daily predictions, the --update of "
            "agent.predict)"
        )
    return "\n".join(lines)


def _download(raw: Path) -> bool:
    """Download the events and insiders tables. False, with the reason printed, without a key."""
    key = base.read_key()
    if not key:
        print(base._NO_KEY, file=sys.stderr)
        return False
    for table in TABLES:
        print(f"downloading the '{table}' table from Sharadar ...", flush=True)
        base.download_table(table, key, raw)
    return True


def add_events(raw: Path, directory: Path, *, download: bool) -> int:
    """Add the company events to the cache in ``directory`` without changing its prices."""
    if not base.is_sharadar_cache(directory):
        base.rebuild_cached_prices(raw, directory)  # says why not
        return 2
    if base.unfinished_volume_cache(directory, "--events"):
        return 2
    if download and not _download(raw):
        return 2
    for table in TABLES:
        base.find_raw(raw, table)  # a missing file is said before the minutes of building
    print("building the prices again in memory, to line the company events up with them ...")
    prices = base.rebuild_cached_prices(raw, directory, insist="--events")
    if prices is None:
        return 2
    panel, summary = build_events(raw, prices)
    store.save_events(panel, directory)
    base.add_to_meta(directory, summary, "events")
    print(format_events_summary(summary))
    print(f"saved to {directory}. The prices were not changed.")
    return 0

"""Company events and insider trades from Sharadar's tables, on small made-up files.

Nothing here contacts Sharadar. The files have the layout of the real tables:
the column names, the "|"-separated event codes, the transaction codes and
the way a form that is filed again shows up were checked against Sharadar's
free sample and its own column descriptions.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_sharadar import (
    ACTIONS,
    CAST,
    KEY,
    SIZE,
    START,
    WATCHLIST,
    FakeResponse,
    query_of,
    serve_tickers,
    write_raw,
)

from data import events as E
from data import sharadar, store
from data import sharadar_events as SE
from data.loader import load_events, load_prices
from data.seal import TEST_START, UNSEAL_ENV_VAR, SealedTestError

REPO = Path(__file__).resolve().parents[1]

# ticker, filing day, codes. 22 is the announcement of results.
EVENT_ROWS = [
    ("BIG0", "2021-05-05", "22|91"),
    ("BIG0", "2021-06-10", "52"),
    ("BIG0", "2021-08-04", "22|91"),
    ("BIG0", "2024-02-07", "22|91"),  # in the sealed period
    ("BIG1", "2021-05-06", "34"),  # a Schedule 13G: not a report by the company
    ("BIG1", "2021-07-01", "35"),  # a Schedule 13D
    ("BIG1", "2021-07-08", "11|71|91"),
    ("BIG2", "2021-09-01", "81"),  # "other events": counts as a filing, says nothing
    ("BIG3", "2021-03-03", "25|26"),  # two codes of one kind
    ("BIG3", "2021-03-10", "xx|22"),
    ("BUST", "2022-02-01", "13|31"),
    ("FUND", "2021-05-05", "22"),  # an ETF: not in the price cache
]

INSIDER_COLUMNS = [
    "ticker",
    "date",
    "formtype",
    "ownername",
    "officertitle",
    "isdirector",
    "isofficer",
    "istenpercentowner",
    "transactiondate",
    "securityadcode",
    "transactioncode",
    "sharesownedbeforetransaction",
    "transactionshares",
    "sharesownedfollowingtransaction",
    "transactionpricepershare",
    "transactionvalue",
    "securitytitle",
    "directorindirect",
    "natureofownership",
    "dateexercisable",
    "priceexercisable",
    "expirationdate",
    "rownum",
]


def insider(ticker, filed, name, role, traded, kind, code, shares, price, value, form="4", row=1):
    """One line of the insiders table. ``role`` is D(irector), O(fficer) or T(en percent owner)."""
    return {
        "ticker": ticker,
        "date": filed,
        "formtype": form,
        "ownername": name,
        "officertitle": "CFO" if "O" in role else "",
        "isdirector": "Y" if "D" in role else "N",
        "isofficer": "Y" if "O" in role else "N",
        "istenpercentowner": "Y" if "T" in role else "N",
        "transactiondate": traded,
        "securityadcode": kind,
        "transactioncode": code,
        "sharesownedbeforetransaction": 1000,
        "transactionshares": shares,
        "sharesownedfollowingtransaction": 1000 + (shares or 0),
        "transactionpricepershare": price,
        "transactionvalue": value,
        "securitytitle": "Com",
        "directorindirect": "D",
        "natureofownership": "",
        "dateexercisable": "",
        "priceexercisable": "",
        "expirationdate": "",
        "rownum": row,
    }


INSIDER_ROWS = [
    # A director buys 100 shares at 50. The form is filed again three days later.
    insider(
        "BIG0", "2021-05-10", "ANN A", "D", "2021-05-07", "NA", "P", 100, 50.0, 5000, "RESTATED - 4"
    ),
    insider("BIG0", "2021-05-13", "ANN A", "D", "2021-05-07", "NA", "P", 100, 50.0, 5000),
    # An officer sells; the same form also has an option exercise and shares withheld for tax.
    insider("BIG0", "2021-05-11", "BOB B", "O", "2021-05-10", "ND", "S", -200, 51.0, 10200),
    insider("BIG0", "2021-05-11", "BOB B", "O", "2021-05-10", "NA", "M", 300, None, None, row=2),
    insider("BIG0", "2021-05-11", "BOB B", "O", "2021-05-10", "ND", "F", -90, 51.0, 4590, row=3),
    insider("BIG0", "2021-05-11", "BOB B", "O", "2021-05-10", "DD", "M", -300, None, None, row=4),
    # A fund with more than 10%, neither director nor officer.
    insider("BIG0", "2021-05-12", "CAT FUND", "T", "2021-05-11", "NA", "P", 9000, 50.0, 450000),
    # A purchase of a derivative is not a purchase of shares.
    insider("BIG0", "2021-05-12", "DAN D", "D", "2021-05-11", "DA", "P", 10, 3.0, 30),
    # No value in the file: shares times price.
    insider("BIG1", "2021-05-20", "EVE E", "DO", "2021-05-19", "NA", "P", 10, 20.0, None),
    # No value and no price: no amount.
    insider("BIG1", "2021-05-21", "EVE E", "DO", "2021-05-20", "NA", "P", 5, None, None),
    # Filed before the trade it reports: the date is wrong.
    insider("BIG1", "2021-06-01", "FAY F", "D", "2021-06-05", "ND", "S", -10, 20.0, 200),
    # Two identical lines of one form are two trades.
    insider("BIG1", "2021-06-10", "GUS G", "D", "2021-06-09", "NA", "P", 7, 10.0, 70, row=1),
    insider("BIG1", "2021-06-10", "GUS G", "D", "2021-06-09", "NA", "P", 7, 10.0, 70, row=2),
    insider("FUND", "2021-05-10", "HAL H", "D", "2021-05-07", "NA", "P", 1, 1.0, 1),
    # In the sealed period.
    insider("BIG0", "2024-02-12", "ANN A", "D", "2024-02-09", "NA", "P", 100, 60.0, 6000),
    # A holding without a trade, as form 3 has it.
    insider("BIG0", "2021-04-01", "ANN A", "D", "", "N", "", 0, None, None, "3"),
]

# ticker -> SIC code, sector, Fama industry, as in the ticker list.
INDUSTRIES = {
    "BIG0": ("7372", "Technology", "Business Services"),
    "BIG1": ("6021", "Financial Services", "Banking"),
    "BIG2": ("7372", "Technology", "Business Services"),
    "BIG3": ("2834", "Healthcare", "Pharmaceutical Products"),
    "BIG4": ("7372", "Technology", "Business Services"),
    "GROW": ("7372", "Communication Services", "Business Services"),  # not the usual sector
    "BUST": ("1311", "Energy", "Petroleum and Natural Gas"),
    "KICK": ("6021", "Financial Services", "Banking"),
}
SECTORS = sorted({sector for _, sector, _ in INDUSTRIES.values()})
FAMA = sorted({industry for _, _, industry in INDUSTRIES.values()})
SIC_CHANGES = [
    # BIG1 was a software company until June 2021.
    ("2021-06-15", "sicchangefrom", "BIG1", 7372),
    ("2021-06-15", "sicchangeto", "BIG1", 6021),
    # BIG3 came from a code no company has today.
    ("2021-02-01", "sicchangefrom", "BIG3", 9999),
    ("2021-02-01", "sicchangeto", "BIG3", 2834),
]


def zipped(directory: Path, name: str, table: pd.DataFrame) -> None:
    with zipfile.ZipFile(directory / f"{name}.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.csv", table.to_csv(index=False))


def write_ticker_list(directory: Path) -> None:
    """The ticker list with the columns of the real one that say what a company does."""
    rows = []
    for i, (name, (category, *_)) in enumerate(CAST.items()):
        sic, sector, fama = INDUSTRIES.get(name, ("", "", ""))
        for table in ("stocks", "fundamentals"):
            rows.append(
                {
                    "table": table,
                    "permaticker": 100 + i,
                    "ticker": name,
                    "name": f"{name} INC",
                    "category": category,
                    "siccode": sic,
                    "sicsector": "x",
                    "famaindustry": fama,
                    "sector": sector,
                    "industry": "x",
                }
            )
    zipped(directory, "tickers", pd.DataFrame(rows))


def write_actions(directory: Path) -> None:
    usual = pd.DataFrame(ACTIONS, columns=["date", "action", "ticker"]).assign(value=1.0)
    changes = pd.DataFrame(SIC_CHANGES, columns=["date", "action", "ticker", "value"])
    table = pd.concat([usual, changes], ignore_index=True)
    table = table.assign(name="x", contraticker="N/A", contraname="N/A")
    zipped(
        directory,
        "actions",
        table[["date", "action", "ticker", "name", "value", "contraticker", "contraname"]],
    )


def write_events(directory: Path, rows=EVENT_ROWS) -> None:
    zipped(directory, "events", pd.DataFrame(rows, columns=["ticker", "date", "eventcodes"]))


def write_insiders(directory: Path, rows=INSIDER_ROWS) -> None:
    zipped(directory, "insiders", pd.DataFrame(rows)[INSIDER_COLUMNS])


def price_tables(directory: Path) -> Path:
    """Prices, with the ticker list and the actions as someone who has the real files has them."""
    write_raw(directory)
    write_ticker_list(directory)
    write_actions(directory)
    return directory


@pytest.fixture(scope="module")
def prices_only(tmp_path_factory):
    return price_tables(tmp_path_factory.mktemp("raw_prices_only"))


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    directory = price_tables(tmp_path_factory.mktemp("raw_with_events"))
    write_events(directory)
    write_insiders(directory)
    return directory


@pytest.fixture(scope="module")
def prices(raw):
    return sharadar.build(raw, start=START, size=SIZE, watchlist=WATCHLIST)[0]


@pytest.fixture(scope="module")
def built(raw, prices):
    return SE.build_events(raw, prices)


def value(panel: pd.DataFrame, day: str, ticker: str, column: str) -> float:
    return float(panel.loc[(pd.Timestamp(day), ticker), column])


# --- reading the events table -----------------------------------------------------------
def test_event_codes_become_kinds_of_event(raw):
    filings, notes, cover = SE.read_filings(raw / "events.csv.zip", list(CAST))

    def kinds(ticker: str, day: str) -> set[str]:
        rows = filings[(filings["ticker"] == ticker) & (filings["filed"] == day)]
        return set(rows["kind"])

    assert kinds("BIG0", "2021-05-05") == {E.EARNINGS, E.FILING}
    assert kinds("BIG0", "2021-06-10") == {"officer_change", E.FILING}
    assert kinds("BIG1", "2021-07-08") == {"agreement", E.FILING}
    assert kinds("BIG2", "2021-09-01") == {E.FILING}
    assert kinds("BIG3", "2021-03-03") == {"writeoff", E.FILING}  # two codes, one kind, once
    assert kinds("BUST", "2022-02-01") == {"trouble", E.FILING}
    # Forms that are not the company's own report of an event.
    assert kinds("BIG1", "2021-05-06") == set()
    assert kinds("BIG1", "2021-07-01") == {"activist"}
    # A code that is not a number is set aside; the rest of the row is read.
    assert kinds("BIG3", "2021-03-10") == {E.EARNINGS, E.FILING}
    assert set(filings["kind"]) <= {*E.EVENT_KINDS, E.FILING}
    assert not filings.duplicated().any()
    # The sealed period is read, since the table needs it, and not counted.
    assert kinds("BIG0", "2024-02-07") == {E.EARNINGS, E.FILING}
    # FUND was asked for here, so its filing is among them.
    assert notes == {"reports_of_events": 9, "results_announcements": 4, "codes_not_read": 1}
    # What the file covers: every ticker with a row of any kind, up to its last day.
    assert cover.tickers == {"BIG0", "BIG1", "BIG2", "BIG3", "BUST", "FUND"}
    assert cover.until == pd.Timestamp("2024-02-07")


def test_filings_of_companies_outside_the_cache_are_not_read(raw):
    filings, _, cover = SE.read_filings(raw / "events.csv.zip", ["BIG0", "BIG1"])
    assert set(filings["ticker"]) == {"BIG0", "BIG1"}
    assert cover.tickers == {"BIG0", "BIG1"}
    assert cover.until == pd.Timestamp("2024-02-07")  # of the file, whoever was asked for
    with pytest.raises(sharadar.SharadarError, match="no rows for the stocks"):
        SE.read_filings(raw / "events.csv.zip", ["NOPE"])


def test_every_kind_a_code_is_read_as_exists():
    assert set(CODE for CODE in SE.CODE_KINDS.values()) == set(E.EVENT_KINDS)
    assert SE.OTHER_FORMS == {34, 35, 36, 37}


def test_a_single_code_is_read_as_text_not_as_a_number(raw, tmp_path):
    """A file whose rows all hold one code must not be read as a column of numbers."""
    write_events(tmp_path, [("BIG0", "2021-05-05", "22"), ("BIG0", "2021-06-10", "52")])
    filings, _, _ = SE.read_filings(tmp_path / "events.csv.zip", ["BIG0"])
    assert set(filings["kind"]) == {E.EARNINGS, "officer_change", E.FILING}


# --- reading the insiders table -----------------------------------------------------------
def test_only_open_market_trades_of_directors_and_officers_are_read(raw):
    in_cache = [ticker for ticker in CAST if ticker != "FUND"]
    trades, notes, cover = SE.read_trades(raw / "insiders.csv.zip", in_cache)
    open_trades = trades[trades["filed"] < TEST_START]
    got = sorted(
        (row.ticker, row.filed.date().isoformat(), row.person, int(row.side), float(row.usd))
        for row in open_trades.itertuples()
    )
    assert got == [
        ("BIG0", "2021-05-10", "ANN A", 1, 5000.0),  # once, from its first filing
        ("BIG0", "2021-05-11", "BOB B", -1, 10200.0),
        ("BIG1", "2021-05-20", "EVE E", 1, 200.0),  # shares times price
        ("BIG1", "2021-06-10", "GUS G", 1, 70.0),
        ("BIG1", "2021-06-10", "GUS G", 1, 70.0),
    ]
    assert notes == {
        "other_than_open_market_shares": 1,  # the purchase of a derivative
        "without_an_amount": 1,
        "filed_before_the_trade": 1,
        "filed_again_later": 1,
        "purchases": 4,
        "sales": 1,
    }
    # The trade in the sealed period is in the table, and in no count.
    assert len(trades) == len(open_trades) + 1
    assert list(trades.columns) == ["ticker", "filed", "person", "side", "usd"]
    # Covered: the companies with a row of any kind. The others are not known to have none.
    assert cover.tickers == {"BIG0", "BIG1"}
    assert cover.until == pd.Timestamp("2024-02-12")


def test_a_company_with_only_grants_on_file_is_covered(raw, tmp_path):
    """No open-market trade is not the same as not being in the table."""
    rows = [
        INSIDER_ROWS[2],  # a sale at BIG0
        insider("BIG2", "2021-05-11", "IDA I", "O", "2021-05-10", "NA", "A", 300, None, None),
    ]
    write_insiders(tmp_path, rows)
    trades, _, cover = SE.read_trades(tmp_path / "insiders.csv.zip", list(CAST))
    assert set(trades["ticker"]) == {"BIG0"}
    assert cover.tickers == {"BIG0", "BIG2"}


def test_a_corrected_form_does_not_count_the_trade_again(raw, tmp_path):
    """The first filing is what was known. Its correction, weeks later, is not a new trade."""
    rows = [
        # Two lines of one form: both stand.
        insider("BIG0", "2021-05-10", "ANN A", "D", "2021-05-07", "NA", "P", 1000, 50.0, 50000),
        insider("BIG0", "2021-05-10", "ANN A", "D", "2021-05-07", "NA", "P", 10, 51.0, 510),
        # The correction: 100 shares, not 1,000.
        insider("BIG0", "2021-06-01", "ANN A", "D", "2021-05-07", "NA", "P", 100, 50.0, 5000),
        # The same person on another day, and on the other side, are other trades.
        insider("BIG0", "2021-06-01", "ANN A", "D", "2021-05-28", "NA", "P", 20, 50.0, 1000),
        insider("BIG0", "2021-06-01", "ANN A", "D", "2021-05-07", "ND", "S", -5, 50.0, 250),
        # Without a day of the trade nothing can be matched: each filing stands.
        insider("BIG1", "2021-05-10", "EVE E", "D", "", "NA", "P", 10, 20.0, 200),
        insider("BIG1", "2021-06-01", "EVE E", "D", "", "NA", "P", 10, 20.0, 200),
    ]
    write_insiders(tmp_path, rows)
    trades, notes, _ = SE.read_trades(tmp_path / "insiders.csv.zip", list(CAST))
    got = sorted(
        (row.ticker, row.filed.date().isoformat(), int(row.side), float(row.usd))
        for row in trades.itertuples()
    )
    assert got == [
        ("BIG0", "2021-05-10", 1, 510.0),
        ("BIG0", "2021-05-10", 1, 50000.0),
        ("BIG0", "2021-06-01", -1, 250.0),
        ("BIG0", "2021-06-01", 1, 1000.0),
        ("BIG1", "2021-05-10", 1, 200.0),
        ("BIG1", "2021-06-01", 1, 200.0),
    ]
    assert notes["filed_again_later"] == 1


def test_dollars_are_shares_times_price_whatever_the_stated_value_says(raw, tmp_path):
    """The description gives the stated value in millions and the data in dollars."""
    rows = [
        insider("BIG0", "2021-05-10", "ANN A", "D", "2021-05-07", "NA", "P", 100, 50.0, 0.005),
        insider("BIG0", "2021-05-11", "BOB B", "O", "2021-05-10", "ND", "S", -200, None, 10200),
    ]
    write_insiders(tmp_path, rows)
    trades, _, _ = SE.read_trades(tmp_path / "insiders.csv.zip", list(CAST))
    assert sorted(trades["usd"]) == [5000.0, 10200.0]


def test_an_insiders_file_without_usable_trades_is_explained(raw, tmp_path):
    write_insiders(tmp_path, [INSIDER_ROWS[3], INSIDER_ROWS[6]])
    with pytest.raises(sharadar.SharadarError, match="no open-market trades"):
        SE.read_trades(tmp_path / "insiders.csv.zip", list(CAST))
    table = pd.DataFrame(INSIDER_ROWS)[INSIDER_COLUMNS].drop(columns="transactioncode")
    zipped(tmp_path, "insiders", table)
    with pytest.raises(sharadar.SharadarError, match="transactioncode"):
        SE.read_trades(tmp_path / "insiders.csv.zip", list(CAST))


# --- industries -----------------------------------------------------------------------------
def test_sectors_and_industries_become_codes(raw):
    groups, names, notes = SE.read_groups(
        raw / "tickers.csv.zip", raw / "actions.csv.zip", list(CAST)
    )
    assert names == {"sector": SECTORS, "industry": FAMA}
    plain = groups[groups["since"].isna()].set_index("ticker")
    assert plain.loc["BIG0", "sector"] == SECTORS.index("Technology")
    assert plain.loc["BIG0", "industry"] == FAMA.index("Business Services")
    assert plain.loc["GROW", "sector"] == SECTORS.index("Communication Services")
    assert np.isnan(plain.loc["MID0", "sector"])  # the list has no sector for it
    assert plain.index.is_unique
    assert "FUND" in plain.index and "NA" in plain.index  # every ticker asked for
    assert notes == {
        "tickers_with_a_recorded_change_of_industry": 2,
        "earlier_industry_unknown": 1,
    }


def test_before_a_recorded_change_a_company_has_the_usual_label_of_its_old_code(raw):
    groups, _, _ = SE.read_groups(raw / "tickers.csv.zip", raw / "actions.csv.zip", list(CAST))
    big1 = groups[groups["ticker"] == "BIG1"].sort_values("since", na_position="first")
    # Software until the change: what most companies with SIC 7372 are called.
    assert big1["since"].isna().tolist() == [True, False]
    assert big1["sector"].tolist() == [
        SECTORS.index("Technology"),
        SECTORS.index("Financial Services"),
    ]
    assert big1["since"].iloc[1] == pd.Timestamp("2021-06-15")
    # BIG3's old code is one no company has: its label of today is all there is.
    big3 = groups[groups["ticker"] == "BIG3"]
    assert set(big3["sector"]) == {SECTORS.index("Healthcare")}


def test_a_ticker_list_without_industries_is_explained(tmp_path, prices):
    write_raw(tmp_path)  # the short ticker list of the other tests
    write_events(tmp_path)
    write_insiders(tmp_path)
    with pytest.raises(sharadar.SharadarError, match="siccode"):
        SE.build_events(tmp_path, prices)


# --- the daily table --------------------------------------------------------------------------
def test_the_table_lines_up_with_the_prices_and_passes_the_check(built, prices):
    panel, summary = built
    assert panel.index.equals(prices.index)
    assert list(panel.columns) == list(E.COLUMNS)
    assert summary["point_in_time_check"].startswith("passed")
    assert summary["rule"] == E.RULE and summary["columns"] == list(E.COLUMNS)


def test_each_day_shows_what_had_been_filed_before_it(built):
    panel, _ = built
    assert np.isnan(value(panel, "2021-05-05", "BIG0", "days_since_earnings"))
    assert value(panel, "2021-05-06", "BIG0", "days_since_earnings") == 1
    assert np.isfinite(value(panel, "2021-05-06", "BIG0", "earnings_reaction"))
    assert value(panel, "2021-06-11", "BIG0", "days_since_officer_change") == 1
    assert value(panel, "2021-07-02", "BIG1", "days_since_activist") == 1
    assert value(panel, "2022-02-02", "BUST", "days_since_trouble") == 1
    # 2021-05-07: the results on the 5th are the one report in ninety days.
    assert value(panel, "2021-05-07", "BIG0", "filings_90d") == 1
    assert value(panel, "2021-05-07", "BIG1", "filings_90d") == 0  # the 13G does not count


def test_insider_trades_show_from_the_day_after_their_first_filing(built):
    panel, _ = built
    # The first trade on record anywhere is filed on 2021-05-10: before the
    # day after it, the table does not know whether insiders traded.
    assert np.isnan(value(panel, "2021-05-10", "BIG0", "insider_buyers_90d"))
    assert value(panel, "2021-05-11", "BIG1", "insider_buyers_90d") == 0
    assert value(panel, "2021-05-11", "BIG0", "insider_buyers_90d") == 1
    # The form filed again on the 13th adds nothing.
    assert value(panel, "2021-05-14", "BIG0", "insider_buy_usd_90d") == 5000
    assert value(panel, "2021-05-14", "BIG0", "insider_buyers_90d") == 1
    assert value(panel, "2021-05-14", "BIG0", "insider_sellers_90d") == 1
    assert value(panel, "2021-05-14", "BIG0", "insider_sell_usd_90d") == 10200
    assert value(panel, "2021-06-11", "BIG1", "insider_buyers_90d") == 2
    assert value(panel, "2021-06-11", "BIG1", "insider_buy_usd_90d") == 340


def test_a_company_a_table_never_mentions_has_blanks_not_zeros(built, prices):
    """ "Nobody bought" is known only of a company the table has on record at all."""
    panel, summary = built
    # BIG2 has no row of any kind in the insiders file.
    assert np.isnan(value(panel, "2021-06-11", "BIG2", "insider_buyers_90d"))
    assert np.isnan(value(panel, "2021-06-11", "BIG2", "insider_sell_usd_90d"))
    assert np.isnan(value(panel, "2021-06-11", "BIG2", "insider_sellers_365d"))
    # It is in the events table, where its zero is a real zero.
    assert value(panel, "2021-06-11", "BIG2", "filings_90d") == 0
    # BIG4 is in neither.
    assert np.isnan(value(panel, "2021-06-11", "BIG4", "filings_90d"))
    in_prices = set(prices.index.unique("ticker"))
    assert summary["tickers_not_in_the_events_table"] == len(
        in_prices - {"BIG0", "BIG1", "BIG2", "BIG3", "BUST"}
    )
    assert summary["tickers_not_in_the_insiders_table"] == len(in_prices - {"BIG0", "BIG1"})
    assert "Their columns are blank" in SE.format_events_summary(summary)


def test_a_file_that_ends_before_the_prices_leaves_blanks_and_says_so(built):
    """Files downloaded earlier than the prices: no record is not "nothing was filed"."""
    panel, summary = built
    # The events file ends on 2024-02-07, the insiders file on 2024-02-12.
    assert value(panel, "2024-02-08", "BIG0", "filings_90d") == 1
    assert value(panel, "2024-02-08", "BIG0", "days_since_earnings") == 1
    assert value(panel, "2024-02-13", "BIG0", "insider_buyers_90d") == 1
    for column in ("filings_90d", "days_since_earnings", "earnings_reaction"):
        assert np.isnan(value(panel, "2024-02-09", "BIG0", column)), column
    for column in ("insider_buyers_90d", "insider_buy_usd_90d", "insider_sellers_365d"):
        assert np.isnan(value(panel, "2024-02-14", "BIG0", column)), column
    # The sector does not come from these files.
    assert np.isfinite(value(panel, "2024-02-14", "BIG0", "sector"))
    assert set(summary["out_of_date"]) == {"events", "insiders"}
    # The last day is blank as well, which the same two warnings say.
    assert set(summary["blank_on_the_last_day"]) == {"events", "insiders"}
    printed = SE.format_events_summary(summary)
    assert printed.count("WARNING") == 2 and "Download the table again" in printed


def test_files_as_fresh_as_the_prices_raise_no_warning(tmp_path, prices):
    price_tables(tmp_path)
    last = prices.index.get_level_values("date").max()
    recent = last.date().isoformat()
    write_events(tmp_path, [*EVENT_ROWS, ("BIG1", recent, "81")])
    write_insiders(
        tmp_path,
        [*INSIDER_ROWS, insider("BIG1", recent, "EVE E", "D", recent, "NA", "A", 5, None, None)],
    )
    panel, summary = SE.build_events(tmp_path, prices)
    assert summary["out_of_date"] == {} and summary["blank_on_the_last_day"] == {}
    assert "WARNING" not in SE.format_events_summary(summary)
    assert np.isfinite(value(panel, last.date().isoformat(), "BIG0", "filings_90d"))
    assert np.isfinite(value(panel, last.date().isoformat(), "BIG0", "insider_buyers_90d"))


def files_that_end_on(directory: Path, day: str) -> Path:
    """Raw files whose events and insiders tables end with what was filed on ``day``."""
    price_tables(directory)
    write_events(directory, [*EVENT_ROWS, ("BIG0", day, "22|91"), ("BIG1", day, "52")])
    write_insiders(
        directory,
        [*INSIDER_ROWS, insider("BIG0", day, "ANN A", "D", day, "NA", "P", 100, 60.0, 6000)],
    )
    return directory


def test_after_a_weekend_the_last_day_of_the_prices_is_not_blank(tmp_path, prices):
    """Prices through Monday, filings through Friday: what daily predictions are made from."""
    # 2024-06-21 is a Friday.
    raw = files_that_end_on(tmp_path, "2024-06-21")
    panel, summary = SE.build_events(raw, prices.loc[: pd.Timestamp("2024-06-24")])
    assert value(panel, "2024-06-24", "BIG1", "days_since_officer_change") == 3
    assert value(panel, "2024-06-24", "BIG1", "filings_90d") == 1
    assert value(panel, "2024-06-24", "BIG0", "insider_buyers_90d") == 1
    assert value(panel, "2024-06-24", "BIG0", "insider_buy_usd_90d") == 6000
    assert value(panel, "2024-06-24", "BIG1", "insider_buyers_90d") == 0
    assert summary["blank_on_the_last_day"] == {} and summary["out_of_date"] == {}
    assert "WARNING" not in SE.format_events_summary(summary)


def test_a_last_day_without_a_value_from_a_table_is_a_warning(tmp_path, prices):
    """Too few days behind to count as out of date, and the day that matters is blank."""
    raw = files_that_end_on(tmp_path, "2024-06-21")
    # Through Tuesday: its row would need Monday's filings, which the files lack.
    panel, summary = SE.build_events(raw, prices.loc[: pd.Timestamp("2024-06-25")])
    dated = [*E.FILING_COLUMNS, *E.TRADE_COLUMNS]
    assert panel.loc[pd.Timestamp("2024-06-25") :, dated].isna().all().all()
    assert np.isfinite(value(panel, "2024-06-24", "BIG0", "filings_90d"))
    assert summary["out_of_date"] == {}
    assert summary["blank_on_the_last_day"] == {"events": 4, "insiders": 4}
    printed = SE.format_events_summary(summary)
    assert printed.count("WARNING") == 2
    assert "every column made from the 'events' file is blank on the last day" in printed
    assert "every column made from the 'insiders' file is blank on the last day" in printed
    assert "4 days before the prices do" in printed and "--add-events" in printed


def test_the_check_cuts_history_on_days_with_filings(built):
    """Only a filing on the day of the cut can show that a filing was used a day early."""
    _, summary = built
    assert "0 filings on or just before them" not in summary["point_in_time_check"]


def test_the_industry_of_a_day_is_the_one_on_record_for_it(built):
    panel, _ = built
    software, banks = SECTORS.index("Technology"), SECTORS.index("Financial Services")
    assert value(panel, "2021-06-15", "BIG1", "sector") == software
    assert value(panel, "2021-06-16", "BIG1", "sector") == banks
    assert value(panel, "2021-06-16", "BIG1", "industry") == FAMA.index("Banking")
    assert value(panel, "2021-06-16", "BIG0", "sector") == software


def test_the_summary_tells_nothing_about_the_sealed_period(built):
    _, summary = built
    text = json.dumps(summary)  # and it can be written to meta.json
    assert "2024" not in text
    assert summary["first_event_filing"] == "2021-03-03"
    assert summary["first_insider_filing"] == "2021-05-10"
    assert summary["read"]["purchases"] == 4 and summary["read"]["results_announcements"] == 3
    assert summary["sectors"] == SECTORS and summary["industries"] == FAMA
    assert set(summary["coverage_of_tradable_rows"]) == set(E.COLUMNS)
    printed = SE.format_events_summary(summary)
    assert "point-in-time check: passed" in printed and "4 purchases and 1 sales" in printed


# --- the command ---------------------------------------------------------------------------
@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    directory = tmp_path / "cache"
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)
    monkeypatch.delenv(sharadar.KEY_ENV_VAR, raising=False)
    return directory


def run(raw, *extra) -> int:
    args = ["--skip-download", "--raw-dir", str(raw), "--start", START]
    return sharadar.main([*args, "--size", str(SIZE), "--watchlist", str(WATCHLIST), *extra])


def add(raw, *extra) -> int:
    return sharadar.main(["--add-events", "--skip-download", "--raw-dir", str(raw), *extra])


def price_files(directory) -> dict[str, bytes]:
    names = (store.PRICES_FILE, store.TEST_PRICES_FILE)
    return {name: (directory / name).read_bytes() for name in names}


def copy_of(folder: Path, target: Path) -> Path:
    target.mkdir()
    for path in folder.iterdir():
        (target / path.name).write_bytes(path.read_bytes())
    return target


def with_event_files(prices_only, tmp_path) -> Path:
    """The folder of someone who has the prices, after the two new tables arrive."""
    folder = copy_of(prices_only, tmp_path / "raw")
    write_events(folder)
    write_insiders(folder)
    return folder


def test_adding_events_leaves_the_prices_untouched(prices_only, cache_dir, tmp_path, capsys):
    folder = copy_of(prices_only, tmp_path / "raw")
    assert run(folder) == 0
    assert not store.has_events() and "events" not in store.read_meta()
    before = price_files(cache_dir)
    meta_before = store.read_meta()
    write_events(folder)
    write_insiders(folder)
    capsys.readouterr()
    assert add(folder) == 0
    out = capsys.readouterr().out
    assert "The prices were not changed" in out and "point-in-time check: passed" in out
    assert price_files(cache_dir) == before
    assert store.has_events()
    meta = store.read_meta()
    assert meta["events"]["rule"] == E.RULE and meta["events"]["source"].startswith("Sharadar")
    assert {key: meta[key] for key in meta_before} == meta_before
    events = load_events()
    assert events.index.equals(load_prices().index)
    assert list(events.columns) == list(E.COLUMNS)
    with pytest.raises(SealedTestError):
        load_events(include_test=True)


def test_adding_and_building_together_give_the_same_tables(
    prices_only, raw, cache_dir, tmp_path, monkeypatch
):
    folder = copy_of(prices_only, tmp_path / "raw")
    assert run(folder) == 0
    write_events(folder)
    write_insiders(folder)
    assert add(folder) == 0
    added = {
        name: pd.read_parquet(cache_dir / name)
        for name in (store.EVENTS_FILE, store.TEST_EVENTS_FILE, store.PRICES_FILE)
    }
    together = tmp_path / "together"
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(together))
    assert run(raw, "--events") == 0
    for name, table in added.items():
        pd.testing.assert_frame_equal(pd.read_parquet(together / name), table)
    assert len(added[store.TEST_EVENTS_FILE])  # the sealed part is written too


def test_events_are_built_with_the_prices_whenever_their_files_are_there(raw, cache_dir, capsys):
    assert run(raw) == 0  # not asked for
    assert store.has_events()
    assert "company events:" in capsys.readouterr().out


def test_events_are_not_added_to_prices_from_other_files(prices_only, cache_dir, tmp_path, capsys):
    folder = with_event_files(prices_only, tmp_path)
    assert run(folder, "--size", "3") == 0  # the cache was built another way ...
    store.remove_events()
    meta = store.read_meta()
    meta["universe_size"] = SIZE  # ... than its record says
    (cache_dir / store.META_FILE).write_text(json.dumps(meta))
    before = price_files(cache_dir)
    capsys.readouterr()
    assert add(folder) == 2
    err = capsys.readouterr().err
    assert "do not give the prices that are in the cache" in err and "nothing was written" in err
    assert not store.has_events() and price_files(cache_dir) == before


def test_adding_needs_a_sharadar_cache_and_both_files(
    prices_only, cache_dir, tmp_path, capsys, cache
):
    folder = copy_of(prices_only, tmp_path / "raw")
    assert add(folder) == 2  # the cache of the other tests: not from Sharadar
    assert "no Sharadar price cache" in capsys.readouterr().err
    assert run(folder) == 0
    capsys.readouterr()
    assert add(folder) == 2
    assert "no events.csv.zip" in capsys.readouterr().err
    write_events(folder)
    assert add(folder) == 2
    assert "no insiders.csv.zip" in capsys.readouterr().err
    assert not store.has_events()


def test_rebuilding_the_prices_rebuilds_or_removes_the_events(prices_only, raw, cache_dir, capsys):
    assert run(raw, "--events") == 0
    assert store.has_events() and "events" in store.read_meta()
    capsys.readouterr()
    assert run(prices_only) == 0  # a folder without the two tables
    assert not store.has_events() and "events" not in store.read_meta()
    assert "python -m data.sharadar --add-events" in capsys.readouterr().out


def test_an_events_file_that_cannot_be_read_does_not_stop_a_prices_build(
    raw, cache_dir, tmp_path, capsys
):
    folder = copy_of(raw, tmp_path / "raw")
    zipped(folder, "events", pd.DataFrame({"ticker": ["BIG0"], "when": ["2021-05-05"]}))
    assert run(folder, "--events") == 2  # asked for: nothing is written
    assert "without --events" in capsys.readouterr().err
    assert not (cache_dir / store.PRICES_FILE).exists()
    assert run(folder) == 0  # not asked for: the prices are built
    out = capsys.readouterr().out
    assert "NOT built" in out and "eventcodes" in out
    assert not store.has_events() and (cache_dir / store.PRICES_FILE).exists()


def test_a_prices_only_build_says_nothing_of_events(prices_only, cache_dir, capsys):
    assert run(prices_only) == 0
    assert "events" not in capsys.readouterr().out
    assert sorted(path.name for path in cache_dir.iterdir()) == sorted(
        [store.PRICES_FILE, store.TEST_PRICES_FILE, store.META_FILE]
    )


def stand_in_for_sharadar(raw, asked: list, monkeypatch, refuse: str | None = None):
    tickers = pd.read_csv(raw / "tickers.csv.zip", dtype=str, keep_default_na=False)

    def opener(request, timeout):
        table = urllib.parse.urlsplit(request.full_url).path.rsplit("/", 1)[-1]
        if table == "tickers":
            return serve_tickers(tickers, asked)(request, timeout)
        asked.append({"whole": table, **query_of(request)})
        if table == refuse:
            body = io.BytesIO(b'{"error":"Unauthorized"}')
            raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, body)
        return FakeResponse((raw / f"{table}.csv.zip").read_bytes())

    monkeypatch.setattr(sharadar.urllib.request, "urlopen", opener)
    monkeypatch.setenv(sharadar.KEY_ENV_VAR, KEY)


def test_the_two_tables_are_downloaded_before_the_large_price_table(
    raw, cache_dir, capsys, monkeypatch, tmp_path
):
    asked: list = []
    stand_in_for_sharadar(raw, asked, monkeypatch)
    args = ["--raw-dir", str(tmp_path / "fetched"), "--start", START, "--events"]
    assert sharadar.main([*args, "--size", str(SIZE), "--watchlist", str(WATCHLIST)]) == 0
    order = [query.get("whole", "tickers") for query in asked]
    assert order == ["tickers", "actions", "events", "insiders", "stocks"]
    assert asked[3] == {"whole": "insiders", "api_key": KEY, "years": "full"}
    printed = capsys.readouterr()
    assert KEY not in printed.out + printed.err
    assert store.has_events() and KEY not in (cache_dir / store.META_FILE).read_text()
    # The downloaded ticker list has the industries: sectors reached the table.
    assert load_events()["sector"].notna().any()


def test_adding_downloads_the_two_tables_and_nothing_else(
    prices_only, raw, cache_dir, capsys, monkeypatch, tmp_path
):
    folder = copy_of(prices_only, tmp_path / "raw")
    assert run(folder) == 0
    before = price_files(cache_dir)
    asked: list = []
    stand_in_for_sharadar(raw, asked, monkeypatch)
    assert sharadar.main(["--add-events", "--raw-dir", str(folder)]) == 0
    assert [query.get("whole") for query in asked] == ["events", "insiders"]
    assert store.has_events() and price_files(cache_dir) == before
    printed = capsys.readouterr()
    assert KEY not in printed.out + printed.err


def test_a_plan_without_the_insiders_table_is_told_which_plan_has_it(
    prices_only, raw, cache_dir, capsys, monkeypatch, tmp_path
):
    folder = copy_of(prices_only, tmp_path / "raw")
    assert run(folder) == 0
    before = price_files(cache_dir)
    stand_in_for_sharadar(raw, [], monkeypatch, refuse="insiders")
    capsys.readouterr()
    assert sharadar.main(["--add-events", "--raw-dir", str(folder)]) == 2
    printed = capsys.readouterr()
    assert "HTTP 401" in printed.err and "Investors or Bundle" in printed.err
    assert KEY not in printed.out + printed.err
    assert not store.has_events() and price_files(cache_dir) == before
    stand_in_for_sharadar(raw, [], monkeypatch, refuse="events")
    assert sharadar.main(["--add-events", "--raw-dir", str(folder)]) == 2
    assert "Fundamentals or Bundle" in capsys.readouterr().err


def test_adding_without_a_key_says_where_to_put_one(
    prices_only, cache_dir, capsys, monkeypatch, tmp_path
):
    folder = copy_of(prices_only, tmp_path / "raw")
    assert run(folder) == 0
    monkeypatch.chdir(tmp_path)  # no .env here
    capsys.readouterr()
    assert sharadar.main(["--add-events", "--raw-dir", str(folder)]) == 2
    assert "SHARADAR_API_KEY" in capsys.readouterr().err


def test_run_as_a_module_a_problem_with_the_files_is_a_message_not_a_traceback(
    prices_only, cache_dir, tmp_path
):
    """``python -m data.sharadar`` and ``data.sharadar_events`` must share one error class."""
    folder = copy_of(prices_only, tmp_path / "raw")
    assert run(folder) == 0
    env = {**os.environ, store.DATA_DIR_ENV_VAR: str(cache_dir)}
    env.pop(sharadar.KEY_ENV_VAR, None)
    command = [sys.executable, "-m", "data.sharadar", "--add-events", "--skip-download"]
    done = subprocess.run(
        [*command, "--raw-dir", str(folder)], cwd=REPO, env=env, capture_output=True, text=True
    )
    assert done.returncode == 2
    assert "no events.csv.zip" in done.stderr and "Traceback" not in done.stderr

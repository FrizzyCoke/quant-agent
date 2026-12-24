"""Company financials from Sharadar's fundamentals table, on small made-up files.

Nothing here contacts Sharadar. The file has the layout of the real table
(https://sharadar.com/docs/fundamentals; the column names were checked against
Sharadar's free sample): six rows per company and quarter, one per
"dimension". Three of them (MRQ, MRT, MRY) hold numbers as later restated and
are dated by the end of the quarter. In this file those are ten times the
numbers of the original filing, so a build that read any of them shows it.
"""

from __future__ import annotations

import io
import json
import os
import urllib.error
import urllib.parse
import zipfile

import numpy as np
import pandas as pd
import pytest
from test_sharadar import (
    CAST,
    DAYS,
    KEY,
    SIZE,
    START,
    WATCHLIST,
    FakeResponse,
    make_stocks,
    query_of,
    serve_tickers,
    write_raw,
)

from data import fundamentals as F
from data import sharadar, store
from data.loader import load_fundamentals, load_prices
from data.seal import TEST_START, UNSEAL_ENV_VAR, SealedTestError

QUARTERS = pd.date_range("2019-12-31", "2024-03-31", freq="QE")
NO_REPORTS = "SML0"  # a company the fundamentals table does not cover
FOREIGN = "BIG1"  # reports in a currency worth half a dollar
TWO_CLASSES = "BIG3"  # each listed share stands for two
LATE_FILER = "BIG2"  # files one quarter months late
RESTATED = 10.0  # what the "most recent" rows multiply every number by

# Columns of the real table that the build does not read. They are in the
# file so that picking columns by name is what is tested.
UNUSED = ("lastupdated", "fiscalperiod", "eps", "pe", "ebitda", "liabilities", "price")


def sales(ticker: str, quarter: pd.Timestamp) -> float:
    """Dollar sales of one quarter: different for every company and quarter."""
    company = list(CAST).index(ticker) + 1
    number = list(QUARTERS).index(quarter) + 1
    return 1e6 * company * (10 + number)


def filing_day(ticker: str, quarter: pd.Timestamp) -> pd.Timestamp:
    lag = 30 + list(CAST).index(ticker)
    if ticker == LATE_FILER and quarter == pd.Timestamp("2021-06-30"):
        lag = 200  # after the next quarter's report
    return quarter + pd.Timedelta(days=lag)


def make_fundamentals(filed_name: str = "date") -> pd.DataFrame:
    """Rows in the layout of Sharadar's fundamentals table."""
    closes = make_stocks().assign(date=lambda t: pd.to_datetime(t["date"]))
    closes = closes.set_index(["ticker", "date"])["close"].sort_index()
    rows = []
    for ticker in CAST:
        if ticker == NO_REPORTS:
            continue
        rate = 0.5 if ticker == FOREIGN else 1.0  # dollars per unit of the reporting currency
        factor = 2.0 if ticker == TWO_CLASSES else 1.0
        shares = 1e6 * (list(CAST).index(ticker) + 1)
        for position, quarter in enumerate(QUARTERS):
            filed = filing_day(ticker, quarter)
            one = sales(ticker, quarter)
            year = sum(sales(ticker, q) for q in QUARTERS[max(0, position - 3) : position + 1])
            known = closes[ticker].loc[:filed]
            close = float(known.iloc[-1]) if len(known) else np.nan
            for dimension in ("ARQ", "ART", "ARY", "MRQ", "MRT", "MRY"):
                if dimension.endswith("Y") and quarter.month != 12:
                    continue
                if dimension == "ART" and position < 3:
                    continue  # no trailing row until there are four quarters
                flow = one if dimension.endswith("Q") else year
                scale = RESTATED if dimension.startswith("MR") else 1.0
                rows.append(
                    {
                        "ticker": ticker,
                        "dimension": dimension,
                        "calendardate": quarter.date().isoformat(),
                        # As reported: the filing day. Most recent: the end of the quarter.
                        filed_name: (filed if dimension.startswith("AR") else quarter)
                        .date()
                        .isoformat(),
                        "reportperiod": (quarter - pd.Timedelta(days=3)).date().isoformat(),
                        "revenue": scale * flow / rate,
                        "revenueusd": scale * flow,
                        "gp": scale * 0.4 * flow / rate,
                        "opinc": scale * 0.2 * flow / rate,
                        "netinccmn": scale * 0.1 * flow / rate,
                        "netinccmnusd": scale * 0.1 * flow,
                        "ncfo": scale * 0.15 * flow / rate,
                        "capex": scale * -0.05 * flow / rate,
                        "assets": scale * 8 * one / rate,
                        "equity": scale * 3 * one / rate,
                        "equityusd": scale * 3 * one,
                        "debtusd": scale * 2 * one,
                        "cashnequsd": scale * 1 * one,
                        "sharesbas": shares,
                        "sharefactor": factor,
                        "marketcap": shares * factor * close,
                        "fxusd": rate,
                        **{name: 1.0 for name in UNUSED},
                    }
                )
    table = pd.DataFrame(rows)
    # Things a real file may have and the build must cope with.
    broken = table[(table.ticker == "BIG0") & (table.dimension == "ARQ")].head(1)
    table = pd.concat([table, broken.assign(**{filed_name: ""})], ignore_index=True)
    return table.sample(frac=1.0, random_state=1)  # the file's order must not matter


def write_fundamentals(directory, table: pd.DataFrame | None = None) -> None:
    table = make_fundamentals() if table is None else table
    with zipfile.ZipFile(directory / "fundamentals.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("fundamentals.csv", table.to_csv(index=False))


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    """The three price tables and the fundamentals table."""
    directory = write_raw(tmp_path_factory.mktemp("raw_with_reports"))
    write_fundamentals(directory)
    return directory


@pytest.fixture(scope="module")
def prices_only(tmp_path_factory):
    """The three price tables alone, as someone on the Prices plan has them."""
    return write_raw(tmp_path_factory.mktemp("raw_prices_only"))


@pytest.fixture(scope="module")
def built(raw):
    prices, _ = sharadar.build(raw, start=START, size=SIZE, watchlist=WATCHLIST, split_close=True)
    split_close = prices.pop(sharadar.SPLIT_CLOSE)
    return prices, split_close


@pytest.fixture(scope="module")
def financials(raw, built):
    prices, split_close = built
    return sharadar.build_fundamentals(raw, prices, split_close)


def value(panel: pd.DataFrame, day: str, ticker: str, column: str) -> float:
    return float(panel.loc[(pd.Timestamp(day), ticker), column])


# --- reading the table ----------------------------------------------------------------
def test_only_the_as_reported_rows_are_read(raw):
    reports, notes = sharadar.read_reports(raw / "fundamentals.csv.zip", list(CAST))
    # One row per company and quarter, and the row with no filing day is dropped.
    assert notes["quarter_rows"] == (len(CAST) - 1) * len(QUARTERS) == len(reports)
    assert notes["without_trailing_row"] == (len(CAST) - 1) * 3
    for _, row in reports.iterrows():
        quarter = row["quarter"]
        # The original numbers and the filing day, never the restated ones.
        assert row["revenue_q"] == pytest.approx(sales(row["ticker"], quarter))
        assert row["filed"] == filing_day(row["ticker"], quarter)
        assert row["period"] == quarter - pd.Timedelta(days=3)
    assert set(reports["ticker"]) == set(CAST) - {NO_REPORTS}


def test_the_trailing_row_of_the_same_filing_gives_the_twelve_month_sums(raw):
    reports, _ = sharadar.read_reports(raw / "fundamentals.csv.zip", ["BIG0"])
    reports = reports.sort_values("quarter").reset_index(drop=True)
    assert reports.loc[:2, ["revenue", "netinc", "gp", "ncfo"]].isna().all().all()
    sums = reports["revenue_q"].rolling(4).sum()
    np.testing.assert_allclose(reports["revenue"][3:], sums[3:])
    np.testing.assert_allclose(reports["netinc"][3:], 0.1 * sums[3:])
    np.testing.assert_allclose(reports["gp"][3:], 0.4 * sums[3:])
    np.testing.assert_allclose(reports["capex"][3:], -0.05 * sums[3:])
    np.testing.assert_allclose(reports["assets"], 8 * reports["revenue_q"])


def test_numbers_in_another_currency_are_turned_into_dollars(raw):
    reports, notes = sharadar.read_reports(raw / "fundamentals.csv.zip", [FOREIGN, "BIG0"])
    assert notes["not_in_dollars"] == len(QUARTERS)
    foreign = reports[reports["ticker"] == FOREIGN].sort_values("quarter")
    one = np.array([sales(FOREIGN, quarter) for quarter in QUARTERS])
    # Columns Sharadar gives in dollars, and columns it gives as reported, agree.
    np.testing.assert_allclose(foreign["revenue_q"], one)
    np.testing.assert_allclose(foreign["assets"], 8 * one)
    np.testing.assert_allclose(foreign["equity"], 3 * one)
    np.testing.assert_allclose(foreign["gp"][3:] / foreign["revenue"][3:], 0.4)


def test_shares_count_each_share_class_at_its_weight(raw):
    reports, _ = sharadar.read_reports(raw / "fundamentals.csv.zip", [TWO_CLASSES, "BIG0"])
    shares = reports.groupby("ticker")["shares"].first()
    assert shares[TWO_CLASSES] == 2 * 1e6 * (list(CAST).index(TWO_CLASSES) + 1)
    assert shares["BIG0"] == 1e6 * (list(CAST).index("BIG0") + 1)


def test_older_files_that_call_the_filing_day_datekey_are_read_the_same(raw, tmp_path):
    write_fundamentals(tmp_path, make_fundamentals(filed_name="datekey"))
    old, _ = sharadar.read_reports(tmp_path / "fundamentals.csv.zip", list(CAST))
    new, _ = sharadar.read_reports(raw / "fundamentals.csv.zip", list(CAST))
    keys = ["ticker", "filed"]
    pd.testing.assert_frame_equal(
        old.sort_values(keys).reset_index(drop=True), new.sort_values(keys).reset_index(drop=True)
    )


def test_a_file_without_the_needed_rows_or_columns_is_explained(raw, tmp_path):
    table = make_fundamentals()
    write_fundamentals(tmp_path, table[table["dimension"].str.startswith("MR")])
    with pytest.raises(sharadar.SharadarError, match="no ARQ or ART rows"):
        sharadar.read_reports(tmp_path / "fundamentals.csv.zip", list(CAST))
    write_fundamentals(tmp_path, table.drop(columns="sharesbas"))
    with pytest.raises(sharadar.SharadarError, match="sharesbas"):
        sharadar.read_reports(tmp_path / "fundamentals.csv.zip", list(CAST))


# --- the daily table ----------------------------------------------------------------------
def test_each_day_shows_the_report_filed_before_it_as_first_reported(financials):
    panel, summary = financials
    quarter = pd.Timestamp("2021-09-30")
    filed = filing_day("BIG0", quarter)
    day_of, day_after = filed, filed + pd.offsets.BDay(1)
    previous = sales("BIG0", pd.Timestamp("2021-06-30"))
    assert value(panel, day_of, "BIG0", "revenue_q") == pytest.approx(previous)
    assert value(panel, day_after, "BIG0", "revenue_q") == pytest.approx(sales("BIG0", quarter))
    # No restated number, ten times too large, is anywhere in the table.
    rows = panel.xs("BIG0", level="ticker")
    assert rows["revenue_q"].max() == pytest.approx(sales("BIG0", QUARTERS[-1]))
    assert "passed" in summary["point_in_time_check"]


def test_a_quarter_filed_late_never_replaces_the_newer_one(financials):
    panel, summary = financials
    late = filing_day(LATE_FILER, pd.Timestamp("2021-06-30"))
    after = late + pd.offsets.BDay(2)
    # By then the September quarter is known: the late June report changes nothing.
    assert value(panel, after, LATE_FILER, "revenue_q") == pytest.approx(
        sales(LATE_FILER, pd.Timestamp("2021-09-30"))
    )
    assert summary["repairs"]["older_than_known"] == 1
    # And before the June report was filed, nobody had its numbers.
    before = filing_day(LATE_FILER, pd.Timestamp("2021-09-30")) - pd.offsets.BDay(1)
    assert value(panel, before, LATE_FILER, "revenue_q") == pytest.approx(
        sales(LATE_FILER, pd.Timestamp("2021-03-31"))
    )


def test_market_value_uses_the_traded_price_not_the_dividend_adjusted_one(financials, built):
    panel, _ = financials
    prices, split_close = built
    day = pd.Timestamp("2021-06-15")
    shares = 1e6 * (list(CAST).index("BIG0") + 1)
    traded = float(split_close.loc[(day, "BIG0")])
    adjusted = float(prices.loc[(day, "BIG0"), "close"])
    assert adjusted < 0.95 * traded  # BIG0 pays dividends: the cache's close is scaled down
    assert value(panel, day, "BIG0", "marketcap") == pytest.approx(shares * traded, rel=1e-5)


def test_a_company_that_failed_keeps_a_market_value_on_its_last_bar(financials, built):
    panel, _ = financials
    prices, split_close = built
    last = prices.xs("BUST", level="ticker").index[-1]  # the bar that books the total loss
    assert (last, "BUST") not in split_close.dropna().index
    before = prices.xs("BUST", level="ticker").index[-2]
    ratio = value(panel, last, "BUST", "marketcap") / value(panel, before, "BUST", "marketcap")
    assert ratio == pytest.approx(sharadar.TOTAL_LOSS_FACTOR, rel=1e-3)


def test_a_company_without_reports_has_empty_rows(financials):
    panel, summary = financials
    if NO_REPORTS in panel.index.get_level_values("ticker"):
        assert panel.xs(NO_REPORTS, level="ticker").isna().all().all()
    assert summary["tickers_with_reports_before_test"] <= len(CAST) - 1


def test_the_summary_tells_nothing_about_the_sealed_period(financials, raw):
    panel, summary = financials
    reports, _ = sharadar.read_reports(raw / "fundamentals.csv.zip", panel.index.unique("ticker"))
    assert summary["reports_before_test"] == int((reports["filed"] < TEST_START).sum())
    assert summary["reports_before_test"] < len(reports)
    assert json.dumps(summary).count("2024") == 0
    assert 0.9 < summary["tradable_rows_with_a_report"] <= 1.0
    assert set(summary["coverage_of_tradable_rows"]) == set(F.COLUMNS)
    text = sharadar.format_fundamentals_summary(summary)
    assert "point-in-time check: passed" in text and "2024" not in text


def test_sharadars_own_market_value_is_used_as_a_cross_check(financials, built, raw):
    _, summary = financials
    prices, split_close = built
    cross = summary["marketcap_cross_check"]
    assert cross["compared"] > 20 and cross["mismatched"] == 0
    # Share counts on another split basis than the prices: every report is off.
    reports, _ = sharadar.read_reports(raw / "fundamentals.csv.zip", prices.index.unique("ticker"))
    doubled = reports.assign(shares=reports["shares"] * 2)
    compared, mismatched = sharadar.marketcap_mismatches(prices, doubled, split_close)
    assert compared > cross["compared"] and mismatched == compared
    # The summary counts the open period only: nothing about the sealed years is printed.
    unsealed = doubled[doubled["filed"] < sharadar.TEST_START]
    assert sharadar.marketcap_mismatches(prices, unsealed, split_close)[0] == cross["compared"]
    warned = sharadar.format_fundamentals_summary(
        {**summary, "marketcap_cross_check": {"compared": compared, "mismatched": mismatched}}
    )
    assert "split in between" in warned


def test_carrying_the_split_adjusted_close_does_not_change_the_prices(raw, built):
    prices, split_close = built
    plain, _ = sharadar.build(raw, start=START, size=SIZE, watchlist=WATCHLIST)
    pd.testing.assert_frame_equal(prices, plain)
    assert split_close.index.equals(prices.index)
    assert split_close.notna().mean() > 0.99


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
    return sharadar.main(["--add-fundamentals", "--skip-download", "--raw-dir", str(raw), *extra])


def price_files(directory) -> dict[str, bytes]:
    names = (store.PRICES_FILE, store.TEST_PRICES_FILE)
    return {name: (directory / name).read_bytes() for name in names}


def with_reports(prices_only, tmp_path):
    """The folder of someone on the Prices plan, after the fundamentals table arrives."""
    folder = tmp_path / "raw"
    folder.mkdir()
    for path in prices_only.iterdir():
        (folder / path.name).write_bytes(path.read_bytes())
    return folder


def test_adding_financials_leaves_the_prices_untouched(prices_only, cache_dir, tmp_path, capsys):
    folder = with_reports(prices_only, tmp_path)
    assert run(folder) == 0  # the cache as built on the Prices plan
    assert not store.has_fundamentals()
    before, meta_before = price_files(cache_dir), store.read_meta()
    capsys.readouterr()

    write_fundamentals(folder)
    assert add(folder) == 0
    out = capsys.readouterr().out
    assert "The prices were not changed" in out and "point-in-time check: passed" in out
    assert price_files(cache_dir) == before

    meta = store.read_meta()
    assert {name: meta[name] for name in meta_before} == meta_before
    recorded = meta["fundamentals"]
    assert recorded["source"].startswith("Sharadar") and "ARQ" in recorded["source"]
    assert recorded["columns"] == list(F.COLUMNS) and "first reported" in recorded["rule"]

    table, prices = load_fundamentals(), load_prices()
    assert table.index.equals(prices.index) and list(table.columns) == list(F.COLUMNS)
    assert table["revenue_q"].notna().mean() > 0.9
    # The sealed part was written too, and stays sealed.
    assert len(pd.read_parquet(cache_dir / store.TEST_FUNDAMENTALS_FILE)) > 0
    with pytest.raises(SealedTestError):
        load_fundamentals(include_test=True)


def test_financials_can_be_added_to_a_cache_built_before_dollar_volume_was_stored(
    prices_only, raw, cache_dir, tmp_path, monkeypatch
):
    folder = with_reports(prices_only, tmp_path)
    assert run(folder) == 0
    # The cache as an earlier version of the build wrote it: the same rows and
    # prices, volume adjusted for splits only, no dollar_volume column, and a
    # meta.json that says nothing about either.
    old, _ = sharadar.build(
        folder, start=START, size=SIZE, watchlist=WATCHLIST, dividend_adjusted_volume=False
    )
    store.save_prices(old.drop(columns=store.DOLLAR_VOLUME_COLUMN), cache_dir)
    meta = store.read_meta()
    for name in ("volume", "dollar_volume_least_traded", "dollar_volume_middle"):
        del meta[name]
    (cache_dir / store.META_FILE).write_text(json.dumps(meta))
    before = price_files(cache_dir)
    write_fundamentals(folder)
    assert add(folder) == 0
    assert price_files(cache_dir) == before
    assert store.DOLLAR_VOLUME_COLUMN not in load_prices().columns
    added = load_fundamentals()

    other = tmp_path / "other_cache"
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(other))
    assert run(raw, "--fundamentals") == 0
    pd.testing.assert_frame_equal(load_fundamentals(), added)


def test_a_cache_with_dollar_volume_that_does_not_state_its_volume_is_refused(
    prices_only, raw, cache_dir, tmp_path, capsys
):
    """A cache of an unfinished version: the column is there, volume is on the old basis."""
    folder = with_reports(prices_only, tmp_path)
    assert run(folder) == 0
    half, _ = sharadar.build(
        folder, start=START, size=SIZE, watchlist=WATCHLIST, dividend_adjusted_volume=False
    )
    store.save_prices(half, cache_dir)
    meta = store.read_meta()
    del meta["volume"]
    (cache_dir / store.META_FILE).write_text(json.dumps(meta))
    assert store.has_dollar_volume() and not store.volume_matches_prices()
    before = price_files(cache_dir)
    write_fundamentals(folder)
    capsys.readouterr()
    assert add(folder) == 2
    said = capsys.readouterr().err
    assert "unfinished version" in said and "downloaded again" not in said
    # The command it names builds this cache again, with its own first day.
    rebuild = (
        f"--skip-download --fundamentals --start {START} --size {SIZE} --watchlist {WATCHLIST}"
    )
    assert rebuild in said
    assert price_files(cache_dir) == before and not store.has_fundamentals()


def test_adding_and_building_together_give_the_same_tables(
    prices_only, raw, cache_dir, tmp_path, monkeypatch
):
    folder = with_reports(prices_only, tmp_path)
    assert run(folder) == 0
    write_fundamentals(folder)
    assert add(folder) == 0
    added, added_prices = load_fundamentals(), load_prices()

    other = tmp_path / "other_cache"
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(other))
    assert run(raw, "--fundamentals") == 0
    pd.testing.assert_frame_equal(load_prices(), added_prices)
    pd.testing.assert_frame_equal(load_fundamentals(), added)
    assert "fundamentals" in store.read_meta()


def test_financials_are_not_added_to_prices_from_other_files(
    prices_only, cache_dir, tmp_path, capsys
):
    folder = with_reports(prices_only, tmp_path)
    assert run(folder) == 0
    before = price_files(cache_dir)
    # The price files are downloaded again later and now end on another day.
    write_raw(folder, days=DAYS[:-40])
    write_fundamentals(folder)
    capsys.readouterr()
    assert add(folder) == 2
    err = capsys.readouterr().err
    assert "do not give the prices that are in the cache" in err and "nothing was written" in err
    # The way out keeps the list the cache was built with, whatever today's default is.
    assert f"--fundamentals --start {START} --size {SIZE} --watchlist {WATCHLIST}" in err
    assert not store.has_fundamentals() and price_files(cache_dir) == before
    assert "fundamentals" not in store.read_meta()


def test_adding_needs_a_sharadar_cache_and_the_fundamentals_file(
    prices_only, cache_dir, capsys, prices
):
    assert add(prices_only) == 2
    assert "no Sharadar price cache" in capsys.readouterr().err
    store.save_prices(prices, cache_dir)
    (cache_dir / store.META_FILE).write_text('{"source": "Yahoo Finance via yfinance 0.2"}')
    assert add(prices_only) == 2
    assert "no Sharadar price cache" in capsys.readouterr().err

    for name in store.CACHE_FILES:
        (cache_dir / name).unlink(missing_ok=True)
    assert run(prices_only) == 0
    capsys.readouterr()
    assert add(prices_only) == 2  # the Prices plan's folder has no fundamentals file
    assert "no fundamentals.csv.zip" in capsys.readouterr().err
    assert not store.has_fundamentals()


def test_rebuilding_the_prices_rebuilds_or_removes_the_financials(
    prices_only, raw, cache_dir, capsys
):
    assert run(raw) == 0  # the file is there, so the financials come along unasked
    assert store.has_fundamentals() and "fundamentals" in store.read_meta()
    first = load_fundamentals()

    assert run(raw, "--start", "2021-06-01") == 0  # other prices: the financials follow them
    assert not load_fundamentals().index.equals(first.index)
    assert load_fundamentals().index.equals(load_prices().index)
    capsys.readouterr()

    assert run(prices_only) == 0  # no fundamentals file: stale financials must not stay
    assert not store.has_fundamentals() and "fundamentals" not in store.read_meta()
    assert "were removed" in capsys.readouterr().out


def test_financials_built_from_a_file_older_than_the_prices_come_with_a_notice(
    raw, cache_dir, tmp_path, capsys
):
    """Prices downloaded again without --fundamentals: the old file is used, and it is said."""
    folder = with_reports(raw, tmp_path)
    assert run(folder) == 0
    assert "NOTE" not in capsys.readouterr().out  # files of one download

    reports = sharadar.find_raw(folder, sharadar.FUNDAMENTALS_TABLE)
    downloaded = sharadar.find_raw(folder, "stocks").stat().st_mtime
    three_days = 3 * 86400
    os.utime(reports, (downloaded - three_days, downloaded - three_days))
    assert run(folder) == 0
    out = capsys.readouterr().out
    assert "NOTE: the 'fundamentals' file" in out and "3 days before the price file" in out
    assert f"python -m data.sharadar --add-fundamentals --raw-dir {folder}" in out
    assert store.has_fundamentals()  # built all the same

    # Adding from the old file says it too; within a day of the prices nothing is said.
    assert add(folder) == 0
    assert "NOTE: the 'fundamentals' file" in capsys.readouterr().out
    os.utime(reports, (downloaded - 3600, downloaded - 3600))
    assert run(folder) == 0
    assert "NOTE" not in capsys.readouterr().out


def test_a_fundamentals_file_that_cannot_be_read_does_not_stop_a_prices_build(
    raw, cache_dir, tmp_path, capsys
):
    assert run(raw) == 0
    assert store.has_fundamentals()
    broken = with_reports(raw, tmp_path)
    write_fundamentals(broken, make_fundamentals().drop(columns="sharesbas"))
    capsys.readouterr()

    # Asked for: nothing is written, and the way out is named.
    before = price_files(cache_dir)
    assert run(broken, "--fundamentals") == 2
    assert "without --fundamentals" in capsys.readouterr().err
    assert price_files(cache_dir) == before and store.has_fundamentals()

    # Not asked for: the prices are built, and the financials made for the old ones go.
    assert run(broken, "--start", "2021-06-01") == 0
    out = capsys.readouterr().out
    assert "NOT built" in out and "sharesbas" in out and "were removed" in out
    assert not store.has_fundamentals() and "fundamentals" not in store.read_meta()
    assert len(load_prices()) > 0


def test_a_prices_only_build_is_the_same_with_and_without_this_feature(
    prices_only, cache_dir, capsys
):
    assert run(prices_only) == 0
    out = capsys.readouterr().out
    assert "financials" not in out
    assert sorted(path.name for path in cache_dir.iterdir()) == sorted(
        [store.PRICES_FILE, store.TEST_PRICES_FILE, store.META_FILE]
    )
    assert "fundamentals" not in store.read_meta()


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


def test_the_fundamentals_table_is_downloaded_before_the_large_price_table(
    raw, cache_dir, capsys, monkeypatch, tmp_path
):
    asked: list = []
    stand_in_for_sharadar(raw, asked, monkeypatch)
    args = ["--raw-dir", str(tmp_path / "fetched"), "--start", START, "--fundamentals"]
    assert sharadar.main([*args, "--size", str(SIZE), "--watchlist", str(WATCHLIST)]) == 0
    order = [query.get("whole", "tickers") for query in asked]
    assert order == ["tickers", "actions", "fundamentals", "stocks"]
    assert asked[2] == {"whole": "fundamentals", "api_key": KEY, "years": "full"}
    printed = capsys.readouterr()
    assert KEY not in printed.out + printed.err
    assert store.has_fundamentals() and KEY not in (cache_dir / store.META_FILE).read_text()


def test_adding_downloads_the_fundamentals_table_and_nothing_else(
    prices_only, raw, cache_dir, capsys, monkeypatch, tmp_path
):
    folder = with_reports(prices_only, tmp_path)
    assert run(folder) == 0
    before = price_files(cache_dir)
    asked: list = []
    stand_in_for_sharadar(raw, asked, monkeypatch)
    assert sharadar.main(["--add-fundamentals", "--raw-dir", str(folder)]) == 0
    assert [query.get("whole") for query in asked] == ["fundamentals"]
    assert store.has_fundamentals() and price_files(cache_dir) == before
    printed = capsys.readouterr()
    assert KEY not in printed.out + printed.err


def test_a_plan_without_fundamentals_is_told_which_plan_has_them(
    prices_only, raw, cache_dir, capsys, monkeypatch, tmp_path
):
    folder = with_reports(prices_only, tmp_path)
    assert run(folder) == 0
    before = price_files(cache_dir)
    stand_in_for_sharadar(raw, [], monkeypatch, refuse="fundamentals")
    capsys.readouterr()
    assert sharadar.main(["--add-fundamentals", "--raw-dir", str(folder)]) == 2
    printed = capsys.readouterr()
    assert "HTTP 401" in printed.err and "Fundamentals or Bundle" in printed.err
    assert KEY not in printed.out + printed.err
    assert not store.has_fundamentals() and price_files(cache_dir) == before

    # Asked for with the prices: refused before the large price table is fetched,
    # and before anything is written.
    asked: list = []
    stand_in_for_sharadar(raw, asked, monkeypatch, refuse="fundamentals")
    args = ["--raw-dir", str(tmp_path / "fetched"), "--start", START, "--fundamentals"]
    assert sharadar.main(args) == 2
    assert [query.get("whole", "tickers") for query in asked] == [
        "tickers",
        "actions",
        "fundamentals",
    ]
    assert price_files(cache_dir) == before


def test_adding_without_a_key_says_where_to_put_one(
    prices_only, cache_dir, capsys, monkeypatch, tmp_path
):
    folder = with_reports(prices_only, tmp_path)
    assert run(folder) == 0
    monkeypatch.chdir(tmp_path)  # no .env here
    capsys.readouterr()
    assert sharadar.main(["--add-fundamentals", "--raw-dir", str(folder)]) == 2
    assert "SHARADAR_API_KEY" in capsys.readouterr().err

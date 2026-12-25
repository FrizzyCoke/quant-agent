"""The rules that turn filings and insider trades into daily columns (data/events.py).

Small hand-made tables, where every expected number can be worked out by
reading the dates, and a larger random one that is checked against a slow
row-by-row calculation of the same definitions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import make_prices
from data import events as E
from data import store
from data.loader import load_events, load_prices
from data.seal import TEST_START, SealedTestError

FILINGS = ["ticker", "filed", "kind"]
TRADES = ["ticker", "filed", "person", "side", "usd"]


def filings_of(*rows) -> pd.DataFrame:
    table = pd.DataFrame(list(rows), columns=FILINGS)
    return table.assign(filed=pd.to_datetime(table["filed"]))


def trades_of(*rows) -> pd.DataFrame:
    table = pd.DataFrame(list(rows), columns=TRADES)
    return table.assign(filed=pd.to_datetime(table["filed"]))


NO_FILINGS, NO_TRADES = filings_of(), trades_of()
# Records of another company from before the prices begin, so that the source
# has begun and "nothing filed" reads as zero in the tests below.
SOURCE_BEGAN = ("EEE", "2019-12-02", "takeover")
TRADES_BEGAN = ("EEE", "2019-12-02", "ZED", -1, 1.0)


def at(panel: pd.DataFrame, day: str, ticker: str, column: str) -> float:
    return float(panel.loc[(pd.Timestamp(day), ticker), column])


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    return make_prices("2020-01-01", "2022-12-30", tickers=["AAA", "BBB", "CCC", "DDD", "EEE"])


# --- the shape ------------------------------------------------------------------------
def test_the_table_has_one_row_per_price_row_and_the_documented_columns(prices):
    panel, _ = E.build_panel(prices, NO_FILINGS, NO_TRADES)
    assert panel.index.equals(prices.index)
    assert list(panel.columns) == list(E.COLUMNS)
    assert set(panel.dtypes) == {np.dtype("float32")}
    assert panel.isna().all().all()  # nothing on record: nothing is known either way
    store_ready = all(pd.api.types.is_float_dtype(kind) for kind in panel.dtypes)
    assert store_ready


def test_every_kind_of_event_has_a_column_and_a_meaning():
    for kind in E.EVENT_KINDS:
        assert f"days_since_{kind}" in E.COLUMNS
    assert all(text and not text.endswith(".") for text in E.COLUMNS.values())
    assert str(E.EVENT_MEMORY_DAYS) in E.RULE and "before t" in E.RULE


def test_tables_that_are_not_as_expected_are_refused(prices):
    with pytest.raises(E.EventsError, match="kind"):
        E.build_panel(prices, NO_FILINGS.drop(columns="kind"), NO_TRADES)
    with pytest.raises(E.EventsError, match="usd"):
        E.build_panel(prices, NO_FILINGS, NO_TRADES.drop(columns="usd"))
    with pytest.raises(E.EventsError, match="not known"):
        E.build_panel(prices, filings_of(("AAA", "2021-03-03", "rumour")), NO_TRADES)


# --- filings: visible from the day after ------------------------------------------------
def test_a_filing_counts_from_the_day_after_it_was_filed(prices):
    # 2021-03-03 is a Wednesday.
    filings = filings_of(
        SOURCE_BEGAN, ("AAA", "2021-03-03", "trouble"), ("AAA", "2021-03-03", E.FILING)
    )
    panel, _ = E.build_panel(prices, filings, NO_TRADES)
    assert np.isnan(at(panel, "2021-03-02", "AAA", "days_since_trouble"))
    assert np.isnan(at(panel, "2021-03-03", "AAA", "days_since_trouble"))  # the filing day itself
    assert at(panel, "2021-03-04", "AAA", "days_since_trouble") == 1
    assert at(panel, "2021-03-08", "AAA", "days_since_trouble") == 5  # calendar days
    assert at(panel, "2021-03-03", "AAA", "filings_90d") == 0
    assert at(panel, "2021-03-04", "AAA", "filings_90d") == 1
    # Another company's filing is not this company's.
    assert np.isnan(at(panel, "2021-03-08", "BBB", "days_since_trouble"))
    assert at(panel, "2021-03-08", "BBB", "filings_90d") == 0
    # And one kind of event is not another.
    assert np.isnan(at(panel, "2021-03-08", "AAA", "days_since_takeover"))


def test_a_filing_at_the_weekend_shows_on_monday(prices):
    filings = filings_of(("AAA", "2021-03-06", "agreement"))  # a Saturday
    panel, _ = E.build_panel(prices, filings, NO_TRADES)
    assert np.isnan(at(panel, "2021-03-05", "AAA", "days_since_agreement"))
    assert at(panel, "2021-03-08", "AAA", "days_since_agreement") == 2


def test_an_event_fades_after_a_year_and_a_newer_one_replaces_an_older(prices):
    filings = filings_of(("AAA", "2020-06-01", "writeoff"), ("AAA", "2020-09-01", "writeoff"))
    panel, _ = E.build_panel(prices, filings, NO_TRADES)
    assert at(panel, "2020-09-01", "AAA", "days_since_writeoff") == 92  # still the first
    assert at(panel, "2020-09-02", "AAA", "days_since_writeoff") == 1
    assert at(panel, "2021-09-01", "AAA", "days_since_writeoff") == E.EVENT_MEMORY_DAYS
    assert np.isnan(at(panel, "2021-09-02", "AAA", "days_since_writeoff"))


def test_filings_are_counted_over_ninety_days_and_only_reports_of_events_count(prices):
    filings = filings_of(
        SOURCE_BEGAN,
        ("AAA", "2021-03-01", E.FILING),
        ("AAA", "2021-03-01", "agreement"),  # the same filing, not a second one
        ("AAA", "2021-03-10", E.FILING),
        ("AAA", "2021-03-15", "activist"),  # another form: not a report by the company
    )
    panel, _ = E.build_panel(prices, filings, NO_TRADES)
    assert at(panel, "2021-03-11", "AAA", "filings_90d") == 2
    assert at(panel, "2021-03-16", "AAA", "filings_90d") == 2
    assert at(panel, "2021-03-16", "AAA", "days_since_activist") == 1
    # 2021-05-31 is 91 days after 2021-03-01 and 82 after 2021-03-10.
    assert at(panel, "2021-05-28", "AAA", "filings_90d") == 2  # 88 days after the first
    assert at(panel, "2021-05-31", "AAA", "filings_90d") == 1
    assert at(panel, "2021-06-09", "AAA", "filings_90d") == 0  # 91 days after the second


def test_counts_are_zero_once_the_source_has_begun_and_blank_before(prices):
    filings = filings_of(("BBB", "2020-06-01", E.FILING))
    trades = trades_of(("BBB", "2020-08-03", "ANN", 1, 5000.0))
    panel, _ = E.build_panel(prices, filings, trades)
    assert np.isnan(at(panel, "2020-06-01", "AAA", "filings_90d"))
    assert at(panel, "2020-06-02", "AAA", "filings_90d") == 0  # nothing filed is information
    assert np.isnan(at(panel, "2020-08-03", "AAA", "insider_buyers_90d"))
    assert at(panel, "2020-08-04", "AAA", "insider_buyers_90d") == 0
    assert at(panel, "2020-08-04", "AAA", "insider_sell_usd_90d") == 0


# --- insider trades ---------------------------------------------------------------------
def test_insiders_are_counted_as_people_and_their_trades_in_dollars(prices):
    trades = trades_of(
        TRADES_BEGAN,
        ("AAA", "2021-03-01", "ANN", 1, 10_000.0),
        ("AAA", "2021-03-01", "ANN", 1, 5_000.0),  # the same person, the same day
        ("AAA", "2021-03-10", "ANN", 1, 1_000.0),  # and again
        ("AAA", "2021-03-10", "BOB", 1, 2_000.4),
        ("AAA", "2021-03-10", "CAT", -1, 70_000.0),
        ("BBB", "2021-03-10", "ANN", 1, 9.0),  # the same name at another company
    )
    panel, _ = E.build_panel(prices, NO_FILINGS, trades)

    def row(day: str, ticker: str = "AAA") -> dict:
        return panel.loc[(pd.Timestamp(day), ticker)].to_dict()

    assert row("2021-03-01")["insider_buyers_90d"] == 0  # the filing day itself
    first = row("2021-03-02")
    assert (first["insider_buyers_90d"], first["insider_buy_usd_90d"]) == (1, 15_000)
    assert (first["insider_sellers_90d"], first["insider_sell_usd_90d"]) == (0, 0)
    both = row("2021-03-11")
    assert (both["insider_buyers_90d"], both["insider_buy_usd_90d"]) == (2, 18_000)
    assert (both["insider_sellers_90d"], both["insider_sell_usd_90d"]) == (1, 70_000)
    assert row("2021-03-11", "BBB")["insider_buyers_90d"] == 1
    assert row("2021-03-11", "BBB")["insider_buy_usd_90d"] == 9
    # 2021-05-31: the trades filed on 2021-03-01 are 91 days old, the others 82.
    late = row("2021-05-31")
    assert (late["insider_buyers_90d"], late["insider_buy_usd_90d"]) == (2, 3_000)
    assert late["insider_buyers_365d"] == 2
    # 2021-06-09: 91 days after 2021-03-10. Nothing is left in the short window.
    gone = row("2021-06-09")
    assert (gone["insider_buyers_90d"], gone["insider_buy_usd_90d"]) == (0, 0)
    assert (gone["insider_buyers_365d"], gone["insider_sellers_365d"]) == (2, 1)
    assert row("2022-03-10")["insider_buyers_365d"] == 2  # 365 days after the last filings
    assert row("2022-03-11")["insider_buyers_365d"] == 0


def test_trades_that_make_no_sense_are_left_out(prices):
    trades = trades_of(
        ("AAA", "2021-03-01", "ANN", 1, 0.0),  # no amount
        ("AAA", "2021-03-01", "BOB", 1, float("nan")),
        ("AAA", "2021-03-01", "CAT", 0, 100.0),  # neither a purchase nor a sale
        ("ZZZ", "2021-03-01", "DAN", 1, 100.0),  # a company without prices
        ("AAA", "2021-03-01", "EVE", 1, 100.0),
    )
    panel, notes = E.build_panel(prices, NO_FILINGS, trades)
    assert notes["insider_trades_used"] == 1
    assert at(panel, "2021-03-02", "AAA", "insider_buyers_90d") == 1
    assert at(panel, "2021-03-02", "AAA", "insider_buy_usd_90d") == 100


# --- the reaction to results --------------------------------------------------------------
def closes(prices: pd.DataFrame, ticker: str) -> pd.Series:
    return prices["close"].xs(ticker, level="ticker")


def expected_reaction(prices: pd.DataFrame, ticker: str, before: str, after: str) -> float:
    """Return of ``ticker`` from the close of ``before`` to ``after``, minus the median stock's."""
    own = closes(prices, ticker)[after] / closes(prices, ticker)[before] - 1
    wide = prices["close"].unstack("ticker")
    daily = wide.pct_change().median(axis=1)
    market = (1 + daily.loc[before:after].iloc[1:]).prod() - 1
    return float(own - market)


def test_the_reaction_to_results_spans_the_day_before_the_filing_to_the_day_after(prices):
    # Filed on Wednesday 2021-03-03: from Monday's close to Thursday's.
    filings = filings_of(("AAA", "2021-03-03", E.EARNINGS))
    panel, notes = E.build_panel(prices, filings, NO_TRADES)
    assert notes["results_announcements"] == 1
    expected = expected_reaction(prices, "AAA", "2021-03-01", "2021-03-04")
    for day in ("2021-03-02", "2021-03-03"):
        assert np.isnan(at(panel, day, "AAA", "earnings_reaction"))
        assert np.isnan(at(panel, day, "AAA", "days_since_earnings"))
    assert at(panel, "2021-03-04", "AAA", "earnings_reaction") == pytest.approx(expected, abs=1e-7)
    assert at(panel, "2021-03-04", "AAA", "days_since_earnings") == 1
    assert at(panel, "2021-04-01", "AAA", "earnings_reaction") == pytest.approx(expected, abs=1e-7)
    assert at(panel, "2021-04-01", "AAA", "days_since_earnings") == 29


def test_results_filed_at_the_weekend_wait_for_the_close_after_the_next_session(prices):
    # Filed on Saturday 2021-03-06. The next session is Monday; its reaction
    # is complete at Tuesday's close: Thursday's close to Tuesday's.
    filings = filings_of(("BBB", "2021-03-06", E.EARNINGS))
    panel, _ = E.build_panel(prices, filings, NO_TRADES)
    assert np.isnan(at(panel, "2021-03-08", "BBB", "days_since_earnings"))
    assert at(panel, "2021-03-09", "BBB", "days_since_earnings") == 3
    expected = expected_reaction(prices, "BBB", "2021-03-04", "2021-03-09")
    assert at(panel, "2021-03-09", "BBB", "earnings_reaction") == pytest.approx(expected, abs=1e-7)


def test_both_columns_about_results_change_together(prices):
    filings = filings_of(("AAA", "2021-03-03", E.EARNINGS), ("AAA", "2021-06-02", E.EARNINGS))
    panel, _ = E.build_panel(prices, filings, NO_TRADES)
    first = expected_reaction(prices, "AAA", "2021-03-01", "2021-03-04")
    second = expected_reaction(prices, "AAA", "2021-05-31", "2021-06-03")
    assert at(panel, "2021-06-02", "AAA", "days_since_earnings") == 91
    assert at(panel, "2021-06-02", "AAA", "earnings_reaction") == pytest.approx(first, abs=1e-7)
    assert at(panel, "2021-06-03", "AAA", "days_since_earnings") == 1
    assert at(panel, "2021-06-03", "AAA", "earnings_reaction") == pytest.approx(second, abs=1e-7)


def test_results_on_the_last_days_of_the_data_wait_until_the_reaction_is_known(prices):
    last = prices.index.get_level_values("date").max()  # Friday 2022-12-30
    filings = filings_of(("AAA", last, E.EARNINGS), ("AAA", "2022-12-28", E.EARNINGS))
    panel, notes = E.build_panel(prices, filings, NO_TRADES)
    assert notes["results_awaiting_the_next_day"] == 1
    assert np.isnan(at(panel, "2022-12-28", "AAA", "days_since_earnings"))
    assert at(panel, "2022-12-29", "AAA", "days_since_earnings") == 1
    assert at(panel, "2022-12-30", "AAA", "days_since_earnings") == 2


def test_without_the_prices_around_it_the_announcement_shows_but_not_its_reaction(prices):
    # CCC has no rows before April 2021, as a ticker that came into view then.
    dates = prices.index.get_level_values("date")
    tickers = prices.index.get_level_values("ticker")
    late = prices[~((tickers == "CCC") & (dates < "2021-04-01"))]
    filings = filings_of(("CCC", "2021-04-01", E.EARNINGS), ("CCC", "2021-07-01", E.EARNINGS))
    panel, _ = E.build_panel(late, filings, NO_TRADES)
    assert at(panel, "2021-04-02", "CCC", "days_since_earnings") == 1
    assert np.isnan(at(panel, "2021-04-02", "CCC", "earnings_reaction"))
    assert np.isfinite(at(panel, "2021-07-02", "CCC", "earnings_reaction"))


def test_the_market_is_the_median_of_the_tradable_stocks(prices):
    flagged = prices.assign(
        in_universe=prices.index.get_level_values("ticker").isin(["AAA", "BBB", "CCC"])
    )
    market = E.market_returns(flagged)
    wide = prices["close"].unstack("ticker")[["AAA", "BBB", "CCC"]]
    expected = wide.pct_change().median(axis=1).fillna(0.0)
    pd.testing.assert_series_equal(market, expected, check_names=False, check_freq=False)
    assert market.index.equals(wide.index)  # every day of the prices: it is the calendar too


def test_a_build_for_some_tickers_agrees_with_the_build_for_all(prices):
    filings = filings_of(
        ("AAA", "2021-03-03", E.EARNINGS),
        ("AAA", "2021-03-03", E.FILING),
        ("BBB", "2020-02-03", E.FILING),
    )
    trades = trades_of(
        ("BBB", "2020-02-05", "ANN", 1, 100.0), ("AAA", "2021-05-05", "BOB", -1, 7.0)
    )
    whole, _ = E.build_panel(prices, filings, trades)
    some = prices[prices.index.get_level_values("ticker").isin(["AAA", "EEE"])]
    part, _ = E.build_panel(some, filings, trades, market=E.market_returns(prices))
    pd.testing.assert_frame_equal(part, whole.loc[some.index])


# --- industries ---------------------------------------------------------------------------
def test_an_industry_label_holds_until_the_day_of_a_recorded_change(prices):
    groups = pd.DataFrame(
        {
            "ticker": ["AAA", "AAA", "BBB", "ZZZ"],
            "since": [pd.NaT, pd.Timestamp("2021-03-03"), pd.NaT, pd.NaT],
            "sector": [2.0, 5.0, 2.0, 1.0],
            "industry": [20.0, 50.0, np.nan, 10.0],
        }
    )
    panel, notes = E.build_panel(prices, NO_FILINGS, NO_TRADES, groups)
    assert notes["tickers_with_a_sector"] == 2
    first_day = prices.index.get_level_values("date").min()
    assert at(panel, first_day, "AAA", "sector") == 2
    assert at(panel, "2021-03-03", "AAA", "sector") == 2
    assert at(panel, "2021-03-04", "AAA", "sector") == 5
    assert at(panel, "2021-03-04", "AAA", "industry") == 50
    assert at(panel, "2021-03-04", "BBB", "sector") == 2
    assert np.isnan(at(panel, "2021-03-04", "BBB", "industry"))
    assert np.isnan(at(panel, "2021-03-04", "CCC", "sector"))  # not in the list
    with pytest.raises(E.EventsError, match="since"):
        E.build_panel(prices, NO_FILINGS, NO_TRADES, groups.drop(columns="since"))


# --- against a slow calculation of the same definitions -----------------------------------
def random_records(prices: pd.DataFrame, seed: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    tickers = sorted(prices.index.get_level_values("ticker").unique())
    days = pd.date_range("2019-11-01", "2023-01-15")  # from before the prices to after them
    kinds = [*E.EVENT_KINDS, E.FILING]
    n = 600
    filings = pd.DataFrame(
        {
            "ticker": rng.choice([*tickers, "ZZZ"], n),
            "filed": rng.choice(days, n),
            "kind": rng.choice(kinds, n),
        }
    )
    trades = pd.DataFrame(
        {
            "ticker": rng.choice([*tickers, "ZZZ"], n),
            "filed": rng.choice(days, n),
            "person": rng.choice(["ANN", "BOB", "CAT", "DAN"], n),
            "side": rng.choice([1, -1], n),
            "usd": rng.integers(1, 10**6, n).astype(float),
        }
    )
    return filings, trades


def test_every_count_and_age_agrees_with_a_row_by_row_calculation(prices):
    filings, trades = random_records(prices)
    panel, _ = E.build_panel(prices, filings, trades)
    known = set(prices.index.get_level_values("ticker"))
    first_filing = filings["filed"].min()
    first_trade = trades["filed"].min()
    sample = prices.sample(400, random_state=1).index
    day = pd.Timedelta(days=1)
    for date, ticker in sample:
        own = filings[(filings["ticker"] == ticker) & (filings["filed"] < date)]
        got = panel.loc[(date, ticker)]
        for kind in E.EVENT_KINDS:
            if kind == E.EARNINGS:
                continue  # has its own tests: it waits for the reaction
            last = own.loc[own["kind"] == kind, "filed"].max()
            age = (date - last).days if pd.notna(last) else np.nan
            expected = age if age <= E.EVENT_MEMORY_DAYS else np.nan
            assert np.array_equal(got[f"days_since_{kind}"], expected, equal_nan=True), (date, kind)
        recent = own[(own["kind"] == E.FILING) & (own["filed"] >= date - 90 * day)]
        expected = recent["filed"].nunique() if date > first_filing else np.nan
        assert np.array_equal(got["filings_90d"], expected, equal_nan=True), date

        mine = trades[(trades["ticker"] == ticker) & (trades["filed"] < date)]
        for side, name in ((1, "buy"), (-1, "sell")):
            for window in E.INSIDER_WINDOWS:
                inside = mine[(mine["side"] == side) & (mine["filed"] >= date - window * day)]
                people = inside["person"].nunique() if date > first_trade else np.nan
                column = f"insider_{name}ers_{window}d"
                assert np.array_equal(got[column], people, equal_nan=True), (date, column)
                if window == E.INSIDER_WINDOWS[0]:
                    dollars = np.float32(inside["usd"].sum()) if date > first_trade else np.nan
                    column = f"insider_{name}_usd_{window}d"
                    assert np.array_equal(got[column], dollars, equal_nan=True), (date, column)
    assert "ZZZ" not in known


# --- the check that hides the future ------------------------------------------------------
def test_the_point_in_time_check_passes_on_the_table_as_built(prices):
    filings, trades = random_records(prices)
    panel, _ = E.build_panel(prices, filings, trades)
    check = E.check_point_in_time(prices, filings, trades, panel, max_tickers=None)
    assert check["ok"] and check["violations"] == []
    assert len(check["cuts"]) == 3 and check["tickers"] == 5 and check["n_compared"] > 1000
    sampled = E.check_point_in_time(prices, filings, trades, panel, max_tickers=2)
    assert sampled["ok"] and sampled["tickers"] == 2


@pytest.mark.parametrize("what", ["filings", "trades"])
def test_the_check_catches_a_table_that_uses_the_filing_day_itself(prices, what):
    filings, trades = random_records(prices)
    one_day = pd.Timedelta(days=1)
    # As if every record had been public a day earlier than it was filed.
    early_filings = filings.assign(filed=filings["filed"] - one_day)
    early_trades = trades.assign(filed=trades["filed"] - one_day)
    if what == "filings":
        cheat, _ = E.build_panel(prices, early_filings, trades)
    else:
        cheat, _ = E.build_panel(prices, filings, early_trades)
    check = E.check_point_in_time(prices, filings, trades, cheat, max_tickers=None)
    assert not check["ok"]
    first = check["violations"][0]
    assert first["n_changed"] > 0 and first["first_column"] in E.COLUMNS


def test_the_check_catches_a_reaction_that_looks_a_day_ahead(prices):
    filings = filings_of(
        *[
            ("AAA", day, E.EARNINGS)
            for day in pd.bdate_range("2020-02-03", "2022-12-01", freq="21B")
        ]
    )
    panel, _ = E.build_panel(prices, filings, NO_TRADES)
    # The reaction shown one row early: on the filing day, before its last close.
    cheat = panel.copy()
    for column in ("earnings_reaction", "days_since_earnings"):
        cheat[column] = panel[column].groupby(level="ticker").shift(-1)
    check = E.check_point_in_time(prices, filings, NO_TRADES, cheat, max_tickers=None)
    assert not check["ok"]


def dense_results(prices: pd.DataFrame) -> pd.DataFrame:
    """Results of every company every few weeks, so that every stretch of days has some."""
    days = pd.bdate_range("2020-02-03", "2022-12-01")
    rows = []
    for offset, ticker in enumerate(prices.index.unique("ticker")):
        rows += [(ticker, day, E.EARNINGS) for day in days[offset::23]]
    return filings_of(*rows)


@pytest.mark.parametrize("what", ["filings", "trades"])
def test_a_build_that_uses_the_filing_day_fails_its_own_check(prices, monkeypatch, what):
    """The build itself is made to leak, so the check has only its cut days to see it by."""
    filings, trades = random_records(prices)
    honest = E.build_panel
    one_day = pd.Timedelta(days=1)

    def leaking(prices_, filings_, trades_, groups=None, **more):
        if what == "filings":
            filings_ = filings_.assign(filed=pd.to_datetime(filings_["filed"]) - one_day)
        else:
            trades_ = trades_.assign(filed=pd.to_datetime(trades_["filed"]) - one_day)
        return honest(prices_, filings_, trades_, groups, **more)

    monkeypatch.setattr(E, "build_panel", leaking)
    panel, _ = E.build_panel(prices, filings, trades)
    check = E.check_point_in_time(prices, filings, trades, panel, max_tickers=None)
    assert check["records_on_cut_days"] > 0
    assert not check["ok"]


def test_a_build_that_shows_the_reaction_a_day_early_fails_its_own_check(prices, monkeypatch):
    filings = dense_results(prices)
    honest = E.build_panel

    def leaking(prices_, *args, **more):
        panel, notes = honest(prices_, *args, **more)
        for column in ("earnings_reaction", "days_since_earnings"):
            panel[column] = panel[column].groupby(level="ticker").shift(-1)
        return panel, notes

    monkeypatch.setattr(E, "build_panel", leaking)
    panel, _ = E.build_panel(prices, filings, NO_TRADES)
    assert not E.check_point_in_time(prices, filings, NO_TRADES, panel, max_tickers=None)["ok"]


def test_a_market_return_that_looks_a_day_ahead_fails_the_check(prices, monkeypatch):
    """The market's return is taken again from the prices up to each cut, not sliced."""
    filings = dense_results(prices)
    honest = E.market_returns
    monkeypatch.setattr(E, "market_returns", lambda table: honest(table).shift(-1).fillna(0.0))
    panel, _ = E.build_panel(prices, filings, NO_TRADES)
    assert not E.check_point_in_time(prices, filings, NO_TRADES, panel, max_tickers=None)["ok"]


def test_the_cuts_fall_on_days_with_filings_and_trades(prices):
    filings, trades = random_records(prices)
    panel, _ = E.build_panel(prices, filings, trades)
    check = E.check_point_in_time(prices, filings, trades, panel, max_tickers=None)
    for cut in pd.to_datetime(check["cuts"]):
        assert (filings["filed"] == cut).any() and (trades["filed"] == cut).any()
    # Without any record the cuts are the evenly spread days, as before.
    empty, _ = E.build_panel(prices, NO_FILINGS, NO_TRADES)
    plain = E.check_point_in_time(prices, NO_FILINGS, NO_TRADES, empty, max_tickers=None)
    assert plain["ok"] and len(plain["cuts"]) == 3 and plain["records_on_cut_days"] == 0


# --- what a source covers ----------------------------------------------------------------
def test_outside_what_a_source_covers_its_columns_are_blank_not_zero(prices):
    filings = filings_of(
        SOURCE_BEGAN, ("AAA", "2021-06-01", E.FILING), ("AAA", "2021-06-01", E.EARNINGS)
    )
    trades = trades_of(TRADES_BEGAN, ("AAA", "2021-06-01", "ANN", 1, 500.0))
    from_filings = [name for name in E.COLUMNS if not name.startswith("insider_")]
    from_filings = [name for name in from_filings if name not in E.GROUP_COLUMNS]
    from_trades = [name for name in E.COLUMNS if name.startswith("insider_")]

    # The filings source knows AAA and BBB and ends on 2021-06-30.
    cover = E.Coverage(tickers=frozenset({"AAA", "BBB"}), until=pd.Timestamp("2021-06-30"))
    panel, _ = E.build_panel(prices, filings, trades, filings_cover=cover)
    assert at(panel, "2021-07-01", "AAA", "filings_90d") == 1  # the day after its last day
    assert at(panel, "2021-07-01", "AAA", "days_since_earnings") == 30
    assert at(panel, "2021-07-01", "BBB", "filings_90d") == 0  # covered, and nothing filed
    assert panel.loc[pd.Timestamp("2021-07-02") :, from_filings].isna().all().all()
    assert panel.xs("CCC", level="ticker")[from_filings].isna().all().all()
    # The trades come from another source, which was not limited.
    assert at(panel, "2021-07-02", "AAA", "insider_buyers_90d") == 1
    assert at(panel, "2021-07-02", "CCC", "insider_buyers_90d") == 0

    limited, _ = E.build_panel(prices, filings, trades, trades_cover=cover)
    assert at(limited, "2021-07-01", "AAA", "insider_buy_usd_90d") == 500
    assert limited.loc[pd.Timestamp("2021-07-02") :, from_trades].isna().all().all()
    assert limited.xs("CCC", level="ticker")[from_trades].isna().all().all()
    assert at(limited, "2021-07-02", "AAA", "filings_90d") == 1

    # Coverage is a fact about the source, so the check passes with it and
    # tells a table built without it apart.
    covers = {"filings_cover": cover, "trades_cover": cover}
    both, _ = E.build_panel(prices, filings, trades, **covers)
    assert E.check_point_in_time(prices, filings, trades, both, max_tickers=None, **covers)["ok"]
    assert not E.check_point_in_time(prices, filings, trades, both, max_tickers=None)["ok"]


def test_a_file_that_ends_on_friday_covers_the_monday_after_and_no_later_day(prices):
    """The row a prediction is made from after a weekend is not blank, and lacks nothing."""
    # 2021-06-25 is a Friday. Each source ends with what was filed that day.
    filings = filings_of(
        SOURCE_BEGAN, ("AAA", "2021-06-25", E.FILING), ("AAA", "2021-06-25", "agreement")
    )
    trades = trades_of(TRADES_BEGAN, ("AAA", "2021-06-25", "ANN", 1, 500.0))
    cover = E.Coverage(until=pd.Timestamp("2021-06-25"))
    covers = {"filings_cover": cover, "trades_cover": cover}
    panel, _ = E.build_panel(prices, filings, trades, **covers)
    dated = [*E.FILING_COLUMNS, *E.TRADE_COLUMNS]

    # Friday's filings reach Monday's row, under the rule of the day after.
    assert at(panel, "2021-06-25", "AAA", "filings_90d") == 0
    assert at(panel, "2021-06-28", "AAA", "filings_90d") == 1
    assert at(panel, "2021-06-28", "AAA", "days_since_agreement") == 3
    assert at(panel, "2021-06-28", "AAA", "insider_buy_usd_90d") == 500
    assert at(panel, "2021-06-28", "BBB", "insider_buyers_90d") == 0
    # Tuesday's row would need Monday's filings, which the sources do not have.
    assert panel.loc[pd.Timestamp("2021-06-29") :, dated].isna().all().all()

    # Up to Monday every row is the one sources that go on would have given,
    # whatever they hold from Monday on: no covered row lacks a filing.
    more = filings_of(("AAA", "2021-06-28", E.FILING), ("BBB", "2021-06-29", "takeover"))
    later = trades_of(("BBB", "2021-06-28", "BOB", -1, 900.0))
    whole, _ = E.build_panel(prices, pd.concat([filings, more]), pd.concat([trades, later]))
    monday = pd.Timestamp("2021-06-28")
    pd.testing.assert_frame_equal(panel.loc[:monday], whole.loc[:monday])
    assert E.check_point_in_time(prices, filings, trades, panel, max_tickers=None, **covers)["ok"]


@pytest.mark.parametrize(
    "last_record, covered_up_to",
    [
        ("2021-06-24", "2021-06-25"),  # Thursday: Friday
        ("2021-06-25", "2021-06-28"),  # Friday: Monday
        ("2021-06-26", "2021-06-28"),  # a record dated on a Saturday: Monday still
        ("2021-05-28", "2021-06-01"),  # the Friday before Memorial Day: Tuesday
        # Companies file on Good Friday although the market is closed, so a file
        # that ends on the Thursday does not cover the Monday after.
        ("2021-04-01", "2021-04-02"),
        # And nobody files on Columbus Day although the market is open, so the
        # Tuesday after needs no day the file lacks.
        ("2021-10-08", "2021-10-12"),
        ("2021-12-23", "2021-12-27"),  # Christmas Day on a Saturday is kept on the Friday
    ],
)
def test_a_source_covers_the_rows_up_to_the_next_day_companies_can_file(
    prices, last_record, covered_up_to
):
    assert E.next_filing_day(last_record) == pd.Timestamp(covered_up_to)
    cover = E.Coverage(until=pd.Timestamp(last_record))
    panel, _ = E.build_panel(prices, filings_of(SOURCE_BEGAN), NO_TRADES, filings_cover=cover)
    known = panel["filings_90d"].notna().groupby(level="date").all()
    days = known.index
    assert known[days <= covered_up_to].all() and not known[days > covered_up_to].any()


def test_a_time_of_day_on_a_filing_does_not_count_the_day_twice(prices):
    stamps = [pd.Timestamp(text) for text in ("2019-12-02", "2021-06-01 08:30", "2021-06-01 17:45")]
    filings = pd.DataFrame({"ticker": ["EEE", "AAA", "AAA"], "filed": stamps, "kind": E.FILING})
    panel, _ = E.build_panel(prices, filings, NO_TRADES)
    assert at(panel, "2021-06-02", "AAA", "filings_90d") == 1


def test_the_market_return_does_not_depend_on_the_order_of_the_rows(prices):
    shuffled = prices.sample(frac=1.0, random_state=3)
    pd.testing.assert_series_equal(E.market_returns(shuffled), E.market_returns(prices))


# --- in the cache: files of their own, behind the same seal -------------------------------
def test_the_events_are_stored_next_to_the_prices_and_split_at_the_seal(cache):
    filings, trades = random_records(cache)
    panel, _ = E.build_panel(cache, filings, trades)
    assert not store.has_events()
    with pytest.raises(FileNotFoundError, match="--add-events"):
        load_events()
    store.save_events(panel)
    assert store.has_events()
    loaded = load_events()
    assert loaded.index.equals(load_prices().index)
    assert loaded.index.get_level_values("date").max() < TEST_START
    pd.testing.assert_frame_equal(loaded, panel.loc[loaded.index])
    one = load_events(tickers=["AAA"], start="2020-01-01", end="2020-12-31")
    assert set(one.index.get_level_values("ticker")) == {"AAA"}
    with pytest.raises(SealedTestError):
        load_events(include_test=True)
    with pytest.raises(SealedTestError):
        load_events(end="2024-03-01")
    assert store.EVENTS_FILE in store.CACHE_FILES and store.TEST_EVENTS_FILE in store.CACHE_FILES
    assert store.remove_events() and not store.has_events()
    assert not store.remove_events()


def test_the_sealed_events_open_only_with_the_seal_and_are_logged(cache, unseal):
    panel, _ = E.build_panel(cache, *random_records(cache))
    store.save_events(panel)
    everything = load_events(include_test=True)
    assert everything.index.equals(cache.index)
    log = (store.data_dir() / store.TEST_ACCESS_LOG).read_text()
    assert "company events" in log


def test_a_table_that_is_not_all_numbers_is_not_stored(cache):
    panel, _ = E.build_panel(cache, NO_FILINGS, NO_TRADES)
    with pytest.raises(ValueError, match="float"):
        store.save_events(panel.assign(sector="Technology"))

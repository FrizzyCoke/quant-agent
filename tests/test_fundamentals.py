"""Company financials: a row may hold only what had been filed before its day.

The reports here are made up. Each test states one way a backtest could see
the future through a company's numbers, and shows that the daily table does
not let it.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from data import fundamentals as F
from data import store
from data.loader import load_fundamentals, load_prices, with_fundamentals
from data.seal import TEST_START, UNSEAL_ENV_VAR, SealedTestError

DAYS = pd.bdate_range("2021-01-01", "2024-03-29")


def make_prices(tickers=("AAA", "BBB", "CCC"), days: pd.DatetimeIndex = DAYS) -> pd.DataFrame:
    """Flat-ish prices; only the index and the close matter here."""
    rng = np.random.default_rng(1)
    index = pd.MultiIndex.from_product([days, list(tickers)], names=["date", "ticker"])
    close = 20.0 + rng.uniform(0, 5, len(index))
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1000.0},
        index=index,
    )


def report(ticker: str, filed: str, period: str, value: float, **more) -> dict:
    """One filing. Every number is ``value`` unless named, so a test can tell reports apart."""
    row = {"ticker": ticker, "filed": filed, "period": period, "quarter": period}
    row.update({name: value for name in F.REPORT_VALUES})
    row.update(more)
    return row


def table(*rows: dict) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    for name in ("filed", "period", "quarter"):
        frame[name] = pd.to_datetime(frame[name])
    return frame


def value_on(panel: pd.DataFrame, day: str, ticker: str, column: str = "revenue") -> float:
    return float(panel.loc[(pd.Timestamp(day), ticker), column])


QUARTERLY = table(
    report("AAA", "2021-05-05", "2021-03-31", 1.0),
    report("AAA", "2021-08-04", "2021-06-30", 2.0),
    report("AAA", "2021-11-03", "2021-09-30", 3.0),
    report("AAA", "2022-02-16", "2021-12-31", 4.0),
    report("AAA", "2022-05-04", "2022-03-31", 5.0),
)


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    return make_prices()


# --- when a report reaches a row --------------------------------------------------
def test_a_report_is_not_used_on_the_day_it_is_filed(prices):
    panel, _ = F.build_panel(prices, QUARTERLY)
    assert value_on(panel, "2021-08-03", "AAA") == 1.0
    # Filed on the 4th, perhaps after the close: that day still shows the old report.
    assert value_on(panel, "2021-08-04", "AAA") == 1.0
    assert value_on(panel, "2021-08-05", "AAA") == 2.0
    assert value_on(panel, "2021-08-05", "AAA", "days_since_report") == 1.0


def test_nothing_is_known_before_the_first_filing(prices):
    panel, _ = F.build_panel(prices, QUARTERLY)
    before = panel.xs("AAA", level="ticker").loc[:"2021-05-05"]
    assert before.isna().all().all()
    # The quarter ended in March. Its numbers must not appear until May.
    assert np.isnan(value_on(panel, "2021-04-15", "AAA"))


def test_a_report_filed_at_the_weekend_counts_from_monday(prices):
    reports = table(report("AAA", "2021-05-08", "2021-03-31", 1.0))  # a Saturday
    panel, _ = F.build_panel(prices, reports)
    assert np.isnan(value_on(panel, "2021-05-07", "AAA"))
    assert value_on(panel, "2021-05-10", "AAA") == 1.0
    assert value_on(panel, "2021-05-10", "AAA", "days_since_report") == 2.0


def test_a_ticker_without_reports_has_no_values_and_does_not_borrow_any(prices):
    panel, notes = F.build_panel(prices, QUARTERLY)
    assert panel.xs("BBB", level="ticker").isna().all().all()
    assert notes["reports_used"] == len(QUARTERLY)


def test_the_table_has_one_row_per_price_row_and_small_floats(prices):
    shuffled = prices.sample(frac=1.0, random_state=0)
    panel, _ = F.build_panel(shuffled, QUARTERLY)
    assert panel.index.equals(shuffled.index)
    assert list(panel.columns) == list(F.COLUMNS)
    assert set(panel.dtypes.astype(str)) == {"float32"}
    again, _ = F.build_panel(prices, QUARTERLY)
    pd.testing.assert_frame_equal(panel.sort_index(), again)


# --- which report counts ------------------------------------------------------------
def test_a_late_report_for_an_older_quarter_does_not_replace_newer_numbers(prices):
    reports = table(
        report("AAA", "2021-08-04", "2021-06-30", 2.0),
        report("AAA", "2021-09-15", "2021-03-31", 1.0),  # the first quarter, filed late
    )
    panel, notes = F.build_panel(prices, reports)
    assert value_on(panel, "2021-09-20", "AAA") == 2.0
    assert notes["older_than_known"] == 1


def test_a_second_filing_for_the_same_quarter_is_a_restatement_and_is_ignored(prices):
    reports = table(
        report("AAA", "2021-05-05", "2021-03-31", 1.0),
        report("AAA", "2021-07-01", "2021-03-31", 99.0),  # corrected numbers, same quarter
    )
    panel, notes = F.build_panel(prices, reports)
    assert value_on(panel, "2021-07-15", "AAA") == 1.0
    assert notes["older_than_known"] == 1
    assert not (panel["revenue"] == 99.0).any()


def test_two_filings_on_one_day_show_the_newer_quarter(prices):
    reports = table(
        report("AAA", "2021-08-04", "2021-06-30", 2.0),
        report("AAA", "2021-08-04", "2021-03-31", 1.0),
    )
    panel, notes = F.build_panel(prices, reports)
    assert value_on(panel, "2021-08-05", "AAA") == 2.0
    assert notes["same_day"] == 1


def test_a_filing_dated_before_its_quarter_ended_is_not_used(prices):
    reports = table(
        report("AAA", "2021-05-05", "2021-03-31", 1.0),
        report("AAA", "2021-06-01", "2021-06-30", 2.0),  # impossible: a wrong date
    )
    panel, notes = F.build_panel(prices, reports)
    assert value_on(panel, "2021-07-15", "AAA") == 1.0
    assert notes["filed_before_period_end"] == 1


def test_old_reports_expire(prices):
    reports = table(report("AAA", "2021-05-05", "2021-03-31", 1.0))
    panel, _ = F.build_panel(prices, reports)
    last_good = pd.Timestamp("2021-05-05") + pd.Timedelta(days=F.STALE_AFTER_DAYS)
    rows = panel.xs("AAA", level="ticker")
    assert rows.loc[:last_good, "revenue"].dropna().eq(1.0).all()
    assert rows.loc[:last_good, "revenue"].notna().sum() > 300
    after = rows.loc[last_good + pd.Timedelta(days=1) :]
    assert len(after) > 50 and after.isna().all().all()


# --- the same quarter a year earlier ---------------------------------------------------
def test_year_ago_columns_hold_the_same_quarter_of_the_year_before(prices):
    panel, _ = F.build_panel(prices, QUARTERLY)
    # The report for the first quarter of 2022 is compared with the first quarter of 2021.
    assert value_on(panel, "2022-05-05", "AAA", "revenue_q") == 5.0
    assert value_on(panel, "2022-05-05", "AAA", "revenue_q_yago") == 1.0
    assert value_on(panel, "2022-05-05", "AAA", "netinc_q_yago") == 1.0
    # A year earlier there was no report for the year before that.
    assert np.isnan(value_on(panel, "2021-08-05", "AAA", "revenue_q_yago"))


def test_year_ago_columns_use_the_first_filing_not_a_restated_one(prices):
    reports = pd.concat(
        [QUARTERLY, table(report("AAA", "2021-12-01", "2021-03-31", 77.0))], ignore_index=True
    )
    panel, _ = F.build_panel(prices, reports)
    assert value_on(panel, "2022-05-05", "AAA", "revenue_q_yago") == 1.0


def test_a_year_ago_quarter_filed_later_than_the_report_is_not_shown(prices):
    reports = table(
        report("AAA", "2022-05-04", "2022-03-31", 5.0),
        # The 2021 quarter reached the public only after the 2022 one.
        report("AAA", "2022-06-01", "2021-03-31", 1.0),
    )
    panel, _ = F.build_panel(prices, reports)
    assert value_on(panel, "2022-07-01", "AAA", "revenue_q") == 5.0
    assert np.isnan(value_on(panel, "2022-07-01", "AAA", "revenue_q_yago"))


def test_quarters_that_end_on_different_days_of_the_month_still_match(prices):
    reports = table(
        # A 52-week fiscal year: the quarter ends on a Saturday near the month end.
        report("AAA", "2021-05-05", "2021-03-27", 1.0) | {"quarter": "2021-03-31"},
        report("AAA", "2022-05-04", "2022-03-26", 5.0) | {"quarter": "2022-03-31"},
    )
    panel, _ = F.build_panel(prices, reports)
    assert value_on(panel, "2022-05-05", "AAA", "revenue_q_yago") == 1.0


# --- market value --------------------------------------------------------------------
def test_market_value_is_shares_times_the_days_split_adjusted_close(prices):
    reports = table(report("AAA", "2021-05-05", "2021-03-31", 1.0, shares=1000.0))
    # Total-return prices are below the traded price in the past; shares must not use them.
    split_close = (prices["close"] * 2.0).astype("float32")
    panel, _ = F.build_panel(prices, reports, split_close)
    day = pd.Timestamp("2021-06-01")
    expected = 1000.0 * float(split_close.loc[(day, "AAA")])
    assert value_on(panel, "2021-06-01", "AAA", "marketcap") == pytest.approx(expected, rel=1e-6)
    # It moves every day with the price, unlike the reported numbers.
    caps = panel.xs("AAA", level="ticker")["marketcap"].loc["2021-06-01":"2021-06-30"]
    assert caps.nunique() > 15


def test_a_row_without_a_split_adjusted_close_carries_the_last_ratio_forward(prices):
    reports = table(report("AAA", "2021-05-05", "2021-03-31", 1.0, shares=1000.0))
    split_close = (prices["close"] * 2.0).astype("float32")
    gap = (pd.Timestamp("2021-06-02"), "AAA")
    split_close = split_close.drop(gap)  # as on the bar that books a delisting loss
    panel, _ = F.build_panel(prices, reports, split_close)
    expected = 1000.0 * 2.0 * float(prices.loc[gap, "close"])
    assert value_on(panel, "2021-06-02", "AAA", "marketcap") == pytest.approx(expected, rel=1e-6)


def test_without_a_split_adjusted_close_the_caches_close_is_used(prices):
    reports = table(report("AAA", "2021-05-05", "2021-03-31", 1.0, shares=10.0))
    panel, _ = F.build_panel(prices, reports)
    close = float(prices.loc[(pd.Timestamp("2021-06-01"), "AAA"), "close"])
    assert value_on(panel, "2021-06-01", "AAA", "marketcap") == pytest.approx(10 * close, rel=1e-6)


# --- the share count -------------------------------------------------------------------
def test_the_share_count_is_only_shown_as_its_change_over_a_year(prices):
    reports = table(
        report("AAA", "2021-05-05", "2021-03-31", 1.0, shares=1000.0),
        report("AAA", "2021-08-04", "2021-06-30", 2.0, shares=1010.0),
        report("AAA", "2022-05-04", "2022-03-31", 5.0, shares=900.0),
    )
    panel, _ = F.build_panel(prices, reports)
    assert "shares" not in panel.columns and "shares_yago" not in panel.columns
    assert np.isnan(value_on(panel, "2021-08-05", "AAA", "share_change"))  # no year-ago report
    assert value_on(panel, "2022-05-05", "AAA", "share_change") == pytest.approx(-0.1)


def test_a_later_split_changes_no_column(prices):
    """Sources restate past share counts and prices for every later split."""
    reports = table(
        report("AAA", "2021-05-05", "2021-03-31", 1.0, shares=1000.0),
        report("AAA", "2022-05-04", "2022-03-31", 5.0, shares=1100.0),
    )
    split_close = (prices["close"] * 2.0).astype("float64")
    before, _ = F.build_panel(prices, reports, split_close)
    # The same history downloaded after a four for one split: four times the
    # shares, a quarter of the price, on every row of the past.
    after, _ = F.build_panel(prices, reports.assign(shares=reports["shares"] * 4), split_close / 4)
    pd.testing.assert_frame_equal(before, after)
    assert before["marketcap"].notna().any() and before["share_change"].notna().any()


def test_the_price_ratio_is_carried_forward_in_time_whatever_the_row_order(prices):
    split_close = (prices["close"] * 2.0).astype("float64")
    gap = (pd.Timestamp("2021-06-02"), "AAA")
    split_close[gap] = np.nan
    shuffled = prices.sample(frac=1.0, random_state=3)
    in_order = F.price_per_share(prices, split_close)
    out_of_order = F.price_per_share(shuffled, split_close)
    pd.testing.assert_series_equal(out_of_order.reindex(prices.index), in_order)
    assert in_order[gap] == pytest.approx(2.0 * prices.loc[gap, "close"])


# --- the whole rule, against a slow and obvious version of it ---------------------------
def random_reports(tickers, seed: int = 5) -> pd.DataFrame:
    """Messy filings: late ones, repeats for the same quarter, several on one day, gaps."""
    rng = np.random.default_rng(seed)
    quarters = pd.date_range("2019-12-31", "2024-03-31", freq="QE")
    rows = []
    for ticker in tickers:
        for quarter in quarters:
            if rng.random() < 0.1:
                continue  # a quarter never reported
            lag = int(rng.choice([25, 40, 44, 60, 150, 420], p=[0.3, 0.3, 0.2, 0.1, 0.07, 0.03]))
            rows.append(
                report(ticker, quarter + pd.Timedelta(days=lag), quarter, rng.uniform(1, 9))
            )
            if rng.random() < 0.15:  # the same quarter filed again later, with other numbers
                again = quarter + pd.Timedelta(days=lag + int(rng.integers(1, 300)))
                rows.append(report(ticker, again, quarter, rng.uniform(100, 900)))
    return table(*rows)


def slow_panel(prices: pd.DataFrame, reports: pd.DataFrame) -> pd.DataFrame:
    """The rule, written out row by row with no shortcuts."""
    out = {}
    for ticker, mine in reports.groupby("ticker"):
        mine = mine.sort_values(["filed", "period"])
        for day in prices.index.get_level_values("date").unique():
            seen = mine[mine["filed"] < day]
            if seen.empty:
                continue
            # What a reader holds on this day: each quarter as first filed ...
            first = seen.drop_duplicates("period", keep="first")
            # ... of which the one that stood as "latest" when it arrived, last.
            latest, newest = None, pd.Timestamp.min
            for _, group in seen.groupby("filed"):
                top = group.sort_values("period").iloc[-1]
                if top["period"] > newest:
                    latest, newest = top, top["period"]
            if (day - latest["filed"]).days > F.STALE_AFTER_DAYS:
                continue
            row = {name: latest[name] for name in F.REPORT_VALUES}
            year_before = latest["period"] - pd.DateOffset(years=1) + pd.offsets.QuarterEnd(0)
            match = first[(first["period"] == year_before) & (first["filed"] <= latest["filed"])]
            for name, source in F.YEAR_AGO.items():
                row[name] = match.iloc[0][source] if len(match) else np.nan
            row["share_change"] = latest["shares"] / row["shares_yago"] - 1
            row["marketcap"] = latest["shares"] * prices.loc[(day, ticker), "close"]
            row["days_since_report"] = (day - latest["filed"]).days
            out[(day, ticker)] = row
    frame = pd.DataFrame.from_dict(out, orient="index").reindex(prices.index)
    return frame[list(F.COLUMNS)].astype("float32")


def test_the_table_matches_the_rule_written_out_row_by_row():
    days = pd.bdate_range("2020-06-01", "2023-12-29")[::3]  # every third day keeps it quick
    prices = make_prices(("AAA", "BBB", "CCC", "DDD"), days)
    reports = random_reports(("AAA", "BBB", "CCC"))
    panel, notes = F.build_panel(prices, reports)
    assert notes["older_than_known"] > 5  # the messy cases are really in there
    pd.testing.assert_frame_equal(panel, slow_panel(prices, reports), check_names=False)


# --- the check that hides the future -----------------------------------------------------
def test_the_check_passes_on_an_honest_table():
    prices = make_prices(("AAA", "BBB", "CCC", "DDD"))
    reports = random_reports(("AAA", "BBB", "CCC"))
    panel, _ = F.build_panel(prices, reports)
    result = F.check_point_in_time(prices, reports, panel, max_tickers=None)
    assert result["ok"] and result["violations"] == []
    assert result["tickers"] == 4 and len(result["cuts"]) == 3
    assert result["n_compared"] > 10_000


def leaky(prices: pd.DataFrame, reports: pd.DataFrame, how: str) -> pd.DataFrame:
    """A table built the wrong way, as a careless build might."""
    if how == "used on the filing day":
        early = reports.assign(filed=reports["filed"] - pd.Timedelta(days=1))
        panel, _ = F.build_panel(prices, early)
        # Keep the ages honest so that only the early use differs.
        honest, _ = F.build_panel(prices, reports)
        panel["days_since_report"] = honest["days_since_report"]
        return panel
    if how == "used from the end of the quarter":
        early = reports.assign(filed=reports["period"] + pd.Timedelta(days=1))
        return F.build_panel(prices, early)[0]
    if how == "restated numbers replace the first":
        last = reports.sort_values("filed").drop_duplicates(["ticker", "period"], keep="last")
        first = reports.sort_values("filed").drop_duplicates(["ticker", "period"], keep="first")
        restated = first[["ticker", "period", "filed"]].merge(
            last.drop(columns="filed"), on=["ticker", "period"]
        )
        return F.build_panel(prices, restated)[0]
    raise ValueError(how)


@pytest.mark.parametrize(
    "how",
    [
        "used on the filing day",
        "used from the end of the quarter",
        "restated numbers replace the first",
    ],
)
def test_the_check_catches_a_table_that_saw_the_future(how):
    prices = make_prices(("AAA", "BBB", "CCC", "DDD"))
    reports = random_reports(("AAA", "BBB", "CCC"))
    panel = leaky(prices, reports, how)
    result = F.check_point_in_time(prices, reports, panel, n_cuts=12, max_tickers=None)
    assert not result["ok"]
    found = result["violations"][0]
    assert found["n_changed"] > 0 and found["first_ticker"] in {"AAA", "BBB", "CCC"}
    assert found["first_column"] in F.COLUMNS


def test_the_check_can_look_at_a_sample_of_the_tickers():
    tickers = [f"T{i:02d}" for i in range(12)]
    prices = make_prices(tickers)
    reports = random_reports(tickers[:10])
    panel, _ = F.build_panel(prices, reports)
    result = F.check_point_in_time(prices, reports, panel, max_tickers=5)
    assert result["ok"] and result["tickers"] == 5


def test_a_reports_table_without_a_needed_column_is_refused(prices):
    with pytest.raises(F.FundamentalsError, match="quarter"):
        F.build_panel(prices, QUARTERLY.drop(columns="quarter"))


# --- in the cache: next to the prices, behind the same seal -------------------------------
@pytest.fixture
def cache(tmp_path, monkeypatch, prices):
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path))
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)
    store.save_prices(prices, tmp_path)
    return tmp_path


def test_saving_financials_leaves_the_prices_exactly_as_they_were(cache, prices):
    before = {
        name: (cache / name).read_bytes() for name in (store.PRICES_FILE, store.TEST_PRICES_FILE)
    }
    assert not store.has_fundamentals()
    store.save_fundamentals(F.build_panel(prices, QUARTERLY)[0])
    assert store.has_fundamentals()
    for name, content in before.items():
        assert (cache / name).read_bytes() == content
    pd.testing.assert_frame_equal(
        load_prices(), prices[prices.index.get_level_values(0) < TEST_START]
    )


def test_the_test_period_of_the_financials_is_sealed_like_the_prices(cache, prices, monkeypatch):
    store.save_fundamentals(F.build_panel(prices, QUARTERLY)[0])
    table = load_fundamentals()
    assert table.index.get_level_values("date").max() < TEST_START
    assert table.index.equals(load_prices().index)
    with pytest.raises(SealedTestError):
        load_fundamentals(include_test=True)
    with pytest.raises(SealedTestError):
        load_fundamentals(end="2024-02-01")
    assert not (cache / store.TEST_ACCESS_LOG).exists()

    monkeypatch.setenv(UNSEAL_ENV_VAR, "1")
    opened = load_fundamentals(include_test=True)
    assert opened.index.get_level_values("date").max() >= TEST_START
    log = (cache / store.TEST_ACCESS_LOG).read_text().splitlines()
    assert len(log) == 1 and "financials" in json.loads(log[0])["purpose"]


def test_the_loader_selects_tickers_and_dates_like_the_price_loader(cache, prices):
    store.save_fundamentals(F.build_panel(prices, QUARTERLY)[0])
    some = load_fundamentals(tickers=["AAA"], start="2021-08-01", end="2021-08-31")
    assert set(some.index.get_level_values("ticker")) == {"AAA"}
    assert some.index.equals(load_prices(["AAA"], "2021-08-01", "2021-08-31").index)
    with pytest.raises(ValueError, match="not in the cache"):
        load_fundamentals(tickers=["NOPE"])


def test_no_financials_in_the_cache_is_explained(cache):
    with pytest.raises(FileNotFoundError, match="add-fundamentals"):
        load_fundamentals()


def test_joining_keeps_the_prices_and_adds_the_columns(cache, prices):
    store.save_fundamentals(F.build_panel(prices, QUARTERLY)[0])
    open_prices = load_prices()
    joined = with_fundamentals(open_prices, load_fundamentals())
    assert list(joined.columns) == [*open_prices.columns, *F.COLUMNS]
    pd.testing.assert_frame_equal(joined[open_prices.columns], open_prices)


def test_financials_built_for_other_prices_are_not_joined(cache, prices):
    fewer_days = prices[prices.index.get_level_values("date") < "2022-01-01"]
    store.save_fundamentals(F.build_panel(fewer_days, QUARTERLY)[0])
    with pytest.raises(ValueError, match="built for other prices"):
        with_fundamentals(load_prices(), load_fundamentals())


def test_only_numbers_on_the_price_index_can_be_saved(cache, prices):
    panel, _ = F.build_panel(prices, QUARTERLY)
    with pytest.raises(ValueError, match="float"):
        store.save_fundamentals(panel.assign(name="x"))
    with pytest.raises(ValueError, match="index"):
        store.save_fundamentals(panel.reset_index(drop=True))


def test_financials_move_with_the_cache_they_belong_to_and_can_be_removed(cache, prices):
    store.save_fundamentals(F.build_panel(prices, QUARTERLY)[0])
    assert store.remove_fundamentals() is True
    assert not store.has_fundamentals() and store.remove_fundamentals() is False
    assert (cache / store.PRICES_FILE).exists()

    store.save_fundamentals(F.build_panel(prices, QUARTERLY)[0])
    (cache / store.META_FILE).write_text(json.dumps({"source": "Sharadar bulk files"}))
    moved = store.set_aside(cache, "Yahoo", when_unknown=True)
    assert moved is not None and (moved / store.FUNDAMENTALS_FILE).exists()
    assert (moved / store.TEST_FUNDAMENTALS_FILE).exists()
    assert not store.has_fundamentals()


def test_coverage_counts_tradable_rows_only(prices):
    panel, _ = F.build_panel(prices, QUARTERLY)
    listed = pd.Series(prices.index.get_level_values("ticker") == "AAA", index=prices.index)
    everywhere, on_the_list = F.coverage(panel), F.coverage(panel, listed)
    assert on_the_list["revenue"] > 2.5 * everywhere["revenue"] > 0
    assert set(everywhere) == set(F.COLUMNS)

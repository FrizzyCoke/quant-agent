"""What daily predictions rest on outside the agent: the calendar of the
exchanges, the rule for fitting a model again after validation, and the door
through which the latest prices are read as inputs with the seal left on."""

import json
from datetime import date, datetime, timezone

import pandas as pd
import pytest

from agent import market_days
from data import store
from data.loader import load_prices, load_recent
from data.seal import PREDICTION_INPUTS, TEST_START, SealedTestError
from referee import splits
from referee.evaluate import evaluate

# The days the New York Stock Exchange lists as holidays and as 1 pm closes,
# from its own calendar pages.
HOLIDAYS = {
    2024: [
        "01-01",
        "01-15",
        "02-19",
        "03-29",
        "05-27",
        "06-19",
        "07-04",
        "09-02",
        "11-28",
        "12-25",
    ],
    2025: [
        "01-01",
        "01-20",
        "02-17",
        "04-18",
        "05-26",
        "06-19",
        "07-04",
        "09-01",
        "11-27",
        "12-25",
    ],
    2026: [
        "01-01",
        "01-19",
        "02-16",
        "04-03",
        "05-25",
        "06-19",
        "07-03",
        "09-07",
        "11-26",
        "12-25",
    ],
    2027: [
        "01-01",
        "01-18",
        "02-15",
        "03-26",
        "05-31",
        "06-18",
        "07-05",
        "09-06",
        "11-25",
        "12-24",
    ],
}
EARLY_CLOSES = {
    2024: ["07-03", "11-29", "12-24"],
    2025: ["07-03", "11-28", "12-24"],
    2026: ["11-27", "12-24"],
    2027: ["11-26"],
}


# --- the calendar -----------------------------------------------------------------
@pytest.mark.parametrize("year", sorted(HOLIDAYS))
def test_the_calendar_has_the_exchanges_holidays_and_no_others(year):
    weekdays = pd.bdate_range(f"{year}-01-01", f"{year}-12-31")
    closed = [day.strftime("%m-%d") for day in weekdays if not market_days.is_trading_day(day)]
    assert closed == HOLIDAYS[year]
    weekend = pd.date_range(f"{year}-01-01", f"{year}-12-31").difference(weekdays)
    assert not any(market_days.is_trading_day(day) for day in weekend)


@pytest.mark.parametrize("year", sorted(EARLY_CLOSES))
def test_the_days_that_end_at_one_are_known(year):
    days = pd.bdate_range(f"{year}-01-01", f"{year}-12-31")
    early = [day.strftime("%m-%d") for day in days if market_days.closes_early(day)]
    assert early == EARLY_CLOSES[year]


def test_the_close_is_given_in_utc_through_summer_and_winter_time():
    assert market_days.close_utc("2026-07-01") == datetime(2026, 7, 1, 20, 0, tzinfo=timezone.utc)
    assert market_days.close_utc("2026-12-22") == datetime(2026, 12, 22, 21, 0, tzinfo=timezone.utc)
    assert market_days.close_utc("2026-12-24") == datetime(2026, 12, 24, 18, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="not a trading day"):
        market_days.close_utc("2026-12-25")


def test_the_next_trading_day_skips_weekends_and_holidays():
    assert market_days.next_trading_day("2026-12-23") == date(2026, 12, 24)
    assert market_days.next_trading_day("2026-12-24") == date(2026, 12, 28)  # Christmas, weekend
    assert market_days.next_trading_day("2026-07-02") == date(2026, 7, 6)  # 4 July kept on the 3rd
    assert market_days.next_trading_day("2026-12-26") == date(2026, 12, 28)  # from a Saturday
    # New Year's Day on a Saturday is not moved back into the old year.
    assert market_days.is_trading_day("2021-12-31")


# --- fitting again after validation --------------------------------------------------
@pytest.mark.parametrize(
    "day, fit_end, start, end",
    [
        ("2024-01-01", "2023-11-26", "2024-01-01", "2025-12-31"),
        ("2025-12-31", "2023-11-26", "2024-01-01", "2025-12-31"),
        ("2026-01-01", "2025-11-26", "2026-01-01", "2027-12-31"),
        ("2026-12-23", "2025-11-26", "2026-01-01", "2027-12-31"),
        ("2028-01-03", "2027-11-26", "2028-01-01", "2029-12-31"),
    ],
)
def test_the_refit_rule_is_carried_on_past_the_start_of_test(day, fit_end, start, end):
    period = {k: v.date().isoformat() for k, v in splits.live_period(day).items()}
    assert period == {"fit_end": fit_end, "start": start, "end": end}


def test_the_rule_after_validation_is_the_rule_inside_it():
    # The same gap before each period, and the same two years between fits.
    last = splits.walk_forward("validation")[-1]
    first_live = splits.live_period(splits.TEST_START)
    assert first_live["start"] - last["start"] == pd.Timestamp("2024-01-01") - pd.Timestamp(
        "2022-01-01"
    )
    assert first_live["start"] - first_live["fit_end"] == last["start"] - last["fit_end"]
    assert first_live["fit_end"] == splits.fit_end_before(splits.TEST_START)


def test_days_before_test_have_no_live_period_and_the_splits_are_as_they_were():
    with pytest.raises(ValueError, match="only days from 2024-01-01"):
        splits.live_period("2023-12-29")
    with pytest.raises(ValueError):
        splits.live_period("not a day")
    # Nothing new is scoreable: the walked splits are still dev and validation.
    assert splits.WALKED == ("dev", "validation")
    assert splits.split_bounds("test") == (pd.Timestamp("2024-01-01"), None)


# --- the inputs-only door ----------------------------------------------------------
def test_recent_prices_are_read_with_the_seal_on_and_every_read_is_logged(cache, tmp_path):
    recent = load_recent()
    pd.testing.assert_frame_equal(recent, cache.sort_index())
    assert recent.index.get_level_values("date").max() >= TEST_START
    log = [json.loads(line) for line in (tmp_path / store.TEST_ACCESS_LOG).read_text().splitlines()]
    assert [entry["purpose"] for entry in log] == [f"{PREDICTION_INPUTS} (prices)"]
    load_recent(tickers=["AAA"], start="2023-06-01")
    assert len((tmp_path / store.TEST_ACCESS_LOG).read_text().splitlines()) == 2


def test_recent_prices_can_be_cut_to_tickers_and_a_start(cache):
    recent = load_recent(tickers=["AAA", "SPY"], start="2023-06-01")
    assert sorted(recent.index.get_level_values("ticker").unique()) == ["AAA", "SPY"]
    assert recent.index.get_level_values("date").min() == pd.Timestamp("2023-06-01")
    assert recent.index.get_level_values("date").max() == pd.Timestamp("2024-06-28")
    with pytest.raises(ValueError, match="table must be one of"):
        load_recent("returns")
    with pytest.raises(ValueError, match="not in the cache"):
        load_recent(tickers=["NOPE"])


def test_the_door_opens_nothing_for_scoring(cache):
    load_recent()  # the door was used
    # The ordinary loader and the referee are as sealed as before.
    with pytest.raises(SealedTestError):
        load_prices(include_test=True)
    with pytest.raises(SealedTestError):
        load_prices(end="2024-03-01")
    assert load_prices().index.get_level_values("date").max() < TEST_START
    scores = cache["close"].unstack("ticker")
    with pytest.raises(SealedTestError):
        evaluate(scores, split="test")
    with pytest.raises(SealedTestError):
        store.read_sealed_prices()


def test_the_door_reads_only_the_tables_it_names(cache):
    with pytest.raises(ValueError, match="table must be one of"):
        store.read_sealed_inputs("test_access_log")
    # A cache without the financials has none to read, sealed or not.
    with pytest.raises(FileNotFoundError):
        store.read_sealed_inputs("fundamentals")

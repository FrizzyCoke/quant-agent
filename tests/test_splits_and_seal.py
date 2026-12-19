"""The split boundaries, the purge gap, and the seal on the test period."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from data import store
from data.loader import load_prices
from data.seal import TEST_START, UNSEAL_ENV_VAR, SealedTestError
from referee.evaluate import evaluate, get_split_dates, read_log
from referee.splits import (
    DEV_START,
    PURGE_DAYS,
    TRAIN_START,
    VALIDATION_START,
    WINDOWS,
    split_bounds,
)

# US federal holidays include every NYSE holiday that falls in the purge gaps
# (Thanksgiving, Christmas), plus a few days the exchange stays open, so this
# calendar never over-counts trading days.
TRADING_DAY = CustomBusinessDay(calendar=USFederalHolidayCalendar())


def _noise(index: pd.MultiIndex, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(size=len(index)), index=index)


# --- splits and purge -----------------------------------------------------------
def test_split_dates_are_locked():
    assert get_split_dates() == {
        "train": ("2010-01-01", "2019-11-26"),
        "fit": ("2010-01-01", "2016-11-26"),
        "dev": ("2017-01-01", "2019-11-26"),
        "validation": ("2020-01-01", "2023-11-26"),
    }
    assert split_bounds("test") == (pd.Timestamp("2024-01-01"), None)
    assert TRAIN_START == pd.Timestamp("2010-01-01")
    assert DEV_START == pd.Timestamp("2017-01-01")
    assert VALIDATION_START == pd.Timestamp("2020-01-01")
    assert TEST_START == pd.Timestamp("2024-01-01")
    with pytest.raises(ValueError):
        split_bounds("holdout")


def test_fit_and_dev_are_the_two_parts_of_train():
    train_start, train_end = split_bounds("train")
    fit_start, fit_end = split_bounds("fit")
    dev_start, dev_end = split_bounds("dev")
    assert fit_start == train_start and dev_end == train_end
    assert fit_end < dev_start
    assert set(WINDOWS) == {"train", "fit", "dev", "validation", "test"}


CONSECUTIVE = [
    ("fit", "dev"),
    ("dev", "validation"),
    ("train", "validation"),
    ("validation", "test"),
]


@pytest.mark.parametrize("earlier, later", CONSECUTIVE)
def test_purge_gap_between_splits(earlier, later):
    _, earlier_end = split_bounds(earlier)
    later_start, _ = split_bounds(later)

    # Exactly PURGE_DAYS calendar days belong to neither split.
    assert (later_start - earlier_end).days - 1 == PURGE_DAYS

    # ... and they contain at least 21 trading days.
    in_gap = pd.date_range(
        earlier_end + pd.Timedelta(days=1), later_start - pd.Timedelta(days=1), freq=TRADING_DAY
    )
    assert len(in_gap) >= 21


@pytest.mark.parametrize("earlier, later", CONSECUTIVE)
def test_a_21_day_label_on_the_last_day_of_a_split_stays_out_of_the_next(earlier, later):
    _, earlier_end = split_bounds(earlier)
    later_start, _ = split_bounds(later)
    last_label_day = earlier_end + 21 * TRADING_DAY  # where a 21-day forward return ends
    assert last_label_day < later_start


def test_evaluate_ignores_predictions_outside_the_split(cache):
    predictions = _noise(load_prices().index)  # every pre-test day, gaps included
    dates = predictions.index.get_level_values("date")
    start, end = get_split_dates()["validation"]
    only_window = predictions[(dates >= start) & (dates <= end)]

    everything = evaluate(predictions)
    windowed = evaluate(only_window)

    assert everything == windowed
    assert everything["start"] >= start
    assert everything["end"] <= end


def test_evaluate_only_on_the_purge_gap_has_nothing_to_score(cache):
    predictions = _noise(load_prices().index)
    dates = predictions.index.get_level_values("date")
    _, validation_end = split_bounds("validation")
    in_gap = predictions[(dates > validation_end) & (dates < TEST_START)]
    assert len(in_gap) > 0
    with pytest.raises(ValueError, match="no usable predictions"):
        evaluate(in_gap)


def test_train_split_is_scored_separately(cache):
    predictions = _noise(load_prices().index)
    train = evaluate(predictions, split="train")
    validation = evaluate(predictions, split="validation")
    assert train["split"] == "train" and validation["split"] == "validation"
    assert train["end"] <= "2019-11-26"
    assert validation["start"] >= "2020-01-01"


def test_dev_is_scored_as_its_own_window(cache):
    predictions = _noise(load_prices().index)
    dev = evaluate(predictions, split="dev")
    assert dev["split"] == "dev"
    assert dev["start"] >= "2017-01-01" and dev["end"] <= "2019-11-26"

    # The synthetic prices start in 2018, inside dev, so on this cache dev and
    # train cover the same days and must score the same.
    train = evaluate(predictions, split="train")
    assert {k: v for k, v in dev.items() if k != "split"} == {
        k: v for k, v in train.items() if k != "split"
    }
    # Nothing from before dev is scored: fit ends before these prices begin.
    with pytest.raises(ValueError, match="fewer than 2 scoreable trading days"):
        evaluate(predictions, split="fit")
    assert list(read_log()["split"]) == ["dev", "train"]


def test_validation_score_does_not_depend_on_test_period_prices(cache, tmp_path):
    predictions = _noise(load_prices().index)
    before = evaluate(predictions)

    # Rewrite the cache with wildly different prices from TEST_START on.
    dates = cache.index.get_level_values("date")
    tampered = cache.copy()
    tampered.loc[dates >= TEST_START, ["open", "high", "low", "close"]] *= 100
    store.save_prices(tampered, tmp_path)
    assert evaluate(predictions) == before

    # The sealed file is not even needed.
    (tmp_path / store.TEST_PRICES_FILE).unlink()
    assert evaluate(predictions) == before


# --- the seal ---------------------------------------------------------------------
def test_default_load_stops_before_the_test_period(cache):
    prices = load_prices()
    dates = prices.index.get_level_values("date")
    assert dates.max() < TEST_START
    assert dates.max() == pd.Timestamp("2023-12-29")  # last business day of 2023
    assert cache.index.get_level_values("date").max() > TEST_START  # the cache has more


def test_sealed_file_is_never_opened_by_default(cache, monkeypatch):
    def forbidden():
        raise AssertionError("the sealed file was opened")

    monkeypatch.setattr(store, "read_sealed_prices", forbidden)
    predictions = _noise(load_prices().index)
    load_prices(start="2021-01-01", end="2023-12-31")
    evaluate(predictions)
    evaluate(predictions, split="train")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"include_test": True},
        {"end": "2024-01-01"},
        {"end": "2025-06-30"},
        {"end": TEST_START},
        {"start": "2024-02-01"},
        {"start": "2023-06-01", "end": "2024-02-01"},
    ],
)
def test_loading_test_period_is_refused_while_sealed(cache, kwargs):
    with pytest.raises(SealedTestError) as error:
        load_prices(**kwargs)
    assert isinstance(error.value, PermissionError)
    # The message must not teach an agent how to unseal.
    assert UNSEAL_ENV_VAR not in str(error.value)


def test_evaluating_on_test_is_refused_while_sealed(cache):
    predictions = _noise(cache.index)
    with pytest.raises(SealedTestError) as error:
        evaluate(predictions, split="test")
    assert UNSEAL_ENV_VAR not in str(error.value)
    assert len(read_log()) == 0  # nothing was evaluated, nothing logged


@pytest.mark.parametrize("value", ["", "0", "true", "yes"])
def test_only_the_exact_unseal_value_opens_the_seal(cache, monkeypatch, value):
    monkeypatch.setenv(UNSEAL_ENV_VAR, value)
    with pytest.raises(SealedTestError):
        load_prices(include_test=True)


def test_unsealed_load_and_evaluate(cache, unseal):
    prices = load_prices(include_test=True)
    pd.testing.assert_frame_equal(prices, cache)
    assert load_prices(end="2024-03-29").index.get_level_values("date").max() == pd.Timestamp(
        "2024-03-29"
    )
    # Even unsealed, a plain load stays in the open period.
    assert load_prices().index.get_level_values("date").max() < TEST_START

    result = evaluate(_noise(cache.index), split="test")
    assert result["split"] == "test"
    assert result["start"] == "2024-01-01"
    # The last two days of data have no outcome yet, so scoring stops before them.
    assert result["end"] == "2024-06-26"


def test_every_evaluation_is_logged(cache, unseal):
    predictions = _noise(cache.index)
    assert len(read_log()) == 0
    evaluate(predictions)
    evaluate(predictions, split="train", cost_bps=5)
    evaluate(predictions, split="test")
    evaluate(predictions * -1)

    log = read_log()
    assert list(log["split"]) == ["validation", "train", "test", "validation"]
    assert list(log["cost_bps"]) == [10, 5, 10, 10]
    assert (log["split"] == "test").sum() == 1  # how many times the test set was used
    # Same predictions, same fingerprint; different predictions, different one.
    assert log["predictions_sha256"].nunique() == 4
    evaluate(predictions)
    log = read_log()
    assert log["predictions_sha256"].iloc[0] == log["predictions_sha256"].iloc[-1]


def test_the_sealed_file_reader_is_itself_gated(cache):
    with pytest.raises(SealedTestError):
        store.read_sealed_prices()


def test_refusal_does_not_point_to_the_unseal_instructions(cache):
    with pytest.raises(SealedTestError) as error:
        load_prices(include_test=True)
    assert "README" not in str(error.value)


def test_every_read_of_the_sealed_file_is_recorded(cache, unseal, tmp_path):
    access_log = tmp_path / store.TEST_ACCESS_LOG
    assert not access_log.exists()
    load_prices()  # open period only: no record
    assert not access_log.exists()

    load_prices(include_test=True)
    load_prices(start="2024-02-01")
    evaluate(_noise(cache.index), split="test")

    lines = access_log.read_text().splitlines()
    assert len(lines) == 3

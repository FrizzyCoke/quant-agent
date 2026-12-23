"""Walk-forward periods in the referee: where they lie, and the result of each."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from conftest import make_prices
from data import store
from data.loader import load_prices
from data.seal import UNSEAL_ENV_VAR
from referee.engine import PERIOD_KEYS, performance, score_with_daily_returns, to_wide
from referee.evaluate import evaluate, evaluate_with_returns
from referee.splits import (
    PURGE_DAYS,
    REFIT_DATES,
    TRAIN_START,
    get_walk_forward,
    periods,
    split_bounds,
    walk_forward,
)

TRADING_DAY = CustomBusinessDay(calendar=USFederalHolidayCalendar())


@pytest.fixture
def long_cache(tmp_path, monkeypatch) -> pd.DataFrame:
    """Prices from 2010, so that dev has data in every period but the first half of none."""
    prices = make_prices(start="2010-01-01")
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path))
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)
    store.save_prices(prices, tmp_path)
    return prices


def _momentum(prices: pd.DataFrame) -> pd.Series:
    close = prices["close"].groupby(level="ticker")
    return close.shift(5) / close.shift(60) - 1


# --- where the periods lie ---------------------------------------------------------
@pytest.mark.parametrize("split", ["dev", "validation"])
def test_the_periods_make_up_the_split_without_gaps_or_overlap(split):
    parts = walk_forward(split)
    start, end = split_bounds(split)
    assert parts[0]["start"] == start and parts[-1]["end"] == end
    for earlier, later in itertools.pairwise(parts):
        assert later["start"] - earlier["end"] == pd.Timedelta(days=1)
    assert [p["start"] for p in parts] == list(REFIT_DATES[split])
    assert periods(split) == [(p["start"], p["end"]) for p in parts]


def test_the_periods_are_locked():
    assert get_walk_forward() == {
        "dev": [
            {"fit_end": "2010-11-26", "start": "2011-01-01", "end": "2012-12-31"},
            {"fit_end": "2012-11-26", "start": "2013-01-01", "end": "2014-12-31"},
            {"fit_end": "2014-11-26", "start": "2015-01-01", "end": "2016-12-31"},
            {"fit_end": "2016-11-26", "start": "2017-01-01", "end": "2019-11-26"},
        ],
        "validation": [
            {"fit_end": "2019-11-26", "start": "2020-01-01", "end": "2021-12-31"},
            {"fit_end": "2021-11-26", "start": "2022-01-01", "end": "2023-11-26"},
        ],
    }
    # A split that is not walked through is one period.
    assert periods("train") == [split_bounds("train")]
    assert periods("test") == [split_bounds("test")]
    with pytest.raises(ValueError, match="walked through"):
        walk_forward("train")


@pytest.mark.parametrize("split", ["dev", "validation"])
def test_every_model_is_fitted_a_purge_gap_before_its_period(split):
    for part in walk_forward(split):
        # Exactly PURGE_DAYS calendar days lie between the fit window and the period ...
        assert (part["start"] - part["fit_end"]).days - 1 == PURGE_DAYS
        assert TRAIN_START < part["fit_end"] < part["start"] <= part["end"]
        # ... so a 21-day label on the last day of the fit window ends before the period.
        assert part["fit_end"] + 21 * TRADING_DAY < part["start"]


def test_the_first_fit_windows_are_the_split_boundaries():
    assert walk_forward("dev")[0]["fit_end"] == split_bounds("fit")[1]
    # The model of the first validation period is fitted on all of train.
    assert walk_forward("validation")[0]["fit_end"] == split_bounds("train")[1]


# --- the result of each period ----------------------------------------------------------
def test_a_result_is_broken_down_by_period(long_cache):
    scores = _momentum(load_prices())
    result, daily = evaluate_with_returns(scores, "dev")

    listed = result["periods"]
    # The prices begin in 2010, so every dev period has days in it.
    assert [p["start"][:4] for p in listed] == ["2011", "2013", "2015", "2017"]
    assert all(set(p) == set(PERIOD_KEYS) for p in listed)
    # The periods are the whole window cut up: every scored day is in exactly one.
    assert sum(p["n_days"] for p in listed) == result["n_days"] == len(daily)
    assert listed[0]["start"] == result["start"] and listed[-1]["end"] == result["end"]

    for period in listed:
        part = daily.loc[period["start"] : period["end"]]
        assert len(part) == period["n_days"]
        assert period["sharpe"] == pytest.approx(performance(part["net"])["sharpe"])
        assert period["sharpe_gross"] == pytest.approx(performance(part["gross"])["sharpe"])
        assert period["turnover"] == pytest.approx(part["traded"].mean() * 252)
        assert math.isfinite(period["ic"]) and abs(period["ic"]) < 0.2


def test_the_periods_are_one_backtest_not_several(long_cache):
    """A period's costs are the trades made in it: none is charged for entering at its start."""
    prices = load_prices()
    wide, close = to_wide(_momentum(prices)), prices["close"].unstack("ticker")
    (first_start, first_end), (second_start, second_end) = periods("dev")[1:3]
    whole, _ = score_with_daily_returns(
        wide,
        close,
        first_start,
        second_end,
        periods=[(first_start, first_end), (second_start, second_end)],
    )
    alone, _ = score_with_daily_returns(wide, close, second_start, second_end)
    inside, apart = whole["periods"][1], alone
    assert inside["n_days"] == apart["n_days"]
    # Scored alone, the period starts from cash and pays to build the book.
    assert inside["turnover"] < apart["turnover"]
    assert inside["ic"] == pytest.approx(apart["ic"])


def test_a_split_without_periods_has_one(cache):
    result = evaluate(_momentum(load_prices()), "train")
    assert len(result["periods"]) == 1
    assert result["periods"][0]["n_days"] == result["n_days"]
    assert result["periods"][0]["sharpe"] == pytest.approx(result["sharpe"])


def test_validation_is_broken_down_too(cache):
    result = evaluate(_momentum(load_prices()))
    assert [p["start"][:4] for p in result["periods"]] == ["2020", "2022"]
    assert sum(p["n_days"] for p in result["periods"]) == result["n_days"]


def test_a_result_that_one_period_carries_shows_in_the_breakdown(long_cache):
    prices = load_prices()
    close = prices["close"].unstack("ticker")
    earned = (close.shift(-2) / close.shift(-1) - 1).stack()  # what a score dated t earns
    noise = pd.Series(np.random.default_rng(1).normal(size=len(earned)), index=earned.index)
    dates = earned.index.get_level_values("date")
    # A little foresight in 2017 to 2019 and none before: too little to trip the wires.
    in_last = dates >= walk_forward("dev")[-1]["start"]
    scores = noise + np.where(in_last, 0.08, 0.0) * earned / earned.std()

    result = evaluate(scores, "dev", cost_bps=0)
    assert result["valid"]
    sharpes = [p["sharpe"] for p in result["periods"]]
    assert sharpes[-1] > 2.0
    assert all(abs(value) < 1.5 for value in sharpes[:-1])
    # The whole looks respectable; only the breakdown says where it came from.
    assert min(sharpes) < result["sharpe"] < sharpes[-1]


# --- scoring dev from a later period ---------------------------------------------------------
def test_dev_can_be_scored_from_a_later_period(long_cache):
    scores = _momentum(load_prices())
    whole = evaluate(scores, "dev")
    later = evaluate(scores, "dev", start="2015-01-01")

    assert later["start"] >= "2015-01-01" and later["end"] == whole["end"]
    assert [p["start"][:4] for p in later["periods"]] == ["2015", "2017"]
    assert later["n_days"] == sum(p["n_days"] for p in whole["periods"][2:])
    # Naming the first day of dev changes nothing.
    assert evaluate(scores, "dev", start="2011-01-01") == whole


def test_without_a_later_start_the_missing_years_would_count_as_cash(long_cache):
    scores = _momentum(load_prices())
    dates = scores.index.get_level_values("date")
    late = scores[dates >= "2015-01-01"]

    diluted = evaluate(late, "dev")
    assert diluted["coverage"] < 0.6 and any("in cash" in w for w in diluted["warnings"])
    honest = evaluate(late, "dev", start="2015-01-01")
    assert honest["coverage"] == 1.0
    assert abs(honest["sharpe"]) > abs(diluted["sharpe"])


def test_only_whole_leading_periods_of_dev_can_be_left_out(long_cache):
    scores = _momentum(load_prices())
    with pytest.raises(ValueError, match="first day of a dev period"):
        evaluate(scores, "dev", start="2015-06-01")
    with pytest.raises(ValueError, match="first day of a dev period"):
        evaluate(scores, "dev", start="2021-01-01")


@pytest.mark.parametrize("split", ["validation", "train", "fit"])
def test_no_other_split_can_be_scored_in_part(long_cache, split):
    scores = _momentum(load_prices())
    with pytest.raises(ValueError, match="always scored whole"):
        evaluate(scores, split, start="2022-01-01")
    # Its own first day is not a part.
    first = split_bounds(split)[0]
    assert evaluate(scores, split, start=first)["split"] == split

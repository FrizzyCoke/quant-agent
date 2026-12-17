"""The public entry point, end to end on a synthetic cache."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from baselines.run import format_table, run_baselines
from baselines.run import main as baselines_main
from baselines.strategies import buy_and_hold, equal_weight, momentum_12_1
from data.loader import load_prices
from referee.evaluate import evaluate, get_split_dates

EXPECTED_KEYS = {
    "split", "mode", "start", "end", "n_days", "valid", "flags", "warnings",
    "ic", "ic_tstat", "sharpe", "cagr", "max_drawdown", "annual_vol", "turnover",
    "sharpe_gross", "cagr_gross", "coverage", "cost_bps",
}  # fmt: skip


def test_buy_and_hold_on_validation_matches_hand_calculation(cache):
    prices = load_prices()
    result = evaluate(buy_and_hold(prices, "SPY"), mode="weights")

    # Work it out from the raw closes. Predictions are scored from the first
    # to the last trading day of the validation window. The first prediction
    # is traded at the next close, and the last one is marked two closes later.
    spy = prices["close"].xs("SPY", level="ticker")
    start, end = get_split_dates()["validation"]
    days = spy.index[(spy.index >= start) & (spy.index <= end)]
    bought_at = spy.iloc[spy.index.get_loc(days[0]) + 1]
    marked_at = spy.iloc[spy.index.get_loc(days[-1]) + 2]
    growth = marked_at / bought_at

    assert result["split"] == "validation"
    assert result["start"] == days[0].date().isoformat() == "2020-01-01"
    assert result["end"] == days[-1].date().isoformat() == "2023-11-24"
    assert result["n_days"] == len(days)
    assert result["cagr_gross"] == pytest.approx(growth ** (252 / len(days)) - 1)

    # After costs: 10 bps on the one purchase, taken off the first day's return.
    first_day_return = spy.iloc[spy.index.get_loc(days[0]) + 2] / bought_at - 1
    net_growth = growth * (1 + first_day_return - 0.001) / (1 + first_day_return)
    assert result["cagr"] == pytest.approx(net_growth ** (252 / len(days)) - 1)
    assert result["turnover"] == pytest.approx(252 / len(days))

    # Max drawdown from the price path itself (entry cost aside, hence the tolerance).
    held = spy.loc[
        spy.index[spy.index.get_loc(days[0]) + 1] : spy.index[spy.index.get_loc(days[-1]) + 2]
    ]
    drawdown = (held / held.cummax() - 1).min()
    assert result["max_drawdown"] == pytest.approx(drawdown, abs=0.002)
    assert result["valid"] is True and result["warnings"] == []


def test_result_has_the_documented_keys_and_types(cache):
    result = evaluate(momentum_12_1(load_prices()))
    assert set(result) == EXPECTED_KEYS
    assert result["mode"] == "long_short" and result["cost_bps"] == 10.0
    assert isinstance(result["valid"], bool)
    assert isinstance(result["n_days"], int)
    for key in ["ic", "ic_tstat", "sharpe", "cagr", "max_drawdown", "annual_vol", "turnover",
                "sharpe_gross", "cagr_gross", "coverage", "cost_bps"]:  # fmt: skip
        assert type(result[key]) is float, key
    assert -1 <= result["max_drawdown"] <= 0
    json.dumps(result)  # plain Python types only


def test_series_dataframe_and_wide_inputs_agree(cache):
    scores = momentum_12_1(load_prices())
    as_series = evaluate(scores)
    assert evaluate(scores.to_frame("score")) == as_series
    assert evaluate(scores.unstack("ticker")) == as_series


def test_long_short_only_depends_on_the_ordering_of_scores(cache):
    scores = momentum_12_1(load_prices())
    assert evaluate(scores) == evaluate(np.sign(scores) * scores.abs() ** 0.5 * 1000)


def test_costs_lower_the_result_and_scale_with_turnover(cache):
    scores = momentum_12_1(load_prices())
    free = evaluate(scores, cost_bps=0)
    default = evaluate(scores)
    expensive = evaluate(scores, cost_bps=50)

    assert free["cagr"] == pytest.approx(free["cagr_gross"])
    assert free["cagr"] > default["cagr"] > expensive["cagr"]
    assert free["turnover"] == default["turnover"] == expensive["turnover"]
    assert free["ic"] == default["ic"]
    # Average daily cost drag is roughly turnover * cost.
    drag = (free["cagr"] - default["cagr"]) / (default["turnover"] * 10 / 1e4)
    assert 0.8 < drag < 1.2


def test_flipping_the_scores_flips_the_ic(cache):
    rng = np.random.default_rng(5)
    prices = load_prices()
    scores = pd.Series(rng.normal(size=len(prices)), index=prices.index)
    assert evaluate(-scores)["ic"] == pytest.approx(-evaluate(scores)["ic"])


def test_bad_arguments_are_rejected(cache):
    scores = momentum_12_1(load_prices())
    with pytest.raises(ValueError, match="split"):
        evaluate(scores, split="holdout")
    with pytest.raises(ValueError, match="mode"):
        evaluate(scores, mode="long_only")
    with pytest.raises(ValueError, match="not in the price data"):
        evaluate(scores.rename(index={"SPY": "TSLA"}, level="ticker"))
    with pytest.raises(ValueError, match="cost_bps"):
        evaluate(scores, cost_bps=float("nan"))


# --- baselines ---------------------------------------------------------------------------
def test_momentum_score_by_hand(cache):
    prices = load_prices()
    scores = momentum_12_1(prices)
    close = prices["close"].xs("AAA", level="ticker")
    day = close.index[400]
    # Return from 252 trading days ago to 21 trading days ago.
    expected = close.iloc[400 - 21] / close.iloc[400 - 252] - 1
    assert scores.loc[(day, "AAA")] == pytest.approx(expected)
    assert scores.index.get_level_values("date").min() == close.index[252]
    assert list(scores.index.names) == ["date", "ticker"]


def test_baseline_weights(cache):
    prices = load_prices()
    hold = buy_and_hold(prices)
    assert set(hold.index.get_level_values("ticker")) == {"SPY"}
    assert (hold == 1.0).all()
    assert len(hold) == prices.index.get_level_values("date").nunique()

    equal = equal_weight(prices)
    assert np.allclose(equal.groupby(level="date").sum(), 1.0)
    assert np.allclose(equal, 1 / 8)

    with pytest.raises(ValueError, match="not in the price data"):
        buy_and_hold(prices, "TSLA")


def test_baselines_run_end_to_end(cache, capsys):
    results = run_baselines()
    assert list(results) == ["buy_and_hold_SPY", "equal_weight", "momentum_12_1"]
    for result in results.values():
        assert set(result) == EXPECTED_KEYS
        assert result["split"] == "validation"
        assert result["valid"] is True
    assert math.isnan(results["buy_and_hold_SPY"]["ic"])
    assert not math.isnan(results["momentum_12_1"]["ic"])
    assert "momentum_12_1" in format_table(results)

    assert baselines_main(["--split", "train", "--cost-bps", "5"]) == 0
    out = capsys.readouterr().out
    assert "split: train" in out and "costs 5 bps" in out

    assert baselines_main(["--json"]) == 0
    assert set(json.loads(capsys.readouterr().out)) == set(results)

    # The sealed split is refused with a message, not a traceback.
    assert baselines_main(["--split", "test"]) == 2
    assert "sealed test period" in capsys.readouterr().err

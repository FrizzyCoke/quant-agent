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
from data.seal import SealedTestError
from referee.engine import performance
from referee.evaluate import (
    compare,
    evaluate,
    evaluate_with_returns,
    get_split_dates,
    read_daily_returns,
    read_log,
)
from referee.significance import sharpe_lead_test

EXPECTED_KEYS = {
    "split", "mode", "start", "end", "n_days", "valid", "flags", "warnings",
    "ic", "ic_tstat", "sharpe", "cagr", "max_drawdown", "annual_vol", "turnover",
    "sharpe_gross", "cagr_gross", "coverage", "cost_bps", "cost_model", "periods",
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
    assert result["cost_model"] == "flat"  # this cache does not tell the stocks apart
    assert isinstance(result["valid"], bool)
    assert isinstance(result["n_days"], int)
    for key in ["ic", "ic_tstat", "sharpe", "cagr", "max_drawdown", "annual_vol", "turnover",
                "sharpe_gross", "cagr_gross", "coverage", "cost_bps"]:  # fmt: skip
        assert type(result[key]) is float, key
    assert -1 <= result["max_drawdown"] <= 0
    # Validation is walked through in two periods: the same backtest, in two parts.
    first, second = result["periods"]
    assert first["start"] == result["start"] and second["end"] == result["end"]
    assert first["n_days"] + second["n_days"] == result["n_days"]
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


def _mixed_ranking_notes(result: dict) -> list[str]:
    return [note for note in result["warnings"] if "ETF" in note]


def test_a_ranking_of_stocks_and_etfs_together_is_called_out(cache):
    # The test cache holds seven made-up stocks and SPY, which is an ETF.
    prices = load_prices()
    tickers = prices.index.get_level_values("ticker")
    mixed = evaluate(momentum_12_1(prices))
    assert len(_mixed_ranking_notes(mixed)) == 1
    assert "1 ETF (SPY)" in mixed["warnings"][-1] and "7 stocks" in mixed["warnings"][-1]
    assert mixed["valid"] is True  # a warning, not a tripwire

    # One kind at a time is what the referee is for: nothing to say.
    assert not _mixed_ranking_notes(evaluate(momentum_12_1(prices[tickers != "SPY"])))
    # A fund scored outside the window that is scored does not count.
    scores = momentum_12_1(prices)
    outside = scores.index.get_level_values("date") < "2019-01-01"
    only_stocks_inside = scores[outside | (scores.index.get_level_values("ticker") != "SPY")]
    assert not _mixed_ranking_notes(evaluate(only_stocks_inside))
    # Weights are a portfolio someone chose, not a ranking: holding both is fine.
    assert not _mixed_ranking_notes(evaluate(equal_weight(prices), mode="weights"))


def test_the_ranked_baseline_is_scored_on_stocks_only(cache):
    prices = load_prices()
    stocks = prices[prices.index.get_level_values("ticker") != "SPY"]
    results = run_baselines()
    assert not _mixed_ranking_notes(results["momentum_12_1"])
    expected = evaluate(momentum_12_1(stocks))
    for key in ("ic", "sharpe", "cagr", "turnover"):
        assert results["momentum_12_1"][key] == pytest.approx(expected[key])
    # It is a different book from the one that ranks SPY along with them.
    assert results["momentum_12_1"]["sharpe"] != pytest.approx(
        evaluate(momentum_12_1(prices))["sharpe"]
    )
    # The baselines that hold given weights still see every ticker.
    everything = evaluate(equal_weight(prices), mode="weights")
    assert results["equal_weight"]["sharpe"] == pytest.approx(everything["sharpe"])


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


# --- daily returns and the paired comparison --------------------------------------
def reversal(prices):
    close = prices["close"].unstack("ticker")
    return -(close / close.shift(5) - 1)


def test_daily_returns_reproduce_the_metrics(cache):
    prices = load_prices()
    result, daily = evaluate_with_returns(momentum_12_1(prices), "validation")

    start, end = get_split_dates()["validation"]
    assert len(daily) == result["n_days"]
    assert daily.index[0].date().isoformat() == result["start"] >= start
    assert daily.index[-1].date().isoformat() == result["end"] <= end
    assert result["sharpe"] == pytest.approx(performance(daily["net"])["sharpe"])
    assert result["cagr"] == pytest.approx(performance(daily["net"])["cagr"])
    assert result["max_drawdown"] == pytest.approx(performance(daily["net"])["max_drawdown"])
    assert result["sharpe_gross"] == pytest.approx(performance(daily["gross"])["sharpe"])
    assert result["turnover"] == pytest.approx(daily["traded"].mean() * 252)
    cost = daily["traded"] * result["cost_bps"] / 1e4
    assert (daily["gross"] - daily["net"]).to_numpy() == pytest.approx(cost.to_numpy())

    # One call, one look on record, and the same numbers as evaluate().
    assert len(read_log()) == 1
    again = evaluate(momentum_12_1(prices), "validation")
    assert again == result and len(read_log()) == 2


def test_evaluate_saves_the_daily_returns_when_given_a_path(cache, tmp_path):
    prices = load_prices()
    path = tmp_path / "kept" / "momentum_dev.parquet"  # the folder does not exist yet
    result = evaluate(momentum_12_1(prices), "dev", returns_path=path)

    saved = read_daily_returns(path)
    _, daily = evaluate_with_returns(momentum_12_1(prices), "dev")
    pd.testing.assert_frame_equal(saved, daily, check_freq=False)
    assert result["sharpe"] == pytest.approx(performance(saved["net"])["sharpe"])
    assert not any("could not be saved" in warning for warning in result["warnings"])
    assert not list(path.parent.glob("*.tmp"))

    # Without a path nothing is written anywhere.
    before = sorted(p.name for p in tmp_path.rglob("*"))
    evaluate(momentum_12_1(prices), "dev")
    assert sorted(p.name for p in tmp_path.rglob("*")) == before


def test_a_result_survives_when_its_returns_cannot_be_saved(cache, tmp_path):
    blocker = tmp_path / "a_file"
    blocker.write_text("not a folder")
    result = evaluate(momentum_12_1(load_prices()), "dev", returns_path=blocker / "x.parquet")
    assert result["valid"] is True and math.isfinite(result["sharpe"])
    assert any("daily returns could not be saved" in w for w in result["warnings"])
    assert len(read_log()) == 1  # the look happened and is on record


def test_read_daily_returns_rejects_other_files(cache, tmp_path):
    path = tmp_path / "other.parquet"
    pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=3), "score": 1.0}).to_parquet(path)
    with pytest.raises(ValueError, match="unexpected columns"):
        read_daily_returns(path)


def test_compare_is_the_paired_test_on_the_two_sets_of_daily_returns(cache):
    prices = load_prices()
    ours, base = reversal(prices), momentum_12_1(prices)

    found = compare(ours, base, "dev")

    _, our_daily = evaluate_with_returns(ours, "dev")
    _, base_daily = evaluate_with_returns(base, "dev")
    expected = sharpe_lead_test(our_daily["net"], base_daily["net"])
    assert {k: found[k] for k in expected} == expected
    assert found["split"] == "dev" and found["valid"] is True and found["flags"] == []
    assert found["sharpe"] == pytest.approx(evaluate(ours, "dev")["sharpe"])
    assert found["benchmark_sharpe"] == pytest.approx(evaluate(base, "dev")["sharpe"])
    assert found["lead"] == pytest.approx(found["sharpe"] - found["benchmark_sharpe"])

    # Swapping the two mirrors the answer; a strategy cannot be compared with itself.
    assert compare(base, ours, "dev")["lead"] == pytest.approx(-found["lead"])
    with pytest.raises(ValueError, match="the same"):
        compare(ours, ours, "dev")


def test_compare_counts_as_two_looks_and_respects_the_seal(cache):
    prices = load_prices()
    compare(reversal(prices), momentum_12_1(prices))
    log = read_log()
    assert list(log["split"]) == ["validation", "validation"]

    with pytest.raises(SealedTestError):
        compare(reversal(prices), momentum_12_1(prices), "test")
    assert len(read_log()) == 2


def test_a_comparison_that_fails_uses_up_no_look(cache):
    """No number comes back from a failed call, so it must not count as a look either."""
    prices = load_prices()
    ours, base = reversal(prices), momentum_12_1(prices)
    held = buy_and_hold(prices, "SPY")
    failures = [
        lambda: compare(ours, base, benchmark_mode="weight"),  # a typo, found on the second side
        lambda: compare(ours, held * 2, benchmark_mode="weights"),  # leveraged benchmark
        lambda: compare(ours, ours),  # the same strategy twice
        lambda: compare(ours, base, split="holdout"),
    ]
    for attempt in failures:
        with pytest.raises(ValueError):
            attempt()
    assert len(read_log()) == 0
    compare(ours, base)
    assert len(read_log()) == 2


def test_compare_scores_the_benchmark_in_its_own_mode(cache):
    """A long-short idea against buy and hold: the benchmark is a set of weights."""
    prices = load_prices()
    found = compare(reversal(prices), buy_and_hold(prices, "SPY"), "dev", benchmark_mode="weights")
    held = evaluate(buy_and_hold(prices, "SPY"), "dev", mode="weights")
    assert found["benchmark_sharpe"] == pytest.approx(held["sharpe"])


def test_compare_carries_the_flags_of_both_sides(cache):
    """A leak on either side makes the comparison invalid."""
    prices = load_prices()
    close = prices["close"].unstack("ticker")
    leak = close.shift(-2) / close.shift(-1) - 1  # the return the position will earn
    honest = momentum_12_1(prices)

    ours = compare(leak, honest, "dev")
    assert ours["valid"] is False and ours["flags"] and "benchmark" not in ours["flags"][0]
    theirs = compare(honest, leak, "dev")
    assert theirs["valid"] is False and theirs["flags"][0].startswith("benchmark: ")

"""Look-ahead must be caught: by the tripwires in evaluate, and by the replay check."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from baselines.strategies import momentum_12_1
from data.loader import load_prices
from referee.evaluate import evaluate
from referee.lookahead import check_no_lookahead


def _close() -> pd.DataFrame:
    return load_prices()["close"].unstack("ticker")


# --- tripwires in evaluate ---------------------------------------------------------
def test_perfect_foresight_is_flagged_invalid(cache):
    close = _close()
    # The exact return each position will earn: close[t+2] / close[t+1] - 1.
    cheat = close.shift(-2) / close.shift(-1) - 1

    result = evaluate(cheat)

    assert result["valid"] is False
    assert result["ic"] > 0.99
    assert any("future prices" in flag for flag in result["flags"])


def test_peeking_one_day_ahead_is_flagged_even_though_it_earns_nothing(cache):
    close = _close()
    # Tomorrow's return. With the one-day execution lag this is not what the
    # position earns, so the IC and Sharpe look ordinary, but it is still a leak.
    cheat = close.shift(-1) / close - 1

    result = evaluate(cheat)

    assert abs(result["ic"]) < 0.1
    assert result["valid"] is False
    assert any("t+1" in flag for flag in result["flags"])


def test_a_diluted_leak_is_still_flagged(cache):
    close = _close()
    # A 21-day forward return: only partly the return that is earned.
    cheat = close.shift(-22) / close.shift(-1) - 1

    result = evaluate(cheat)

    assert result["valid"] is False


def test_cheating_weights_trip_the_sharpe_wire(cache):
    close = _close()
    earned = close.shift(-2) / close.shift(-1) - 1
    # All capital in whichever ticker will do best. One name a day means there
    # is no IC to give it away; the Sharpe ratio does.
    best = earned.dropna(how="all").idxmax(axis=1)
    cheat = pd.Series(1.0, index=pd.MultiIndex.from_arrays([best.index, best.to_numpy()]))

    result = evaluate(cheat, mode="weights")

    assert np.isnan(result["ic"])
    assert result["valid"] is False
    assert any("Sharpe" in flag for flag in result["flags"])


def test_honest_strategies_are_not_flagged(cache):
    close = _close()
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.normal(size=close.shape), index=close.index, columns=close.columns)
    reversal = -(close / close.shift(1) - 1)  # today's return, known at today's close

    for predictions in (noise, reversal, momentum_12_1(load_prices())):
        result = evaluate(predictions)
        assert result["valid"] is True, result["flags"]
        assert result["flags"] == []


# --- replay check ---------------------------------------------------------------------
def _score_from_close(transform):
    def make_predictions(prices: pd.DataFrame) -> pd.Series:
        close = prices["close"].unstack("ticker")
        return transform(close).unstack().dropna().swaplevel()

    return make_predictions


def test_replay_passes_an_honest_function(cache):
    report = check_no_lookahead(momentum_12_1)
    assert report["ok"] is True
    assert report["violations"] == []
    assert report["n_compared"] > 0
    assert len(report["cuts"]) == 3
    assert all("2020-01-01" < cut < "2023-11-26" for cut in report["cuts"])


def test_replay_catches_a_shifted_future_return(cache):
    cheat = _score_from_close(lambda close: close.shift(-1) / close - 1)
    report = check_no_lookahead(cheat)
    assert report["ok"] is False
    assert report["violations"][0]["problem"].startswith("predictions changed")


def test_replay_catches_full_sample_normalisation(cache):
    # Looks innocent, and no tripwire would notice it: z-scoring a legitimate
    # signal with the mean and standard deviation of the whole history.
    def normalise(close: pd.DataFrame) -> pd.DataFrame:
        signal = close / close.shift(5) - 1
        return (signal - signal.mean()) / signal.std()

    subtle = _score_from_close(normalise)
    assert evaluate(subtle(load_prices()))["valid"] is True  # the tripwires miss it
    report = check_no_lookahead(subtle)
    assert report["ok"] is False
    assert report["violations"][0]["n_changed"] > 0


def test_replay_catches_predictions_dated_after_the_data(cache):
    def from_the_future(prices: pd.DataFrame) -> pd.Series:
        scores = momentum_12_1(prices)
        dates = scores.index.get_level_values("date") + pd.offsets.BDay(3)
        scores.index = pd.MultiIndex.from_arrays(
            [dates, scores.index.get_level_values("ticker")], names=["date", "ticker"]
        )
        return scores

    report = check_no_lookahead(from_the_future)
    assert report["ok"] is False
    assert any("after the last available price" in v["problem"] for v in report["violations"])


def test_replay_refuses_to_pass_when_there_was_nothing_to_compare(cache):
    def only_old_predictions(prices: pd.DataFrame) -> pd.Series:
        scores = momentum_12_1(prices)
        return scores[scores.index.get_level_values("date") < "2019-06-01"]

    with pytest.raises(ValueError, match="nothing to check"):
        check_no_lookahead(only_old_predictions)


def test_replay_accepts_explicit_prices_and_window(prices):
    report = check_no_lookahead(
        momentum_12_1, prices, start="2019-06-03", end="2019-12-31", n_cuts=2
    )
    assert report["ok"] is True
    assert len(report["cuts"]) == 2

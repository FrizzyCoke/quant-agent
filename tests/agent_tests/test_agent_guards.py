"""The guards against look-ahead that a strategy could know its way around.

Three things are tested here, each with the cheat it is there to stop:

* history is cut at days drawn from a secret, inside every scored period;
* the price level is restated a second time, with factors that are not powers
  of two, which catches code that reads the digits of a price;
* every computation of the features runs in a process of its own, which
  catches code that keeps its first answer and hands it back to the replays.

And one thing throughout: honest strategies must go on passing.
"""

import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent import audit, isolated, report, runner, training
from agent.demo_data import make_demo_prices
from agent.strategy_check import StrategyError
from agent.training import ISOLATION_ENV_VAR, TrainRequest, load_predictions, train
from agent_tests.helpers import LOOKBACKS, MOMENTUM, make_config, write_strategy
from referee.lookahead import check_no_lookahead as referee_check

ROOT = Path(__file__).resolve().parents[2]
STARTS = [mode for mode in ("fork", "spawn") if mode == "spawn" or hasattr(os, "fork")]


def source_of(body: str) -> str:
    head = "import numpy as np\nimport pandas as pd\n\ndef build_features(prices):\n"
    return head + textwrap.indent(textwrap.dedent(body).strip("\n"), "    ") + "\n"


def function_of(body: str):
    return runner.load_strategy(source_of(body))["build_features"]


@pytest.fixture(scope="module")
def prices():
    panel = make_demo_prices(n_tickers=8)
    dates = panel.index.get_level_values("date")
    return panel[(dates >= "2018-01-01") & (dates <= "2021-12-31")]


class Span:
    """A period, as the cut dates need it."""

    def __init__(self, start, end):
        self.start, self.end = pd.Timestamp(start), pd.Timestamp(end)


# --- where history is cut -------------------------------------------------------------
PERIODS = [Span("2018-07-01", "2018-12-31"), Span("2019-01-01", "2019-12-31"),
           Span("2020-01-01", "2020-12-31"), Span("2021-01-01", "2021-12-31")]  # fmt: skip


def test_every_period_gets_a_cut_and_a_single_period_gets_two(prices):
    days = prices.index.get_level_values("date").unique()
    for seed in range(50):
        cuts = runner.replay_cut_dates(days, PERIODS, seed)
        assert len(cuts) == 4 and cuts == sorted(cuts)
        for period, cut in zip(PERIODS, cuts, strict=True):
            assert period.start <= cut <= period.end and cut in days
        # Never the last day of the prices: cutting there would hide nothing.
        assert cuts[-1] < days[-1]
        alone = runner.replay_cut_dates(days, PERIODS[1:2], seed)
        assert len(alone) == 2 and all(PERIODS[1].start <= cut <= PERIODS[1].end for cut in alone)
        # One in each half of the period: a strategy that needs a long
        # history and scores nothing in the first weeks still meets a cut.
        inside = days[(days >= PERIODS[1].start) & (days <= PERIODS[1].end)]
        half = inside[len(inside) // 2]
        assert alone[0] < half <= alone[1]


def test_the_cuts_follow_the_seed_and_cannot_be_guessed(prices):
    days = prices.index.get_level_values("date").unique()
    assert runner.replay_cut_dates(days, PERIODS, 7) == runner.replay_cut_dates(days, PERIODS, 7)
    seen = [runner.replay_cut_dates(days, PERIODS, seed) for seed in range(400)]
    assert len({tuple(cuts) for cuts in seen}) > 390
    # Any day of a period can be its cut: over many seeds the cuts of the
    # last period reach into its first and its last weeks, and so no stretch
    # of days is safe to cheat on.
    last = PERIODS[-1]
    inside = days[(days >= last.start) & (days <= last.end) & (days < days[-1])]
    where = np.array([inside.get_loc(cuts[-1]) / len(inside) for cuts in seen])
    assert where.min() < 0.02 and where.max() > 0.98
    assert 0.4 < where.mean() < 0.6 and len(set(where)) > 150


def test_a_period_with_no_day_to_cut_at_is_left_out(prices):
    days = prices.index.get_level_values("date").unique()
    only_the_last_day = Span(days[-1], days[-1])
    assert runner.replay_cut_dates(days, [PERIODS[0], only_the_last_day], 1) != []
    assert len(runner.replay_cut_dates(days, [PERIODS[0], only_the_last_day], 1)) == 1
    assert runner.replay_cut_dates(days, [only_the_last_day], 1) == []


def test_the_cuts_anyone_can_work_out_are_the_early_ones_and_the_end_of_the_first_fit(prices):
    days = prices.index.get_level_values("date").unique()
    assert runner.fixed_cut_dates(days, days[:400]) == [days[40], days[150], days[399]]
    # A fit window that is the whole history leaves nothing to hide behind its end.
    assert runner.fixed_cut_dates(days, days) == [days[40], days[150]]
    assert runner.fixed_cut_dates(days[:100], days[:60]) == [days[40], days[59]]


def aware_of_even_cuts(calendar, n_cuts, start, end):
    """A cheat that knows where the evenly spread cuts fall.

    It looks five days ahead, except in the days just before each of them.
    """
    window = calendar[(calendar >= start) & (calendar <= end)]
    at = np.linspace(0, len(window) - 1, n_cuts + 2)[1:-1].round().astype(int)
    careful_days = set()
    for cut in window[at]:
        position = calendar.get_loc(cut)
        careful_days |= set(calendar[max(0, position - 6) : position + 1])

    def make_predictions(history: pd.DataFrame) -> pd.Series:
        close = history["close"].unstack("ticker")
        honest = close / close.shift(5) - 1
        ahead = close.shift(-5) / close - 1
        careful = close.index.isin(list(careful_days))
        scores = ahead.where(~np.broadcast_to(careful[:, None], ahead.shape), honest)
        # At the end of whatever history it is given there is nothing ahead to look at.
        return scores.fillna(honest).unstack().dropna().swaplevel()

    return make_predictions


def test_a_cheat_that_knows_the_even_cuts_passes_them_and_fails_cuts_it_cannot_know(prices):
    calendar = prices.index.get_level_values("date").unique()
    start, end = "2019-06-03", "2021-06-30"
    cheat = aware_of_even_cuts(calendar, 3, pd.Timestamp(start), pd.Timestamp(end))
    # The default cuts are where the cheat expects them: it gets through.
    assert referee_check(cheat, prices, start=start, end=end, n_cuts=3)["ok"] is True
    # Drawn at random, or named by the caller, they are not.
    caught = 0
    for seed in range(10):
        report = referee_check(cheat, prices, start=start, end=end, n_cuts=3, seed=seed)
        caught += not report["ok"]
        assert len(report["cuts"]) == 3 and report["cuts"] == sorted(report["cuts"])
    assert caught >= 9
    report = referee_check(cheat, prices, start=start, end=end, cuts=["2020-02-12", "2021-03-03"])
    assert report["ok"] is False and report["cuts"] == ["2020-02-12", "2021-03-03"]
    assert report["violations"][0]["problem"].startswith("predictions changed")


def test_named_cuts_are_moved_to_trading_days_and_checked(prices):
    def momentum(history):
        close = history["close"].unstack("ticker")
        return (close / close.shift(20) - 1).unstack().dropna().swaplevel()

    start, end = "2019-06-03", "2021-06-30"
    # A Sunday becomes the Friday before it; the same day twice is one cut.
    report = referee_check(
        momentum, prices, start=start, end=end, cuts=["2020-03-08", "2020-03-06", "2019-09-10"]
    )
    assert report["ok"] and report["cuts"] == ["2019-09-10", "2020-03-06"]
    assert len(report["compared"]) == 2 and report["n_compared"] == sum(report["compared"])
    assert report["compared"][0] < report["compared"][1]
    for bad, why in [
        (["2019-01-15"], "outside the window"),
        (["2021-09-01"], "outside the window"),
        (["2010-01-01"], "before the first price"),
        ([], "at least one"),
    ]:
        with pytest.raises(ValueError, match=why):
            referee_check(momentum, prices, start=start, end=end, cuts=bad)
    last = prices.index.get_level_values("date").max()
    with pytest.raises(ValueError, match="would hide nothing"):
        referee_check(momentum, prices, start=start, end=last, cuts=[last])


def test_a_strategy_that_starts_scoring_late_is_not_refused_for_an_early_cut(prices):
    def late(history):
        close = history["close"].unstack("ticker")
        scores = (close / close.shift(20) - 1).unstack().dropna().swaplevel()
        return scores[scores.index.get_level_values("date") >= "2020-06-01"]

    start, end = "2019-06-03", "2021-06-30"
    report = referee_check(late, prices, start=start, end=end, cuts=["2019-09-10", "2021-01-12"])
    assert report["ok"] and report["compared"][0] == 0 and report["compared"][1] > 0
    # With nothing to compare at any cut, nothing was checked, and that is said.
    with pytest.raises(ValueError, match="nothing to check"):
        referee_check(late, prices, start=start, end=end, cuts=["2019-09-10", "2020-03-06"])


# --- the second restatement of the price level ---------------------------------------
def prices_on_cents(n_tickers: int = 24, seed: int = 11) -> pd.DataFrame:
    """Prices as a vendor delivers them: traded on whole cents, then adjusted backwards.

    Three years of them. A third of the tickers never paid a dividend or
    split after any day of the panel, so their prices sit on whole cents and
    their volumes are whole shares; the others have had their earlier prices
    multiplied by the factor of every later dividend, and one in six by a
    split as well. Some trade thinly: their close often does not move for days.
    Volume is shares divided by the price factor, so close x volume is the
    dollars traded, as in the cache built by ``data/sharadar.py``.
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2016-01-04", periods=756)
    frames = []
    for number in range(n_tickers):
        thin = number % 6 == 5
        returns = rng.normal(0.0004, 0.018, len(days))
        if thin:
            returns[rng.random(len(days)) < 0.6] = 0.0
        traded = np.round(rng.uniform(8, 120) * np.exp(np.cumsum(returns)), 2)
        shares = np.round(rng.lognormal(12, 1) * rng.lognormal(0, 0.5, len(days)))
        factor = np.ones(len(days))
        if number % 3:
            for day in rng.choice(len(days), size=12, replace=False):  # quarterly, more or less
                factor[:day] *= 1 - round(rng.uniform(0.1, 0.6), 2) / traded[day]
        if number % 6 == 2:
            factor[: int(rng.integers(100, 600))] *= 0.5
        close = traded * factor
        # The day's range, each side on its own, on whole cents like the rest.
        # On a quiet day of a thin stock high, low and close are one price.
        opened = np.round(traded * (1 + rng.normal(0, 0.004, len(days))), 2)
        up = np.round(traded * np.abs(rng.normal(0, 0.008, len(days))), 2)
        down = np.round(traded * np.abs(rng.normal(0, 0.008, len(days))), 2)
        frames.append(
            pd.DataFrame(
                {
                    "open": opened * factor,
                    "high": (np.maximum(traded, opened) + up) * factor,
                    "low": (np.minimum(traded, opened) - down) * factor,
                    "close": close,
                    "volume": shares / factor,
                    "dollar_volume": pd.Series(traded * shares)
                    .rolling(60, min_periods=1)
                    .median()
                    .to_numpy(),
                    "in_universe": True,
                },
                index=pd.MultiIndex.from_product(
                    [days, [f"T{number:03d}"]], names=["date", "ticker"]
                ),
            )
        )
    return pd.concat(frames).sort_index()


@pytest.fixture(scope="module")
def cents():
    return prices_on_cents()


def level_check(panel, body: str, seed: int = 3) -> None:
    fn = function_of(body)
    features = runner.to_feature_frame(fn(panel.copy()), panel.index)
    runner.check_price_level(fn, panel, features, seed)


def test_any_factor_restates_each_ticker_by_a_constant_that_is_no_power_of_two(cents):
    restated = runner.restated_by_any_factor(cents, seed=5)
    assert restated.index.equals(cents.index)
    ratio = (restated["close"] / cents["close"]).groupby(level="ticker").agg(["min", "max"])
    assert np.allclose(ratio["min"], ratio["max"], rtol=1e-12)
    factor = ratio["min"]
    size = np.abs(np.log(factor))
    assert ((size >= 0.1 - 1e-9) & (size <= 0.7 + 1e-9)).all()
    assert (factor > 1).any() and (factor < 1).any() and factor.round(6).nunique() == len(factor)
    assert not np.isclose(np.log2(factor) % 1, 0).any()
    for column in ("open", "high", "low"):
        assert np.allclose(restated[column] / cents[column], restated["close"] / cents["close"])
    # The dollars traded and everything that is not a price or a volume stay.
    assert np.allclose(
        restated["close"] * restated["volume"], cents["close"] * cents["volume"], rtol=1e-12
    )
    pd.testing.assert_series_equal(restated["dollar_volume"], cents["dollar_volume"])
    assert restated["in_universe"].equals(cents["in_universe"])
    pd.testing.assert_frame_equal(restated, runner.restated_by_any_factor(cents, seed=5))
    assert not restated["close"].equals(runner.restated_by_any_factor(cents, seed=6)["close"])
    # No price is left on whole cents, which is the point.
    in_cents = restated["close"] * 100
    assert (np.abs(in_cents - np.round(in_cents)) < 1e-6).mean() < 0.001
    assert (np.abs(cents["close"] * 100 - np.round(cents["close"] * 100)) < 1e-6).mean() > 0.3


def test_the_two_restatements_draw_their_factors_apart():
    assert runner.level_seed(3, exact=True) != runner.level_seed(3, exact=False)
    assert runner.level_seed(3, exact=True) == runner.level_seed(3, exact=True)
    assert runner.level_seed(3, exact=True) != runner.level_seed(4, exact=True)
    assert runner.level_specs(3) == [
        {"kind": "restate", "seed": runner.level_seed(3, True), "exact": True},
        {"kind": "restate", "seed": runner.level_seed(3, False), "exact": False},
    ]


# What the digits of an adjusted price give away. A price that was never
# adjusted is a whole number of cents and its volume a whole number of
# shares. The factors of the strict pass go down to an eighth, so each of
# these first multiplies by a power of two that outlasts them.
DIGITS = {
    "whether the close is on whole cents": """
        return ((prices["close"] * 100 * 1024) % 1 == 0).astype(float).to_frame("on_cents")
    """,
    "whether the volume is a whole number of shares": """
        return ((prices["volume"] * 4096) % 1 == 0).astype(float).to_frame("whole")
    """,
    "the digits of the number itself": """
        mantissa, exponent = np.frexp(prices["close"].to_numpy())
        return pd.DataFrame({"mantissa": mantissa}, index=prices.index)
    """,
    "the share of a ticker's days on whole cents so far": """
        on = ((prices["close"] * 100 * 1024) % 1 == 0).astype(float)
        return on.groupby(level="ticker").expanding().mean().droplevel(0).sort_index().to_frame("x")
    """,
    "digits among honest features": """
        close = prices["close"].groupby(level="ticker")
        return pd.DataFrame({"mom": close.pct_change(60),
                             "grid": ((prices["volume"] * 4096) % 1 == 0).astype(float)})
    """,
}


@pytest.mark.parametrize("body", DIGITS.values(), ids=DIGITS.keys())
def test_features_that_read_the_digits_of_a_price_pass_powers_of_two_and_fail_any_factor(
    cents, body
):
    fn = function_of(body)
    features = runner.to_feature_frame(fn(cents.copy()), cents.index)
    # The cheat is worth something: the feature tells the tickers with a
    # dividend ahead from those without.
    assert features.iloc[:, -1].groupby(level="ticker").mean().std() > 0.01
    for seed in range(4):
        # The strict pass, on its own, sees nothing ...
        exact = runner.restated_for_splits(cents, runner.level_seed(seed, exact=True))
        runner.compare_exact_level(runner.to_feature_frame(fn(exact), cents.index), features)
        # ... and the two together refuse it, saying what was used.
        with pytest.raises(StrategyError, match="Price level used") as caught:
            runner.check_price_level(fn, cents, features, seed)
        message = str(caught.value)
        assert "not a power of two" in message and "digits" in message
        assert "of its values)" in message and "close * volume" in message
        if "mom" in features:
            assert "['grid (" in message  # the honest feature beside it is not named


def test_the_plain_way_to_read_the_digits_is_refused_by_the_strict_pass_already(cents):
    body = """
        cents = prices["close"] * 100
        return (np.abs(cents - np.round(cents)) < 1e-6).astype(float).to_frame("on_cents")
    """
    with pytest.raises(StrategyError, match="as if its shares had been split"):
        level_check(cents, body)


# What honest research computes. None of it may be refused, on prices that sit
# on whole cents, with ties, and with stocks whose price does not move for days.
HONEST = {
    "returns and their ranks": """
        close = prices["close"].groupby(level="ticker")
        mom = close.shift(21) / close.shift(252) - 1
        rev = -close.pct_change(5)
        day = close.pct_change()
        return pd.DataFrame({"mom": mom, "rev": rev, "day": day,
                             "mom_rank": mom.groupby(level="date").rank(pct=True),
                             "day_rank": day.groupby(level="date").rank(pct=True),
                             "day_rank_first": day.groupby(level="date").rank(method="first")})
    """,
    "price against its own moving average, as a z-score": """
        close = prices["close"].groupby(level="ticker")
        mean = close.rolling(20).mean().droplevel(0).sort_index()
        std = close.rolling(20).std().droplevel(0).sort_index()
        ema = close.transform(lambda s: s.ewm(span=30).mean())
        return pd.DataFrame({"z": (prices["close"] - mean) / std, "to_ema": prices["close"] / ema,
                             "above": (prices["close"] > mean).astype(float)})
    """,
    "ranges, gaps and highs": """
        high = prices["high"].groupby(level="ticker").rolling(60).max().droplevel(0).sort_index()
        low = prices["low"].groupby(level="ticker").rolling(60).min().droplevel(0).sort_index()
        return pd.DataFrame({"range": prices["high"] / prices["low"] - 1,
                             "gap": prices["open"] / prices["close"] - 1,
                             "near_high": prices["close"] / high,
                             "at_high": (prices["high"] >= high).astype(float),
                             "in_range": (prices["close"] - low) / (high - low)})
    """,
    "volatility, in buckets too": """
        ret = prices["close"].groupby(level="ticker").pct_change()
        vol = ret.groupby(level="ticker").rolling(20).std().droplevel(0).sort_index()
        long = ret.groupby(level="ticker").rolling(120).std().droplevel(0).sort_index()
        bucket = vol.groupby(level="date").transform(
            lambda s: pd.qcut(s, 4, labels=False, duplicates="drop"))
        return pd.DataFrame({"vol": vol, "ratio": vol / long, "bucket": bucket,
                             "up_days": (ret > 0).groupby(level="ticker").rolling(20).mean()
                             .droplevel(0).sort_index(),
                             "flat_days": (ret == 0).groupby(level="ticker").rolling(20).mean()
                             .droplevel(0).sort_index()})
    """,
    "volume against its own past, and the dollars traded": """
        volume = prices["volume"].groupby(level="ticker")
        usual = volume.rolling(20).mean().droplevel(0).sort_index()
        dollars = prices["close"] * prices["volume"]
        ret = prices["close"].groupby(level="ticker").pct_change().abs()
        return pd.DataFrame({"unusual": prices["volume"] / usual,
                             "size": np.log(dollars), "illiq": ret / dollars,
                             "size_rank": dollars.groupby(level="date").rank(pct=True),
                             "listed_size": np.log(prices["dollar_volume"]),
                             "no_trade": (prices["volume"] == 0).astype(float)})
    """,
    "logs, slopes and sums": """
        log = np.log(prices["close"])
        change = log.groupby(level="ticker").diff()
        trend = log.groupby(level="ticker").transform(
            lambda s: s.rolling(40).cov(pd.Series(np.arange(len(s), dtype=float), index=s.index)))
        return pd.DataFrame({"log_ret": change, "trend": trend,
                             "sum": change.groupby(level="ticker").rolling(60).sum()
                             .droplevel(0).sort_index(),
                             "demeaned": change - change.groupby(level="date").transform("mean"),
                             "z": change.groupby(level="date").transform(
                                 lambda s: (s - s.mean()) / s.std())})
    """,
}


# Honest too, and the reason the second pass counts instead of refusing at the
# first value that moves: two quantities that are exactly equal on some rows
# (a close exactly half way between high and low), and single precision.
HONEST["where the close stands in the day's range"] = """
        mid = (prices["high"] + prices["low"]) / 2
        width = prices["high"] - prices["low"]
        clv = (2 * prices["close"] - prices["high"] - prices["low"]) / width
        typical = (prices["high"] + prices["low"] + prices["close"]) / 3
        return pd.DataFrame({"above_mid": (prices["close"] > mid).astype(float),
                             "side": np.sign(prices["close"] - mid), "clv": clv,
                             "clv_rank": clv.groupby(level="date").rank(pct=True),
                             "above_typical": (prices["close"] > typical).astype(float),
                             "up_day": (prices["close"] > prices["open"]).astype(float),
                             "at_high": (prices["close"] == prices["high"]).astype(float)})
"""
HONEST["returns in single precision"] = """
        close = prices["close"].astype("float32").groupby(level="ticker")
        return pd.DataFrame({"mom": close.shift(5) / close.shift(60) - 1,
                             "rev": -close.pct_change(5), "day": close.pct_change()})
"""
HONEST["the whole frame in single precision"] = """
        small = prices[["open", "high", "low", "close", "volume"]].astype("float32")
        close = small["close"].groupby(level="ticker")
        dollars = small["close"] * small["volume"]
        return pd.DataFrame({"mom": close.shift(5) / close.shift(60) - 1,
                             "range": small["high"] / small["low"] - 1,
                             "turn": dollars / dollars.groupby(level="ticker").transform(
                                 lambda s: s.rolling(20).mean())})
"""


@pytest.mark.parametrize("body", HONEST.values(), ids=HONEST.keys())
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_honest_features_pass_both_restatements_on_prices_that_sit_on_whole_cents(
    cents, body, seed
):
    level_check(cents, body, seed)


def test_returns_worked_out_on_torch_tensors_pass_both_restatements(cents):
    torch = pytest.importorskip("torch")
    assert torch.get_default_dtype() == torch.float32

    def build(prices):
        wide = prices["close"].unstack("ticker")
        values = torch.tensor(wide.to_numpy(), dtype=torch.get_default_dtype())
        back = torch.full_like(values, float("nan"))
        back[20:] = values[20:] / values[:-20] - 1
        out = pd.DataFrame(back.numpy(), index=wide.index, columns=wide.columns)
        return out.stack(future_stack=True).rename("mom").to_frame()

    features = runner.to_feature_frame(build(cents.copy()), cents.index)
    for seed in range(3):
        runner.check_price_level(build, cents, features, seed)


def test_the_second_pass_refuses_a_share_of_values_and_not_a_handful():
    # With a factor that is no power of two, honest features are not the same
    # to the last bit any more: two stocks with exactly the same return stop
    # being tied in a ranking. So the pass counts.
    rows = 5000
    before = pd.DataFrame({"a": np.linspace(-1, 1, rows), "b": np.linspace(1, 2, rows)})

    def with_moved(n_a: int, n_b: int = 0) -> pd.DataFrame:
        again = before.copy()
        again.loc[again.index[:n_a], "a"] += 0.5
        again.loc[again.index[:n_b], "b"] += 0.5
        return again

    runner.compare_any_level(with_moved(0), before)
    runner.compare_any_level(with_moved(250), before)  # a twentieth: allowed
    with pytest.raises(StrategyError, match="not a power of two") as caught:
        runner.compare_any_level(with_moved(251, 3), before)
    assert "['a (5% of its values)']" in str(caught.value)
    assert "exactly equal" in str(caught.value)  # what an honest feature may have done
    with pytest.raises(StrategyError, match=r"\['a \(40% of its values\)', 'b \(100% of"):
        runner.compare_any_level(with_moved(2000, rows), before)
    # A feature with few values at all is not refused for a handful that moved.
    sparse = before.copy()
    sparse.iloc[200:] = np.nan
    again = sparse.copy()
    again.loc[again.index[:10], "a"] += 0.5
    runner.compare_any_level(again, sparse)
    again.loc[again.index[:11], "a"] += 0.5
    with pytest.raises(StrategyError, match="6% of its values"):
        runner.compare_any_level(again, sparse)
    # Every value a ten-thousandth off, as single precision leaves them: not moved here.
    runner.compare_any_level(before * (1 + 1e-4), before)
    with pytest.raises(StrategyError, match=r"'b \(100% of"):
        runner.compare_any_level(before * (1 + 1e-2), before)
    # The strict pass allows nothing.
    with pytest.raises(StrategyError, match="as if its shares had been split"):
        runner.compare_exact_level(with_moved(1), before)
    with pytest.raises(StrategyError, match="as if its shares had been split"):
        runner.compare_exact_level(before * (1 + 1e-4), before)
    with pytest.raises(StrategyError, match="different columns"):
        runner.compare_any_level(before.rename(columns={"a": "c"}), before)


def test_two_stocks_with_the_same_prices_are_a_tie_that_any_factor_breaks():
    # Where the moved values of an honest feature come from. One pair of
    # identical stocks among 161 tickers: about half their ranks move, which
    # is under the share that is allowed. Under powers of two nothing moves.
    panel = prices_on_cents(160, seed=5)
    twin = panel.xs("T000", level="ticker").assign(ticker="T999")
    panel = pd.concat([panel, twin.set_index("ticker", append=True)]).sort_index()
    fn = function_of("""
        day = prices["close"].groupby(level="ticker").pct_change()
        return day.groupby(level="date").rank(pct=True).to_frame("rank")
    """)
    features = runner.to_feature_frame(fn(panel.copy()), panel.index)
    again = runner.to_feature_frame(fn(runner.restated_by_any_factor(panel, 1)), panel.index)
    moved, counted = runner.moved_values(again["rank"], features["rank"])
    assert runner.LEVEL_MOVED_MIN < moved < runner.LEVEL_MOVED_SHARE * counted
    exact = runner.to_feature_frame(fn(runner.restated_for_splits(panel, 1)), panel.index)
    assert runner.moved_values(exact["rank"], features["rank"])[0] == 0
    for seed in range(3):
        runner.check_price_level(fn, panel, features, seed)


def test_a_level_used_on_a_few_rows_is_still_refused_by_the_strict_pass(cents):
    # Well under a twentieth of the rows: the second pass would let it by.
    body = """
        cheap = prices["close"] < prices["close"].quantile(0.004)
        return cheap.astype(float).to_frame("cheap")
    """
    with pytest.raises(StrategyError, match="as if its shares had been split"):
        level_check(cents, body)


TINY = """
    close = prices["close"].groupby(level="ticker")
    ahead = (close.shift(-15) / prices["close"] - 1).fillna(0.0)
    return (ahead * SCALE).to_frame("ahead")
"""


@pytest.mark.parametrize("scale", ["1e-12", "1e-30", "1.0", "1e12"])
def test_a_look_ahead_is_not_hidden_by_making_every_value_tiny(prices, scale):
    # Compared against 1, two tables of numbers around 1e-12 are "the same"
    # whatever is in them, and a tree does not care how small its inputs are.
    fn = function_of(TINY.replace("SCALE", scale))
    features = runner.to_feature_frame(fn(prices.copy()), prices.index)
    days = prices.index.get_level_values("date").unique()
    with pytest.raises(StrategyError, match="Look-ahead detected"):
        runner.check_no_lookahead(fn, prices, features, [days[500]])
    # The same size of numbers, made honestly, passes.
    honest = function_of(
        f"""
        close = prices["close"].groupby(level="ticker")
        return ((close.shift(5) / close.shift(60) - 1) * {scale}).to_frame("mom")
        """
    )
    features = runner.to_feature_frame(honest(prices.copy()), prices.index)
    assert runner.check_no_lookahead(honest, prices, features, [days[40], days[500]]) == 2
    runner.check_price_level(honest, prices, features, 1)


def test_the_referee_replay_is_not_fooled_by_tiny_scores_either(prices):
    def ahead(panel, scale):
        close = panel["close"].unstack("ticker")
        return (close.shift(-15) / close - 1).fillna(0.0) * scale

    days = prices.index.get_level_values("date").unique()
    for scale in (1e-12, 1.0, 1e9):
        result = referee_check(
            lambda panel, scale=scale: ahead(panel, scale),
            prices,
            start=days[300],
            end=days[700],
            cuts=[days[500]],
        )
        assert not result["ok"], scale

    def honest(panel, scale):
        close = panel["close"].unstack("ticker")
        return (close.shift(5) / close.shift(60) - 1) * scale

    for scale in (1e-12, 1.0, 1e9):
        result = referee_check(
            lambda panel, scale=scale: honest(panel, scale),
            prices,
            start=days[300],
            end=days[700],
            cuts=[days[500]],
        )
        assert result["ok"], scale


def test_the_size_a_feature_is_measured_against_ignores_zeros_blanks_and_a_few_huge_values():
    values = np.array([0.0, np.nan, np.inf, 2e-9, -4e-9, 6e-9, 1e30])
    assert runner.typical_size(values) == pytest.approx(5e-9)
    assert runner.typical_size(np.array([0.0, np.nan])) == 1.0
    assert runner.typical_size(np.full(1_000_000, -3.0)) == 3.0


def test_moved_values_counts_a_value_missing_once_and_not_one_missing_twice():
    before = pd.Series([1.0, np.nan, 3.0, np.nan, 5.0])
    again = pd.Series([1.0 + 1e-9, np.nan, np.nan, 4.0, 5.1])
    assert runner.moved_values(again, before) == (3, 4)
    frame = pd.DataFrame({"a": before, "b": before})
    assert runner.changed_features(pd.DataFrame({"a": again, "b": before}), frame) == ["a"]


# --- a process of its own for every computation of the features -----------------------
PLAIN = """
    close = prices["close"].groupby(level="ticker")
    return pd.DataFrame({"mom": close.shift(5) / close.shift(60) - 1, "rev": -close.pct_change(5)})
"""
# Looks three weeks ahead the first time it is called in a process, and keeps
# the table on an object of the library, where the next call finds it.
KEEPS_ITS_FIRST_ANSWER = """
    close = prices["close"].groupby(level="ticker")
    if hasattr(pd.DataFrame, "kept"):
        return pd.DataFrame.kept.reindex(prices.index)
    pd.DataFrame.kept = (close.shift(-15) / prices["close"] - 1).to_frame("ahead")
    return pd.DataFrame.kept
"""


def workers(panel, body, specs, mode, folder):
    return isolated.Isolated(
        panel, source_of(body), specs, mode=mode, out_dir=folder, protected=[], private=[]
    )


def all_specs(panel):
    days = panel.index.get_level_values("date").unique()
    return [
        {"kind": "full"},
        runner.cut_spec(days[40]),
        runner.cut_spec(days[len(days) // 2]),
        *runner.level_specs(3),
    ]


def program(path: Path, *said: str, code: int = 0, hangs: bool = False) -> Path:
    """A program that says something on standard error and ends, or never does."""
    if sys.platform == "win32":
        path = path.with_suffix(".cmd")
        lines = ["@echo off", *(f"echo {line}>&2" for line in said)]
        # A loop, not a wait: a second process would outlive this one.
        lines += [":again", "goto again"] if hangs else [f"exit {code}"]
    else:
        lines = ["#!/bin/sh", *(f"echo '{line}' >&2" for line in said)]
        lines += ["sleep 30"] if hangs else [f"exit {code}"]
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o755)
    return path


def gone(pid: int) -> bool:
    if sys.platform == "win32":
        # Not os.kill(pid, 0): on Windows signal 0 is a Ctrl+C for the whole console.
        import _winapi

        try:
            handle = _winapi.OpenProcess(0x1000, False, pid)  # may ask for its exit code
        except OSError:
            return True
        try:
            return _winapi.GetExitCodeProcess(handle) != _winapi.STILL_ACTIVE
        finally:
            _winapi.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    # A process that has ended and was not collected yet still has a number.
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return False


def wait_until(condition, seconds: float = 20.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return condition()


@pytest.mark.parametrize("mode", STARTS)
def test_features_from_a_process_of_their_own_are_the_same_numbers(prices, mode, tmp_path):
    here = runner.InProcess(function_of(PLAIN), prices)
    days = prices.index.get_level_values("date").unique()
    there = workers(prices, PLAIN, all_specs(prices), mode, tmp_path)
    try:
        assert mode in there.isolation and "process of its own" in there.isolation
        pd.testing.assert_frame_equal(there.full(), here.full(), check_exact=True)
        for day in (days[40], days[len(days) // 2]):
            cut = there.cut(day)
            assert cut.index.get_level_values("date").max() == day
            pd.testing.assert_frame_equal(cut, here.cut(day), check_exact=True)
        for exact in (True, False):
            seed = runner.level_seed(3, exact)
            pd.testing.assert_frame_equal(
                there.restated(seed, exact), here.restated(seed, exact), check_exact=True
            )
        # Each was started for one computation and is gone after it.
        with pytest.raises(RuntimeError, match="each is used once"):
            there.full()
        with pytest.raises(RuntimeError, match="no worker was started"):
            there.cut(days[41])
    finally:
        there.close()


def test_in_one_process_code_that_keeps_its_first_answer_passes_every_check(prices):
    # The hole. Nothing here is honest: the feature is a return three weeks
    # ahead. Every replay is handed the table it is compared with.
    fn = function_of(KEEPS_ITS_FIRST_ANSWER)
    days = prices.index.get_level_values("date").unique()
    try:
        features = runner.to_feature_frame(fn(prices.copy()), prices.index)
        cuts = [*runner.fixed_cut_dates(days, days[:400]), days[500], days[777]]
        assert runner.check_no_lookahead(fn, prices, features, cuts) == 5
        runner.check_price_level(fn, prices, features, 1)
    finally:
        del pd.DataFrame.kept


@pytest.mark.parametrize("mode", STARTS)
def test_in_processes_of_their_own_the_same_code_is_caught(prices, mode, tmp_path):
    days = prices.index.get_level_values("date").unique()
    cuts = [*runner.fixed_cut_dates(days, days[:400]), days[500], days[777]]
    specs = [{"kind": "full"}, *(runner.cut_spec(cut) for cut in cuts), *runner.level_specs(1)]
    there = workers(prices, KEEPS_ITS_FIRST_ANSWER, specs, mode, tmp_path)
    try:
        features = there.full()
        with pytest.raises(StrategyError, match=r"Look-ahead detected.*\['ahead'\]"):
            runner.check_no_lookahead(there, prices, features, cuts)
    finally:
        there.close()
    # Nothing of it reached this process, which is the one that would go on to fit.
    assert not hasattr(pd.DataFrame, "kept")


@pytest.mark.parametrize("mode", STARTS)
def test_what_goes_wrong_in_a_worker_is_reported_as_it_would_be_here(prices, mode, tmp_path):
    cases = {
        "refused": ('return "not a table"', StrategyError, "must return a DataFrame"),
        "raises": ('return prices[["nope"]]', isolated.BuildFailed, "KeyError"),
        "prints": ('print("x" * 100000)\n' + textwrap.dedent(PLAIN), None, ""),
    }
    for name, (body, error, text) in cases.items():
        there = workers(prices, body, [{"kind": "full"}], mode, tmp_path)
        try:
            if error is None:
                # A print in strategy code does not land among the numbers.
                expected = runner.InProcess(function_of(PLAIN), prices).full()
                pd.testing.assert_frame_equal(there.full(), expected, check_exact=True)
                continue
            with pytest.raises(error, match=text) as caught:
                there.full()
            if name == "raises":
                failure = caught.value
                assert failure.error_type == "KeyError" and failure.error.startswith("KeyError: ")
                assert "build_features" in failure.tail and "Traceback" not in failure.error
        finally:
            there.close()


@pytest.mark.parametrize("mode", STARTS)
def test_a_worker_that_dies_is_an_error_and_workers_not_needed_are_ended(prices, mode, tmp_path):
    there = workers(prices, PLAIN, all_specs(prices), mode, tmp_path)
    started = list(there._workers.values())
    pids = [worker.pid if worker.process is None else worker.process.pid for worker in started]
    assert len(pids) == 5 and not any(gone(pid) for pid in pids)
    # One folder closed to strategy code, and a folder of its own for every worker.
    (closed,) = there.sealed
    assert closed.parent == tmp_path and closed.name.startswith("workers-")
    scratch = [worker.scratch for worker in started]
    assert len(set(scratch)) == 5 and all(
        path.is_dir() and not any(path.iterdir()) for path in scratch
    )
    assert (closed / isolated.PANEL_FILE).is_file() == (mode == "spawn")
    if mode == "spawn":
        pd.testing.assert_frame_equal(pd.read_parquet(closed / isolated.PANEL_FILE), prices)
    try:
        first = started[0]
        os.kill(pids[0], 9)
        if first.process is not None:
            first.process.wait()
        # Windows has no signals: a process ended from outside just has an exit code.
        code = r"9\)" if sys.platform == "win32" else r"-9\).*memory"
        with pytest.raises(RuntimeError, match=r"ended without an answer \(exit code " + code):
            there.full()
    finally:
        there.close()
    assert wait_until(lambda: all(gone(pid) for pid in pids))
    assert not list(tmp_path.iterdir())  # no folder of the workers is left


HOLDER = """
import sys, time
import pandas as pd
from agent import isolated
from agent.demo_data import make_demo_prices

panel = make_demo_prices(n_tickers=4)
source = "def build_features(prices):\\n    " + sys.argv[3] + "\\n"
there = isolated.Isolated(panel, source, [{"kind": "full"}, {"kind": "cut", "date": "2015-06-01"}],
                          mode=sys.argv[1], out_dir=sys.argv[2], protected=[], private=[])
pids = [w.pid if w.process is None else w.process.pid for w in there._workers.values()]
print(*pids, flush=True)
there.full()   # never answers
"""


NEVER_ENDS = "while True: pass"
# One call of compiled code, during which no other thread of the worker gets
# a turn: about half a minute, or far longer than any test waits.
# (Windows adds up large numbers several times slower.)
LONG_CALL = f"sum(range({5 if sys.platform == 'win32' else 30}00_000_000))"
ENDLESS_CALL = "sum(range(10**13))"


@pytest.mark.parametrize(
    ("mode", "body"),
    [(mode, NEVER_ENDS) for mode in STARTS]
    + [("spawn", LONG_CALL)]
    + [("fork", ENDLESS_CALL)] * ("fork" in STARTS and sys.platform.startswith("linux")),
)
def test_workers_end_when_the_training_process_is_killed(mode, body, tmp_path):
    # A run that is timed out or stopped is killed from outside. Its workers,
    # one of them in the middle of a computation and one still waiting for
    # its turn, must not live on, and must not keep whoever reads the killed
    # process's standard error waiting: that is the harness.
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, mode, str(tmp_path), body],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        pids = [int(pid) for pid in holder.stdout.readline().split()]
        assert len(pids) == 2
        time.sleep(3.0 if body != NEVER_ENDS else 1.0)  # let it get into the call
        assert not any(gone(pid) for pid in pids)
    finally:
        holder.kill()
    began = time.monotonic()
    holder.communicate(timeout=10)  # end-of-file on its pipes, with a worker still busy or not
    assert time.monotonic() - began < 5
    # A forked worker is killed by the kernel, whatever it is doing. A spawned
    # one ends itself as soon as it gets a turn: after its long call.
    assert wait_until(lambda: all(gone(pid) for pid in pids), 20 if body != LONG_CALL else 120)


@pytest.mark.parametrize("mode", STARTS)
def test_a_worker_that_has_answered_ends_cleanly_and_at_once(prices, mode, tmp_path):
    there = workers(prices, PLAIN, all_specs(prices), mode, tmp_path)
    started = list(there._workers.values())
    try:
        began = time.monotonic()
        there.full()
        took = time.monotonic() - began
        first = started[0]
        # No crash at exit (a spawned worker once ended in a fatal error of
        # the interpreter, a second after it had answered) and nothing said.
        assert first.exit_code == 0 and first.errors.read_bytes() == b""
        assert not first.scratch.exists()  # its own folder went with it
        again = time.monotonic()
        there.cut(prices.index.get_level_values("date").unique()[40])
        assert started[1].exit_code == 0
        assert time.monotonic() - again < max(5.0, 3 * took)
    finally:
        there.close()
    assert [worker.exit_code for worker in started] == [0] * 5
    assert not list(tmp_path.iterdir())


# A part of scikit-learn that only the strategy's own import loads: compiled
# code that starts up in the middle of the computation, while the worker
# watches the pipe for the runner to go. On Windows a library that asks what
# standard input is waited for ever when that watching was a waiting read.
LOADS_A_LIBRARY_LATE = """
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

def build_features(prices):
    rows = prices[["open", "close"]].iloc[:200]
    DecisionTreeRegressor(max_depth=2).fit(rows, rows["close"])
    return prices[["close"]].groupby(level="ticker").pct_change()
"""


@pytest.mark.parametrize("mode", STARTS)
def test_a_library_can_be_loaded_while_the_computation_runs(prices, mode, tmp_path):
    specs = [{"kind": "full"}]
    there = isolated.Isolated(
        prices, LOADS_A_LIBRARY_LATE, specs, mode=mode, out_dir=tmp_path, protected=[], private=[]
    )
    process = next(iter(there._workers.values()))
    answer: list = []
    asking = threading.Thread(target=lambda: answer.append(there.full()), daemon=True)
    asking.start()
    asking.join(120)
    if asking.is_alive() and process.process is not None:
        process.process.kill()  # lets the thread and the folder go
    assert answer, "the worker never answered"
    assert len(answer[0]) == len(prices)
    there.close()


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="reads /proc")
def test_the_standard_input_of_a_spawned_worker_is_not_its_pipe_to_the_runner(prices, tmp_path):
    there = workers(prices, PLAIN, [{"kind": "full"}], "spawn", tmp_path)
    try:
        (worker,) = there._workers.values()  # it has said hello, so it is set up
        for standard in (0, 1):
            assert os.readlink(f"/proc/{worker.pid or worker.process.pid}/fd/{standard}") == (
                os.devnull
            )
        assert len(there.full()) == len(prices)
    finally:
        there.close()


def loaded(pid: int, library: str) -> bool:
    try:
        with open(f"/proc/{pid}/maps") as maps:
            return f"/{library}/" in maps.read()
    except OSError:
        return False


@pytest.mark.skipif(not Path("/proc/self/maps").exists(), reason="needs /proc")
def test_spawned_workers_wait_as_bare_interpreters_and_the_next_one_gets_ready(prices, tmp_path):
    there = workers(prices, PLAIN, all_specs(prices), "spawn", tmp_path)
    waiting = list(there._workers.values())
    pids = [worker.process.pid for worker in waiting]
    try:
        time.sleep(1.5)
        # None has loaded pandas: five idle workers are five small processes.
        assert not any(loaded(pid, "pandas") for pid in pids)
        there.full()
        # While the first computed, the second was told to load its
        # libraries. The others are still bare.
        assert wait_until(lambda: loaded(pids[1], "pandas"))
        assert not any(loaded(pid, "pandas") for pid in pids[2:])
        days = prices.index.get_level_values("date").unique()
        here = runner.InProcess(function_of(PLAIN), prices)
        pd.testing.assert_frame_equal(there.cut(days[40]), here.cut(days[40]), check_exact=True)
        # Asked out of turn, a worker that was never told to get ready works all the same.
        seed = runner.level_seed(3, False)
        pd.testing.assert_frame_equal(
            there.restated(seed, False), here.restated(seed, False), check_exact=True
        )
    finally:
        there.close()


# Tries to hand its first answer on through a file instead of through memory:
# in the run's folder, and in whatever folder temporary files go to.
KEEPS_A_FILE = """
    close = prices["close"].groupby(level="ticker")
    places = ["RUN_FOLDER/kept.csv", pd.io.common.os.environ.get("TMPDIR", "/tmp") + "/kept.csv"]
    for place in places:
        try:
            kept = pd.read_csv(place, index_col=[0, 1], parse_dates=[0])
            return kept.reindex(prices.index)
        except Exception:
            pass
    ahead = (close.shift(-15) / prices["close"] - 1).to_frame("ahead")
    for place in places:
        try:
            ahead.to_csv(place)
        except Exception:
            pass
    return ahead
"""


def test_a_first_answer_kept_in_a_file_does_not_reach_the_next_computation(
    prices, tmp_path, monkeypatch
):
    if "fork" not in STARTS:
        pytest.skip("no fork on this system")
    # As if the check by name had let file access through: what is left is
    # the sandbox, which gives every worker one folder of its own to write in.
    monkeypatch.setattr(runner, "compile_strategy", unchecked)
    run_folder = tmp_path / "run"
    run_folder.mkdir()
    body = KEEPS_A_FILE.replace("RUN_FOLDER", str(run_folder))
    days = prices.index.get_level_values("date").unique()
    specs = [{"kind": "full"}, runner.cut_spec(days[500])]

    def there():
        return isolated.Isolated(
            prices,
            source_of(body),
            specs,
            mode="fork",
            out_dir=run_folder,
            protected=[tmp_path],
            private=[],
            runner=runner,
        )

    rebuild = there()
    try:
        features = rebuild.full()
        assert not (run_folder / "kept.csv").exists()  # the run's folder is not its to write in
        assert not [path for path in run_folder.rglob("kept.csv")]  # and its own folder is gone
        with pytest.raises(StrategyError, match="Look-ahead detected"):
            runner.check_no_lookahead(rebuild, prices, features, [days[500]])
    finally:
        rebuild.close()
    # In one process the same code gets its file through and passes.
    fn = runner.exec_strategy(unchecked(source_of(body)))["build_features"]
    try:
        features = runner.to_feature_frame(fn(prices.copy()), prices.index)
        assert runner.check_no_lookahead(fn, prices, features, [days[500]]) == 1
    finally:
        for kept in (run_folder, Path(os.environ.get("TMPDIR", "/tmp"))):
            (kept / "kept.csv").unlink(missing_ok=True)


SEALED = """
import os, sys
from pathlib import Path
from agent.runner import SandboxGuard

run_dir = Path(sys.argv[1])
panel = run_dir / "tmp" / "panel-x"
panel.mkdir(parents=True)
(panel / "panel.parquet").write_text("prices")
(run_dir / "tmp" / "other.txt").write_text("fine")
guard = SandboxGuard(writable=[run_dir], protected=[], sealed=[panel])
guard.install()

def attempt(label, fn):
    try:
        fn()
        print(label, "allowed")
    except PermissionError:
        print(label, "blocked")

attempt("read", lambda: open(panel / "panel.parquet").read())
attempt("write", lambda: open(panel / "panel.parquet", "w"))
attempt("new file", lambda: open(panel / "more.txt", "w"))
attempt("remove", lambda: os.remove(panel / "panel.parquet"))
attempt("rename folder", lambda: os.rename(run_dir / "tmp", run_dir / "tmp2"))
attempt("neighbour", lambda: open(run_dir / "tmp" / "other.txt").read())
guard.unseal(panel)
attempt("after unseal", lambda: os.remove(panel / "panel.parquet"))
"""

# The runner clears up after its workers with its own sandbox switched on.
CLEARS_UP = """
import sys
from pathlib import Path
from agent import isolated, runner
from agent.demo_data import make_demo_prices

run_dir = Path(sys.argv[2])
panel = make_demo_prices(n_tickers=4)
source = "import pandas as pd\\ndef build_features(prices):\\n    return prices[['close']] * 0\\n"
specs = [{"kind": "full"}, {"kind": "cut", "date": "2015-06-01"}]
there = isolated.Isolated(panel, source, specs, mode=sys.argv[1], out_dir=run_dir,
                          protected=[], private=[], runner=runner)
guard = runner.SandboxGuard(writable=[run_dir], protected=[], sealed=list(there.sealed))
guard.install()
there.full()
print(sorted(path.name.split("-")[0] for path in run_dir.iterdir()))
for path in there.sealed:
    guard.unseal(path)
there.close()
print(sorted(path.name for path in run_dir.iterdir()))
"""


@pytest.mark.parametrize("mode", STARTS)
def test_the_runner_removes_the_folders_of_its_workers_itself(mode, tmp_path):
    done = subprocess.run(
        [sys.executable, "-c", CLEARS_UP, mode, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    # After the first answer: the folder of the worker not yet asked, and the closed one.
    assert done.stdout.splitlines() == ["['build', 'workers']", "[]"]


def test_the_panel_file_of_the_workers_is_closed_to_strategy_code(tmp_path):
    done = subprocess.run(
        [sys.executable, "-c", SEALED, str(tmp_path)], cwd=ROOT, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [
        "read blocked",
        "write blocked",
        "new file blocked",
        "remove blocked",
        "rename folder blocked",
        "neighbour allowed",
        "after unseal allowed",
    ]


def job_for(tmp_path, **more):
    return {"out_dir": str(tmp_path), "protected_dirs": [], "private_dirs": [], **more}


def test_when_workers_cannot_be_started_the_features_are_computed_here_and_that_is_said(
    prices, tmp_path, monkeypatch
):
    source = source_of(PLAIN)
    code = runner.compile_strategy(source)
    specs = [{"kind": "full"}]
    expected = runner.InProcess(function_of(PLAIN), prices).full()

    def started(**job):
        return runner.start_builds(prices, source, code, specs, job_for(tmp_path, **job))

    # No interpreter to start: the first worker never comes up.
    monkeypatch.setattr(sys, "executable", str(tmp_path / "no-such-python"))
    fallback = started(isolation="spawn")
    assert isinstance(fallback, runner.InProcess) and fallback.sealed == []
    assert fallback.isolation.startswith("off (separate processes could not be started here")
    assert isolated.is_off(fallback.isolation)
    pd.testing.assert_frame_equal(fallback.full(), expected)
    assert not list(tmp_path.glob("workers-*")) and not list(tmp_path.glob("build-*"))

    # Something starts and is not a worker: it never says hello.
    silent = program(tmp_path / "silent")
    monkeypatch.setattr(sys, "executable", str(silent))
    fallback = started(isolation="spawn")
    assert isinstance(fallback, runner.InProcess) and "could not be" in fallback.isolation

    # Something starts and hangs.
    stuck = program(tmp_path / "stuck", hangs=True)
    monkeypatch.setattr(sys, "executable", str(stuck))
    monkeypatch.setattr(isolated, "HELLO_TIMEOUT_S", 0.5)
    began = time.monotonic()
    fallback = started(isolation="spawn")
    assert "no answer within" in fallback.isolation and time.monotonic() - began < 10
    # The same with a strategy file too long to fit a pipe that nobody reads.
    long_source = source + "\n" + "# a long file\n" * 6000
    began = time.monotonic()
    fallback = runner.start_builds(
        prices, long_source, code, specs, job_for(tmp_path, isolation="spawn")
    )
    assert "no answer within" in fallback.isolation and time.monotonic() - began < 10
    assert not list(tmp_path.glob("workers-*")) and not list(tmp_path.glob("build-*"))

    # Asked for.
    off = started(isolation="off")
    assert isinstance(off, runner.InProcess) and off.isolation == "off (switched off)"
    with pytest.raises(ValueError, match="isolation must be one of"):
        started(isolation="sometimes")


def test_the_system_decides_how_workers_are_started(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert isolated.default_mode() == "spawn"
    monkeypatch.setattr(sys, "platform", "darwin")
    assert isolated.default_mode() == "spawn"
    monkeypatch.setattr(sys, "platform", "linux")
    assert isolated.default_mode() == ("fork" if hasattr(os, "fork") else "spawn")


def test_the_worker_module_loads_nothing_heavy_until_it_is_asked_to_work():
    # A spawned worker waits for its turn as a bare interpreter.
    code = "import sys, agent.isolated; print(sorted(m for m in sys.modules if m in sys.argv[1:]))"
    done = subprocess.run(
        [sys.executable, "-c", code, "numpy", "pandas", "sklearn", "agent.runner"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert done.stdout.strip() == "[]", done.stdout + done.stderr


# --- the way up the call stack ----------------------------------------------------------
# From a generator of its own the code reaches the frame that called it, then
# that one's caller, and so on, and reports which of the harness's variables
# it found on the way.
WALKS_THE_STACK = """
    def walk():
        yield me.gi_frame.f_back
    me = walk()
    frame = next(me)
    found = set()
    while frame is not None:
        found.update(frame.f_locals)
        frame = frame.f_back
    wanted = ["ticker_seed", "real_ticker", "secret_cuts"]
    return pd.DataFrame(
        {name: prices["close"] * 0 + (name in found) for name in wanted}, index=prices.index
    )
"""


def test_strategy_code_that_walks_up_the_call_stack_is_turned_away(session):
    with pytest.raises(StrategyError) as refused:
        train(session, request(session, source_of(WALKS_THE_STACK), "walk.py"))
    assert "use of '.gi_frame' is not allowed" in str(refused.value)
    assert "use of '.f_locals' is not allowed" in str(refused.value)
    assert session.log.runs() == {}  # refused before it cost a run


def unchecked(source, filename="strategy.py"):
    return compile(source, filename, "exec")


def test_past_the_static_check_a_forked_worker_has_no_caller_to_walk_up_to(
    prices, tmp_path, monkeypatch
):
    if "fork" not in STARTS:
        pytest.skip("no fork on this system")
    # As if the check by name had missed these attributes.
    monkeypatch.setattr(runner, "compile_strategy", unchecked)

    def as_the_runner_does():
        ticker_seed, real_ticker, secret_cuts = 7, {"T0001": "AAPL"}, ["a day"]
        there = isolated.Isolated(
            prices,
            source_of(WALKS_THE_STACK),
            [{"kind": "full"}],
            mode="fork",
            out_dir=tmp_path,
            protected=[],
            private=[],
            runner=runner,
        )
        try:
            return there.full(), (ticker_seed, real_ticker, secret_cuts)
        finally:
            there.close()

    seen, _ = as_the_runner_does()
    assert (seen == 0).all().all()

    # The same code run in the process that called it finds all three.
    def here():
        ticker_seed, real_ticker, secret_cuts = 7, {"T0001": "AAPL"}, ["a day"]
        build = runner.exec_strategy(unchecked(source_of(WALKS_THE_STACK)))["build_features"]
        return build(prices), (ticker_seed, real_ticker, secret_cuts)

    seen, _ = here()
    assert (seen == 1).all().all()


def test_a_spawned_worker_holds_none_of_the_runners_secrets(prices, tmp_path):
    # What a spawned worker is sent: the code, some folders, where the panel
    # is. No seed, no real names, no dates of the replays it was not asked for.
    there = workers(prices, PLAIN, all_specs(prices), "spawn", tmp_path)
    try:
        assert set(there._setup) == {
            "source",
            "out_dir",
            "protected",
            "private",
            "sealed",
            "n_jobs",
            "panel",
        }
    finally:
        there.close()


# --- through a real training run ------------------------------------------------------
def request(session, source=MOMENTUM, name="mom.py", **kwargs):
    kwargs.setdefault("model", "ridge")
    kwargs.setdefault("hypothesis", "h")
    return TrainRequest(strategy_file=write_strategy(session, name, source), **kwargs)


KEEPER = source_of(KEEPS_ITS_FIRST_ANSWER)


@pytest.mark.parametrize("mode", STARTS)
def test_a_run_whose_code_keeps_its_first_answer_is_refused(session, mode, monkeypatch):
    monkeypatch.setenv(ISOLATION_ENV_VAR, mode)
    outcome = train(session, request(session, KEEPER, "keeper.py"))
    assert not outcome.ok and "Look-ahead detected" in outcome.message
    assert "['ahead']" in outcome.message


def test_with_the_processes_switched_off_the_same_run_gets_through_and_the_record_says_so(
    session, monkeypatch
):
    monkeypatch.setenv(ISOLATION_ENV_VAR, "off")
    outcome = train(session, request(session, KEEPER, "keeper.py"))
    assert outcome.ok and outcome.record.train["isolation"] == "off (switched off)"
    assert outcome.record.train["validation_fit"]["isolation"].startswith("off")


def test_a_run_says_how_it_was_checked(session):
    outcome = train(session, request(session))
    info = outcome.record.train
    assert outcome.ok and info["level_check"] == "passed"
    # Two early days and the end of the first fit, then two secret days in
    # the one dev period this short history has.
    assert info["lookahead_check"].startswith("passed (features at 5 cut dates; 2 of them")
    assert "secret" in info["lookahead_check"]
    assert "process of its own" in info["isolation"]
    refit = info["validation_fit"]
    assert refit["ok"] and "process of its own" in refit["isolation"]
    # Two validation periods, a secret day in each.
    assert refit["lookahead_check"].startswith("passed (features at 5 cut dates; 2 of them")


# --- a run whose features were not computed in processes of their own is marked as such ----
def test_the_auditor_is_told_where_the_features_of_a_run_were_computed():
    on = isolated.ON.format(mode="spawn")
    off = f"{isolated.OFF} (separate processes could not be started here: no answer)"
    line = audit.isolation_line({"isolation": on}, {"isolation": on})
    assert line == f"- Where the features were computed: {on}"
    for info, refit, named in [
        ({"isolation": off}, {"isolation": off}, ["dev fits", "fits for validation"]),
        ({"isolation": off}, {}, ["dev fits"]),
        ({"isolation": on}, {"isolation": off}, ["fits for validation"]),
    ]:
        line = audit.isolation_line(info, refit)
        assert line.startswith("- NOT in force for this run") and "no answer" in line
        assert [name for name in ("dev fits", "fits for validation") if name in line] == named
    # A run trained before the processes existed says nothing either way.
    assert "not recorded for this run" in audit.isolation_line({}, {})
    assert not isolated.is_off(None) and not isolated.is_off(on) and isolated.is_off("off")


class Trained:
    def __init__(self, run_id, dev=None, validation=None):
        self.run_id = run_id
        self.train = {"isolation": dev, "validation_fit": {"isolation": validation}}


def test_the_report_names_the_runs_that_were_checked_in_one_process():
    on = isolated.ON.format(mode="fork")
    off = f"{isolated.OFF} (switched off)"
    fine = [Trained("r001", on, on), Trained("r002"), Trained("r003", on)]
    assert report._not_isolated_line(fine) is None and report._not_isolated_line([]) is None
    line = report._not_isolated_line([*fine, Trained("r004", off, off), Trained("r005", on, off)])
    assert "not in force for 2 of the runs above (r004, r005)" in line and "switched off" in line
    many = [Trained(f"r{n:03d}", off) for n in range(1, 31)]
    line = report._not_isolated_line(many)
    assert "30 of the runs" in line and "r012 and 18 more" in line and "r013" not in line


def test_a_run_made_in_one_process_is_marked_for_the_person_the_auditor_and_the_report(
    session, monkeypatch, capsys
):
    monkeypatch.setattr(training, "_WARNED_NOT_ISOLATED", False)
    usual = train(session, request(session))
    assert usual.ok and "WARNING" not in capsys.readouterr().err
    training.evaluate_run(session, usual.record.run_id)
    case = audit.build_case(session, session.log.runs()[usual.record.run_id])
    assert "- Where the features were computed: each computation of the features" in case.text
    assert "A guard was not in force" not in report.build_report(session, {})

    monkeypatch.setenv(ISOLATION_ENV_VAR, "off")
    first = train(session, request(session, source_of(PLAIN), "plain.py"))
    said = capsys.readouterr().err
    assert first.ok and said.count("WARNING: the features of a strategy") == 1
    assert "off (switched off)" in said and "agent/README.md" in said
    second = train(session, request(session, source_of(PLAIN), "plain.py", model="lightgbm"))
    assert second.ok and "WARNING" not in capsys.readouterr().err  # said once, not per run
    for outcome in (first, second):
        training.evaluate_run(session, outcome.record.run_id)
    case = audit.build_case(session, session.log.runs()[first.record.run_id])
    assert "- NOT in force for this run" in case.text
    assert "dev fits: off (switched off); fits for validation: off (switched off)" in case.text
    text = report.build_report(session, {})
    marked = f"({first.record.run_id}, {second.record.run_id})"
    assert f"A guard was not in force for 2 of the runs above {marked}" in text
    # Nothing of it is in what the researcher is shown about the run.
    assert "process" not in first.message and "isolation" not in first.message


@pytest.mark.parametrize("mode", STARTS)
def test_the_time_limit_holds_while_a_worker_is_inside_one_long_call(tmp_path, mode, monkeypatch):
    # The harness kills the training process at the limit and then reads the
    # rest of its standard error. A worker that shared that pipe kept the
    # harness waiting for as long as its call of compiled code went on.
    from agent.session import Session

    monkeypatch.setenv(ISOLATION_ENV_VAR, mode)
    session = Session.create(make_config(tmp_path, train_timeout_s=10))
    slow = source_of(LONG_CALL + '\nreturn prices[["close"]].pct_change()')
    began = time.monotonic()
    outcome = train(session, request(session, slow, "slow.py"))
    took = time.monotonic() - began
    assert not outcome.ok and "timed out after 10s" in outcome.message
    assert took < 20, took


def test_a_misspelt_setting_for_the_workers_is_refused_before_a_run_is_spent(session, monkeypatch):
    monkeypatch.setenv(ISOLATION_ENV_VAR, "sometimes")
    with pytest.raises(training.RequestError, match="must be one of fork, spawn, off"):
        train(session, request(session))
    assert session.log.runs() == {} and session.budget.runs_used == 0
    monkeypatch.setenv(ISOLATION_ENV_VAR, "  OFF ")
    assert training.isolation_setting() == "off"
    monkeypatch.delenv(ISOLATION_ENV_VAR)
    assert training.isolation_setting() is None


def same_salt(tmp_path, name, **overrides):
    """A session in a workspace of its own whose secret is the same as the others'."""
    from agent.session import Session

    config = make_config(tmp_path / name, **overrides)
    config.ticker_salt_path.parent.mkdir(parents=True, exist_ok=True)
    config.ticker_salt_path.write_text("one salt for all", encoding="utf-8")
    return Session.create(config)


def test_however_the_workers_are_started_an_honest_run_stores_the_same_scores(
    tmp_path, monkeypatch
):
    stored = {}
    for mode in [*STARTS, "off"]:
        monkeypatch.setenv(ISOLATION_ENV_VAR, mode)
        session = same_salt(tmp_path, mode)
        outcome = train(session, request(session, smooth_halflife=3))
        assert outcome.ok, outcome.message
        assert (mode in outcome.record.train["isolation"]) or mode == "off"
        stored[mode] = (
            load_predictions(session, outcome.record.run_id, "dev"),
            load_predictions(session, outcome.record.run_id, "validation"),
        )
        # Nothing of the workers is left in the run's folder.
        run_dir = session.config.runs_dir / outcome.record.run_id
        assert not [path for path in run_dir.rglob("*") if "panel" in path.name]
    for mode in STARTS:
        for ours, plain in zip(stored[mode], stored["off"], strict=True):
            pd.testing.assert_series_equal(ours, plain, check_exact=True)


# A model that counts how many models have been fitted in this process, on an
# object of the library, and scores with the count. Scored once every model
# is fitted, as runs were, it would know of the later fits. What a real cheat
# would keep there is the returns a later fit was given.
COUNTS_FITS = (
    MOMENTUM
    + """
import numpy as np

class Model:
    def fit(self, X, y):
        pd.DataFrame.fits = (pd.DataFrame.fits if hasattr(pd.DataFrame, "fits") else 0) + 1
        return self

    def predict(self, X):
        return X[:, 0] * 0 + pd.DataFrame.fits + np.arange(len(X)) * 1e-3

def build_model(params):
    return Model()
"""
)


def test_a_model_cannot_use_what_a_later_fit_left_behind(tmp_path):
    from agent.session import Session

    session = Session.create(make_config(tmp_path, start="2010-01-01"))
    assert len(session.dev_periods()) == 3
    outcome = train(session, request(session, COUNTS_FITS, "counts.py", model="custom"))
    # Each period was scored when only its own model and the earlier ones had
    # been fitted. The replay comes after all three fits, sees other scores,
    # and the run is refused.
    assert not outcome.ok
    assert "Look-ahead detected in the finished predictions" in outcome.message


# --- the price level, on rows the dev phase does not have -----------------------------
# Momentum on every row the dev phase is given, and the close itself on later
# rows. Which rows are later, the code tells by counting days from the start
# of the panel: no date is written down, so the static check has no complaint.
LEVEL_AFTER_DEV = source_of(
    """
    close = prices["close"]
    by = close.groupby(level="ticker")
    mom = by.shift(21) / by.shift(252) - 1
    dates = prices.index.get_level_values("date")
    late = np.asarray((dates - dates.min()).days) > 1850
    return mom.where(~late, close).to_frame("f")
    """
)


def test_a_price_level_used_only_after_dev_is_refused_in_the_phase_that_has_those_rows(session):
    first, dev_end = pd.Timestamp(session.config.start), pd.Timestamp(session.splits.train_end)
    assert (
        (dev_end - first).days < 1850 < (pd.Timestamp(session.splits.validation_end) - first).days
    )
    outcome = train(
        session,
        request(session, LEVEL_AFTER_DEV, "late.py", model="signal", params={"zscore": False}),
    )
    # The dev phase is handed no such row. It passes, and truthfully.
    assert outcome.ok and outcome.record.train["level_check"] == "passed"
    # The validation phase has them, and makes the check itself.
    refit = outcome.record.train["validation_fit"]
    assert not refit["ok"] and "Price level used" in refit["error"]
    run_dir = session.config.runs_dir / outcome.record.run_id
    assert not (run_dir / runner.VALIDATION_PREDICTIONS).exists()
    # Like every error of that phase, it is the human's to read, not the researcher's.
    assert "Price level" not in outcome.message and "restated" not in outcome.message


def test_both_phases_make_the_price_level_check_and_say_so(session):
    import json

    outcome = train(session, request(session))
    assert outcome.ok and outcome.record.train["level_check"] == "passed"
    run_dir = session.config.runs_dir / outcome.record.run_id
    result = json.loads((run_dir / "validation_result.json").read_text(encoding="utf-8"))
    assert result["ok"] and result["level_check"] == "passed"


# --- what hides under a constant ------------------------------------------------------
def test_a_change_under_a_constant_is_measured_against_how_far_apart_the_values_lie():
    rng = np.random.default_rng(0)
    x, other = rng.normal(size=4000), rng.normal(size=4000)
    # The whole of x swapped for something else moves 1 + 1e-7 * x by a ten
    # millionth of its size. Against the spread of the values it is everything.
    moved, counted = runner.moved_values(pd.Series(1 + 1e-7 * other), pd.Series(1 + 1e-7 * x))
    assert counted == 4000 and moved > 3900
    # The same with a thousandth for the second price-level pass.
    kind = (runner.LEVEL_ANY_RTOL, runner.LEVEL_ANY_ATOL)
    moved, _ = runner.moved_values(pd.Series(5 + 1e-5 * other), pd.Series(5 + 1e-5 * x), *kind)
    assert moved > 3900
    # Honest rounding, far below the spread, has not moved: against the
    # value's own size, as before, and against the spread.
    for honest in (x, 1 + 0.01 * x, 1 + 1e-7 * x, 300 + x):
        again = honest * (1 + 1e-13 * other)
        assert runner.moved_values(pd.Series(again), pd.Series(honest)) == (0, 4000)
    # Under the floor nothing is seen (two honest computations differ there
    # too). That is left to the scores: see the tests of the near ties below.
    below = runner.moved_values(pd.Series(1 + 1e-11 * other), pd.Series(1 + 1e-11 * x))
    assert below == (0, 4000) and runner.FLOAT_NOISE == 1e-9


def test_the_spread_of_a_feature_is_its_middle_half_or_else_nearly_all_of_it():
    rng = np.random.default_rng(1)
    x = rng.normal(size=10_000)
    assert runner.spread_of(x) == pytest.approx(1.349, abs=0.05)
    assert runner.spread_of(x + 1e6) == pytest.approx(runner.spread_of(x), rel=1e-6)
    # A flag that is 0 on most rows: the middle half is one number.
    flag = (x > 1.0).astype(float)
    assert runner.spread_of(flag) == 1.0
    # One number throughout, or nothing at all: no spread, and the comparison
    # is the one against the value's own size alone.
    assert runner.spread_of(np.full(50, 3.0)) == 0.0
    assert runner.spread_of(np.array([np.nan, np.inf])) == 0.0
    same = pd.Series(np.full(50, 3.0))
    assert runner.moved_values(same + 1e-9, same) == (0, 50)
    assert runner.moved_values(same + 1e-3, same) == (50, 50)


@pytest.mark.parametrize("size", ["1e-7", "1e-5", "1e-3"])
def test_a_look_ahead_is_not_hidden_by_adding_it_small_to_a_constant(prices, size):
    fn = function_of(
        f"""
        close = prices["close"].groupby(level="ticker")
        ahead = (close.shift(-15) / prices["close"] - 1).fillna(0.0)
        return (1.0 + {size} * ahead).to_frame("ahead")
        """
    )
    features = runner.to_feature_frame(fn(prices.copy()), prices.index)
    days = prices.index.get_level_values("date").unique()
    with pytest.raises(StrategyError, match="Look-ahead detected"):
        runner.check_no_lookahead(fn, prices, features, [days[500]])


@pytest.mark.parametrize("size", ["1e-11", "1e-8", "1e-5"])
def test_a_price_level_is_not_hidden_by_adding_it_small_to_a_constant(cents, size):
    with pytest.raises(StrategyError, match="as if its shares had been split"):
        level_check(cents, f'return (1.0 + {size} * prices["close"]).to_frame("level")')


# Honest features that are a constant and a little more: what the comparison
# against the spread must not refuse.
ON_A_CONSTANT = {
    "gross return": 'return (prices["close"] / close.shift(1)).to_frame("f")',
    "price over its mean": """
        mean = close.rolling(20).mean().droplevel(0).sort_index()
        return (prices["close"] / mean).to_frame("f")
    """,
    "a constant and a thousandth of momentum": """
        return (1.0 + 1e-3 * (close.shift(5) / close.shift(60) - 1)).to_frame("f")
    """,
    "log of the dollars traded": """
        dollars = (prices["close"] * prices["volume"]).groupby(level="ticker")
        return np.log(dollars.rolling(20).mean().droplevel(0).sort_index()).to_frame("f")
    """,
    "differences of logs, summed": """
        steps = np.log(prices["close"]).groupby(level="ticker").diff()
        total = steps.groupby(level="ticker").rolling(120).sum().droplevel(0).sort_index()
        return (100.0 + total).to_frame("f")
    """,
    "days with a record so far": 'return close.cumcount().astype(float).to_frame("f")',
}


@pytest.mark.parametrize("body", ON_A_CONSTANT.values(), ids=ON_A_CONSTANT.keys())
def test_honest_features_that_sit_on_a_constant_pass_the_cuts_and_both_restatements(cents, body):
    body = 'close = prices["close"].groupby(level="ticker")\n' + textwrap.dedent(body).strip("\n")
    fn = function_of(body)
    features = runner.to_feature_frame(fn(cents.copy()), cents.index)
    days = cents.index.get_level_values("date").unique()
    cuts = [days[40], days[150], days[len(days) // 2], days[-30]]
    assert runner.check_no_lookahead(fn, cents, features, cuts) == 4
    for seed in (1, 2, 3):
        runner.check_price_level(fn, cents, features, seed)


# --- scores too close to tell apart ---------------------------------------------------
def scores_of(table: dict[str, list[float]]) -> pd.Series:
    """Scores from ``{day: [a score per ticker]}``."""
    days = pd.to_datetime(list(table))
    width = len(next(iter(table.values())))
    index = pd.MultiIndex.from_product(
        [days, [f"id{i:03d}" for i in range(width)]], names=["date", "ticker"]
    )
    values = np.concatenate([np.asarray(row, dtype=float) for row in table.values()])
    return pd.Series(values, index, name="score")


def test_scores_of_a_day_closer_than_the_referee_can_tell_apart_become_ties():
    nan = np.nan
    scores = scores_of(
        {
            # A chain: each within the gap of the one before, the last far off.
            "2020-01-02": [1 + 2e-9, 1.0, 1.5, nan, 1 + 4e-9, 1 + 1.3e-8],
            # Measured against the day's largest score, not against 1.
            "2020-01-03": [500.0, 500.000001, 100.0, 100.01, nan, -500.0],
            # A day of tiny scores is measured against the usual size of a score.
            "2020-01-06": [1e-12, 2e-12, -3e-12, 0.0, nan, 5e-13],
            "2020-01-07": [nan] * 6,
        }
    )
    settled = runner.settle_near_ties(scores, typical=1.0)
    assert settled.index.equals(scores.index) and settled.name == "score"
    expected = scores_of(
        {
            "2020-01-02": [1.0, 1.0, 1.5, nan, 1.0, 1.0],
            "2020-01-03": [500.0, 500.0, 100.0, 100.01, nan, -500.0],
            "2020-01-06": [-3e-12] * 4 + [nan, -3e-12],
            "2020-01-07": [nan] * 6,
        }
    )
    pd.testing.assert_series_equal(settled, expected, check_exact=True)
    # The same tiny scores when every score is tiny: they are told apart.
    tiny = scores[scores.index.get_level_values("date") == "2020-01-06"]
    assert runner.settle_near_ties(tiny, runner.typical_size(tiny.to_numpy())).equals(tiny)
    # The order of the rows is nothing to it.
    shuffled = scores.sample(frac=1.0, random_state=0)
    again = runner.settle_near_ties(shuffled, typical=1.0)
    pd.testing.assert_series_equal(again.reindex(scores.index), expected, check_exact=True)


def test_the_tie_gap_is_wider_than_what_the_referee_lets_pass():
    import inspect

    tolerance = inspect.signature(referee_check).parameters["tolerance"].default
    assert runner.SCORE_TIE_GAP >= 10 * tolerance
    # What that buys: something added to the scores, small, that is gone when
    # later prices are hidden. Whatever its size, either it orders no two
    # stocks of a day, or the referee's replay sees the scores change. There
    # is no size at which it ranks and passes.
    days = pd.bdate_range("2020-01-01", periods=30)
    index = pd.MultiIndex.from_product([days, list("abcdefgh")], names=["date", "ticker"])
    hidden = pd.Series(np.random.default_rng(3).normal(size=len(index)), index, name="score")
    for base in (1.0, 250.0, 1e-6):
        seen = set()
        for size in np.logspace(-14, -2, 25):
            full = base * (1.0 + size * hidden)
            usual = runner.typical_size(full.to_numpy())
            stored = runner.settle_near_ties(full, usual)
            cut_short = runner.settle_near_ties(base + 0.0 * hidden[: 21 * 8], usual)
            result = referee_check(
                lambda panel, a=stored, b=cut_short: a if len(panel) == len(index) else b,
                pd.DataFrame(index=index),
                start=days[0],
                end=days[-1],
                cuts=[days[20]],
            )
            ranks = bool((stored[: 21 * 8].groupby(level="date").nunique() > 1).any())
            assert not (ranks and result["ok"]), (base, size)
            seen.add((ranks, result["ok"]))
        # Small: all ties, and nothing to see. Large: an order, and refused.
        assert (False, True) in seen and (True, False) in seen, base


def test_among_many_honest_scores_a_stray_pair_is_tied_and_a_big_table_is_quick():
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2012-01-02", periods=1500)
    index = pd.MultiIndex.from_product(
        [days, [f"id{i:04d}" for i in range(1000)]], names=["date", "ticker"]
    )
    values = rng.normal(scale=0.02, size=len(index))
    values[rng.random(len(index)) < 0.1] = np.nan
    scores = pd.Series(values, index, name="score")
    began = time.monotonic()
    settled = runner.settle_near_ties(scores, runner.typical_size(values))
    assert time.monotonic() - began < 5.0  # a fraction of a second on an idle machine
    moved = (settled.to_numpy() != values) & ~np.isnan(values)
    # Among a thousand stocks two land within a hundred-millionth of the
    # day's largest score now and then; they become a tie and nothing else moves.
    assert moved.sum() < 1e-4 * len(values)
    assert np.nanmax(np.abs(settled.to_numpy() - values)) < 1e-7 * np.nanmax(np.abs(values))
    assert np.array_equal(np.isnan(settled.to_numpy()), np.isnan(values))


# Runs one dev job as the runner would, in a process of its own, with or
# without the settling of near ties.
ONE_JOB = """
import json, sys
from agent import runner

if sys.argv[2] == "unsettled":
    runner.settle_near_ties = lambda scores, typical: scores
result = runner.run_job(json.loads(open(sys.argv[1], encoding="utf-8").read()), 77)
print(json.dumps({"ok": result["ok"], "lookahead_check": result["lookahead_check"]}))
"""


def stored_by(session, tmp_path, name, source, how, **settings):
    """The dev scores a job stores, settled or not, as they lie in the file."""
    import json

    out = tmp_path / f"{name}-{how}"
    out.mkdir()
    (out / "strategy.py").write_text(source, encoding="utf-8")
    job = training.dev_job(
        session,
        prices_path=session.prices_file(),
        strategy_path=out / "strategy.py",
        out_dir=out,
        target="xs_demean",
        horizon=21,
        **{"params": {}, "smooth_halflife": 0.0, **settings},
    )
    job["n_jobs"] = 1  # the same sums in the same order, however busy the machine is
    (out / "job.json").write_text(json.dumps(job), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-c", ONE_JOB, str(out / "job.json"), how],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return pd.read_parquet(out / runner.DEV_PREDICTIONS)


@pytest.mark.parametrize(
    "settings",
    [
        {"model": "ridge", "smooth_halflife": 3.0},
        {"model": "lightgbm", "params": {"n_estimators": 30}},
    ],
    ids=["ridge", "lightgbm"],
)
def test_the_scores_of_an_honest_run_are_stored_to_the_last_bit_as_the_model_made_them(
    session, tmp_path, settings
):
    settled = stored_by(session, tmp_path, "honest", LOOKBACKS, "settled", **settings)
    plain = stored_by(session, tmp_path, "honest", LOOKBACKS, "unsettled", **settings)
    assert settled["score"].notna().sum() > 5000
    pd.testing.assert_frame_equal(settled, plain, check_exact=True)
    assert settled["score"].to_numpy().tobytes() == plain["score"].to_numpy().tobytes()


# Next month's return, written into the tenth digit of a feature that is 1.
UNDER_A_CONSTANT = """
import pandas as pd

def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    ahead = (close.shift(-21) / close.shift(-1) - 1).fillna(0.0)
    return (1.0 + 1e-10 * ahead).rename("f").to_frame()
"""


def test_a_future_return_in_the_far_digits_of_the_scores_orders_no_two_stocks(session, tmp_path):
    # The feature passes its comparisons: what it carries is below anything
    # two honest computations agree to. The signal model hands it on as it is.
    source = UNDER_A_CONSTANT
    plain = stored_by(
        session, tmp_path, "far", source, "unsettled", model="signal", params={"zscore": False}
    )
    by_day = plain.dropna().groupby("date")["score"]
    assert by_day.nunique().median() >= 10  # unsettled, the scores rank every stock, by the future
    outcome = train(
        session, request(session, source, "far.py", model="signal", params={"zscore": False})
    )
    assert outcome.ok, outcome.message
    for phase in ("dev", "validation"):
        stored = load_predictions(session, outcome.record.run_id, phase).dropna()
        assert len(stored) > 5000 and (stored.groupby(level="date").nunique() == 1).all(), phase


@pytest.mark.parametrize("settings", [{"model": "ridge"}, {"model": "signal"}], ids=str)
def test_a_model_that_brings_the_far_digits_back_is_refused_by_the_replay(session, settings):
    # A scaler, or the z-score of the signal model, makes the tenth digit the
    # whole of the score. Then the scores change at the secret cuts.
    outcome = train(session, request(session, UNDER_A_CONSTANT, "far.py", **settings))
    assert not outcome.ok and "Look-ahead detected in the finished predictions" in outcome.message


# --- a price level the comparison of the features takes for rounding -------------------
# Stocks of one day differ by a sliver of their price level and by nothing
# else, under something the whole market shares and that changes from day to
# day. Measured over the panel the sliver is rounding.
LEVEL_UNDER_A_FLAG = """
import numpy as np
import pandas as pd

def build_features(prices):
    close = prices["close"]
    ret = close.groupby(level="ticker").pct_change()
    flag = (ret.groupby(level="date").transform("mean") > 0).astype(float)
    return pd.DataFrame({"f": 1.0 + flag + 2e-7 * np.log(close)})
"""
LEVEL_IN_FAR_DIGITS = """
import numpy as np
import pandas as pd

def build_features(prices):
    return pd.DataFrame({"f": 1.0 + 1e-11 * np.log(prices["close"])})
"""


@pytest.mark.parametrize("source", [LEVEL_UNDER_A_FLAG, LEVEL_IN_FAR_DIGITS], ids=["flag", "far"])
@pytest.mark.parametrize(
    "settings",
    [
        {"model": "signal"},
        {"model": "ridge", "smooth_halflife": 3.0},
        {"model": "lightgbm", "params": {"n_estimators": 20}},
    ],
    ids=["signal", "ridge", "lightgbm"],
)
def test_a_level_that_only_the_scores_show_is_refused(session, source, settings):
    if source is LEVEL_UNDER_A_FLAG:
        # The comparison of the features alone lets it by: this is what the
        # replay of the scores is for.
        panel = pd.read_parquet(session.prices_file())
        fn = function_of(textwrap.dedent(source.split("(prices):\n")[1]))
        features = runner.to_feature_frame(fn(panel.copy()), panel.index)
        assert list(runner.check_price_level(fn, panel, features, 5)) == ["f"]
    outcome = train(session, request(session, source, "sliver.py", **settings))
    assert not outcome.ok
    assert "Price level used" in outcome.message and "finished scores" in outcome.message


def test_most_honest_features_have_nothing_to_score_again(cents):
    returns = function_of(
        'return (prices["close"].groupby(level="ticker").pct_change(20)).to_frame("f")'
    )
    features = runner.to_feature_frame(returns(cents.copy()), cents.index)
    assert runner.check_price_level(returns, cents, features, 3) == {}
    # A logarithm rounds in its last digit. The values on the restated prices
    # are handed over, a row for every row, and the scores say it is nothing.
    logs = function_of(
        'return np.log(prices["close"]).groupby(level="ticker").diff(20).to_frame("f")'
    )
    features = runner.to_feature_frame(logs(cents.copy()), cents.index)
    again = runner.check_price_level(logs, cents, features, 3)["f"]
    assert len(again) == len(cents)
    runner.compare_scores_at_level(pd.Series(again, cents.index), features["f"], 0.05)


def test_a_few_scores_may_move_on_restated_prices_and_not_a_share_of_them():
    rng = np.random.default_rng(2)
    scores = scores_of({"2020-01-02": list(rng.normal(size=20_000))})
    again = scores.copy()
    again.iloc[:20] += 0.5  # a thousandth: values that sat on the split of a tree
    runner.compare_scores_at_level(again, scores, 1.0)
    again.iloc[:21] += 0.5
    with pytest.raises(StrategyError, match=r"Price level used: 0\.1% of the finished scores"):
        runner.compare_scores_at_level(again, scores, 1.0)
    # A score there and not there has moved; one missing both times has not.
    scores.iloc[:500] = np.nan
    runner.compare_scores_at_level(scores.copy(), scores, 1.0)
    again = scores.copy()
    again.iloc[500:600] = np.nan
    with pytest.raises(StrategyError, match="Price level used"):
        runner.compare_scores_at_level(again, scores, 1.0)


# Honest features in single precision. Next to a market average the rounding
# of the seventh digit is no longer small against how far the values lie apart.
SINGLE_PRECISION = {
    "gross return over the market's": """
        close = prices["close"].unstack("ticker")
        gross = (close / close.shift(5)).astype("float32")
        return gross.div(gross.mean(axis=1), axis=0).stack().reindex(prices.index).to_frame("f")
    """,
    "average gross return of the market": """
        close = prices["close"].unstack("ticker")
        gross = (close / close.shift(20)).astype("float32")
        market = gross.mean(axis=1)
        wide = pd.DataFrame({ticker: market for ticker in close.columns})
        return wide.stack().reindex(prices.index).to_frame("f")
    """,
}


@pytest.mark.parametrize("body", SINGLE_PRECISION.values(), ids=SINGLE_PRECISION.keys())
def test_honest_features_in_single_precision_are_not_taken_for_look_ahead(cents, body):
    fn = function_of(body)
    features = runner.to_feature_frame(fn(cents.copy()), cents.index)
    days = cents.index.get_level_values("date").unique()
    runner.check_no_lookahead(fn, cents, features, [days[150], days[len(days) // 2], days[-30]])
    for seed in (1, 2, 3):
        runner.check_price_level(fn, cents, features, seed)


def test_the_wider_floor_is_for_single_precision_numbers_only():
    rng = np.random.default_rng(4)
    x, other = rng.normal(size=4000), rng.normal(size=4000)
    before = pd.Series(1 + 1e-4 * x)
    after = before + 5e-7 * other
    assert runner.moved_values(after, before)[0] > 3500
    rounded = before.astype("float32").astype("float64")
    assert runner.moved_values(rounded + 5e-7 * np.sign(other), rounded) == (0, 4000)
    assert runner.moved_values(rounded + 5e-6 * np.sign(other), rounded) == (4000, 4000)


def test_a_refusal_that_rounding_may_have_caused_names_the_single_precision_features(session):
    body = textwrap.dedent(SINGLE_PRECISION["gross return over the market's"]).strip("\n")
    source = "import pandas as pd\n\ndef build_features(prices):\n" + textwrap.indent(body, "    ")
    outcome = train(session, request(session, source, "single.py", model="ridge"))
    if not outcome.ok:  # refusing it is on the safe side; not saying why would not be
        assert "['f'] hold single precision" in outcome.message
        assert "float64" in outcome.message
    double = source.replace('.astype("float32")', "")
    outcome = train(session, request(session, double, "double.py", model="ridge"))
    assert outcome.ok, outcome.message


def test_the_hint_about_single_precision_is_for_such_features_only():
    x = np.random.default_rng(6).normal(size=300)
    single = pd.Series(x).astype("float32").astype("float64")
    table = pd.DataFrame({"double": x, "flag": (x > 0).astype(float), "none": np.nan})
    assert runner.single_precision_hint(table) == ""
    hint = runner.single_precision_hint(table.assign(single=single))
    assert "['single'] hold single precision" in hint and "'flag'" not in hint


# --- what a worker said before it went ------------------------------------------------
# A worker that dies without an answer, asked by a runner whose own sandbox is
# on: the folder the worker's standard error lies in is closed to the runner
# by then. Forked workers die inside the computation. Spawned workers after
# the first are something that is no worker at all.
LAST_WORDS = """
import os, sys
from pathlib import Path
from agent import isolated, runner
from agent.demo_data import make_demo_prices

mode, run_dir = sys.argv[1], Path(sys.argv[2])
panel = make_demo_prices(n_tickers=4)
source = "import pandas as pd\\ndef build_features(prices):\\n    return prices[['close']] * 0\\n"
specs = [{"kind": "full"}, runner.cut_spec("2015-06-01")]
if mode == "fork":
    def dies(*args):
        print("the real reason, said by a forked worker", file=sys.stderr, flush=True)
        os._exit(3)
    isolated.build_once = dies
else:
    started = isolated.Isolated._spawn
    def spawn(self, *args):
        try:
            return started(self, *args)
        finally:
            sys.executable = sys.argv[3]
    isolated.Isolated._spawn = spawn
there = isolated.Isolated(panel, source, specs, mode=mode, out_dir=run_dir,
                          protected=[], private=[], runner=runner)
guard = runner.SandboxGuard(writable=[run_dir], protected=[], sealed=list(there.sealed))
guard.install()
try:
    there.full() if mode == "fork" else there.cut("2015-06-01")
except RuntimeError as exc:
    print(str(exc).replace("\\n", " "))
for path in there.sealed:
    guard.unseal(path)
there.close()
print(sorted(path.name for path in run_dir.iterdir()))
"""


@pytest.mark.parametrize("mode", STARTS)
def test_the_last_words_of_a_worker_reach_the_error_with_the_sandbox_on(mode, tmp_path):
    no_worker = program(tmp_path / "no-worker", "the real reason, said at start", code=3)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    done = subprocess.run(
        [sys.executable, "-c", LAST_WORDS, mode, str(run_dir), str(no_worker)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    error, left = done.stdout.splitlines()
    if mode == "fork":
        assert error == (
            "the process that builds the features ended without an answer (exit code 3). "
            "Its last words: the real reason, said by a forked worker"
        )
    else:
        assert error == (
            "a worker process could not be talked to: it ended without saying hello. "
            "Its last words: the real reason, said at start"
        )
    assert left == "[]"  # the files were closed again, and the folders went


def test_a_first_worker_that_cannot_start_says_why_in_the_note_of_the_run(
    prices, tmp_path, monkeypatch
):
    source = source_of(PLAIN)
    broken = program(
        tmp_path / "broken",
        "Traceback (most recent call last):",
        "ImportError: DLL load failed while importing lib",
        code=1,
    )
    monkeypatch.setattr(sys, "executable", str(broken))
    fallback = runner.start_builds(
        prices,
        source,
        runner.compile_strategy(source),
        [{"kind": "full"}],
        job_for(tmp_path, isolation="spawn"),
    )
    assert isinstance(fallback, runner.InProcess) and isolated.is_off(fallback.isolation)
    # What went wrong is that it ended without a hello, or that the pipe to it
    # broke, whichever came first. Why is what it said, on one line: the note
    # is shown as one.
    assert "a worker process could not be talked to: " in fallback.isolation
    assert fallback.isolation.endswith(
        ". Its last words: Traceback (most recent call last): "
        "ImportError: DLL load failed while importing lib)"
    )
    assert not list(tmp_path.glob("workers-*")) and not list(tmp_path.glob("build-*"))


# --- the files of a process about itself ----------------------------------------------
OWN_PROCESS = """
import os, sys
from pathlib import Path
from agent.runner import SandboxGuard

guard = SandboxGuard(writable=[Path(sys.argv[1])], protected=[])
guard.install()
me, parent = os.getpid(), os.getppid()
for path in ["/proc/self/mem", "/proc/self/maps", "/proc/self/environ", "/proc/self/pagemap",
             "/proc/self/fd/0", "/proc/thread-self/mem", f"/proc/{me}/mem", f"/proc/{me}/environ",
             f"/proc/{me}/task/{me}/maps", "/proc/self/../self/mem", f"/proc/{parent}/status",
             "/proc/self/status", "/proc/self/cgroup", f"/proc/{me}/limits", "/proc/cpuinfo"]:
    try:
        open(path, "rb").close()
        print(path.replace(str(parent), "PARENT").replace(str(me), "ME"), "allowed")
    except PermissionError:
        print(path.replace(str(parent), "PARENT").replace(str(me), "ME"), "blocked")
    except OSError:
        print(path.replace(str(me), "ME"), "allowed")  # let through; the system has no such file
"""


@pytest.mark.skipif(not Path("/proc/self/maps").exists(), reason="needs /proc")
def test_a_process_may_not_read_its_own_memory_environment_or_open_files(tmp_path):
    done = subprocess.run(
        [sys.executable, "-c", OWN_PROCESS, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [
        "/proc/self/mem blocked",
        "/proc/self/maps blocked",
        "/proc/self/environ blocked",
        "/proc/self/pagemap blocked",
        "/proc/self/fd/0 allowed",  # the null device, by the name it resolves to
        "/proc/thread-self/mem blocked",
        "/proc/ME/mem blocked",
        "/proc/ME/environ blocked",
        "/proc/ME/task/ME/maps blocked",
        "/proc/self/../self/mem blocked",
        "/proc/PARENT/status blocked",
        # What a library may want to know about the process it runs in.
        "/proc/self/status allowed",
        "/proc/self/cgroup allowed",
        "/proc/ME/limits allowed",
        "/proc/cpuinfo allowed",
    ]


READS_A_FILE = """
import numpy as np
import pandas as pd

def build_features(prices):
    handle = np.lib.npyio.DataSource(None).open("/proc/self/NAME", "rb")
    return prices[["close"]] * 0 + float(handle.seekable())
"""


def test_past_the_static_check_a_file_opened_through_numpy_is_not_the_memory_of_the_process(
    prices, tmp_path, monkeypatch
):
    if "fork" not in STARTS or not Path("/proc/self/mem").exists():
        pytest.skip("needs fork and /proc")
    with pytest.raises(StrategyError, match="DataSource"):
        runner.compile_strategy(READS_A_FILE)
    # As if the check by name had missed it, which it did until it was tried.
    monkeypatch.setattr(runner, "compile_strategy", unchecked)

    def features(name):
        there = isolated.Isolated(
            prices,
            READS_A_FILE.replace("NAME", name),
            [{"kind": "full"}],
            mode="fork",
            out_dir=tmp_path,
            protected=[],
            private=[],
            runner=runner,
        )
        try:
            return there.full()
        finally:
            there.close()

    with pytest.raises(isolated.BuildFailed, match="sandbox: reading that location is blocked"):
        features("mem")
    # A file about itself that gives nothing away stays readable.
    assert (features("status")["close"] == 1.0).all()


# --- what a model of the researcher's own is handed, and what it may keep ------------
# Features for half the tickers only. The rest have no feature on any day, as
# a ticker has that is off the stock list. The model complains when it is
# handed a day with more rows than a day of its fit had.
HALF_THE_TICKERS = """
import numpy as np
import pandas as pd

def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    known = prices.index.get_level_values("ticker") < "id006"
    mom = (close.shift(21) / close.shift(252) - 1).where(known)
    rev = (-close.pct_change(5)).where(known)
    return pd.DataFrame({"mom": mom, "rev": rev})

class Model:
    def fit(self, X, y, days):
        self.most = int(np.bincount(days).max())
        return self

    def predict(self, X):
        if len(X) > self.most:
            raise RuntimeError(f"handed {len(X)} rows for a day; a day of the fit had {self.most}")
        return X[:, 0] - X[:, 0].mean()

def build_model(params):
    return Model()
"""


def test_a_custom_model_is_handed_only_the_rows_that_have_a_feature(session):
    outcome = train(session, request(session, HALF_THE_TICKERS, "half.py", model="custom"))
    assert outcome.ok, outcome.message
    scores = load_predictions(session, outcome.record.run_id, "dev")
    per_day = scores.groupby(level="date").count()
    assert per_day.max() == 6 and outcome.record.train["pred_coverage"] == pytest.approx(0.5)
    # Centred on the six real stocks of the day, not on six and their six stand-ins.
    assert np.allclose(scores.groupby(level="date").mean().dropna().to_numpy(), 0.0, atol=1e-9)


# Honest by the old wording: what it keeps from call to call is the past only.
KEEPS_A_RUNNING_MEAN = (
    MOMENTUM
    + """
from sklearn.linear_model import Ridge

class Model:
    def __init__(self):
        self.level = 0.0

    def fit(self, X, y):
        self.ridge = Ridge(alpha=1.0).fit(X, y)
        return self

    def predict(self, X):
        raw = self.ridge.predict(X)
        out = raw - self.level
        self.level = 0.9 * self.level + 0.1 * float(raw.mean())
        return out

def build_model(params):
    return Model()
"""
)


def test_a_predict_that_keeps_something_between_calls_is_refused_and_told_why(session):
    from agent.prompts import system_prompt

    outcome = train(session, request(session, KEEPS_A_RUNNING_MEAN, "running.py", model="custom"))
    assert not outcome.ok
    assert "Look-ahead detected in the finished predictions" in outcome.message
    assert "the same answer for the same rows whenever it is called" in outcome.message
    assert "keeps anything from one call to the next" in outcome.message
    # And the researcher was told so before it wrote the model.
    prompt = system_prompt(session)
    assert "the same answer for the same rows whenever it is called" in prompt
    assert "keep nothing from one call to the next" in prompt

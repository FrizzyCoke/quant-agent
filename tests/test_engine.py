"""The referee's arithmetic, checked against numbers worked out by hand.

Reminder of the timeline: a prediction dated day i is traded at the close of
day i+1 and earns the close-to-close return of day i+2.
"""

from __future__ import annotations

import math
import statistics

import numpy as np
import pandas as pd
import pytest

from referee.engine import (
    long_short_weights,
    performance,
    rank_ic,
    score_predictions,
    score_with_daily_returns,
    to_wide,
)


def table(columns: dict, start="2021-03-01") -> pd.DataFrame:
    """A small date x ticker table on consecutive business days."""
    n = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=pd.bdate_range(start, periods=n), dtype="float64")


# --- buy and hold, by hand ------------------------------------------------------
def test_buy_and_hold_matches_hand_calculation():
    close = table({"A": [100, 110, 99, 108.9, 120, 114, 114, 125.4]})
    weights = table({"A": [1.0] * 8})

    result = score_predictions(weights, close, close.index[0], mode="weights", cost_bps=10)

    # Days 0..5 can be scored (days 6 and 7 have no day i+2 yet).
    # Return earned by day i's prediction = close[i+2] / close[i+1] - 1:
    #   99/110-1, 108.9/99-1, 120/108.9-1, 114/120-1, 114/114-1, 125.4/114-1
    gross = [-0.10, 0.10, 120 / 108.9 - 1, -0.05, 0.0, 0.10]
    # Costs: buying the whole portfolio on the first day trades 1.0 of capital
    # at 10 bps = 0.001. After that nothing is traded (one asset, fully invested).
    net = [gross[0] - 0.001, *gross[1:]]

    assert result["n_days"] == 6
    assert result["start"] == "2021-03-01"
    assert result["end"] == "2021-03-08"

    # Before costs the equity is just the price ratio: 125.4 / 110 = 1.14.
    assert result["cagr_gross"] == pytest.approx(1.14 ** (252 / 6) - 1)
    equity = math.prod(1 + r for r in net)
    assert result["cagr"] == pytest.approx(equity ** (252 / 6) - 1)

    # Equity curve after costs: 1 -> 0.899 -> 0.9889 -> 1.0897 -> 1.0352 -> 1.0352 -> 1.1387.
    # The worst fall from a peak is the first day: 0.899 / 1 - 1.
    assert result["max_drawdown"] == pytest.approx(-0.101)

    expected_sharpe = statistics.mean(net) / statistics.stdev(net) * math.sqrt(252)
    assert result["sharpe"] == pytest.approx(expected_sharpe)
    assert result["annual_vol"] == pytest.approx(statistics.stdev(net) * math.sqrt(252))
    expected_gross_sharpe = statistics.mean(gross) / statistics.stdev(gross) * math.sqrt(252)
    assert result["sharpe_gross"] == pytest.approx(expected_gross_sharpe)

    # One full purchase over 6 days, annualised: 1/6 * 252.
    assert result["turnover"] == pytest.approx(42.0)
    assert math.isnan(result["ic"])  # one ticker: no cross-section to rank
    assert result["valid"] is True
    assert result["coverage"] == 1.0
    assert result["cost_bps"] == 10.0


def test_daily_returns_by_hand():
    """The same buy and hold, day by day: the series every metric is computed from."""
    close = table({"A": [100, 110, 99, 108.9, 120, 114, 114, 125.4]})
    weights = table({"A": [1.0] * 8})

    result, daily = score_with_daily_returns(
        weights, close, close.index[0], mode="weights", cost_bps=10
    )

    gross = [-0.10, 0.10, 120 / 108.9 - 1, -0.05, 0.0, 0.10]
    assert list(daily.columns) == ["gross", "net", "traded"]
    # One row per scored day, dated by the prediction (its return comes two days later).
    assert daily.index.equals(close.index[:6]) and daily.index.name == "date"
    assert daily["gross"].tolist() == pytest.approx(gross)
    assert daily["traded"].tolist() == pytest.approx([1.0, 0, 0, 0, 0, 0])  # bought once
    assert daily["net"].tolist() == pytest.approx([gross[0] - 0.001, *gross[1:]])

    # The metrics are functions of these rows and nothing else.
    assert result == score_predictions(weights, close, close.index[0], mode="weights", cost_bps=10)
    assert result["sharpe"] == pytest.approx(performance(daily["net"])["sharpe"])
    assert result["sharpe_gross"] == pytest.approx(performance(daily["gross"])["sharpe"])
    assert result["cagr"] == pytest.approx(performance(daily["net"])["cagr"])
    assert result["turnover"] == pytest.approx(daily["traded"].mean() * 252)


def test_daily_returns_cover_the_same_days_whatever_is_predicted():
    """Two strategies on the same prices and window can always be paired day by day."""
    rng = np.random.default_rng(0)
    close = table({name: 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 30))) for name in "ABCDEF"})
    full = pd.DataFrame(rng.normal(size=close.shape), index=close.index, columns=close.columns)
    sparse = full.iloc[10:20]  # scores on a third of the days only

    _, one = score_with_daily_returns(full, close, close.index[0])
    _, other = score_with_daily_returns(sparse, close, close.index[0])

    assert one.index.equals(other.index) and len(one) == 28
    in_cash = other.index.difference(sparse.index)
    # Without a score the book is flat, and so is the day the book is closed
    # (it pays the cost of closing, which lands on that day).
    assert (other.loc[in_cash, "gross"] == 0).all()
    assert (other.loc[in_cash, "traded"] > 0).sum() == 1


def test_costs_are_zero_when_cost_bps_is_zero():
    close = table({"A": [100, 110, 99, 108.9, 120, 114, 114, 125.4]})
    weights = table({"A": [1.0] * 8})
    result = score_predictions(weights, close, close.index[0], mode="weights", cost_bps=0)
    assert result["cagr"] == pytest.approx(result["cagr_gross"])
    assert result["sharpe"] == pytest.approx(result["sharpe_gross"])


# --- timing ---------------------------------------------------------------------
@pytest.mark.parametrize("signal_day, expected", [(2, 0.0), (3, 0.5), (4, 0.0), (5, 0.0)])
def test_prediction_dated_t_earns_the_return_of_day_t_plus_2(signal_day, expected):
    # Flat at 100, one jump to 150 on day 5, flat again.
    close = table({"A": [100, 100, 100, 100, 100, 150, 150, 150, 150, 150]})
    weights = table({"A": [np.nan] * 10})
    weights.iloc[signal_day, 0] = 1.0  # invested on this one signal day only

    result = score_predictions(weights, close, close.index[0], mode="weights", cost_bps=0)

    # Only the prediction dated day 3 is in the market from close 4 to close 5.
    total_growth = (1 + result["cagr_gross"]) ** (result["n_days"] / 252)
    assert total_growth == pytest.approx(1 + expected)


# --- turnover with drifting weights -----------------------------------------------
def test_turnover_counts_the_rebalance_back_to_target():
    close = table({"A": [100, 100, 110, 110, 110], "B": [100, 100, 100, 100, 100]})
    weights = table({"A": [0.5] * 5, "B": [0.5] * 5})

    result = score_predictions(weights, close, close.index[0], mode="weights", cost_bps=10)

    # Day 0: buy 0.5 + 0.5 = 1.0. Its holding day has A +10%, B 0%: portfolio +5%.
    #   Weights drift to A = 0.55/1.05 = 0.5238, B = 0.50/1.05 = 0.4762.
    # Day 1: trade back to 0.5/0.5: |0.5-0.5238| + |0.5-0.4762| = 0.047619. No return.
    # Day 2: nothing to trade, no return.
    assert result["n_days"] == 3
    assert result["turnover"] == pytest.approx((1.0 + 0.1 / 2.1) / 3 * 252)
    net = [0.05 - 0.001, -(0.1 / 2.1) * 0.001, 0.0]
    assert result["cagr"] == pytest.approx(math.prod(1 + r for r in net) ** (252 / 3) - 1)


def test_long_short_portfolio_by_hand():
    close = table({"A": [100, 100, 110, 121], "B": [100, 100, 100, 110]})
    scores = table({"A": [2.0] * 4, "B": [1.0] * 4})  # A always ranked above B

    result = score_predictions(scores, close, close.index[0], mode="long_short", cost_bps=10)

    # Weights: A +0.5, B -0.5 every day.
    # Day 0 earns 0.5 * 10% - 0.5 * 0% = +5%, minus the entry cost of 1.0 * 10 bps.
    #   Weights drift to A = 0.55/1.05, B = -0.50/1.05.
    # Day 1 earns 0.5 * 10% - 0.5 * 10% = 0, minus the rebalance cost.
    traded_day_1 = abs(0.5 - 0.55 / 1.05) + abs(-0.5 + 0.5 / 1.05)
    net = [0.05 - 0.001, -traded_day_1 * 0.001]
    assert result["n_days"] == 2
    assert result["cagr"] == pytest.approx(math.prod(1 + r for r in net) ** (252 / 2) - 1)
    assert result["turnover"] == pytest.approx((1.0 + traded_day_1) / 2 * 252)


def test_days_without_predictions_are_in_cash_and_reported():
    close = table({"A": [100, 110, 121, 133.1, 146.41, 161.051]})  # +10% every day
    weights = table({"A": [1.0, np.nan, 1.0, 1.0, np.nan, np.nan]})

    result = score_predictions(weights, close, close.index[0], mode="weights", cost_bps=0)

    # Scoreable days 0..3; invested on days 0, 2 and 3 only.
    assert result["n_days"] == 4
    assert result["coverage"] == pytest.approx(0.75)
    assert (1 + result["cagr_gross"]) ** (4 / 252) == pytest.approx(1.1**3)
    # Buy, sell, buy again: 3 full trades over 4 days.
    assert result["turnover"] == pytest.approx(3 / 4 * 252)
    assert any("no predictions" in w for w in result["warnings"])


# --- pieces -------------------------------------------------------------------------
def test_long_short_weights_by_hand():
    scores = pd.DataFrame(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],  # ranks 1..5, centred -2..2, divided by 6
            [np.nan, 10.0, 30.0, 20.0, np.nan],  # ranks 1,3,2 among three names
            [7.0, 7.0, 7.0, 7.0, 7.0],  # no ordering: flat
            [1.0, 1.0, 2.0, 2.0, np.nan],  # ties share a rank
            [np.nan] * 5,  # nothing scored: flat
        ],
        columns=list("ABCDE"),
    )
    expected = [
        [-2 / 6, -1 / 6, 0, 1 / 6, 2 / 6],
        [0, -0.5, 0.5, 0, 0],
        [0, 0, 0, 0, 0],
        [-0.25, -0.25, 0.25, 0.25, 0],
        [0, 0, 0, 0, 0],
    ]
    weights = long_short_weights(scores)
    np.testing.assert_allclose(weights.to_numpy(), expected, atol=1e-12)
    np.testing.assert_allclose(weights.sum(axis=1), 0, atol=1e-12)  # dollar neutral


def test_long_short_weights_ignore_the_scale_of_scores():
    scores = pd.DataFrame([[0.1, 0.5, 0.2, 0.9, 0.3]], columns=list("ABCDE"))
    squashed = scores**3 * 1e6 - 5  # same ordering, very different numbers
    pd.testing.assert_frame_equal(long_short_weights(scores), long_short_weights(squashed))


def test_rank_ic_by_hand():
    # One day, five names. Score ranks 1..5 against return ranks 2,1,3,5,4:
    # Spearman = 1 - 6 * sum(d^2) / (n (n^2 - 1)) = 1 - 6 * 4 / 120 = 0.8
    scores = pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 5.0]], columns=list("ABCDE"))
    returns = pd.DataFrame([[0.02, 0.01, 0.03, 0.05, 0.04]], columns=list("ABCDE"))
    ic, tstat, n = rank_ic(scores, returns)
    assert ic == pytest.approx(0.8)
    assert n == 1
    assert math.isnan(tstat)  # one day: no t-statistic


def test_rank_ic_mean_and_tstat_over_days():
    columns = list("ABCDE")
    scores = pd.DataFrame([[1.0, 2, 3, 4, 5]] * 3, columns=columns)
    returns = pd.DataFrame(
        [
            [0.01, 0.02, 0.03, 0.04, 0.05],  # IC +1
            [0.02, 0.01, 0.03, 0.05, 0.04],  # IC 0.8
            [0.05, 0.04, 0.03, 0.02, 0.01],  # IC -1
        ],
        columns=columns,
    )
    ic, tstat, n = rank_ic(scores, returns)
    daily = [1.0, 0.8, -1.0]
    assert n == 3
    assert ic == pytest.approx(statistics.mean(daily))
    assert tstat == pytest.approx(statistics.mean(daily) / (statistics.stdev(daily) / math.sqrt(3)))


def test_rank_ic_skips_days_with_too_few_names_or_no_variation():
    columns = list("ABCDE")
    scores = pd.DataFrame(
        [
            [1.0, 2, 3, 4, np.nan],  # only 4 names paired
            [3.0, 3, 3, 3, 3],  # constant scores
            [1.0, 2, 3, 4, 5],  # fine
        ],
        columns=columns,
    )
    returns = pd.DataFrame([[0.01, 0.02, 0.03, 0.04, 0.05]] * 3, columns=columns)
    ic, _, n = rank_ic(scores, returns)
    assert n == 1
    assert ic == pytest.approx(1.0)

    ic, tstat, n = rank_ic(scores.iloc[:2], returns.iloc[:2])
    assert n == 0 and math.isnan(ic) and math.isnan(tstat)


def test_performance_by_hand():
    stats = performance(pd.Series([0.10, -0.50, 0.20]))
    # Equity 1 -> 1.1 -> 0.55 -> 0.66. Worst fall: 0.55 / 1.1 - 1 = -50%.
    assert stats["max_drawdown"] == pytest.approx(-0.5)
    assert stats["cagr"] == pytest.approx(0.66 ** (252 / 3) - 1)
    values = [0.10, -0.50, 0.20]
    assert stats["sharpe"] == pytest.approx(
        statistics.mean(values) / statistics.stdev(values) * math.sqrt(252)
    )


def test_performance_edge_cases():
    always_up = performance(pd.Series([0.01, 0.02, 0.03]))
    assert always_up["max_drawdown"] == 0.0

    flat = performance(pd.Series([0.0, 0.0, 0.0]))
    assert math.isnan(flat["sharpe"]) and flat["cagr"] == 0.0

    ruined = performance(pd.Series([0.05, -1.0, 0.05]))
    assert ruined["cagr"] == -1.0 and ruined["max_drawdown"] == -1.0


# --- input handling -------------------------------------------------------------------
def _long_series() -> pd.Series:
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2021-03-01", "2021-03-02"]), ["A", "B"]], names=["date", "ticker"]
    )
    return pd.Series([1.0, 2.0, 3.0, 4.0], index=index, name="score")


def test_to_wide_accepts_the_documented_shapes():
    series = _long_series()
    expected = to_wide(series)
    assert expected.loc["2021-03-02", "A"] == 3.0
    assert list(expected.columns) == ["A", "B"]

    pd.testing.assert_frame_equal(to_wide(series.to_frame("anything")), expected)
    pd.testing.assert_frame_equal(to_wide(series.swaplevel()), expected)  # (ticker, date) named
    pd.testing.assert_frame_equal(to_wide(series.unstack("ticker")), expected)  # wide

    unnamed = series.copy()
    unnamed.index.names = [None, None]  # first level is taken as the date
    pd.testing.assert_frame_equal(to_wide(unnamed), expected)

    as_strings = series.copy()
    as_strings.index = pd.MultiIndex.from_tuples(
        [(d.date().isoformat(), t) for d, t in series.index], names=["date", "ticker"]
    )
    pd.testing.assert_frame_equal(to_wide(as_strings), expected)

    nullable = series.astype("Float64")
    pd.testing.assert_frame_equal(to_wide(nullable), expected)
    nullable.iloc[0] = pd.NA  # pandas' own missing value means "no opinion" too
    assert np.isnan(to_wide(nullable).loc["2021-03-01", "A"])
    assert np.isnan(to_wide(nullable.unstack("ticker")).loc["2021-03-01", "A"])

    with_timezone = series.copy()
    with_timezone.index = series.index.set_levels(
        series.index.levels[0].tz_localize("America/New_York"), level="date"
    )
    pd.testing.assert_frame_equal(to_wide(with_timezone), expected)


@pytest.mark.filterwarnings("ignore:Could not infer format")
def test_to_wide_rejects_bad_input():
    series = _long_series()
    with pytest.raises(ValueError, match="more than one value"):
        to_wide(pd.concat([series, series]))
    with pytest.raises(ValueError, match="infinite"):
        to_wide(series.replace(4.0, np.inf))
    wide = series.unstack("ticker")
    with pytest.raises(ValueError, match="duplicate"):
        to_wide(pd.concat([wide, wide], axis=1))
    with pytest.raises(ValueError, match="duplicate"):
        to_wide(pd.concat([wide, wide]))
    with pytest.raises(ValueError, match="numeric"):
        words = wide.astype(object)
        words.iloc[1, 1] = "high"
        to_wide(words)
    with pytest.raises(ValueError, match="infinite"):
        to_wide(wide.replace(4.0, -np.inf))
    with pytest.raises(ValueError, match="numeric"):
        words = series.astype(object)
        words.iloc[3] = "high"
        to_wide(words)
    with pytest.raises(ValueError, match="exactly one column"):
        to_wide(pd.DataFrame({"a": series, "b": series}))
    with pytest.raises(ValueError, match=r"\(date, ticker\)"):
        to_wide(pd.Series([1.0, 2.0]))
    with pytest.raises(TypeError):
        to_wide([1.0, 2.0])
    with pytest.raises(ValueError, match="parsed"):
        bad_dates = series.copy()
        bad_dates.index = pd.MultiIndex.from_product([["soon", "later"], ["A", "B"]])
        to_wide(bad_dates)


def test_score_predictions_rejects_bad_requests():
    close = table({"A": [100, 101, 102, 103, 104, 105], "B": [50, 51, 52, 53, 54, 55]})
    weights = table({"A": [0.5] * 6, "B": [0.5] * 6})
    start = close.index[0]

    with pytest.raises(ValueError, match="not in the price data"):
        score_predictions(weights.rename(columns={"B": "ZZZ"}), close, start, mode="weights")
    with pytest.raises(ValueError, match="leverage"):
        score_predictions(weights * 1.5, close, start, mode="weights")
    with pytest.raises(ValueError, match="mode"):
        score_predictions(weights, close, start, mode="yolo")
    with pytest.raises(ValueError, match="cost_bps"):
        score_predictions(weights, close, start, mode="weights", cost_bps=-1)
    with pytest.raises(ValueError, match="no usable predictions"):
        score_predictions(weights * np.nan, close, start, mode="weights")
    with pytest.raises(ValueError, match="fewer than 2"):
        score_predictions(weights, close, close.index[-3], mode="weights")


def test_shorts_are_allowed_in_weights_mode_up_to_gross_one():
    close = table({"A": [100, 100, 110, 110], "B": [100, 100, 90, 90]})
    weights = table({"A": [0.5] * 4, "B": [-0.5] * 4})
    result = score_predictions(weights, close, close.index[0], mode="weights", cost_bps=0)
    # Day 0 earns 0.5 * 10% + (-0.5) * (-10%) = +10%; day 1 earns nothing.
    assert (1 + result["cagr_gross"]) ** (2 / 252) == pytest.approx(1.10)


def test_predictions_on_non_trading_days_are_ignored_with_a_warning():
    close = table({"A": [100, 101, 102, 103, 104, 105]})  # Mon 1 Mar .. Mon 8 Mar 2021
    weights = table({"A": [1.0] * 6})
    saturday = pd.DataFrame({"A": [1.0]}, index=[pd.Timestamp("2021-03-06")])
    with_weekend = pd.concat([weights, saturday]).sort_index()

    base = score_predictions(weights, close, close.index[0], mode="weights")
    result = score_predictions(with_weekend, close, close.index[0], mode="weights")
    assert any("not trading days" in w for w in result["warnings"])
    assert result["cagr"] == base["cagr"]


def test_ticker_without_a_price_on_the_signal_day_is_not_held():
    close = table({"A": [100, 110, 121, 133.1, 146.41], "B": [np.nan, np.nan, 50, 55, 60.5]})
    weights = table({"A": [0.5] * 5, "B": [0.5] * 5})
    result = score_predictions(weights, close, close.index[0], mode="weights", cost_bps=0)
    # Days 0 and 1: B has no price yet, so only the 0.5 in A earns +10%.
    # Day 2: both held, both earn +10%.
    assert (1 + result["cagr_gross"]) ** (3 / 252) == pytest.approx(1.05 * 1.05 * 1.10)


# --- holes and errors in the price data ------------------------------------------------
def test_a_move_across_a_missing_bar_is_still_booked():
    # The price drops 10% while one bar is missing. The loss must not vanish.
    # (Longer holes, and the other books, are in tests/test_engine_holes.py.)
    close = table({"A": [100, 100, np.nan, 90, 90, 90, 90]})
    weights = table({"A": [1.0] * 7})

    result, daily = score_with_daily_returns(
        weights, close, close.index[0], mode="weights", cost_bps=0
    )

    # Day 0: in from close 1 to close 2. No bar on day 2, so the position is
    # marked at the next real close, 90 on day 3: -10%.
    # Day 1: asked for at close 2, filled at the next real close (90) and
    # marked at close 3 (90): 0%.
    # Day 2: no price on the signal day, so in cash. Days 3 and 4: flat at 90.
    assert result["n_days"] == 5
    assert daily["gross"].tolist() == pytest.approx([-0.1, 0.0, 0.0, 0.0, 0.0])
    assert (1 + result["cagr_gross"]) ** (5 / 252) == pytest.approx(0.9)
    assert result["max_drawdown"] == pytest.approx(-0.1)
    assert any("2 ticker-days had no price bar" in w for w in result["warnings"])


def test_non_positive_prices_are_treated_as_missing():
    good = table({"A": [100, 100, np.nan, 90, 90, 90, 90], "B": [10.0] * 7})
    bad = table({"A": [100, 100, 0.0, 90, 90, 90, 90], "B": [10, 10, 10, -3, 10, 10, 10]})
    weights = table({"A": [0.5] * 7, "B": [0.5] * 7})

    result = score_predictions(weights, bad, bad.index[0], mode="weights", cost_bps=0)

    for key in ["sharpe", "cagr", "max_drawdown", "annual_vol", "turnover", "cagr_gross"]:
        assert math.isfinite(result[key]), key
    assert any("2 non-positive or infinite prices" in w for w in result["warnings"])
    # Half the capital sat in A while it fell 10%; B never really moved.
    assert (1 + result["cagr_gross"]) ** (5 / 252) == pytest.approx(0.95)
    # Same as if the bad A bar had simply been absent.
    same = score_predictions(weights, good, good.index[0], mode="weights", cost_bps=0)
    assert same["max_drawdown"] == pytest.approx(-0.05)
    assert result["max_drawdown"] == pytest.approx(-0.05)

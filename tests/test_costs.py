"""Trading costs per stock: the rule, the table and the referee's arithmetic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from baselines.run import format_table, run_baselines
from conftest import make_prices
from data import store
from data.seal import TEST_START, UNSEAL_ENV_VAR
from referee import costs
from referee.engine import DEFAULT_COST_BPS, score_with_daily_returns
from referee.evaluate import evaluate, evaluate_with_returns, read_log


def table(columns: dict, start="2021-03-01") -> pd.DataFrame:
    """A small date x ticker table on consecutive business days."""
    n = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=pd.bdate_range(start, periods=n), dtype="float64")


# --- the rule ----------------------------------------------------------------------------------
def test_the_rule_by_hand():
    # 10 bps on every trade, plus half the spread: 10 bps at $1 million a day,
    # falling with the square root of the dollars traded.
    assert costs.cost_bps(1e6) == pytest.approx(20.0)
    assert costs.cost_bps(100e6) == pytest.approx(11.0)
    assert costs.cost_bps(4e6) == pytest.approx(15.0)
    assert costs.cost_bps(250_000) == pytest.approx(30.0)
    # Half the spread is capped at 50 bps, which is reached at $40,000 a day.
    assert costs.cost_bps(40_000) == pytest.approx(60.0)
    assert costs.cost_bps(1_000) == pytest.approx(60.0)


def test_no_stock_is_cheaper_than_the_flat_rate_and_less_traded_costs_more():
    volume = np.logspace(3, 11, 200)
    cost = costs.cost_bps(volume)
    assert (cost > DEFAULT_COST_BPS).all() and (cost <= costs.MAX_BPS).all()
    assert (np.diff(cost) <= 0).all()
    assert cost[-1] == pytest.approx(DEFAULT_COST_BPS, abs=0.05)


def test_an_unknown_volume_pays_the_most():
    cost = costs.cost_bps(pd.Series([np.nan, 0.0, -5.0, np.inf, 1e6]))
    assert list(cost) == [costs.MAX_BPS] * 4 + [pytest.approx(20.0)]


def test_the_rule_keeps_the_shape_it_is_given():
    frame = table({"A": [1e6, 4e6], "B": [np.nan, 100e6]})
    out = costs.cost_bps(frame)
    assert isinstance(out, pd.DataFrame) and out.index.equals(frame.index)
    assert out.to_numpy().tolist() == [[20.0, 60.0], [15.0, 11.0]]
    assert isinstance(costs.cost_bps(frame["A"]), pd.Series)
    assert isinstance(costs.cost_bps(frame["A"].to_numpy()), np.ndarray)
    assert isinstance(costs.cost_bps(1e6), float)


def test_the_rule_fits_the_published_spreads():
    # Median daily dollar volume and half the median effective spread of
    # stocks priced $10 to $40, by size, from the SEC study named in
    # referee/costs.py (its tables 4 and 5). The spread part of the rule
    # stays within a factor of 1.5 of every one of them down to $180,000 a day.
    published = [
        (16.8e6, 3.2), (14.2e6, 2.25), (5.8e6, 3.8), (5.3e6, 3.6), (2.4e6, 4.95),
        (2.2e6, 6.25), (761e3, 9.35), (650e3, 13.9), (185e3, 22.4), (178e3, 28.3),
    ]  # fmt: skip
    for volume, half_spread in published:
        ours = costs.cost_bps(volume) - costs.BASE_BPS
        assert half_spread / 1.5 < ours < half_spread * 1.5, (volume, half_spread, ours)


# --- the table ---------------------------------------------------------------------------------
def long_prices(volume: dict, close: dict | None = None) -> pd.DataFrame:
    """A long price table from a wide one of dollar volumes; NaN in ``close`` drops the row."""
    volume = table(volume)
    close = table(close) if close is not None else volume.notna() * 50.0
    frame = pd.DataFrame(
        {
            "close": close.stack(future_stack=True),
            store.DOLLAR_VOLUME_COLUMN: volume.stack(future_stack=True),
        }
    ).rename_axis(store.INDEX_NAMES)
    return frame[frame["close"].notna()]


def test_no_table_without_the_column(prices):
    assert costs.cost_table(prices) is None


def test_the_table_has_the_rate_of_each_row():
    out = costs.cost_table(long_prices({"A": [1e6, 1e6, 4e6], "B": [100e6, np.nan, 100e6]}))
    assert out["A"].tolist() == [20.0, 20.0, 15.0]
    # B's volume is unknown on its second day: that row pays the most, and the
    # rate of the day before is not carried into it.
    assert out["B"].tolist() == [11.0, 60.0, 11.0]


def test_a_day_without_a_row_takes_the_rate_of_the_row_before():
    prices = long_prices(
        {"A": [1e6] * 4, "B": [4e6, 4e6, 4e6, 4e6], "C": [9e6] * 4},
        # B stops trading after its second day; C comes into view on the third.
        close={"A": [50.0] * 4, "B": [50, 50, np.nan, np.nan], "C": [np.nan, np.nan, 50, 50]},
    )
    out = costs.cost_table(prices)
    assert out["B"].tolist() == [15.0] * 4
    assert out["C"].iloc[:2].tolist() == [costs.MAX_BPS] * 2
    assert out["C"].iloc[2:].tolist() == [pytest.approx(10 + 10 / 3)] * 2
    assert not out.isna().any().any()


# --- the referee's arithmetic ------------------------------------------------------------------
def test_each_trade_pays_the_rate_of_its_stock_by_hand():
    close = table({"A": [100.0] * 6, "B": [100.0] * 6})
    # Day 0: buy 0.6 of A and 0.4 of B. Day 2: move 0.2 from A to B. Prices do
    # not move, so nothing drifts and these are the only trades.
    weights = table({"A": [0.6, 0.6, 0.4, 0.4, 0.4, 0.4], "B": [0.4, 0.4, 0.6, 0.6, 0.6, 0.6]})
    rates = table({"A": [20.0] * 6, "B": [50.0] * 6})

    result, daily = score_with_daily_returns(
        weights, close, close.index[0], mode="weights", cost_bps=rates
    )

    assert daily["traded"].tolist() == pytest.approx([1.0, 0.0, 0.4, 0.0])
    # 0.6 x 20 bps + 0.4 x 50 bps = 32 bps of capital; then 0.2 x 20 + 0.2 x 50 = 14 bps.
    assert (-daily["net"]).tolist() == pytest.approx([0.0032, 0.0, 0.0014, 0.0])
    assert result["cost_model"] == "per_stock"
    # The average rate paid: 46 bps of capital on 1.4 of capital traded.
    assert result["cost_bps"] == pytest.approx(46 / 1.4)


def test_the_rate_is_the_one_of_the_day_the_prediction_is_dated():
    close = table({"A": [100.0] * 6})
    weights = table({"A": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]})
    rates = table({"A": [10.0, 30.0, 70.0, 70.0, 70.0, 70.0]})
    _, daily = score_with_daily_returns(
        weights, close, close.index[0], mode="weights", cost_bps=rates
    )
    assert (-daily["net"]).tolist() == pytest.approx([0.0, 0.0030, 0.0, 0.0])


def test_the_table_may_keep_its_dates_in_another_unit():
    close = table({"A": [100.0] * 6})
    weights = table({"A": [1.0] * 6})
    rates = table({"A": [30.0] * 6})
    rates.index = rates.index.as_unit("s")
    result, daily = score_with_daily_returns(
        weights, close, close.index[0], mode="weights", cost_bps=rates
    )
    assert -daily["net"].iloc[0] == pytest.approx(0.0030) and not result["warnings"]


def test_one_rate_for_all_in_a_table_is_the_flat_rate():
    prices = make_prices(end="2019-12-31")
    close = prices["close"].unstack("ticker")
    scores = close.pct_change(20)
    start = close.index[30]
    flat, flat_daily = score_with_daily_returns(scores, close, start, cost_bps=10)
    same, same_daily = score_with_daily_returns(scores, close, start, cost_bps=close * 0 + 10.0)
    pd.testing.assert_frame_equal(flat_daily, same_daily)
    assert flat["cost_model"] == "flat" and same["cost_model"] == "per_stock"
    assert same["cost_bps"] == pytest.approx(10.0)
    for key in ("sharpe", "cagr", "max_drawdown", "turnover", "sharpe_gross", "ic"):
        assert flat[key] == pytest.approx(same[key])


def test_dearer_stocks_lower_the_result_and_nothing_else():
    prices = make_prices(end="2019-12-31")
    close = prices["close"].unstack("ticker")
    scores = close.pct_change(20)
    start = close.index[30]
    cheap = close * 0 + 10.0
    dear = cheap.copy()
    dear[["AAA", "BBB"]] = 40.0
    low, low_daily = score_with_daily_returns(scores, close, start, cost_bps=cheap)
    high, high_daily = score_with_daily_returns(scores, close, start, cost_bps=dear)
    pd.testing.assert_series_equal(low_daily["gross"], high_daily["gross"])
    pd.testing.assert_series_equal(low_daily["traded"], high_daily["traded"])
    assert (high_daily["net"] <= low_daily["net"] + 1e-15).all()
    assert high["cagr"] < low["cagr"] and 10.0 < high["cost_bps"] < 40.0
    assert high["sharpe_gross"] == low["sharpe_gross"] and high["ic"] == low["ic"]


def test_a_trade_without_a_rate_pays_the_highest_and_says_so():
    close = table({"A": [100.0] * 6, "B": [100.0] * 6})
    weights = table({"A": [0.5] * 6, "B": [0.5] * 6})
    rates = table({"A": [20.0] * 6})  # nothing for B
    result, daily = score_with_daily_returns(
        weights, close, close.index[0], mode="weights", cost_bps=rates
    )
    assert -daily["net"].iloc[0] == pytest.approx(0.0020)
    assert any("1 trades had no rate" in warning for warning in result["warnings"])
    # A rate that is missing where nothing is traded is nobody's business.
    rates = table({"A": [20.0] * 6, "B": [20.0, np.nan, np.nan, np.nan, np.nan, np.nan]})
    result, _ = score_with_daily_returns(
        weights, close, close.index[0], mode="weights", cost_bps=rates
    )
    assert not any("no rate" in warning for warning in result["warnings"])


@pytest.mark.parametrize(
    "bad",
    [
        table({"A": [-1.0] * 6}),
        table({"A": [np.inf] * 6}),
        table({"A": [np.nan] * 6}),
        pd.DataFrame(),
    ],
)
def test_a_bad_table_is_refused(bad):
    close = table({"A": [100.0] * 6})
    with pytest.raises(ValueError, match="cost_bps table"):
        score_with_daily_returns(close * 0 + 1, close, close.index[0], mode="weights", cost_bps=bad)


# --- through the referee's front door ----------------------------------------------------------
@pytest.fixture
def with_volume(tmp_path, monkeypatch) -> pd.DataFrame:
    """A sealed cache with a changing list and a dollar volume for every row."""
    prices = make_prices()
    tickers = prices.index.get_level_values("ticker")
    prices[store.UNIVERSE_COLUMN] = True
    # AAA is traded the most; each next ticker a quarter as much.
    order = {ticker: k for k, ticker in enumerate(sorted(tickers.unique()))}
    prices[store.DOLLAR_VOLUME_COLUMN] = 64e6 / 4.0 ** tickers.map(order).to_numpy()
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path))
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)
    store.save_prices(prices, tmp_path)
    return prices


def momentum(prices: pd.DataFrame) -> pd.Series:
    close = prices["close"].unstack("ticker")
    return (close.shift(5) / close.shift(60) - 1.0).stack().rename_axis(store.INDEX_NAMES)


def test_the_column_is_stored_and_loaded(with_volume, tmp_path):
    stored = pd.read_parquet(tmp_path / store.PRICES_FILE)
    extra = [store.UNIVERSE_COLUMN, store.DOLLAR_VOLUME_COLUMN]
    assert list(stored.columns) == [*store.COLUMNS, *extra]
    assert stored[store.DOLLAR_VOLUME_COLUMN].dtype == "float64"


def test_a_negative_volume_is_refused(with_volume, tmp_path):
    bad = with_volume.copy()
    bad.iloc[3, bad.columns.get_loc(store.DOLLAR_VOLUME_COLUMN)] = -1.0
    with pytest.raises(ValueError, match="dollar_volume"):
        store.save_prices(bad, tmp_path)
    with pytest.raises(ValueError, match="dollar_volume"):
        store.save_prices(with_volume.assign(**{store.DOLLAR_VOLUME_COLUMN: "much"}), tmp_path)


def test_evaluate_charges_per_stock_when_the_cache_has_volumes(with_volume):
    scores = momentum(with_volume)
    result, daily = evaluate_with_returns(scores)
    assert result["cost_model"] == "per_stock"
    # Rates run from 11.25 bps (AAA) to 60 (the least traded), so the average
    # paid lies between them, and above the flat 10.
    assert 11.25 < result["cost_bps"] < 60.0
    cost = daily["gross"] - daily["net"]
    assert cost.sum() / daily["traded"].sum() * 1e4 == pytest.approx(result["cost_bps"])

    flat = evaluate(scores, cost_bps=10)
    assert flat["cost_model"] == "flat" and flat["cost_bps"] == 10.0
    assert flat["sharpe_gross"] == result["sharpe_gross"]
    assert flat["turnover"] == pytest.approx(result["turnover"])
    assert flat["cagr"] > result["cagr"]

    log = read_log()
    assert log["cost_bps"].tolist() == pytest.approx([result["cost_bps"], 10.0])


def test_evaluate_uses_the_table_of_the_open_prices(with_volume):
    scores = momentum(with_volume)
    result, daily = evaluate_with_returns(scores)
    visible = with_volume[with_volume.index.get_level_values("date") < TEST_START]
    close = visible["close"].unstack("ticker")
    _, by_hand = score_with_daily_returns(
        scores.unstack("ticker"),
        close,
        result["start"],
        result["end"],
        cost_bps=costs.cost_table(visible),
    )
    pd.testing.assert_frame_equal(daily, by_hand, check_freq=False)


def rate_by_hand(prices: pd.DataFrame, ticker: str, day: pd.Timestamp) -> float:
    """The rule, read off the long table without ``referee.costs``."""
    rows = prices.xs(ticker, level="ticker")
    rows = rows[rows.index <= day]
    if rows.empty:
        return 60.0
    volume = rows[store.DOLLAR_VOLUME_COLUMN].iloc[-1]
    if not volume > 0:  # unknown
        return 60.0
    return 10.0 + min(50.0, 10.0 * (1e6 / volume) ** 0.5)


def test_evaluate_charges_the_rate_of_the_day_through_changes_gaps_and_a_delisting(
    tmp_path, monkeypatch
):
    """One stock held at a time and swapped monthly, so every trade is known by hand.

    The volumes change every month, BBB's is unknown for a year, and CCC
    stops trading while it is held.
    """
    prices = make_prices()
    dates = prices.index.get_level_values("date")
    tickers = prices.index.get_level_values("ticker")
    month = (dates.year - 2018) * 12 + dates.month
    base = pd.Series({"AAA": 400e6, "BBB": 30e6, "CCC": 4e6, "DDD": 0.5e6})
    volume = tickers.map(base).to_numpy(dtype="float64") * (1 + 0.6 * np.sin(month.to_numpy()))
    volume[(tickers == "BBB") & (dates.year == 2021)] = np.nan
    prices[store.UNIVERSE_COLUMN] = True
    prices[store.DOLLAR_VOLUME_COLUMN] = volume
    last_bar = pd.Timestamp("2022-06-15")
    prices = prices[~((tickers == "CCC") & (dates > last_bar))]
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path))
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)
    store.save_prices(prices, tmp_path)

    days = pd.DatetimeIndex(sorted(set(dates[(dates >= "2019-12-01") & (dates < TEST_START)])))
    cycle = ["AAA", "BBB", "CCC", "DDD"]
    wanted = pd.Series([cycle[(day.year * 12 + day.month) % 4] for day in days], index=days)
    assert wanted[last_bar] == "CCC"  # it dies while it is the one held
    weights = pd.Series(
        1.0, index=pd.MultiIndex.from_arrays([days, wanted], names=store.INDEX_NAMES)
    )
    result, daily = evaluate_with_returns(weights, mode="weights")
    assert result["cost_model"] == "per_stock"

    # A weight in a stock without a price that day is ignored, so CCC is sold
    # the day after its last bar and nothing is held until the month is over.
    held = wanted.where(~((wanted == "CCC") & (wanted.index > last_bar)))
    expected, before = [], None
    for day in daily.index:
        now = held[day] if isinstance(held[day], str) else None
        cost = 0.0
        if now != before:
            cost += rate_by_hand(prices, before, day) if before else 0.0
            cost += rate_by_hand(prices, now, day) if now else 0.0
        expected.append(cost / 1e4)
        before = now
    paid = daily["gross"] - daily["net"]
    np.testing.assert_allclose(paid.to_numpy(), expected, atol=1e-12)

    # The cases the fixture is there for were really met.
    switch_days = paid[paid > 0]
    assert len(switch_days) > 45
    in_2021 = switch_days["2021-02-01":"2021-12-31"]
    assert (in_2021 > 0.0060).any()  # a trade in BBB while its volume was unknown
    sold_dead = paid[daily.index[daily.index > last_bar][0]]
    assert sold_dead == pytest.approx(rate_by_hand(prices, "CCC", last_bar) / 1e4)
    rates = {round(rate_by_hand(prices, "DDD", day), 6) for day in switch_days.index}
    assert len(rates) > 10  # the rate moves from month to month


def test_the_sealed_test_period_is_charged_per_stock_too(with_volume, unseal):
    result = evaluate(momentum(with_volume), "test")
    assert result["cost_model"] == "per_stock" and result["cost_bps"] > 11.25


def test_the_log_says_which_costs_a_look_was_scored_with(with_volume):
    scores = momentum(with_volume)
    evaluate(scores)
    evaluate(scores, cost_bps=10)
    assert read_log()["cost_model"].tolist() == ["per_stock", "flat"]


def test_the_baselines_table_says_costs_are_by_stock(with_volume):
    table_text = format_table(run_baselines("dev"))
    assert "costs by stock" in table_text.splitlines()[0]
    flat = format_table(run_baselines("dev", cost_bps=7))
    assert "costs 7 bps" in flat.splitlines()[0]


def test_evaluate_is_flat_without_volumes(cache):
    result = evaluate(momentum(cache))
    assert result["cost_model"] == "flat" and result["cost_bps"] == DEFAULT_COST_BPS

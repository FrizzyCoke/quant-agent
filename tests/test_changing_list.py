"""A stock list that changes over time: the cache, the loader, the referee and the baselines.

The cache then has an ``in_universe`` column (see data/sharadar.py). These
tests build such a cache by hand, so each rule can be seen on a few tickers.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from baselines.run import format_table, run_baselines
from baselines.strategies import BUY_AND_HOLD, equal_weight, momentum_12_1
from conftest import make_prices
from data import download, sharadar, store
from data.loader import load_prices, tradable
from data.seal import TEST_START, UNSEAL_ENV_VAR
from data.universe import UNIVERSE
from referee.engine import score_with_daily_returns
from referee.evaluate import evaluate, evaluate_with_returns

STOCKS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]
JOINS = pd.Timestamp("2021-01-04")  # FFF comes onto the list
LEAVES = pd.Timestamp("2021-07-01")  # GGG drops off it
LAST_BAR = pd.Timestamp("2021-06-15")  # HHH's last trade; it went bankrupt


def changing_prices() -> pd.DataFrame:
    """Eight stocks: five always listed, one joins, one leaves, one fails."""
    prices = make_prices(tickers=STOCKS)
    dates = prices.index.get_level_values("date")
    tickers = prices.index.get_level_values("ticker")
    listed = np.ones(len(prices), dtype=bool)
    listed &= ~((tickers == "FFF") & (dates < JOINS))
    listed &= ~((tickers == "GGG") & (dates >= LEAVES))
    prices[store.UNIVERSE_COLUMN] = listed
    prices = prices[~((tickers == "HHH") & (dates > LAST_BAR))]
    calendar = dates.unique().sort_values()
    failed = pd.DataFrame(
        {"date": [LAST_BAR], "ticker": ["HHH"], "action": ["bankruptcyliquidation"]}
    )
    prices, added = sharadar.add_delisting_bars(prices, failed, calendar)
    assert len(added) == 1
    return prices


@pytest.fixture
def changing(tmp_path, monkeypatch) -> pd.DataFrame:
    """A cache with a changing stock list, sealed, and the full table behind it."""
    prices = changing_prices()
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path))
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)
    store.save_prices(prices, tmp_path)
    return prices


def momentum_everywhere(prices: pd.DataFrame) -> pd.Series:
    """12-1 momentum for every row, tradable or not."""
    close = prices["close"].unstack("ticker")
    wide = close.shift(21) / close.shift(252) - 1.0
    return wide.stack().rename("score").rename_axis(["date", "ticker"])


# --- the cache and the loader ----------------------------------------------------------------
def test_the_flag_is_stored_and_split_with_the_prices(changing, tmp_path, unseal):
    open_part = pd.read_parquet(tmp_path / store.PRICES_FILE)
    assert list(open_part.columns) == [*store.COLUMNS, store.UNIVERSE_COLUMN]
    assert open_part[store.UNIVERSE_COLUMN].dtype == bool
    assert open_part.index.get_level_values("date").max() < TEST_START
    pd.testing.assert_frame_equal(load_prices(include_test=True), changing)


def test_the_flag_must_be_true_or_false(tmp_path, prices):
    unsure = prices.assign(**{store.UNIVERSE_COLUMN: 1.0})
    with pytest.raises(ValueError, match="True or False"):
        store.save_prices(unsure, tmp_path)
    # A cache with a fixed list has no flag, and is stored as before.
    store.save_prices(prices, tmp_path)
    assert list(pd.read_parquet(tmp_path / store.PRICES_FILE).columns) == store.COLUMNS


def test_tradable_is_a_table_of_the_flag_and_none_for_a_fixed_list(changing, prices):
    assert tradable(prices) is None
    table = tradable(load_prices())
    assert table.dtypes.eq(bool).all() and list(table.columns) == STOCKS
    assert not table.loc[JOINS - pd.Timedelta(days=3), "FFF"] and table.loc[JOINS, "FFF"]
    assert table.loc[LEAVES - pd.Timedelta(days=1), "GGG"] and not table.loc[LEAVES, "GGG"]
    # A day on which a ticker has no row at all is not a tradable day.
    assert table.loc[LAST_BAR, "HHH"] and not table.loc["2022-01-03", "HHH"]


# --- moving a cache from another source aside ------------------------------------------------
def test_set_aside_moves_a_cache_of_another_source_with_its_logs(tmp_path, prices):
    assert store.set_aside(tmp_path, "Sharadar", when_unknown=True) is None  # nothing there

    store.save_prices(prices, tmp_path)
    # No meta.json: of unknown origin.
    assert store.set_aside(tmp_path, "Yahoo", when_unknown=False) is None
    assert (tmp_path / store.PRICES_FILE).exists()

    (tmp_path / store.META_FILE).write_text(json.dumps({"source": "Sharadar bulk files"}))
    assert store.set_aside(tmp_path, "Sharadar", when_unknown=True) is None  # its own

    (tmp_path / store.TEST_ACCESS_LOG).write_text("{}\n")
    moved = store.set_aside(tmp_path, "Yahoo", when_unknown=False)
    assert moved is not None and moved.parent == tmp_path and moved.name.startswith("replaced_")
    assert sorted(path.name for path in moved.iterdir()) == sorted(
        [store.PRICES_FILE, store.TEST_PRICES_FILE, store.META_FILE, store.TEST_ACCESS_LOG]
    )
    assert [path.name for path in tmp_path.iterdir()] == [moved.name]


def test_an_unreadable_meta_file_counts_as_unknown(tmp_path, prices):
    store.save_prices(prices, tmp_path)
    (tmp_path / store.META_FILE).write_text("not json")
    assert store.read_meta(tmp_path) == {}
    assert store.set_aside(tmp_path, "Sharadar", when_unknown=True) is not None


def test_the_yahoo_download_does_not_overwrite_a_sharadar_cache(
    changing, tmp_path, monkeypatch, capsys
):
    (tmp_path / store.META_FILE).write_text(json.dumps({"source": "Sharadar bulk files"}))
    yahoo = make_prices(tickers=UNIVERSE)
    monkeypatch.setattr(download, "fetch", lambda tickers, start: yahoo)

    assert download.main([]) == 0
    out = capsys.readouterr().out
    moved = [path for path in tmp_path.iterdir() if path.name.startswith("replaced_")]
    assert len(moved) == 1 and str(moved[0]) in out
    kept = pd.read_parquet(moved[0] / store.PRICES_FILE)
    assert store.UNIVERSE_COLUMN in kept.columns
    assert store.UNIVERSE_COLUMN not in load_prices().columns

    # Downloading from Yahoo again replaces its own cache in place.
    assert download.main([]) == 0
    assert len([p for p in tmp_path.iterdir() if p.name.startswith("replaced_")]) == 1


# --- the referee -----------------------------------------------------------------------------
def test_scores_for_tickers_off_the_list_are_ignored(changing):
    open_prices = load_prices()
    close = open_prices["close"].unstack("ticker")
    listed = tradable(open_prices)
    scores = momentum_everywhere(open_prices).unstack("ticker")
    window = dict(start="2020-06-01", end="2021-12-31")

    result, daily = score_with_daily_returns(scores, close, tradable=listed, **window)
    by_hand, daily_by_hand = score_with_daily_returns(scores.where(listed), close, **window)
    pd.testing.assert_frame_equal(daily, daily_by_hand)
    for key in ("ic", "sharpe", "turnover", "cagr"):
        assert result[key] == by_hand[key]
    # It differs from scoring every row, so the list did something.
    assert score_with_daily_returns(scores, close, **window)[0]["sharpe"] != result["sharpe"]

    ignored = [w for w in result["warnings"] if "outside the tradable universe" in w]
    assert len(ignored) == 1 and not any("outside" in w for w in by_hand["warnings"])
    # Counted among the scores that had a price to trade at: one without is no prediction.
    made = (scores.notna() & close.notna()).loc["2020-06-01":"2021-12-31"]
    n_ignored = int((made & ~listed).to_numpy().sum())
    assert n_ignored > 100 and ignored[0].startswith(f"{n_ignored} predictions")


def test_a_position_is_closed_when_its_ticker_leaves_the_list(changing):
    open_prices = load_prices()
    close = open_prices["close"].unstack("ticker")
    days = close.loc["2021-06-01":"2021-07-30"].index
    weights = pd.DataFrame({"GGG": 0.5}, index=days)
    result, daily = score_with_daily_returns(
        weights, close, "2021-06-01", "2021-07-30", mode="weights", tradable=tradable(open_prices)
    )
    held, after = daily.loc[: LEAVES - pd.Timedelta(days=1)], daily.loc[LEAVES:]
    assert (held["gross"] != 0).all()
    # From the day GGG is off the list its weight is zero: one closing trade, then nothing.
    assert (after["gross"] == 0).all()
    assert after["traded"].iloc[0] == pytest.approx(0.5, rel=0.05)
    assert (after["traded"].iloc[1:] == 0).all()
    assert result["valid"]


def test_evaluate_applies_the_list_whoever_calls_it(changing):
    open_prices = load_prices()
    everywhere = momentum_everywhere(open_prices)
    result = evaluate(everywhere)
    listed = tradable(open_prices)
    on_the_list = everywhere[[listed.at[date, ticker] for date, ticker in everywhere.index]]
    assert len(on_the_list) < len(everywhere)
    by_hand = evaluate(on_the_list)
    for key in ("ic", "sharpe", "turnover", "max_drawdown"):
        assert result[key] == by_hand[key]
    assert any("outside the tradable universe" in w for w in result["warnings"])
    assert not any("outside the tradable universe" in w for w in by_hand["warnings"])


def test_a_bankruptcy_is_a_total_loss_for_whoever_held_the_stock(changing):
    calendar = changing.index.get_level_values("date").unique().sort_values()
    position = calendar.get_loc(LAST_BAR)
    day_before, day_after = calendar[position - 1], calendar[position + 1]
    hhh = changing.xs("HHH", level="ticker")
    assert hhh.index[-1] == day_after and not hhh[store.UNIVERSE_COLUMN].iloc[-1]

    # A quarter of the capital in HHH, every day it has a row.
    weights = pd.Series(0.25, index=changing.index[changing.index.get_level_values(1) == "HHH"])
    result, daily = evaluate_with_returns(weights.rename("weight"), mode="weights")
    # A prediction dated t trades at the close of t+1 and is marked at t+2.
    # The position bought on the last bar is worth nothing a day later.
    assert daily.loc[day_before, "gross"] == pytest.approx(
        0.25 * (sharadar.TOTAL_LOSS_FACTOR - 1), rel=1e-9
    )
    # The prediction on the last bar buys at the final price and nothing moves after it;
    # the one dated a day later is for a ticker that is off the list.
    assert daily.loc[LAST_BAR, "gross"] == 0 and (daily.loc[day_after:, "gross"] == 0).all()
    assert result["max_drawdown"] < -0.2 and result["valid"]


# --- the baselines ---------------------------------------------------------------------------
def test_baselines_score_and_weight_the_tickers_on_the_list_only(changing):
    open_prices = load_prices()
    listed = tradable(open_prices)

    scores = momentum_12_1(open_prices).unstack("ticker")
    assert not (scores.notna() & ~listed.reindex_like(scores)).to_numpy().any()
    # FFF had prices all along, so it has a score on its first day on the list.
    assert np.isfinite(scores.loc[JOINS, "FFF"]) and np.isnan(scores.loc[LEAVES, "GGG"])

    weights = equal_weight(open_prices).unstack("ticker")
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert weights.loc[JOINS - pd.Timedelta(days=3)].count() == 7  # all but FFF
    assert np.isnan(weights.loc["2022-01-03", ["GGG", "HHH"]]).all()


def test_baselines_run_on_a_cache_without_the_index_fund(changing, capsys):
    results = run_baselines()
    assert BUY_AND_HOLD not in results and set(results) == {"equal_weight", "momentum_12_1"}
    assert all(result["valid"] for result in results.values())
    assert "outside the tradable universe" not in format_table(results)

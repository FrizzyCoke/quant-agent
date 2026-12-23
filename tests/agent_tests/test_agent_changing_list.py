"""The research agent on a cache whose stock list changes over time.

The harness applies the list itself: a model is fitted on, and scores are kept
for, only the days a ticker is tradable, whatever the strategy code does.
"""

import json

import numpy as np
import pandas as pd
import pytest

from agent import runner
from agent.demo_data import make_demo_prices
from agent.prompts import CHANGING_LIST_RULES, system_prompt
from agent.report import build_report
from agent.session import Session
from agent.tools import ResearchTools
from agent.training import TrainRequest, evaluate_run, load_predictions, train
from agent_tests.helpers import MOMENTUM, make_config, write_strategy
from data import sharadar, store

NOTE = sharadar.universe_note(10)
OFF_FROM = pd.Timestamp("2018-01-01")  # S08 drops off the list
ON_FROM = pd.Timestamp("2018-01-01")  # S09 comes onto it
IN_VIEW_FROM = pd.Timestamp("2016-07-01")  # S10 has no rows before this
LAST_BAR = pd.Timestamp("2018-06-15")  # S11 goes bankrupt
HORIZON = 10


def changing_panel() -> pd.DataFrame:
    """Twelve simulated stocks whose list changes the ways a real one does."""
    prices = make_demo_prices(n_tickers=12)
    dates = prices.index.get_level_values("date")
    tickers = prices.index.get_level_values("ticker")
    listed = np.ones(len(prices), dtype=bool)
    listed &= ~((tickers == "S08") & (dates >= OFF_FROM))
    listed &= ~((tickers == "S09") & (dates < ON_FROM))
    prices[store.UNIVERSE_COLUMN] = listed
    prices = prices[~((tickers == "S10") & (dates < IN_VIEW_FROM))]
    prices = prices[~((prices.index.get_level_values("ticker") == "S11")
                      & (prices.index.get_level_values("date") > LAST_BAR))]  # fmt: skip
    failed = pd.DataFrame(
        {"date": [LAST_BAR], "ticker": ["S11"], "action": ["bankruptcyliquidation"]}
    )
    prices, _ = sharadar.add_delisting_bars(prices, failed, dates.unique().sort_values())
    return prices


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return changing_panel()


@pytest.fixture
def changing_cache(tmp_path, monkeypatch, panel):
    """A price cache with a changing list, described in meta.json as the Sharadar build does."""
    directory = tmp_path / "cache"
    store.save_prices(panel, directory)
    meta = {"source": "Sharadar bulk files", "kind": "point_in_time", "universe_note": NOTE}
    (directory / store.META_FILE).write_text(json.dumps(meta))
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))
    return directory


def real_session(tmp_path, **overrides) -> Session:
    """A session on the cache the environment points at, not on the demo cache."""
    values = dict(demo=False, tickers=None)
    values.update(overrides)
    return Session.create(make_config(tmp_path, **values))


def flags(session: Session) -> pd.Series:
    return session.prices()[store.UNIVERSE_COLUMN]


# --- the building blocks ---------------------------------------------------------------------
def test_labels_follow_a_stock_to_its_last_bar(panel):
    window = panel[panel.index.get_level_values("date") <= "2018-12-31"]
    forward = runner.forward_returns(window, horizon=HORIZON)
    close = window["close"].unstack("ticker")
    days = close.index
    position = days.get_loc(LAST_BAR)
    final_price = close["S11"].dropna().iloc[-1]  # the bar that books the loss

    # Five days before the end: bought at the next close, and worth the final
    # price when the horizon is over. The label is there, and it is the loss.
    day = days[position - 5]
    expected = final_price / close.at[days[position - 4], "S11"] - 1
    assert forward.at[day, "S11"] == pytest.approx(expected) and expected < -0.99
    # A stock that lives on gets the plain forward return.
    assert forward.at[day, "S00"] == pytest.approx(
        close.at[days[position - 4 + HORIZON], "S00"] / close.at[days[position - 4], "S00"] - 1
    )
    # No label where the horizon runs past the end of the window, for anyone.
    assert forward.iloc[-(HORIZON + 1) :].isna().all().all()
    # And none before a ticker came into view.
    assert forward.loc[: IN_VIEW_FROM - pd.Timedelta(days=5), "S10"].isna().all()


def test_feature_rows_of_untradable_days_are_blanked(panel):
    features = pd.DataFrame({"a": 1.0, "b": 2.0}, index=panel.index)
    kept = runner.only_on_the_list(features, panel)
    listed = panel[store.UNIVERSE_COLUMN].to_numpy()
    assert kept[listed].notna().all().all() and kept[~listed].isna().all().all()
    assert (~listed).sum() > 1000
    # Without the column every row counts.
    fixed = panel.drop(columns=store.UNIVERSE_COLUMN)
    assert runner.on_the_list(fixed) is None
    assert runner.only_on_the_list(features, fixed) is features


# --- a training run --------------------------------------------------------------------------
def test_a_model_is_fitted_and_scored_on_tradable_days_only(changing_cache, tmp_path):
    session = real_session(tmp_path)
    file = write_strategy(session, "mom.py", MOMENTUM)
    outcome = train(
        session, TrainRequest(strategy_file=file, model="ridge", horizon=HORIZON, hypothesis="h")
    )
    assert outcome.ok, outcome.message
    record = outcome.record
    assert record.train["lookahead_check"].startswith("passed")
    assert record.train["validation_fit"]["ok"]

    # The fit (the last one, before the last dev period): every tradable row
    # of its window that has a label and a feature.
    prices, listed = session.prices(), flags(session)
    dates = prices.index.get_level_values("date")
    splits = session.splits
    in_fit = (dates >= splits.train_start) & (dates <= session.dev_periods()[-1].fit_end)
    fit_days = dates[in_fit].unique().sort_values()
    has_label = dates <= fit_days[-(HORIZON + 2)]
    has_feature = prices.groupby(level="ticker").cumcount() >= 5  # the 5-day reversal
    expected = int((in_fit & has_label & has_feature & listed).sum())
    assert record.train["n_train_rows"] == expected
    # S09 was off the list throughout the fit window, and S10 not yet in view for most of it.
    assert expected < int((in_fit & has_label & has_feature).sum()) - 400

    # The scores: one for every tradable row of dev, none for any other row.
    scores = load_predictions(session, record.run_id, "dev").dropna()
    in_dev = (dates >= session.dev_start()) & (dates <= splits.dev_end)
    assert scores.index.equals(prices.index[in_dev & listed.to_numpy()])
    by_ticker = scores.reset_index().groupby("ticker")["date"].agg(["min", "max"])
    assert by_ticker.loc["S08", "max"] < OFF_FROM <= by_ticker.loc["S09", "min"]
    assert by_ticker.loc["S11", "max"] == LAST_BAR
    assert record.train["pred_coverage"] == 1.0

    # The referee has nothing left to ignore.
    scored, _ = evaluate_run(session, record.run_id)
    metrics = scored.metrics
    assert metrics["valid"] and metrics["n_days"] > 700
    assert not any("outside the tradable universe" in w for w in metrics["warnings"])


def test_the_signal_model_ranks_the_tradable_tickers_only(changing_cache, tmp_path):
    session = real_session(tmp_path)
    file = write_strategy(session, "mom.py", MOMENTUM)
    outcome = train(session, TrainRequest(strategy_file=file, model="signal", hypothesis="h"))
    assert outcome.ok, outcome.message
    scores = load_predictions(session, outcome.record.run_id, "dev").dropna()
    listed = flags(session)
    assert listed.reindex(scores.index).all()
    # Z-scores are taken across the tradable tickers of the day: they average zero there.
    # (From 2018, when every tradable ticker has both features.)
    by_day = scores.groupby(level="date").mean().loc["2018-01-01":]
    assert len(by_day) > 400 and by_day.abs().max() < 1e-9
    # Missing values are reported among tradable rows: S09's untradable years do not count.
    assert outcome.record.train["feature_nan_frac_train"]["rev"] < 0.02


def test_strategy_code_can_use_the_flag(changing_cache, tmp_path):
    source = """
import pandas as pd

def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    mom = close.shift(21) / close.shift(126) - 1
    # The average over the tradable tickers of the day, as the market.
    market = mom[prices["in_universe"]].groupby(level="date").mean()
    return (mom - market.reindex(mom.index, level="date")).rename("rel").to_frame()
"""
    session = real_session(tmp_path)
    file = write_strategy(session, "rel.py", source)
    outcome = train(session, TrainRequest(strategy_file=file, model="signal", hypothesis="h"))
    assert outcome.ok, outcome.message
    assert outcome.record.train["lookahead_check"].startswith("passed")


# --- what the researcher and the human are told ----------------------------------------------
def test_the_researcher_is_told_how_the_list_works(changing_cache, tmp_path):
    session = real_session(tmp_path)
    assert session.backend.changing_list == NOTE
    prompt = system_prompt(session)
    assert NOTE in prompt and CHANGING_LIST_RULES.strip() in prompt
    assert "`in_universe`" in prompt

    described = ResearchTools(session)._describe_data({})["content"][0]["text"]
    assert NOTE in described and "in_universe: True on the days a ticker is tradable" in described
    assert "10 tickers on a typical day" in described
    report = build_report(session)
    assert "- Universe: individual stocks only" in report and NOTE in report


def test_a_fixed_list_is_described_as_before(tmp_path):
    session = Session.create(make_config(tmp_path))  # the demo cache
    assert session.backend.changing_list == ""
    prompt = system_prompt(session)
    assert "in_universe" not in prompt and "changes over time" not in prompt
    described = ResearchTools(session)._describe_data({})["content"][0]["text"]
    assert "in_universe" not in described

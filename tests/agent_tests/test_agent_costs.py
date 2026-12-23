"""The research agent on a cache that says how much each stock is traded.

The referee then charges a trading cost per stock. Nothing in the agent
computes a cost: these tests check that the column reaches strategy code,
that a run is scored with the cost per stock, and that the researcher, the
auditor and the reader of the report are told the rule.
"""

import json

import numpy as np
import pandas as pd
import pytest

from agent import auditor
from agent.demo_data import make_demo_prices
from agent.interfaces import BackendError
from agent.prompts import DOLLAR_VOLUME_RULES, system_prompt
from agent.report import build_report
from agent.session import Session
from agent.tools import ResearchTools
from agent.training import TrainRequest, evaluate_run, train
from agent_tests.helpers import MOMENTUM, make_config, write_strategy
from data import sharadar, store
from referee import costs

NOTE = sharadar.universe_note(12)


def panel_with_volume() -> pd.DataFrame:
    """Twelve simulated stocks, all tradable, each traded a third as much as the one before."""
    prices = make_demo_prices(n_tickers=12)
    tickers = prices.index.get_level_values("ticker")
    order = {ticker: k for k, ticker in enumerate(sorted(tickers.unique()))}
    prices[store.UNIVERSE_COLUMN] = True
    prices[store.DOLLAR_VOLUME_COLUMN] = 300e6 / 3.0 ** tickers.map(order).to_numpy()
    return prices


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return panel_with_volume()


def write_cache(directory, prices) -> None:
    store.save_prices(prices, directory)
    meta = {
        "source": "Sharadar bulk files",
        "kind": "point_in_time",
        "universe_note": NOTE,
        "volume": store.VOLUME_BASIS,
    }
    (directory / store.META_FILE).write_text(json.dumps(meta))


@pytest.fixture
def volume_cache(tmp_path, monkeypatch, panel):
    directory = tmp_path / "cache"
    write_cache(directory, panel)
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))
    return directory


def real_session(tmp_path, **overrides) -> Session:
    values = dict(demo=False, tickers=None)
    values.update(overrides)
    return Session.create(make_config(tmp_path, **values))


def test_the_backend_knows_the_rule_only_when_the_cache_has_the_column(volume_cache, tmp_path):
    assert store.has_dollar_volume()
    session = real_session(tmp_path)
    assert session.backend.cost_note == costs.describe()
    assert store.DOLLAR_VOLUME_COLUMN in session.prices().columns

    plain = tmp_path / "plain"
    assert not store.has_dollar_volume(plain)  # no cache there at all
    demo = Session.create(make_config(tmp_path / "demo"))
    assert demo.backend.cost_note == ""


def test_a_cache_without_the_column_is_another_dataset(volume_cache, tmp_path, monkeypatch, panel):
    with_column = real_session(tmp_path / "a").data_tag()
    other = tmp_path / "other_cache"
    write_cache(other, panel.drop(columns=store.DOLLAR_VOLUME_COLUMN))
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(other))
    assert not store.has_dollar_volume()
    session = real_session(tmp_path / "b")
    assert session.backend.cost_note == "" and session.data_tag() != with_column


def test_another_cost_rule_is_another_dataset(volume_cache, tmp_path, monkeypatch):
    before = real_session(tmp_path / "a").data_tag()
    monkeypatch.setattr(costs, "SPREAD_AT_REFERENCE_BPS", 25.0)
    assert real_session(tmp_path / "b").data_tag() != before


def test_a_run_is_scored_with_the_cost_of_each_stock(volume_cache, tmp_path, panel):
    session = real_session(tmp_path)
    file = write_strategy(session, "mom.py", MOMENTUM)
    outcome = train(session, TrainRequest(strategy_file=file, model="signal", hypothesis="h"))
    assert outcome.ok, outcome.message
    scored, _ = evaluate_run(session, outcome.record.run_id)
    metrics = scored.metrics
    assert metrics["valid"] and metrics["cost_model"] == "per_stock"
    # The rates run from 10.6 bps (the most traded) to 60 (the least): the
    # average paid lies between, well above the flat 10.
    rates = costs.cost_bps(panel[store.DOLLAR_VOLUME_COLUMN].groupby(level="ticker").first())
    assert rates.min() == pytest.approx(10 + 10 / np.sqrt(300)) and rates.max() == costs.MAX_BPS
    assert rates.min() + 1 < metrics["cost_bps"] < rates.max()


def test_strategy_code_can_use_the_column_and_passes_the_level_check(volume_cache, tmp_path):
    source = """
import numpy as np
import pandas as pd

def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    mom = close.shift(21) / close.shift(126) - 1
    size = np.log(prices["dollar_volume"])
    # Today's trading against the usual. In a cache built by data.sharadar both are
    # real dollars (tests/test_sharadar.py holds close x volume to that).
    busy = prices["close"] * prices["volume"] / prices["dollar_volume"]
    return pd.DataFrame({"mom": mom, "size": size, "busy": busy})
"""
    session = real_session(tmp_path)
    file = write_strategy(session, "size.py", source)
    outcome = train(session, TrainRequest(strategy_file=file, model="ridge", hypothesis="h"))
    assert outcome.ok, outcome.message
    assert outcome.record.train["lookahead_check"].startswith("passed")


def test_a_cache_that_does_not_state_its_volume_is_refused(volume_cache, tmp_path):
    """The column without the statement is an unfinished build, and the leak is back on it."""
    meta = store.read_meta()
    for wrong in (None, sharadar.SPLIT_VOLUME_BASIS):
        said = {k: v for k, v in meta.items() if k != "volume"} | (
            {"volume": wrong} if wrong else {}
        )
        (volume_cache / store.META_FILE).write_text(json.dumps(said))
        with pytest.raises(BackendError, match="unfinished version of the loader"):
            real_session(tmp_path / str(wrong))


def test_everyone_is_told_the_rule(volume_cache, tmp_path):
    session = real_session(tmp_path)
    rule = costs.describe()
    prompt = system_prompt(session)
    assert DOLLAR_VOLUME_RULES.format(cost_note=rule).strip() in prompt
    assert "`dollar_volume`" in prompt and "10 bps x sqrt($1 million / dollar_volume)" in prompt

    described = ResearchTools(session)._describe_data({})["content"][0]["text"]
    assert "dollar_volume: the median dollars of the stock traded per day" in described
    assert rule in described and "dollar_volume" in described.split("Columns: ")[1].splitlines()[0]

    assert rule in auditor.system_prompt(session)
    assert f"- Trading costs: by stock: {rule}." in build_report(session)


def test_a_cache_with_one_rate_is_described_as_before(tmp_path):
    session = Session.create(make_config(tmp_path))  # the demo cache
    prompt = system_prompt(session)
    assert "dollar_volume" not in prompt
    assert "dollar_volume" not in ResearchTools(session)._describe_data({})["content"][0]["text"]
    assert "dollar_volume" not in auditor.system_prompt(session)
    assert "- Trading costs: the same for every stock" in build_report(session)

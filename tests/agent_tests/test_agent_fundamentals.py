"""The research agent with company financials next to the prices.

Off by default: a session that does not ask for them works on exactly the
price panel it had before they existed. On: the panel has more columns, each
row holding what was known on its day, and the harness's look-ahead checks
cover them like any price.
"""

import json

import numpy as np
import pandas as pd
import pytest

import agent.settings
from agent import auditor, runner
from agent.demo_data import (
    make_demo_fundamentals,
    make_demo_prices,
    make_demo_reports,
    write_demo_cache,
)
from agent.interfaces import BackendError
from agent.library import dataset_line, describe_dataset
from agent.prompts import system_prompt
from agent.report import build_report
from agent.run import config_from, data_settings, main, parse_args
from agent.session import Session
from agent.settings import load_settings
from agent.tools import ResearchTools
from agent.training import TrainRequest, evaluate_run, load_predictions, train
from agent_tests.helpers import MOMENTUM, TICKERS, make_config, write_strategy
from data import fundamentals as F
from data import store

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]

# Value, an earnings surprise and growth, each as a ratio.
FINANCIALS = """
import pandas as pd

def build_features(prices):
    cap = prices["marketcap"].where(prices["marketcap"] > 0)
    cheap = (prices["netinc"] / cap).rename("earnings_yield")
    surprise = ((prices["netinc_q"] - prices["netinc_q_yago"]) / cap).rename("surprise")
    sales = prices["revenue"].groupby(level="ticker")
    growth = (prices["revenue"] / sales.shift(252) - 1).rename("growth")
    return pd.concat([cheap, surprise, growth], axis=1)
"""

# The next report, read a quarter early.
NEXT_REPORT = """
def build_features(prices):
    ahead = prices["netinc"].groupby(level="ticker").shift(-70)
    return (ahead / prices["marketcap"]).rename("peek").to_frame()
"""

# No shift at all, and still the future: the last value of each ticker's whole history.
LAST_KNOWN = """
def build_features(prices):
    final = prices["equity"].groupby(level="ticker").transform("last")
    return (final / prices["marketcap"]).rename("peek").to_frame()
"""


def request(file: str, **overrides) -> TrainRequest:
    values = dict(
        strategy_file=file,
        model="signal",
        params={},
        target="xs_demean",
        horizon=21,
        smooth_halflife=0.0,
        hypothesis="profitable and cheap companies do better | test",
    )
    values.update(overrides)
    return TrainRequest(**values)


@pytest.fixture
def plain(tmp_path) -> Session:
    return Session.create(make_config(tmp_path / "plain"))


@pytest.fixture
def rich(tmp_path) -> Session:
    return Session.create(make_config(tmp_path / "rich", fundamentals=True))


def text_of(result: dict) -> str:
    return result["content"][0]["text"]


# --- off by default: nothing changes ------------------------------------------------------
def test_a_session_has_no_financials_unless_it_asks(plain):
    assert plain.config.fundamentals is False
    assert list(plain.prices().columns) == PRICE_COLUMNS
    assert list(pd.read_parquet(plain.prices_file()).columns) == PRICE_COLUMNS
    # The cache does have them; the session just does not read them.
    assert plain.backend.has_fundamentals


def test_without_financials_the_panel_is_the_one_from_before_they_existed(plain, tmp_path):
    """Same rows, same values, same identity: earlier runs stay comparable."""
    cache = tmp_path / "old_cache"
    store.save_prices(make_demo_prices(), cache)  # a demo cache as older versions wrote it
    before = pd.read_parquet(cache / store.PRICES_FILE)
    expected = before[
        before.index.get_level_values("ticker").isin(TICKERS)
        & (before.index.get_level_values("date") >= "2015-01-01")
        & (before.index.get_level_values("date") <= plain.splits.validation_end)
    ]
    pd.testing.assert_frame_equal(plain.prices(), expected)


def test_turning_financials_on_is_another_dataset_with_the_same_prices(plain, rich):
    assert list(rich.prices().columns) == [*PRICE_COLUMNS, *F.COLUMNS]
    pd.testing.assert_frame_equal(rich.prices()[PRICE_COLUMNS], plain.prices())
    assert rich.data_tag() != plain.data_tag()
    assert describe_dataset(rich)["fundamentals"] is True
    assert describe_dataset(plain)["fundamentals"] is False
    assert "with company financials" in dataset_line(describe_dataset(rich))
    assert "financials" not in dataset_line(describe_dataset(plain))


def test_an_older_demo_cache_gets_financials_added_without_touching_its_prices(tmp_path):
    cache = tmp_path / "cache"
    store.save_prices(make_demo_prices(), cache)
    files = (store.PRICES_FILE, store.TEST_PRICES_FILE)
    before = {name: (cache / name).read_bytes() for name in files}
    write_demo_cache(cache)
    assert store.has_fundamentals(cache)
    assert {name: (cache / name).read_bytes() for name in files} == before


def test_the_prompt_and_the_tool_say_nothing_of_financials_when_they_are_off(plain):
    assert "financials" not in system_prompt(plain).lower()
    assert "marketcap" not in system_prompt(plain)
    assert "financials" not in text_of(ResearchTools(plain)._describe_data({})).lower()
    assert "marketcap" not in auditor.system_prompt(plain)
    assert "Company financials: not used" in build_report(plain)


def test_a_strategy_that_needs_financials_fails_clearly_without_them(plain):
    outcome = train(plain, request(write_strategy(plain, "f.py", FINANCIALS)))
    assert not outcome.ok and "marketcap" in outcome.message


# --- on: the columns, and what the researcher is told ---------------------------------------
def test_strategy_code_receives_the_financials_with_tickers_hidden(rich):
    panel = pd.read_parquet(rich.prices_file())
    assert list(panel.columns) == [*PRICE_COLUMNS, *F.COLUMNS]
    hidden, back = runner.hide_tickers(panel, seed=3)
    assert set(hidden.index.get_level_values("ticker")) == set(back)
    assert not set(back) & set(TICKERS)
    # Each row keeps its own company's numbers under the new label.
    some_id = sorted(back)[0]
    pd.testing.assert_series_equal(
        hidden.xs(some_id, level="ticker")["revenue"],
        panel.xs(back[some_id], level="ticker")["revenue"],
    )


def test_the_financials_stop_at_the_end_of_validation(rich):
    last = rich.prices().index.get_level_values("date").max()
    assert last <= pd.Timestamp(rich.splits.validation_end)
    # Not even a report filed in the test period reaches the panel.
    newest_filing = last - pd.to_timedelta(rich.prices()["days_since_report"].min(), unit="D")
    assert newest_filing < pd.Timestamp(rich.splits.test_start)


def test_the_researcher_is_told_the_columns_and_the_rule(rich):
    prompt = system_prompt(rich)
    for name, meaning in F.COLUMNS.items():
        assert f"- {name}: {meaning}" in prompt
    assert "filed before t" in prompt and "as first reported" in prompt
    assert "simulated company reports" in prompt
    assert "shift(252)" in prompt and "hindsight" in prompt.lower()
    # Price levels carry later splits and dividends: size comes from marketcap.
    assert "never close or volume as a level" in prompt and "- shares:" not in prompt

    described = text_of(ResearchTools(rich)._describe_data({}))
    assert "Company financials: 17 more columns" in described
    assert "marketcap: market value of the company" in described
    # The preview shows prices only: no company's own numbers are printed.
    preview = described.split("rows of the last day")[1].split("Strategy code receives")[0]
    assert "close" in preview and "revenue" not in preview and "marketcap" not in preview


def test_the_auditor_and_the_report_are_told_too(rich):
    brief = auditor.system_prompt(rich)
    assert "company financials as columns (revenue, gp," in brief
    assert "filed before t" in brief and "Financials used with hindsight" in brief
    assert "set against close or volume as a level" in brief
    report = build_report(rich)
    assert "Company financials: available to strategies" in report
    assert "filed before t" in report and "simulated company reports" in report


# --- on: training, and the look-ahead checks ------------------------------------------------
def test_a_strategy_built_on_financials_trains_and_is_scored(rich):
    outcome = train(rich, request(write_strategy(rich, "f.py", FINANCIALS)))
    assert outcome.ok, outcome.message
    info = outcome.record.train
    assert info["features"] == ["earnings_yield", "surprise", "growth"]
    assert "passed" in info["lookahead_check"] and info["validation_fit"]["ok"]
    assert info["pred_coverage"] > 0.9
    record, _ = evaluate_run(rich, outcome.record.run_id)
    assert record.metrics["valid"] is True and np.isfinite(record.metrics["sharpe"])
    scores = load_predictions(rich, outcome.record.run_id)
    assert set(scores.index.get_level_values("ticker")) <= set(TICKERS)


def test_financials_can_feed_a_fitted_model_next_to_price_features(rich):
    both = FINANCIALS.replace(
        "return pd.concat([cheap, surprise, growth], axis=1)",
        "close = prices['close'].groupby(level='ticker')\n"
        "    mom = (close.shift(21) / close.shift(252) - 1).rename('mom')\n"
        "    return pd.concat([cheap, surprise, growth, mom], axis=1)",
    )
    outcome = train(rich, request(write_strategy(rich, "both.py", both), model="ridge"))
    assert outcome.ok, outcome.message
    assert outcome.record.train["n_features"] == 4


@pytest.mark.parametrize("source", [NEXT_REPORT, LAST_KNOWN], ids=["shifted", "whole-history"])
def test_reading_a_later_report_is_rejected_as_look_ahead(rich, source):
    outcome = train(rich, request(write_strategy(rich, "peek.py", source)))
    assert not outcome.ok
    assert "Look-ahead detected" in outcome.message and "peek" in outcome.message
    assert outcome.record is None or outcome.record.status != "trained"


def test_a_price_only_strategy_scores_the_same_with_and_without_financials(plain, rich):
    scores = {}
    for name, session in (("plain", plain), ("rich", rich)):
        outcome = train(session, request(write_strategy(session, "m.py", MOMENTUM)))
        assert outcome.ok, outcome.message
        record, _ = evaluate_run(session, outcome.record.run_id)
        scores[name] = record.metrics
    for metric in ("sharpe", "ic", "turnover", "n_days"):
        assert scores["plain"][metric] == pytest.approx(scores["rich"][metric], rel=1e-9)


def test_the_simulated_reports_pass_the_point_in_time_check():
    prices = make_demo_prices(n_tickers=12)
    reports = make_demo_reports(n_tickers=12)
    panel = make_demo_fundamentals(prices, n_tickers=12)
    result = F.check_point_in_time(prices, reports, panel, max_tickers=None)
    assert result["ok"], result["violations"]
    # As with real companies: filed after the quarter ends, one stops, one never reports.
    assert ((reports["filed"] - reports["period"]).dt.days >= 20).all()
    assert panel.xs("S11", level="ticker").isna().all().all()
    stopped = panel.xs("S00", level="ticker")["revenue"]
    assert stopped.loc["2018"].notna().all() and stopped.loc["2022"].isna().all()


def test_the_demo_prices_did_not_change_when_reports_were_added_to_the_simulation():
    """The reports draw from a generator of their own. The numbers are from before the change."""
    prices = make_demo_prices(n_tickers=3)
    assert prices["close"].iloc[:3].round(6).tolist() == [50.113352, 50.251184, 49.624093]
    assert float(prices["volume"].sum()) == 6629293425.0
    assert float(prices["close"].sum()) == pytest.approx(356893.7984997231, rel=1e-12)


# --- asking for financials that are not there -------------------------------------------------
@pytest.fixture
def real_cache(tmp_path, monkeypatch):
    """A price cache of the session's own, not the demo's."""
    directory = tmp_path / "cache"
    store.save_prices(make_demo_prices(n_tickers=12), directory)
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))
    return directory


def test_asking_for_financials_the_cache_does_not_have_is_explained(real_cache, tmp_path):
    session = Session.create(make_config(tmp_path, demo=False, fundamentals=True))
    assert not session.backend.has_fundamentals
    with pytest.raises(BackendError, match="add-fundamentals"):
        session.prices()
    # Without the request the same cache works as ever.
    fine = Session.create(make_config(tmp_path / "fine", demo=False))
    assert list(fine.prices().columns) == PRICE_COLUMNS


def test_financials_built_for_other_prices_are_refused(real_cache, tmp_path):
    prices = make_demo_prices(n_tickers=12)
    earlier = prices[prices.index.get_level_values("date") < "2019-01-01"]
    store.save_fundamentals(make_demo_fundamentals(earlier, n_tickers=12), real_cache)
    session = Session.create(make_config(tmp_path, demo=False, fundamentals=True))
    with pytest.raises(BackendError, match="built for other prices"):
        session.prices()


def test_real_financials_name_their_source_in_the_report(real_cache, tmp_path):
    prices = make_demo_prices(n_tickers=12)
    store.save_fundamentals(make_demo_fundamentals(prices, n_tickers=12), real_cache)
    source = "Sharadar fundamentals table, as first reported (ARQ and ART rows)"
    (real_cache / store.META_FILE).write_text(json.dumps({"fundamentals": {"source": source}}))
    session = Session.create(make_config(tmp_path, demo=False, fundamentals=True))
    assert session.backend.fundamentals_source == source
    assert source in build_report(session) and source in system_prompt(session)


def test_the_command_line_says_how_to_get_financials(real_cache, tmp_path, capsys):
    code = main(["--goal", "g", "--fundamentals", "--quiet", "--workdir", str(tmp_path / "ws")])
    assert code == 2
    assert "python -m data.sharadar --add-fundamentals" in capsys.readouterr().err


# --- the switch: flag, settings file, and what a workspace remembers -----------------------
def test_the_switch_is_a_flag_and_a_setting(tmp_path):
    assert config_from(parse_args(["--goal", "g"])).fundamentals is False
    assert config_from(parse_args(["--goal", "g", "--fundamentals"])).fundamentals is True
    path = tmp_path / "settings.toml"
    path.write_text("[data]\nfundamentals = true\n")
    assert load_settings(path) == {"fundamentals": True}
    from_file = ["--goal", "g", "--settings", str(path)]
    assert config_from(parse_args(from_file)).fundamentals is True
    # The flag wins over the file, in both directions.
    assert config_from(parse_args([*from_file, "--no-fundamentals"])).fundamentals is False
    path.write_text('[data]\nfundamentals = "yes"\n')
    with pytest.raises(agent.settings.SettingsError, match="true or false"):
        load_settings(path)


def test_a_session_records_the_switch_and_later_commands_take_it_over(rich, capsys):
    assert data_settings(rich.config)["fundamentals"] is True
    rich.log.append("session", event="start", data=data_settings(rich.config))
    outcome = train(rich, request(write_strategy(rich, "f.py", FINANCIALS)))
    assert outcome.ok, outcome.message
    evaluate_run(rich, outcome.record.run_id)

    workdir = str(rich.config.workdir)
    library = ["--memory-dir", str(rich.config.memory_dir)]
    # No --fundamentals on the command line: the report still covers the run.
    assert main(["--workdir", workdir, "--report-only", *library]) == 0
    assert "with company financials" in capsys.readouterr().out
    report = rich.config.report_path.read_text()
    assert outcome.record.run_id in report and "Company financials: available" in report

    # Asked to report on the prices-only panel, there is nothing made on it.
    arguments = ["--workdir", workdir, "--report-only", "--no-fundamentals", "--quiet", *library]
    assert main(arguments) == 2
    assert "--fundamentals" in capsys.readouterr().err


def test_a_workspace_from_before_the_switch_is_reported_as_prices_only(plain, tmp_path, capsys):
    """Its log has no record of the switch. A settings file that now turns it on must not apply."""
    settings = data_settings(plain.config)
    del settings["fundamentals"]  # as sessions wrote it before
    plain.log.append("session", event="start", data=settings)
    outcome = train(plain, request(write_strategy(plain, "m.py", MOMENTUM)))
    assert outcome.ok, outcome.message
    evaluate_run(plain, outcome.record.run_id)

    path = tmp_path / "settings.toml"
    path.write_text("[data]\nfundamentals = true\n")
    arguments = ["--workdir", str(plain.config.workdir), "--report-only", "--settings", str(path)]
    assert main([*arguments, "--memory-dir", str(plain.config.memory_dir)]) == 0
    assert "without company financials" in capsys.readouterr().out
    report = plain.config.report_path.read_text()
    assert outcome.record.run_id in report and "Company financials: not used" in report

"""The research agent with the scores of company announcements next to the prices.

Off by default, like the company financials and the company events: a session
that does not ask for them works on exactly the price panel it had before
they existed. On: the panel has more columns, the look-ahead checks cover
them like any price, and everyone who reads a result made with them (the
researcher, the auditor, the reader of the report) is told that the model
that gave the scores may have known what happened next.
"""

import json

import numpy as np
import pandas as pd
import pytest

from agent import auditor
from agent.column_groups import SPECS, labels
from agent.config import COLUMN_GROUPS
from agent.demo_data import (
    make_demo_announcements,
    make_demo_prices,
    make_demo_scores,
    write_demo_cache,
)
from agent.interfaces import BackendError
from agent.library import dataset_line, describe_dataset, same_prices
from agent.prompts import GROUP_RULES, system_prompt
from agent.report import build_report
from agent.run import FLAG_FIELDS, config_from, data_settings, main, parse_args
from agent.session import Session
from agent.settings import LAYOUT, load_settings
from agent.tools import ResearchTools
from agent.training import TrainRequest, evaluate_run, train
from agent_tests.helpers import MOMENTUM, make_config, write_strategy
from data import announcements as A
from data import events as E
from data import store

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]

# A favourable text that is still fresh, and a tone better than the quarter before.
TEXTS = """
import numpy as np
import pandas as pd

def build_features(prices):
    fresh = np.exp(-prices["earn_text_age"].fillna(1000.0) / 30.0)
    tone = (prices["earn_text_tone"].fillna(0.0) * fresh).rename("tone")
    change = (prices["earn_text_tone_change"].fillna(0.0) * fresh).rename("change")
    plain = prices["earn_text_tone"] - prices["earn_text_hype"]
    day = plain.index.get_level_values("date")
    sober = (plain - plain.groupby(day).transform("mean")).fillna(0.0).rename("sober")
    return pd.concat([tone, change, sober], axis=1)
"""

# The tone of the next announcement, read before it is out.
NEXT_TONE = """
def build_features(prices):
    ahead = prices["earn_text_tone"].groupby(level="ticker").shift(-70)
    return ahead.fillna(0.0).rename("peek").to_frame()
"""

# No shift at all, and still the future: the mean tone of the whole history.
ALL_TONES = """
def build_features(prices):
    total = prices["earn_text_tone"].groupby(level="ticker").transform("mean")
    return total.fillna(0.0).rename("peek").to_frame()
"""


def request(file: str, **overrides) -> TrainRequest:
    values = dict(
        strategy_file=file,
        model="signal",
        params={},
        target="xs_demean",
        horizon=21,
        smooth_halflife=0.0,
        hypothesis="prices take in the tone of results slowly, uses announcement scores | test",
    )
    values.update(overrides)
    return TrainRequest(**values)


@pytest.fixture
def plain(tmp_path) -> Session:
    return Session.create(make_config(tmp_path / "plain"))


@pytest.fixture
def rich(tmp_path) -> Session:
    return Session.create(make_config(tmp_path / "rich", announcements=True))


@pytest.fixture
def everything(tmp_path) -> Session:
    config = make_config(tmp_path / "all", announcements=True, events=True, fundamentals=True)
    return Session.create(config)


def text_of(result: dict) -> str:
    return result["content"][0]["text"]


# --- off by default: nothing changes ------------------------------------------------------
def test_a_session_has_no_announcement_scores_unless_it_asks(plain):
    assert plain.config.announcements is False and plain.config.column_groups() == ()
    assert list(plain.prices().columns) == PRICE_COLUMNS
    assert list(pd.read_parquet(plain.prices_file()).columns) == PRICE_COLUMNS
    # The cache does have them; the session just does not read them.
    assert "announcements" in plain.backend.groups and plain.column_groups() == []


def test_nothing_is_said_of_the_scores_when_they_are_off(plain):
    for text in (system_prompt(plain), auditor.system_prompt(plain)):
        assert "earn_text_" not in text and "news_text_" not in text
        assert "announcement" not in text.lower()
    described = text_of(ResearchTools(plain)._describe_data({}))
    assert "earn_text_" not in described and "announcement" not in described.lower()
    assert "Announcement scores: not used." in build_report(plain)


def test_a_strategy_that_needs_the_scores_fails_clearly_without_them(plain):
    outcome = train(plain, request(write_strategy(plain, "t.py", TEXTS)))
    assert not outcome.ok and "earn_text_age" in outcome.message


def test_turning_the_scores_on_is_another_dataset_with_the_same_prices(plain, rich, everything):
    assert list(rich.prices().columns) == [*PRICE_COLUMNS, *A.EARNINGS_COLUMNS]
    pd.testing.assert_frame_equal(rich.prices()[PRICE_COLUMNS], plain.prices())
    assert everything.config.column_groups() == ("fundamentals", "events", "announcements")
    columns = list(everything.prices().columns)
    assert columns[-len(A.EARNINGS_COLUMNS) :] == list(A.EARNINGS_COLUMNS)
    assert columns.index("marketcap") < columns.index("days_since_earnings")
    assert len({plain.data_tag(), rich.data_tag(), everything.data_tag()}) == 3
    assert describe_dataset(rich)["announcements"] is True
    assert describe_dataset(rich)["events"] is False
    assert describe_dataset(plain)["announcements"] is False
    assert "with announcement scores" in dataset_line(describe_dataset(rich))
    assert "announcement" not in dataset_line(describe_dataset(plain))


def test_a_dataset_described_before_the_scores_existed_had_none(plain, rich):
    """Old library entries have no "announcements" key. They are prices without the scores."""
    now = {**describe_dataset(plain), "exact": True}
    before = {key: value for key, value in now.items() if key != "announcements"}
    assert same_prices(before, now)
    assert not same_prices(before, {**describe_dataset(rich), "exact": True})


def test_an_older_demo_cache_gets_the_scores_added_without_touching_what_it_has(tmp_path):
    cache = tmp_path / "cache"
    write_demo_cache(cache)
    store.remove_announcements(cache)
    files = (store.PRICES_FILE, store.TEST_PRICES_FILE, store.FUNDAMENTALS_FILE, store.EVENTS_FILE)
    before = {name: (cache / name).read_bytes() for name in files}
    assert not store.has_announcements(cache)
    write_demo_cache(cache)
    assert store.has_announcements(cache)
    assert {name: (cache / name).read_bytes() for name in files} == before


# --- on: what the researcher, the auditor and the reader are told ---------------------------
def test_the_researcher_is_told_the_columns_the_rule_and_the_doubt(rich):
    prompt = system_prompt(rich)
    for name in A.EARNINGS_COLUMNS:
        assert f"- {name}: {A.COLUMNS[name]}" in prompt
    # The demo scored results announcements only: the other columns are not promised.
    assert "- news_text_tone" not in prompt and "- news_text_count" not in prompt
    assert "SEC filing date before t" in prompt and "simulated scores" in prompt
    assert "may know the future" in prompt and "train the same file without them" in prompt
    assert "earn_text_age <= 30" in prompt and "a ticker whose features are all blank" in prompt
    assert "days_since_earnings count" in prompt

    described = text_of(ResearchTools(rich)._describe_data({}))
    assert f"Announcement scores: {len(A.EARNINGS_COLUMNS)} more columns" in described
    assert A.HINDSIGHT_NOTE in described
    assert "earn_text_tone: latest results announcement:" in described
    preview = described.split("rows of the last day")[1].split("Strategy code receives")[0]
    assert "close" in preview and "earn_text" not in preview


def test_the_auditor_treats_the_scores_as_a_standing_concern(rich):
    brief = auditor.system_prompt(rich)
    assert (
        "scores of company announcements as columns (earn_text_tone, earn_text_surprise," in brief
    )
    assert "news_text_" not in brief.split("where to look")[0].split("as columns (")[1][:400]
    assert "SEC filing date before t" in brief and "simulated scores" in brief
    assert "This is a standing concern under leakage" in brief
    assert 'give leakage at least "concern"' in brief
    assert "the replay checks cover dates, not what the scorer knew" in brief
    assert "company events as columns" not in brief


def test_the_report_carries_the_caution_wherever_the_scores_were_available(rich, plain):
    report = build_report(rich)
    assert "Announcement scores: available to strategies" in report
    assert f"**Caution.** {A.HINDSIGHT_NOTE}." in report
    assert "simulated scores (no text was read and no model was asked)" in report
    assert "Company events: not used." in report
    assert "Caution" not in build_report(plain)


def test_with_every_group_everyone_is_told_of_each(everything):
    prompt = system_prompt(everything)
    order = [
        prompt.index("the company financials, one column"),
        prompt.index("the company events, one column"),
        prompt.index("scores of the companies' own announcements, one column"),
    ]
    assert order == sorted(order)
    brief = auditor.system_prompt(everything)
    for words in ("company financials as columns", "company events as columns"):
        assert words in brief
    assert "scores of company announcements as columns" in brief
    report = build_report(everything)
    for label in ("Company financials", "Company events", "Announcement scores"):
        assert f"{label}: available" in report


def test_every_group_has_its_texts_and_its_switch_everywhere():
    assert tuple(SPECS) == COLUMN_GROUPS == ("fundamentals", "events", "announcements")
    assert set(GROUP_RULES) == set(auditor.GROUP_NOTES) == set(auditor.GROUP_CHECKS) == set(SPECS)
    spec = SPECS["announcements"]
    assert LAYOUT["data"]["announcements"][0] == "announcements"
    assert FLAG_FIELDS["announcements"] == "announcements"
    assert callable(getattr(store, spec.has)) and spec.build == "python -m data.edgar --build"
    for text in (GROUP_RULES["announcements"], auditor.GROUP_NOTES["announcements"]):
        assert "{columns}" in text and "{rule}" in text and "{source}" in text
    assert spec.caution == A.HINDSIGHT_NOTE + "."
    assert labels(["announcements", "fundamentals"]) == (
        "company financials and announcement scores"
    )
    # The module the agent reads the columns from names every column a cache may have.
    assert set(A.COLUMNS) == {*A.EARNINGS_COLUMNS, *A.NEWS_COLUMNS}


# --- on: training, and the look-ahead checks ------------------------------------------------
def test_a_strategy_built_on_the_scores_trains_and_is_scored(rich):
    outcome = train(rich, request(write_strategy(rich, "t.py", TEXTS)))
    assert outcome.ok, outcome.message
    info = outcome.record.train
    assert info["features"] == ["tone", "change", "sober"]
    assert "passed" in info["lookahead_check"] and info["validation_fit"]["ok"]
    assert info["level_check"] == "passed"
    assert info["pred_coverage"] > 0.9
    record, _ = evaluate_run(rich, outcome.record.run_id)
    assert record.metrics["valid"] is True and np.isfinite(record.metrics["sharpe"])


def test_the_scores_can_feed_a_fitted_model(rich):
    outcome = train(rich, request(write_strategy(rich, "t.py", TEXTS), model="ridge"))
    assert outcome.ok, outcome.message
    assert outcome.record.train["n_features"] == 3


@pytest.mark.parametrize("source", [NEXT_TONE, ALL_TONES], ids=["shifted", "whole-history"])
def test_reading_a_later_announcement_is_rejected_as_look_ahead(rich, source):
    outcome = train(rich, request(write_strategy(rich, "peek.py", source)))
    assert not outcome.ok
    assert "Look-ahead detected" in outcome.message and "peek" in outcome.message
    assert outcome.record is None or outcome.record.status != "trained"


def test_a_price_only_strategy_scores_the_same_with_and_without_the_scores(plain, rich):
    scores = {}
    for name, session in (("plain", plain), ("rich", rich)):
        outcome = train(session, request(write_strategy(session, "m.py", MOMENTUM)))
        assert outcome.ok, outcome.message
        record, _ = evaluate_run(session, outcome.record.run_id)
        scores[name] = record.metrics
    for metric in ("sharpe", "ic", "turnover", "n_days"):
        assert scores["plain"][metric] == pytest.approx(scores["rich"][metric], rel=1e-9)


def test_with_the_events_the_two_ages_of_the_results_agree(everything):
    """The demo dates both from one list of filings, so here they are equal where both exist."""
    panel = everything.prices()
    both = panel[["earn_text_age", "days_since_earnings"]].dropna()
    assert len(both) > 1000
    assert (both["earn_text_age"] == both["days_since_earnings"]).mean() > 0.99
    assert set(E.COLUMNS) & set(A.COLUMNS) == set()


# --- the simulated scores -------------------------------------------------------------------
def test_the_simulated_scores_pass_the_point_in_time_check():
    prices = make_demo_prices(n_tickers=12)
    scores = make_demo_scores(n_tickers=12)
    table = make_demo_announcements(prices, n_tickers=12)
    assert list(table.columns) == list(A.EARNINGS_COLUMNS) and table.index.equals(prices.index)
    assert A.check_point_in_time(prices, scores, table, kinds=(A.EARNINGS,))["ok"]
    assert scores["tone"].isna().mean() == pytest.approx(1 / 12, abs=0.05)
    whole = scores.dropna()
    assert set(whole["tone"]) <= {-2, -1, 0, 1, 2} and set(whole["hype"]) <= {0, 1, 2}
    # An announcement without scores blanks the scores and keeps the age.
    blank = table["earn_text_tone"].isna() & table["earn_text_age"].notna()
    assert 0.02 < blank.mean() < 0.2


# --- a real cache ---------------------------------------------------------------------------
@pytest.fixture
def real_cache(tmp_path, monkeypatch):
    """A price cache of the session's own, not the demo's."""
    directory = tmp_path / "cache"
    store.save_prices(make_demo_prices(n_tickers=12), directory)
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))
    return directory


def test_asking_for_scores_the_cache_does_not_have_is_explained(real_cache, tmp_path, capsys):
    session = Session.create(make_config(tmp_path, demo=False, announcements=True))
    assert "announcements" not in session.backend.groups
    with pytest.raises(BackendError, match=r"python -m data\.edgar --build"):
        session.prices()
    workdir = str(tmp_path / "ws2")
    assert main(["--goal", "g", "--announcements", "--quiet", "--workdir", workdir]) == 2
    assert "python -m data.edgar --build" in capsys.readouterr().err


def test_scores_built_for_other_prices_are_refused(real_cache, tmp_path):
    prices = make_demo_prices(n_tickers=12)
    earlier = prices[prices.index.get_level_values("date") < "2019-01-01"]
    store.save_announcements(make_demo_announcements(earlier, n_tickers=12), real_cache)
    session = Session.create(make_config(tmp_path, demo=False, announcements=True))
    with pytest.raises(BackendError, match="built for other prices"):
        session.prices()


def test_real_scores_name_the_model_that_gave_them(real_cache, tmp_path):
    prices = make_demo_prices(n_tickers=12)
    store.save_announcements(make_demo_announcements(prices, n_tickers=12), real_cache)
    source = "SEC EDGAR form 8-K press releases, each scored by the language model claude-haiku-5-5"
    meta = {"announcements": {"source": source, "model": "claude-haiku-5-5"}}
    (real_cache / store.META_FILE).write_text(json.dumps(meta))
    session = Session.create(make_config(tmp_path, demo=False, announcements=True))
    assert session.backend.groups["announcements"].source == source
    for text in (build_report(session), system_prompt(session), auditor.system_prompt(session)):
        assert source in text


def test_a_cache_with_both_kinds_of_announcement_is_described_with_both(real_cache, tmp_path):
    prices = make_demo_prices(n_tickers=12)
    scores = make_demo_scores(n_tickers=12)
    news = scores.dropna().assign(kind=A.OTHER)
    table, _ = A.build_panel(prices, pd.concat([scores, news], ignore_index=True))
    store.save_announcements(table, real_cache)
    session = Session.create(make_config(tmp_path, demo=False, announcements=True))
    assert list(session.prices().columns) == [*PRICE_COLUMNS, *A.COLUMNS]
    prompt = system_prompt(session)
    assert f"- news_text_count: {A.COLUMNS['news_text_count']}" in prompt
    assert "company press releases scored by a language model" in prompt  # no meta.json here


# --- the switch: flag, settings file, and what a workspace remembers -----------------------
def test_the_switch_is_a_flag_and_a_setting(tmp_path):
    assert config_from(parse_args(["--goal", "g"])).announcements is False
    assert config_from(parse_args(["--goal", "g", "--announcements"])).announcements is True
    path = tmp_path / "settings.toml"
    path.write_text("[data]\nannouncements = true\n")
    assert load_settings(path) == {"announcements": True}
    from_file = ["--goal", "g", "--settings", str(path)]
    assert config_from(parse_args(from_file)).announcements is True
    assert config_from(parse_args([*from_file, "--no-announcements"])).announcements is False


def test_a_session_records_the_switch_and_later_commands_take_it_over(rich, capsys):
    assert data_settings(rich.config)["announcements"] is True
    rich.log.append("session", event="start", data=data_settings(rich.config))
    outcome = train(rich, request(write_strategy(rich, "t.py", TEXTS)))
    assert outcome.ok, outcome.message
    evaluate_run(rich, outcome.record.run_id)

    workdir = str(rich.config.workdir)
    library = ["--memory-dir", str(rich.config.memory_dir)]
    # No --announcements on the command line: the report still covers the run.
    assert main(["--workdir", workdir, "--report-only", *library]) == 0
    assert "with announcement scores" in capsys.readouterr().out
    report = rich.config.report_path.read_text()
    assert outcome.record.run_id in report and "Announcement scores: available" in report
    assert A.HINDSIGHT_NOTE in report

    arguments = ["--workdir", workdir, "--report-only", "--no-announcements", "--quiet", *library]
    assert main(arguments) == 2
    assert "--announcements" in capsys.readouterr().err

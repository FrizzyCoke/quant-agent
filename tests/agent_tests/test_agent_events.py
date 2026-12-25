"""The research agent with company events next to the prices.

Off by default, like the company financials: a session that does not ask for
them works on exactly the price panel it had before they existed. On: the
panel has more columns, each row holding what had been filed before its day,
the look-ahead checks cover them like any price, and the codes of sector and
industry are reshuffled for every strategy file.
"""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from agent import auditor, runner
from agent.column_groups import SPECS, labels
from agent.config import COLUMN_GROUPS
from agent.demo_data import (
    make_demo_events,
    make_demo_filings,
    make_demo_groups,
    make_demo_prices,
    make_demo_trades,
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
from agent.training import TrainRequest, evaluate_run, load_predictions, train
from agent_tests.helpers import MOMENTUM, TICKERS, make_config, write_strategy
from data import events as E
from data import fundamentals as F
from data import store

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]

# Recent results that the market liked, insiders buying, and momentum against
# the company's own sector.
EVENTS = """
import numpy as np
import pandas as pd

def build_features(prices):
    fresh = np.exp(-prices["days_since_earnings"].fillna(1000.0) / 30.0)
    drift = (prices["earnings_reaction"].fillna(0.0) * fresh).rename("drift")
    net = prices["insider_buyers_90d"].fillna(0.0) - prices["insider_sellers_90d"].fillna(0.0)
    insiders = net.rename("insiders")
    trouble = (prices["days_since_trouble"] <= 60).astype(float).rename("trouble")
    close = prices["close"].groupby(level="ticker")
    momentum = close.shift(21) / close.shift(252) - 1
    day = momentum.index.get_level_values("date")
    peers = momentum.groupby([day, prices["sector"]]).transform("mean")
    against = (momentum - peers).rename("against_sector")
    return pd.concat([drift, insiders, trouble, against], axis=1)
"""

# The reaction to the next results, read before they are out.
NEXT_REACTION = """
def build_features(prices):
    ahead = prices["earnings_reaction"].groupby(level="ticker").shift(-70)
    return ahead.fillna(0.0).rename("peek").to_frame()
"""

# No shift at all, and still the future: every purchase of the whole history.
ALL_PURCHASES = """
def build_features(prices):
    total = prices["insider_buyers_90d"].groupby(level="ticker").transform("sum")
    return total.rename("peek").to_frame()
"""

# One sector picked out by its number.
# The age of the last trouble as it comes, blank for most tickers.
RAW_AGE = """
def build_features(prices):
    return prices["days_since_trouble"].rename("age").to_frame()
"""

ONE_SECTOR = """
def build_features(prices):
    return (prices["sector"] == 3.0).astype(float).rename("chosen").to_frame()
"""


def request(file: str, **overrides) -> TrainRequest:
    values = dict(
        strategy_file=file,
        model="signal",
        params={},
        target="xs_demean",
        horizon=21,
        smooth_halflife=0.0,
        hypothesis="prices keep drifting the way they reacted to results | test",
    )
    values.update(overrides)
    return TrainRequest(**values)


@pytest.fixture
def plain(tmp_path) -> Session:
    return Session.create(make_config(tmp_path / "plain"))


@pytest.fixture
def rich(tmp_path) -> Session:
    return Session.create(make_config(tmp_path / "rich", events=True))


@pytest.fixture
def both(tmp_path) -> Session:
    return Session.create(make_config(tmp_path / "both", events=True, fundamentals=True))


def text_of(result: dict) -> str:
    return result["content"][0]["text"]


# --- off by default: nothing changes ------------------------------------------------------
def test_a_session_has_no_events_unless_it_asks(plain):
    assert plain.config.events is False and plain.config.column_groups() == ()
    assert list(plain.prices().columns) == PRICE_COLUMNS
    assert list(pd.read_parquet(plain.prices_file()).columns) == PRICE_COLUMNS
    # The cache does have them; the session just does not read them.
    assert "events" in plain.backend.groups and plain.column_groups() == []


def test_the_prompt_and_the_tool_say_nothing_of_events_when_they_are_off(plain):
    for text in (system_prompt(plain), auditor.system_prompt(plain)):
        assert "company events" not in text.lower() and "earnings_reaction" not in text
        assert "insider_" not in text and "days_since_" not in text
    described = text_of(ResearchTools(plain)._describe_data({}))
    assert "events" not in described.lower() and "insider_" not in described
    report = build_report(plain)
    assert "Company events: not used." in report and "Company financials: not used." in report


def test_a_strategy_that_needs_events_fails_clearly_without_them(plain):
    outcome = train(plain, request(write_strategy(plain, "e.py", EVENTS)))
    assert not outcome.ok and "days_since_earnings" in outcome.message


def test_turning_events_on_is_another_dataset_with_the_same_prices(plain, rich, both):
    assert list(rich.prices().columns) == [*PRICE_COLUMNS, *E.COLUMNS]
    pd.testing.assert_frame_equal(rich.prices()[PRICE_COLUMNS], plain.prices())
    # With both groups: the financials first, then the events, whatever the order asked.
    assert list(both.prices().columns) == [*PRICE_COLUMNS, *F.COLUMNS, *E.COLUMNS]
    assert both.config.column_groups() == ("fundamentals", "events")
    assert len({plain.data_tag(), rich.data_tag(), both.data_tag()}) == 3
    assert describe_dataset(rich)["events"] is True
    assert describe_dataset(rich)["fundamentals"] is False
    assert describe_dataset(plain)["events"] is False
    assert "with company events" in dataset_line(describe_dataset(rich))
    line = dataset_line(describe_dataset(both))
    assert "with company financials" in line and "with company events" in line
    assert "events" not in dataset_line(describe_dataset(plain))


def test_a_dataset_described_before_events_existed_had_none(plain, rich):
    """Old library entries have no "events" key. They are prices without events."""
    now = {**describe_dataset(plain), "exact": True}
    before = {key: value for key, value in now.items() if key != "events"}
    assert same_prices(before, now)
    assert not same_prices(before, {**describe_dataset(rich), "exact": True})
    # The same for a description from before the financials were recorded.
    older = {key: value for key, value in before.items() if key != "fundamentals"}
    assert same_prices(older, now)


def test_an_older_demo_cache_gets_events_added_without_touching_its_prices(tmp_path):
    cache = tmp_path / "cache"
    store.save_prices(make_demo_prices(), cache)
    store.save_fundamentals(make_demo_events(make_demo_prices())[["sector"]], cache)  # any table
    files = (store.PRICES_FILE, store.TEST_PRICES_FILE, store.FUNDAMENTALS_FILE)
    before = {name: (cache / name).read_bytes() for name in files}
    write_demo_cache(cache)
    assert store.has_events(cache)
    assert {name: (cache / name).read_bytes() for name in files} == before


# --- on: the columns, and what the researcher is told ---------------------------------------
def test_strategy_code_receives_the_events_with_tickers_hidden(rich):
    panel = pd.read_parquet(rich.prices_file())
    assert list(panel.columns) == [*PRICE_COLUMNS, *E.COLUMNS]
    hidden, back = runner.hide_tickers(panel, seed=3)
    assert not set(back) & set(TICKERS)
    some_id = sorted(back)[0]
    for column in ("days_since_earnings", "earnings_reaction", "insider_buyers_365d"):
        pd.testing.assert_series_equal(
            hidden.xs(some_id, level="ticker")[column],
            panel.xs(back[some_id], level="ticker")[column],
        )


def test_sector_and_industry_codes_are_reshuffled_for_every_strategy_file(rich):
    panel = pd.read_parquet(rich.prices_file())
    assert runner.LABEL_COLUMNS == E.GROUP_COLUMNS
    seen = set()
    for seed in range(8):
        hidden, back = runner.hide_tickers(panel, seed=seed)
        real = hidden.rename(index=back, level="ticker").sort_index()
        for column in runner.LABEL_COLUMNS:
            pairs = pd.DataFrame({"was": panel[column], "now": real[column]}).dropna()
            # The same rows belong together as before: one code for one code.
            assert pairs.groupby("was")["now"].nunique().eq(1).all()
            assert pairs.groupby("now")["was"].nunique().eq(1).all()
            assert set(pairs["now"]) == set(range(pairs["was"].nunique()))
            assert real[column].isna().equals(panel[column].isna())
            assert real[column].dtype == panel[column].dtype
        seen.add(tuple(real["sector"].iloc[:40].tolist()))
        again, _ = runner.hide_tickers(panel, seed=seed)
        pd.testing.assert_frame_equal(again, hidden)  # the same file sees the same codes
    assert len(seen) > 1  # and another file sees others
    # Nothing but the labels and the tickers is touched.
    others = [name for name in panel.columns if name not in runner.LABEL_COLUMNS]
    pd.testing.assert_frame_equal(real[others], panel[others])


def test_a_panel_without_labels_is_hidden_as_before(plain):
    panel = pd.read_parquet(plain.prices_file())
    hidden, back = runner.hide_tickers(panel, seed=3)
    pd.testing.assert_frame_equal(hidden.rename(index=back, level="ticker").sort_index(), panel)


def test_the_events_come_from_the_open_file_and_stop_at_the_end_of_validation(rich, monkeypatch):
    def sealed(*args, **kwargs):
        raise AssertionError("a session must not open the sealed events")

    monkeypatch.setattr(store, "read_sealed_events", sealed)
    panel = rich.prices()
    assert panel.index.get_level_values("date").max() <= pd.Timestamp(rich.splits.validation_end)
    # The values are those of the open file, row for row.
    file = rich.config.state_dir / "demo_cache" / store.EVENTS_FILE
    stored = pd.read_parquet(file).reindex(panel.index)
    pd.testing.assert_frame_equal(panel[list(E.COLUMNS)], stored[list(E.COLUMNS)])


def test_a_loader_that_returns_later_rows_is_cut_at_the_end_of_validation(rich):
    """Belt and braces: the backend does not rely on the loader to stop in time."""
    end = pd.Timestamp(rich.splits.validation_end)
    group = rich.backend.groups["events"]
    seen = {}

    def generous(tickers=None, start=None, end=None):
        table = group.load_fn(tickers=tickers, start=start, end=end)
        days = table.index.get_level_values("date")
        late = table.loc[days == days.max()]
        late = late.rename(index=lambda day: day + pd.Timedelta(days=400), level="date")
        seen["late"] = late.index
        return pd.concat([table, late])

    rich.backend.groups["events"] = replace(group, load_fn=generous)
    panel = rich.prices()
    assert len(seen["late"]) and panel.index.get_level_values("date").max() <= end


def test_the_researcher_is_told_the_columns_and_the_rule(rich):
    prompt = system_prompt(rich)
    for name, meaning in E.COLUMNS.items():
        assert f"- {name}: {meaning}" in prompt
    assert "filings made before t" in prompt and "simulated filings and insider trades" in prompt
    assert 'read a blank as "no event"' in prompt and "reshuffled for every strategy file" in prompt
    # What is not strictly point-in-time is said, to the researcher and to the auditor.
    assert "the labels companies carry today" in prompt
    assert "the labels are those companies carry today" in auditor.system_prompt(rich)
    assert "hindsight" in prompt.lower() and "marketcap: market value" not in prompt

    described = text_of(ResearchTools(rich)._describe_data({}))
    assert f"Company events: {len(E.COLUMNS)} more columns" in described
    assert "earnings_reaction: the stock's return over the three trading days" in described
    assert "Money is in US dollars" not in described  # the note of the financials
    # The preview shows prices only: no company's own numbers are printed.
    preview = described.split("rows of the last day")[1].split("Strategy code receives")[0]
    assert "close" in preview and "sector" not in preview and "insider" not in preview


def test_with_both_groups_the_researcher_is_told_of_both(both):
    prompt = system_prompt(both)
    assert prompt.index("the company financials, one column") < prompt.index(
        "the company events, one column"
    )
    described = text_of(ResearchTools(both)._describe_data({}))
    assert "Company financials: 17 more columns" in described
    assert f"Company events: {len(E.COLUMNS)} more columns" in described
    assert "Money is in US dollars" in described
    brief = auditor.system_prompt(both)
    assert "company financials as columns" in brief and "company events as columns" in brief
    report = build_report(both)
    assert "Company financials: available" in report and "Company events: available" in report


def test_the_auditor_and_the_report_are_told_too(rich):
    brief = auditor.system_prompt(rich)
    assert "company events as columns (days_since_earnings, earnings_reaction," in brief
    assert "filings made before t" in brief and "Events used with hindsight" in brief
    assert "codes are for grouping only" in brief
    assert "company financials as columns" not in brief
    report = build_report(rich)
    assert "Company events: available to strategies" in report
    assert "filings made before t" in report and "simulated filings and insider trades" in report
    assert "Company financials: not used." in report


def test_every_group_has_its_texts_and_its_switch_everywhere():
    """What a new group of columns needs, so that a third one is not half added."""
    assert tuple(SPECS) == COLUMN_GROUPS == ("fundamentals", "events", "announcements")
    assert set(GROUP_RULES) == set(auditor.GROUP_NOTES) == set(auditor.GROUP_CHECKS) == set(SPECS)
    for key, spec in SPECS.items():
        assert LAYOUT["data"][key][0] == key and FLAG_FIELDS[key] == key
        assert getattr(make_config_defaults(), key) is False
        assert callable(getattr(store, spec.has)) and spec.build.startswith("python -m data.")
        for text in (GROUP_RULES[key], auditor.GROUP_NOTES[key]):
            assert "{columns}" in text and "{rule}" in text and "{source}" in text
    assert labels(["events", "fundamentals"]) == "company financials and company events"


def make_config_defaults():
    return config_from(parse_args(["--goal", "g"]))


# --- on: training, and the look-ahead checks ------------------------------------------------
def test_a_strategy_built_on_events_trains_and_is_scored(rich):
    outcome = train(rich, request(write_strategy(rich, "e.py", EVENTS)))
    assert outcome.ok, outcome.message
    info = outcome.record.train
    assert info["features"] == ["drift", "insiders", "trouble", "against_sector"]
    assert "passed" in info["lookahead_check"] and info["validation_fit"]["ok"]
    assert info["level_check"] == "passed"
    assert info["pred_coverage"] > 0.9
    record, _ = evaluate_run(rich, outcome.record.run_id)
    assert record.metrics["valid"] is True and np.isfinite(record.metrics["sharpe"])
    scores = load_predictions(rich, outcome.record.run_id)
    assert set(scores.index.get_level_values("ticker")) <= set(TICKERS)


def test_events_can_feed_a_fitted_model(rich):
    outcome = train(rich, request(write_strategy(rich, "e.py", EVENTS), model="ridge"))
    assert outcome.ok, outcome.message
    assert outcome.record.train["n_features"] == 4


@pytest.mark.parametrize("source", [NEXT_REACTION, ALL_PURCHASES], ids=["shifted", "whole-history"])
def test_reading_a_later_filing_is_rejected_as_look_ahead(rich, source):
    outcome = train(rich, request(write_strategy(rich, "peek.py", source)))
    assert not outcome.ok
    assert "Look-ahead detected" in outcome.message and "peek" in outcome.message
    assert outcome.record is None or outcome.record.status != "trained"


def test_a_sector_picked_out_by_number_is_another_sector_in_the_next_file(rich):
    """The code cannot be known in advance: the same number names other companies."""
    # The shuffle depends on a secret of the workspace. A fixed one here, so that the test
    # does not fail on the one draw in a hundred in which four files agree.
    rich.config.ticker_salt_path.parent.mkdir(parents=True, exist_ok=True)
    rich.config.ticker_salt_path.write_text("a fixed secret for this test", encoding="utf-8")
    chosen = []
    for name in ("one.py", "two.py", "three.py", "four.py"):
        source = ONE_SECTOR + f"\n# {name}\n"  # an edited file: a new shuffle
        outcome = train(rich, request(write_strategy(rich, name, source)))
        assert outcome.ok, outcome.message
        scores = load_predictions(rich, outcome.record.run_id)
        last = scores[scores.index.get_level_values("date") == scores.index.levels[0][-1]]
        chosen.append(frozenset(last[last > last.min()].index.get_level_values("ticker")))
    assert len(set(chosen)) > 1


def test_a_signal_on_a_raw_age_ranks_only_the_tickers_with_an_event(rich):
    """What the researcher and the auditor are told of blanks in a signal is what happens."""
    outcome = train(rich, request(write_strategy(rich, "raw.py", RAW_AGE)))
    assert outcome.ok, outcome.message
    column = rich.prices()["days_since_trouble"]
    assert outcome.record.train["pred_coverage"] < 0.6
    assert outcome.record.train["pred_coverage"] == pytest.approx(column.notna().mean(), abs=0.1)
    for text in (system_prompt(rich), auditor.system_prompt(rich)):
        assert "a ticker whose features are all blank" in text and "lightgbm gets the blank" in text


def test_a_session_describes_only_the_columns_its_panel_holds(rich):
    """A group may describe more columns than a cache was built with."""
    group = rich.backend.groups["events"]
    more = {**group.columns, "not_built_here": "a column this cache does not have"}
    rich.backend.groups["events"] = replace(group, columns=more)
    (described,) = rich.column_groups()
    assert list(described.columns) == list(E.COLUMNS)
    assert "not_built_here" not in system_prompt(rich)
    assert "not_built_here" not in text_of(ResearchTools(rich)._describe_data({}))


def test_a_price_only_strategy_scores_the_same_with_and_without_events(plain, rich):
    scores = {}
    for name, session in (("plain", plain), ("rich", rich)):
        outcome = train(session, request(write_strategy(session, "m.py", MOMENTUM)))
        assert outcome.ok, outcome.message
        record, _ = evaluate_run(session, outcome.record.run_id)
        scores[name] = record.metrics
    for metric in ("sharpe", "ic", "turnover", "n_days"):
        assert scores["plain"][metric] == pytest.approx(scores["rich"][metric], rel=1e-9)


def test_the_simulated_events_pass_the_point_in_time_check():
    prices = make_demo_prices(n_tickers=12)
    filings, trades = make_demo_filings(n_tickers=12), make_demo_trades(n_tickers=12)
    panel = make_demo_events(prices, n_tickers=12)
    result = E.check_point_in_time(prices, filings, trades, panel, max_tickers=None)
    assert result["ok"], result["violations"]
    # As with real companies: results every quarter, one company with nothing on record,
    # one that changed its industry.
    quiet = panel.xs("S11", level="ticker")
    assert quiet["days_since_earnings"].isna().all() and (quiet["filings_90d"].dropna() == 0).all()
    assert panel.xs("S01", level="ticker")["days_since_earnings"].max() < 150
    moved = panel.xs("S00", level="ticker")["industry"]
    assert moved.loc["2015"].eq(0).all() and moved.loc["2017"].eq(6).all()
    assert set(make_demo_groups(12)["sector"]) == {0.0, 1.0, 2.0, 3.0, 4.0}


def test_insiders_of_the_demo_buy_more_when_their_company_does_well():
    """Something for a strategy to find, as momentum is in the prices."""
    prices = make_demo_prices()
    panel = make_demo_events(prices)
    close = prices["close"].groupby(level="ticker")
    ahead = close.shift(-63) / close.shift(-1) - 1
    buying = panel["insider_buyers_90d"] > 0
    assert ahead[buying].mean() > ahead[~buying].mean()


def test_the_demo_prices_did_not_change_when_events_were_added_to_the_simulation():
    """The events draw from generators of their own. The numbers are from before the change."""
    prices = make_demo_prices(n_tickers=3)
    assert prices["close"].iloc[:3].round(6).tolist() == [50.113352, 50.251184, 49.624093]
    assert float(prices["volume"].sum()) == 6629293425.0
    assert float(prices["close"].sum()) == pytest.approx(356893.7984997231, rel=1e-12)


# --- asking for events that are not there -----------------------------------------------------
@pytest.fixture
def real_cache(tmp_path, monkeypatch):
    """A price cache of the session's own, not the demo's."""
    directory = tmp_path / "cache"
    store.save_prices(make_demo_prices(n_tickers=12), directory)
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))
    return directory


def test_asking_for_events_the_cache_does_not_have_is_explained(real_cache, tmp_path):
    session = Session.create(make_config(tmp_path, demo=False, events=True))
    assert "events" not in session.backend.groups
    with pytest.raises(BackendError, match="add-events"):
        session.prices()
    fine = Session.create(make_config(tmp_path / "fine", demo=False))
    assert list(fine.prices().columns) == PRICE_COLUMNS


def test_events_built_for_other_prices_are_refused(real_cache, tmp_path):
    prices = make_demo_prices(n_tickers=12)
    earlier = prices[prices.index.get_level_values("date") < "2019-01-01"]
    store.save_events(make_demo_events(earlier, n_tickers=12), real_cache)
    session = Session.create(make_config(tmp_path, demo=False, events=True))
    with pytest.raises(BackendError, match="built for other prices"):
        session.prices()


def test_real_events_name_their_source_in_the_report(real_cache, tmp_path):
    prices = make_demo_prices(n_tickers=12)
    store.save_events(make_demo_events(prices, n_tickers=12), real_cache)
    source = "Sharadar events table (SEC form 8-K items by filing day)"
    (real_cache / store.META_FILE).write_text(json.dumps({"events": {"source": source}}))
    session = Session.create(make_config(tmp_path, demo=False, events=True))
    assert session.backend.groups["events"].source == source
    assert source in build_report(session) and source in system_prompt(session)


def test_the_command_line_says_how_to_get_events(real_cache, tmp_path, capsys):
    code = main(["--goal", "g", "--events", "--quiet", "--workdir", str(tmp_path / "ws")])
    assert code == 2
    assert "python -m data.sharadar --add-events" in capsys.readouterr().err


def test_an_unknown_group_of_columns_is_refused(plain):
    with pytest.raises(ValueError, match="groups must be among"):
        plain.backend.load_prices(tickers=TICKERS, groups=("news",))


# --- the switch: flag, settings file, and what a workspace remembers -----------------------
def test_the_switch_is_a_flag_and_a_setting(tmp_path):
    assert config_from(parse_args(["--goal", "g"])).events is False
    assert config_from(parse_args(["--goal", "g", "--events"])).events is True
    both = config_from(parse_args(["--goal", "g", "--events", "--fundamentals"]))
    assert both.column_groups() == ("fundamentals", "events")
    path = tmp_path / "settings.toml"
    path.write_text("[data]\nevents = true\n")
    assert load_settings(path) == {"events": True}
    from_file = ["--goal", "g", "--settings", str(path)]
    assert config_from(parse_args(from_file)).events is True
    assert config_from(parse_args([*from_file, "--no-events"])).events is False


def test_a_session_records_the_switch_and_later_commands_take_it_over(rich, capsys):
    assert data_settings(rich.config)["events"] is True
    assert data_settings(rich.config)["fundamentals"] is False
    rich.log.append("session", event="start", data=data_settings(rich.config))
    outcome = train(rich, request(write_strategy(rich, "e.py", EVENTS)))
    assert outcome.ok, outcome.message
    evaluate_run(rich, outcome.record.run_id)

    workdir = str(rich.config.workdir)
    library = ["--memory-dir", str(rich.config.memory_dir)]
    # No --events on the command line: the report still covers the run.
    assert main(["--workdir", workdir, "--report-only", *library]) == 0
    assert "with company events" in capsys.readouterr().out
    report = rich.config.report_path.read_text()
    assert outcome.record.run_id in report and "Company events: available" in report

    # Asked to report on the panel without them, there is nothing made on it.
    arguments = ["--workdir", workdir, "--report-only", "--no-events", "--quiet", *library]
    assert main(arguments) == 2
    assert "--events" in capsys.readouterr().err


def test_a_workspace_from_before_the_switch_is_reported_without_events(plain, tmp_path, capsys):
    """Its log has no record of the switch. A settings file that now turns it on must not apply."""
    settings = data_settings(plain.config)
    del settings["events"]  # as sessions wrote it before
    plain.log.append("session", event="start", data=settings)
    outcome = train(plain, request(write_strategy(plain, "m.py", MOMENTUM)))
    assert outcome.ok, outcome.message
    evaluate_run(plain, outcome.record.run_id)

    path = tmp_path / "settings.toml"
    path.write_text("[data]\nevents = true\n")
    arguments = ["--workdir", str(plain.config.workdir), "--report-only", "--settings", str(path)]
    assert main([*arguments, "--memory-dir", str(plain.config.memory_dir)]) == 0
    assert "without company events" in capsys.readouterr().out
    report = plain.config.report_path.read_text()
    assert outcome.record.run_id in report and "Company events: not used" in report

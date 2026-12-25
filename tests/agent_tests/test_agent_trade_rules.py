"""A buy-only session and the trade_rules tool, on demo data.

The book itself (which names are held, how much of each, when a trade is
made) is tested on its own in tests/test_portfolio.py. Here a buy-only
session is followed through the code the researcher's tools call: the market
as the baseline, runs scored with the standard book, other rules on stored
scores, and from there to the shortlist, the auditor, the report, the library
and a rerun.
"""

import asyncio
import dataclasses
import json
import shutil

import numpy as np
import pytest

from agent import auditor
from agent import blend as blend_module
from agent.audit import build_case
from agent.blend import confirmed, is_blend, make_blend
from agent.blendmath import parse_recipe
from agent.book import (
    LONG_ONLY_STANDARD,
    MARKET_FILE,
    MARKET_LABEL,
    MARKET_RULES,
    MOMENTUM_LABEL,
    bar,
    baseline_label,
    book_of_baseline,
    fingerprint_with_rules,
    rules_text,
    run_fingerprint,
    standard_rules,
    starting_rules,
)
from agent.budget import BudgetTracker
from agent.config import BOOK_CHOICES, DEFAULT_BOOK, RESEARCH_TOOLS, AgentConfig, mcp_tool_name
from agent.hooks import GuardPolicy
from agent.library import (
    attach,
    build_snapshot,
    dataset_line,
    earlier_search,
    file_workspace,
    settings_line,
)
from agent.noise import expected_best_of, luck_allowance
from agent.paired import lead_test, stored_returns, typical_lead_error
from agent.prompts import kickoff_prompt, system_prompt
from agent.recall import OTHER_BOOK, digest, render_tried
from agent.report import build_report
from agent.rerun import RerunError, read_source
from agent.research_log import ResearchLog, on_data, ranked, summarize
from agent.run import config_from, main, parse_args, recorded_book
from agent.runner import DEV_PREDICTIONS, VALIDATION_PREDICTIONS
from agent.session import Session
from agent.shortlist import contenders, pick_shortlist, score_shortlist
from agent.tools import ResearchTools
from agent.traderules import (
    SETTINGS as RULE_SETTINGS,
)
from agent.traderules import (
    _names,
    against_market,
    apply_rules,
    book_lines,
    book_summary,
    cost_per_year,
    rules_asked_for,
    schema,
    variants,
)
from agent.training import (
    BASELINE_FILE,
    MAX_SMOOTH_HALFLIFE,
    RequestError,
    TrainRequest,
    ensure_baseline,
    evaluate_run,
    load_predictions,
    train,
    validate_run,
)
from agent_tests.helpers import LOOKBACKS, TICKERS, add_run, make_config, write_strategy
from referee.portfolio import check_rules

# Prices from 2010 give three dev periods, which a blend needs.
SETTINGS = dict(start="2010-01-01", max_runs=30, book="long_only")
LONG_SHORT = dict(start="2010-01-01", max_runs=30, book="long_short")
STANDARD = check_rules(LONG_ONLY_STANDARD)
# On the demo prices: slower and wider than the standard book, and ahead of the market on dev.
WIDER = {"hold": 0.4, "rebalance_every": 5}


def call(coro):
    return asyncio.run(coro)


def text(result):
    return result["content"][0]["text"]


def signal(session, name, hypothesis="momentum over one lookback"):
    outcome = train(
        session,
        TrainRequest(
            strategy_file=write_strategy(session, "look.py", LOOKBACKS),
            model="signal",
            params={"weights": {name: 1.0}},
            hypothesis=hypothesis,
        ),
    )
    assert outcome.ok, outcome.message
    record, _ = evaluate_run(session, outcome.record.run_id)
    return record


@pytest.fixture(scope="module")
def trained_config(tmp_path_factory):
    """A buy-only workspace: the market (r001) and two momentum runs (r002, r003), scored on dev."""
    config = make_config(tmp_path_factory.mktemp("book"), **SETTINGS)
    session = Session.create(config)
    ensure_baseline(session)
    signal(session, "m24")
    signal(session, "m3")
    assert len(session.dev_periods()) == 3
    return config


@pytest.fixture
def session(trained_config, tmp_path):
    """A fresh session on a copy of that workspace, so the tests do not see each other's runs."""
    shutil.copytree(trained_config.workdir, tmp_path / "ws")
    return Session.create(make_config(tmp_path, **SETTINGS))


# A run event as the log keeps it, for a baseline that is the market.
RUN_FIELDS = ("run_id", "status", "fingerprint", "data_tag", "model", "params", "target")
RUN_FIELDS += ("horizon", "smooth_halflife", "hypothesis", "baseline", "error", "train")
MARKET_RUN = {"strategy_file": MARKET_FILE, "trade_rules": dict(MARKET_RULES)}


def validation_events(session):
    return [
        event["run_id"]
        for event in session.log.events()
        if event["kind"] == "eval" and event.get("split") == "validation"
    ]


# --- the book of a session --------------------------------------------------------------


def test_buy_only_is_the_default_and_long_short_can_still_be_asked_for(tmp_path):
    assert DEFAULT_BOOK == "long_only" and BOOK_CHOICES == ("long_only", "long_short")
    assert AgentConfig(goal="g", workdir=tmp_path).book == "long_only"
    assert config_from(parse_args(["--goal", "g"])).book == "long_only"
    assert config_from(parse_args(["--goal", "g", "--book", "long_short"])).book == "long_short"
    with pytest.raises(ValueError, match="book"):
        AgentConfig(goal="g", workdir=tmp_path, book="short_only")
    # The standard book: the top fifth, kept until out of the top two fifths, equal amounts.
    assert STANDARD["side"] == "long_only" and STANDARD["hold"] == 0.2 and STANDARD["keep"] == 0.4
    assert STANDARD["weighting"] == "equal" and STANDARD["rebalance_every"] == 1
    assert standard_rules("long_only") == LONG_ONLY_STANDARD
    # A long-short session is scored by the referee's own book, as before there was a choice.
    assert standard_rules("long_short") is None
    assert starting_rules("long_short")["side"] == "long_short"


def test_the_book_can_be_set_in_the_settings_file_and_a_flag_wins(tmp_path):
    file = tmp_path / "mine.toml"
    file.write_text('[trading]\nbook = "long_short"\n', encoding="utf-8")
    assert config_from(parse_args(["--goal", "g", "--settings", str(file)])).book == "long_short"
    flagged = parse_args(["--goal", "g", "--settings", str(file), "--book", "long_only"])
    assert config_from(flagged).book == "long_only"


def test_the_baseline_of_a_buy_only_session_is_the_market(session):
    baseline = session.log.runs()["r001"]
    assert baseline.baseline and baseline.strategy_file == MARKET_FILE
    assert baseline.trade_rules == check_rules(MARKET_RULES)
    assert baseline_label(baseline) == MARKET_LABEL and book_of_baseline(baseline) == "long_only"
    assert [e["run_id"] for e in session.log.events() if e["kind"] == "run"] == [
        "r001",
        "r002",
        "r003",
    ]
    # Every stock in equal amounts, fully invested, nothing short, and little trading.
    result = baseline.metrics
    assert result["rules"] == check_rules(MARKET_RULES)
    book = result["book"]
    assert book["long_names"] == pytest.approx(len(TICKERS)) and book["short_names"] == 0
    assert book["gross"] == pytest.approx(1.0) and book["net"] == pytest.approx(1.0)
    assert 1 / len(TICKERS) <= book["largest_position"] < 2 / len(TICKERS)
    assert 0 < result["turnover"] < 2
    # The momentum file is still there: it is the example the researcher starts from.
    assert (session.config.sandbox_dir / BASELINE_FILE).is_file()
    assert (session.config.sandbox_dir / MARKET_FILE).is_file()
    # Asked for again, it is the same run.
    assert ensure_baseline(session).run_id == "r001" and len(session.log.runs()) == 3


def test_a_run_is_scored_with_the_standard_buy_only_book(session):
    record = session.log.runs()["r002"]
    assert record.trade_rules is None and record.based_on is None
    assert record.metrics["rules"] == STANDARD
    book = book_summary(record)
    held = round(STANDARD["hold"] * len(TICKERS))
    assert book["long_names"] == pytest.approx(held) and book["short_names"] == 0
    assert book["gross"] == pytest.approx(1.0, abs=1e-6) and book["net"] == book["gross"]
    assert book["largest_position"] <= 1.0
    assert rules_text("long_only", None).startswith("buy-only: holds the top 20% of the ranking;")
    assert rules_text("long_only", None).endswith("(the standard book)")
    # The session says which book a run without rules of its own is scored with.
    assert session.rules_for(None) == STANDARD and session.rules_for(WIDER) == WIDER
    scores = load_predictions(session, "r002")
    again = session.backend.evaluate(
        scores, "dev", start=session.dev_start(), rules=session.rules_for(None)
    )
    assert again["sharpe"] == pytest.approx(record.metric("sharpe"))
    everything = session.backend.evaluate(
        scores, "dev", start=session.dev_start(), rules=MARKET_RULES
    )
    assert everything["book"]["long_names"] == pytest.approx(len(TICKERS))


def test_the_backend_hands_the_referee_rules_only_when_there_are_some(session):
    seen = []

    def referee(predictions, split, **kwargs):
        seen.append(kwargs)
        return {"sharpe": 0.0, "valid": True}

    backend = dataclasses.replace(session.backend, evaluate_fn=referee)
    scores = load_predictions(session, "r002")
    backend.evaluate(scores, "dev")
    backend.evaluate(scores, "dev", rules=MARKET_RULES)
    assert "rules" not in seen[0]  # the referee's own long-short book
    assert seen[1]["rules"] == MARKET_RULES


def test_two_sessions_with_different_books_can_share_a_backend(session, tmp_path):
    # A backend has no book of its own: each session says how its runs are scored.
    config = make_config(tmp_path / "ls", **{**SETTINGS, "book": "long_short"})
    other = Session.create(config, backend=session.backend)
    assert other.rules_for(None) is None and session.rules_for(None) == STANDARD
    momentum = ensure_baseline(other)
    assert "rules" not in momentum.metrics and "book" not in momentum.metrics
    # The buy-only session, used after the other was made, still builds its own book.
    made = signal(session, "m12")
    assert made.metrics["rules"] == STANDARD and made.metrics["book"]["short_names"] == 0
    blend = make_blend(
        session, parse_recipe({"members": ["r002", "r003"]}, MAX_SMOOTH_HALFLIFE), "two"
    ).record
    assert blend.metrics["rules"] == STANDARD
    record, _ = validate_run(session, "r002")
    assert record.validation["rules"] == STANDARD


def test_a_buy_only_session_cannot_go_without_its_baseline(trained_config, tmp_path, capsys):
    # Refused when the session is made, by which time the book is final.
    with pytest.raises(ValueError, match="cannot go without one"):
        Session.create(make_config(tmp_path, **SETTINGS, baseline=False))
    plain = config_from(parse_args(["--goal", "g", "--no-baseline", "--book", "long_short"]))
    assert not plain.baseline and plain.book == "long_short"
    Session.create(make_config(tmp_path / "ls", **LONG_SHORT, baseline=False))  # allowed

    # A command that takes the book from the workspace: the buy-only one refuses...
    shutil.copytree(trained_config.workdir, tmp_path / "ws")
    data = ["--demo", "--tickers", ",".join(TICKERS), "--start", SETTINGS["start"]]
    command = ["--workdir", str(tmp_path / "ws"), "--report-only", "--no-baseline", *data]
    assert main(command) == 2
    assert "a buy-only session is read against the market" in capsys.readouterr().err
    # ...and a long-short workspace is not turned away for the default book.
    other = Session.create(make_config(tmp_path / "old", **LONG_SHORT))
    ensure_baseline(other)
    signal(other, "m3")
    assert (
        main(["--workdir", str(other.config.workdir), "--report-only", "--no-baseline", *data]) == 0
    )


def test_a_buy_only_result_is_never_ranked_with_a_long_short_one(session, tmp_path):
    other = Session.create(make_config(tmp_path, **{**SETTINGS, "book": "long_short"}))
    assert other.data_tag() != session.data_tag()
    runs = other.log.runs()
    assert len(runs) == 3 and on_data(runs, other.data_tag()) == {}
    # So a long-short session in the same workspace trains a baseline of its own: momentum.
    baseline = ensure_baseline(other)
    assert baseline.run_id == "r004" and baseline_label(baseline) == MOMENTUM_LABEL
    assert baseline.trade_rules is None and "rules" not in baseline.metrics
    assert book_of_baseline(baseline) == "long_short"


def test_a_run_of_the_other_book_cannot_be_scored_or_shown_in_this_session(session, tmp_path):
    # One workspace, a buy-only session and then a long-short one. The earlier
    # runs are still in the log. Asked for by number, one of them would come
    # back with its buy-only figures next to the momentum baseline, described
    # by the long-short rules.
    other = Session.create(make_config(tmp_path, **{**SETTINGS, "book": "long_short"}))
    ensure_baseline(other)
    with pytest.raises(RequestError, match="other kind of book"):
        evaluate_run(other, "r002")
    said = text(call(ResearchTools(other).evaluate({"run_id": "r002"})))
    assert "other kind of book" in said and "sharpe" not in said.lower()
    # Its own runs are scored as ever, and the buy-only session still has its own.
    assert evaluate_run(other, "r004")[0].evaluated
    assert evaluate_run(session, "r002")[1] is True


def test_evaluate_says_how_alike_a_run_is_to_the_best_one_trained(session):
    # The market ranks nothing, so no run is "like" it, and on these prices
    # it can be ahead of every run: the comparison is with the best run the
    # researcher trained, whoever leads.
    tools = ResearchTools(session)
    order = [r.run_id for r in ranked(on_data(session.log.runs(), session.data_tag()), "sharpe")]
    best, other = [run_id for run_id in order if run_id != "r001"]
    said = text(call(tools.evaluate({"run_id": other})))
    alike = f"rank correlation of these scores with the best run you have trained so far ({best})"
    assert alike in said
    assert "with the baseline (r001)" not in said
    # The best one has nothing to be compared with but itself.
    assert "Daily rank correlation" not in text(call(tools.evaluate({"run_id": best})))
    prompt = system_prompt(session)
    assert "daily rank correlation with the best run you have trained so far" in prompt
    assert "rank correlation with the baseline" not in prompt


# --- other rules on stored scores -------------------------------------------------------


def test_what_a_call_asks_for_is_the_standard_book_with_its_changes():
    assert "side" not in RULE_SETTINGS and "side" not in schema("long_only")["properties"]
    assert set(schema("long_only")["properties"]) == {"run_id", "hypothesis", *RULE_SETTINGS}
    assert schema("long_only")["properties"]["hold"]["maximum"] == 1.0
    assert schema("long_short")["properties"]["hold"]["maximum"] == 0.5
    assert "Standard: 0.2." in schema("long_only")["properties"]["hold"]["description"]

    asked = rules_asked_for("long_only", {"run_id": "r002", "rebalance_every": 5})
    assert asked == {**STANDARD, "rebalance_every": 5}
    # The buffer is the standard one, unless more than that is held in the first place.
    assert rules_asked_for("long_only", {"hold": 0.3})["keep"] == 0.4
    assert rules_asked_for("long_only", {"hold": 0.5})["keep"] == 0.5
    assert rules_asked_for("long_only", {"hold": 0.1, "keep": 0.1})["keep"] == 0.1
    assert rules_asked_for("long_only", {"rebalance_every": 5.0})["rebalance_every"] == 5
    # The long-short book has no buffer, and a change of hold gives it none.
    assert rules_asked_for("long_short", {"hold": 0.1})["keep"] == 0.1
    assert rules_asked_for("long_short", {"band": 0.5})["keep"] == 0.5
    assert rules_asked_for("long_short", {"hold": 0.1, "keep": 0.3})["keep"] == 0.3
    assert "whichever is larger" in schema("long_only")["properties"]["keep"]["description"]
    assert "no buffer" in schema("long_short")["properties"]["keep"]["description"]
    # A cap that cannot bind is no cap: the same rules, however they are spelled.
    assert rules_asked_for("long_only", {"band": 0.5, "max_weight": 1.0})["max_weight"] is None
    # The side of the book is the session's, whatever a call says.
    assert rules_asked_for("long_only", {"band": 0.5, "side": "long_short"})["side"] == "long_only"
    assert rules_asked_for("long_short", {"band": 0.5})["side"] == "long_short"
    for bad, says in (
        ({}, "name at least one setting"),
        ({"side": "long_short"}, "name at least one setting"),
        ({"hold": 0.3, "keep": 0.2}, "keep"),
        ({"hold": "many"}, "hold"),
        ({"hold": 0.7, "weighting": "rank"}, None),
        ({"weighting": "by_gut"}, "weighting"),
        ({"rebalance_every": 500}, "rebalance_every"),
        ({"band": -1}, "band"),
        ({"max_weight": 0}, "max_weight"),
    ):
        if says is None:
            assert rules_asked_for("long_only", bad)["hold"] == 0.7  # fine for a buy-only book
            with pytest.raises(RequestError, match="hold"):
                rules_asked_for("long_short", bad)  # more than half cannot be held on each side
            continue
        with pytest.raises(RequestError, match=says):
            rules_asked_for("long_only", bad)


def test_other_rules_make_a_new_run_on_the_same_scores(session):
    used = session.budget.runs_used
    parent = session.log.runs()["r002"]
    outcome = apply_rules(session, "r002", WIDER, "the signal is slow: trade it weekly")
    assert outcome.ok and not outcome.reused, outcome.message
    record = outcome.record
    assert record.run_id == "r004" and record.based_on == "r002" and not record.baseline
    assert record.trade_rules == {**STANDARD, "hold": 0.4, "keep": 0.4, "rebalance_every": 5}
    assert session.budget.runs_used == used + 1  # other rules are a try
    assert record.fingerprint == fingerprint_with_rules(parent.fingerprint, record.trade_rules)
    assert record.fingerprint != parent.fingerprint
    # What made the scores is the parent's, and says so wherever the run is described.
    assert (record.model, record.params, record.strategy_file) == (
        parent.model,
        parent.params,
        parent.strategy_file,
    )
    assert record.train == parent.train and record.hypothesis.startswith("the signal is slow")

    # Nothing was trained: the scores are the parent's, byte for byte, dev and validation.
    folder, source = session.config.runs_dir / "r004", session.config.runs_dir / "r002"
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        [DEV_PREDICTIONS, VALIDATION_PREDICTIONS, "strategy.py"]
    )
    for name in (DEV_PREDICTIONS, VALIDATION_PREDICTIONS, "strategy.py"):
        assert (folder / name).read_bytes() == (source / name).read_bytes()

    # It was scored on dev with its rules, and on dev only.
    assert record.evaluated and record.metrics["rules"] == record.trade_rules
    assert book_summary(record)["long_names"] == pytest.approx(round(0.4 * len(TICKERS)))
    assert record.metric("sharpe") != pytest.approx(parent.metric("sharpe"))
    assert stored_returns(session, record, "dev") is not None
    assert not record.validated and validation_events(session) == []

    # The same rules again, however they are spelled, cost nothing.
    for again in (WIDER, {**WIDER, "keep": 0.4, "band": 0.0, "weighting": "equal"}):
        repeat = apply_rules(session, "r002", again, "once more")
        assert repeat.ok and repeat.reused and repeat.record.run_id == "r004"
        assert "no budget used" in repeat.message
    assert session.budget.runs_used == used + 1 and len(session.log.runs()) == 4


def test_rules_asked_of_a_run_made_this_way_go_back_to_the_scores(session):
    apply_rules(session, "r002", WIDER, "weekly")
    # From r004, with only a band named: the scores are r002's, and every
    # setting left out is the standard one, not r004's.
    outcome = apply_rules(session, "r004", {"band": 0.5}, "leave small differences alone")
    record = outcome.record
    assert outcome.ok and record.run_id == "r005" and record.based_on == "r002"
    assert record.trade_rules == {**STANDARD, "band": 0.5}
    runs = session.log.runs()
    assert record.fingerprint == fingerprint_with_rules(
        runs["r002"].fingerprint, record.trade_rules
    )
    # A band leaves small differences alone, so less is traded.
    assert record.metric("turnover") < runs["r002"].metric("turnover")
    # The same asked of r002 itself is that run again.
    assert apply_rules(session, "r002", {"band": 0.5}, "x").record.run_id == "r005"
    for name in ("r002", "r004", "r005"):
        assert [r.run_id for r in variants(runs, runs[name])] == ["r002", "r004", "r005"]
    assert [r.run_id for r in variants(runs, runs["r003"])] == ["r003"]


def test_what_cannot_be_traded_by_other_rules_is_refused_before_it_costs_a_run(session):
    add_run(session.log, "r900", 0.5, data_tag="other data")
    add_run(session.log, "r901", status="failed", data_tag=session.data_tag())
    used, runs = session.budget.runs_used, len(session.log.runs())
    for run_id, args, says in (
        ("r404", WIDER, "unknown run_id"),
        ("r901", WIDER, "failed in training"),
        ("r900", WIDER, "other data"),
        ("r001", WIDER, "market baseline"),
        ("r002", {"hold": 0.2}, "these are the standard rules r002 is already scored with"),
        ("r002", {"keep": 0.4, "weighting": "equal"}, "standard rules"),
        ("r002", {}, "name at least one setting"),
        ("r002", {"hold": 0.3, "keep": 0.1}, "keep"),
        ("r002", {"hold": 1.5}, "hold"),
        # A cap that is a slip of the pen, and one that no book of these 12 stocks can fill.
        ("r002", {"max_weight": 1e-12}, "max_weight must be at least 0.0001"),
        ("r002", {"max_weight": 0.05}, "cannot give an invested book here: this session has 12"),
    ):
        with pytest.raises(RequestError, match=says):
            apply_rules(session, run_id, args, "h")
    assert session.budget.runs_used == used and len(session.log.runs()) == runs
    assert sorted(p.name for p in session.config.runs_dir.iterdir()) == ["r001", "r002", "r003"]


def test_trade_rules_work_in_a_long_short_session(tmp_path):
    other = Session.create(make_config(tmp_path, start="2010-01-01", max_runs=30))
    baseline = ensure_baseline(other)
    record = signal(other, "m3")
    assert "rules" not in record.metrics  # the referee's own book
    plain = starting_rules("long_short")
    for args, says in (
        ({"hold": 0.5}, "these are the standard rules"),  # the plain book, spelled out
        ({"hold": 0.7}, "hold"),  # more than half cannot be held on each side
    ):
        with pytest.raises(RequestError, match=says):
            apply_rules(other, record.run_id, args, "h")
    made = apply_rules(other, record.run_id, {"hold": 0.2, "weighting": "equal"}, "the ends").record
    assert made.trade_rules == {**plain, "hold": 0.2, "keep": 0.2, "weighting": "equal"}
    assert made.metrics["rules"] == made.trade_rules and made.based_on == record.run_id
    book = book_summary(made)
    assert book["long_names"] == pytest.approx(2) and book["short_names"] == pytest.approx(2)
    assert book["gross"] == pytest.approx(1.0) and book["net"] == pytest.approx(0.0, abs=1e-9)
    assert book["largest_tilt"] == pytest.approx(0.0, abs=1e-9)
    # No market to be read against here: the baseline is 12-1 momentum.
    assert against_market(other, made, baseline) is None
    (line,) = book_lines(other, made, baseline)
    assert "2 names long and 2 short on an average day" in line
    body = text(call(ResearchTools(other).evaluate({"run_id": made.run_id})))
    assert "Against the market" not in body and "Same scores under" in body
    again, _ = validate_run(other, made.run_id)
    assert again.validation["rules"] == made.trade_rules


def test_a_cap_too_tight_for_the_names_held_leaves_cash_and_says_so(session):
    made = apply_rules(session, "r002", {"max_weight": 0.2}, "a fifth in one name at most").record
    book = book_summary(made)
    # Two names are held, and each may have a fifth: the rest is not invested.
    assert book["long_names"] == pytest.approx(2) and book["largest_position"] <= 0.2 + 1e-9
    assert book["gross"] == pytest.approx(0.4) and book["lowest_gross"] == pytest.approx(0.4)
    line = book_lines(session, made, session.log.runs()["r001"])[0]
    assert "2 names held on an average day, 40.0% of the capital invested on average" in line
    assert _names(1.2) == "1 name" and _names(0.4) == "0 names" and _names(23.5) == "24 names"


def test_a_cap_is_held_against_the_length_of_the_list(session):
    assert len(TICKERS) == 12
    # A twelfth in each of twelve names is a full book: the smallest cap that can be.
    full = apply_rules(session, "r002", {"hold": 1.0, "keep": 1.0, "max_weight": 1 / 12}, "h")
    assert book_summary(full.record)["gross"] == pytest.approx(1.0)
    used = session.budget.runs_used
    with pytest.raises(RequestError, match="smallest cap that can fill a book of this list is"):
        apply_rules(session, "r002", {"hold": 1.0, "keep": 1.0, "max_weight": 0.08}, "h")
    assert session.budget.runs_used == used
    assert schema("long_only")["properties"]["max_weight"]["minimum"] == 1e-4


def test_other_rules_are_refused_where_the_session_ranks_by_ic(tmp_path):
    """The IC is of the scores, and the same however they are traded: every variant would tie."""
    other = Session.create(make_config(tmp_path, rank_by="ic", max_runs=3))
    with pytest.raises(RequestError, match="ranks its runs by ic"):
        apply_rules(other, "r002", {"hold": 0.2}, "h")
    result = call(ResearchTools(other).trade_rules({"run_id": "r002", "hold": 0.2}))
    assert result["is_error"] and "no budget was used" in text(result)
    assert "0/3 training runs used" in text(result)
    assert other.budget.runs_used == 0 and other.log.runs() == {}


def test_a_run_trained_with_rules_of_its_own_cannot_be_a_member_of_a_blend(session):
    """A rerun of a run that had rules: rules of its own, and no run here to point back to."""

    def trained_with(rules, name):
        outcome = train(
            session,
            TrainRequest(
                strategy_file=write_strategy(session, "look.py", LOOKBACKS),
                model="signal",
                params={"weights": {name: 1.0}},
                hypothesis="as a rerun would",
                trade_rules=rules,
            ),
        )
        assert outcome.ok, outcome.message
        return evaluate_run(session, outcome.record.run_id)[0]

    own = trained_with(check_rules({**STANDARD, "hold": 1.0, "keep": 1.0}), "m18")
    assert own.trade_rules and own.based_on is None
    used, runs = session.budget.runs_used, len(session.log.runs())
    # Its dev result is of another book than the blend's: the choice of members,
    # the fitted weights and the bar the blend must clear would compare two books.
    with pytest.raises(RequestError, match=f"{own.run_id} is scored with trade rules of its own"):
        make_blend(session, parse_recipe({"members": [own.run_id, "r002"]}, 20.0), "h")
    with pytest.raises(RequestError, match="Train the same configuration again with train_model"):
        make_blend(session, parse_recipe({"members": ["r003", own.run_id, "r002"]}, 20.0), "h")
    assert session.budget.runs_used == used and len(session.log.runs()) == runs
    # The standard rules written out are no rules of its own: such a run is a member like any.
    plain = trained_with(dict(STANDARD), "m9")
    blended = make_blend(session, parse_recipe({"members": [plain.run_id, "r002"]}, 20.0), "h")
    assert blended.ok and is_blend(blended.record), blended.message


def test_a_run_trained_with_rules_of_its_own_knows_the_fingerprint_of_its_scores(session):
    plain = session.log.runs()["r003"]
    full = check_rules({**STANDARD, **WIDER, "keep": 0.4})

    def trained_with(rules):
        return train(
            session,
            TrainRequest(
                strategy_file=write_strategy(session, "look.py", LOOKBACKS),
                model="signal",
                params={"weights": {"m3": 1.0}},
                hypothesis="as a rerun would",
                trade_rules=rules,
            ),
        )

    # What a rerun of a run with rules does: train the scores again, with those rules.
    owner = trained_with(full).record
    assert owner.run_id == "r004" and owner.trade_rules == full and owner.based_on is None
    assert owner.scores_fingerprint == plain.fingerprint
    assert owner.fingerprint == fingerprint_with_rules(plain.fingerprint, full)
    assert plain.scores_fingerprint is None
    # Other rules on it are identified by its scores and the rules, as if asked of the plain run.
    made = apply_rules(session, owner.run_id, {"band": 0.5}, "h").record
    assert made.based_on == owner.run_id and made.scores_fingerprint == plain.fingerprint
    assert made.fingerprint == fingerprint_with_rules(plain.fingerprint, made.trade_rules)
    for run_id in (made.run_id, owner.run_id):
        assert read_source(session.config.workdir, run_id).matches_log
    # The standard rules asked of it are the plain configuration: no second copy, no budget.
    used = session.budget.runs_used
    standard = apply_rules(session, owner.run_id, {"hold": 0.2}, "back to the standard book")
    assert standard.reused and standard.record.run_id == "r003"
    again = trained_with(dict(STANDARD))
    assert again.reused and again.record.run_id == "r003"
    assert session.budget.runs_used == used
    assert run_fingerprint("long_only", "abc", None) == "abc"
    assert run_fingerprint("long_only", "abc", STANDARD) == "abc"
    assert run_fingerprint("long_short", "abc", starting_rules("long_short")) == "abc"
    assert run_fingerprint("long_short", "abc", STANDARD) == fingerprint_with_rules("abc", STANDARD)


def test_stored_scores_that_are_gone_cannot_be_traded(session):
    (session.config.runs_dir / "r002" / DEV_PREDICTIONS).unlink()
    with pytest.raises(RequestError, match="stored dev scores of r002 are missing"):
        apply_rules(session, "r002", WIDER, "h")
    assert session.budget.runs_used == 0


def test_other_rules_stop_with_the_budget_like_training(trained_config, tmp_path):
    shutil.copytree(trained_config.workdir, tmp_path / "ws")
    session = Session.create(make_config(tmp_path, **{**SETTINGS, "max_runs": 1}))
    assert apply_rules(session, "r002", WIDER, "h").ok
    refused = apply_rules(session, "r002", {"band": 0.5}, "h")
    assert not refused.ok and refused.record is None and "budget" in refused.message.lower()
    assert len(session.log.runs()) == 4
    # What was already made is still answered from the log.
    assert apply_rules(session, "r002", WIDER, "h").reused

    # The guard in front of the tools refuses the call before it is made.
    assert "trade_rules" in RESEARCH_TOOLS
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    budget = BudgetTracker(max_runs=2, max_usd=1.0)
    policy = GuardPolicy(sandbox, "2024-01-01", budget)
    name = mcp_tool_name("trade_rules")
    assert policy.check(name, {"run_id": "r002", "hold": 0.4}) is None
    budget.runs_used = 2
    assert "budget" in policy.check(name, {"run_id": "r002", "hold": 0.4}).lower()


# --- what the researcher is told --------------------------------------------------------


def test_the_tool_says_what_the_rules_changed_and_shows_dev_only(session):
    tools = ResearchTools(session)
    made = call(
        tools.trade_rules({"run_id": "r002", **WIDER, "hypothesis": "slow signal, trade weekly"})
    )
    body = text(made)
    assert "is_error" not in made, body
    assert "Made r004: the scores of r002, traded by other rules." in body
    assert "Its rules: buy-only: holds the top 40% of the ranking" in body
    assert "looks at the ranking every 5 trading days" in body
    assert "Trade rules: buy-only: holds the top 40%" in body and "5 names held" in body
    assert "trading cost about" in body and "largest single position" in body
    assert "Against the market (r001, every stock in equal amounts)" in body and "Beta" in body
    assert "Same scores under r002's rules (buy-only: holds the top 20%" in body
    assert "The difference is the rules alone." in body
    assert "2 sets of trade rules have now been scored on these scores (r002, r004)" in body
    assert "this used a training run and it counts as a try" in body
    assert "1/30 training runs used" in body
    assert "Baseline r001 (the market: every stock on the list held in equal amounts)" in body
    assert not session.log.runs()["r004"].validated and validation_events(session) == []

    # Asked again, it is answered from the log and nothing is used.
    again = text(call(tools.trade_rules({"run_id": "r002", **WIDER, "hypothesis": "again"})))
    assert "already traded by exactly these rules as r004; no budget used" in again
    assert "counts as a try" not in again and "1/30 training runs used" in again

    # evaluate on the new run says the same; on the parent it names the family.
    scored = text(call(tools.evaluate({"run_id": "r004"})))
    assert "Same scores under r002's rules" in scored and "Against the market" in scored
    parent = text(call(tools.evaluate({"run_id": "r002"})))
    assert "Trade rules: buy-only: holds the top 20%" in parent and "(the standard book)" in parent
    assert "2 sets of trade rules have now been scored" in parent
    assert "Same scores under" not in parent

    # The log the researcher reads back says which runs have rules of their own.
    log = text(call(tools.read_research_log({})))
    assert "trade rules: hold 0.4, keep 0.4, equal, every 5 days (scores of r002)" in log
    assert summarize(session.log, "sharpe", data_tag=session.data_tag()) in log

    # What cannot be done is an error that says why, and uses nothing.
    for args, says in (
        ({"run_id": "r001", "hold": 0.4, "hypothesis": "h"}, "market baseline"),
        ({"run_id": "r002", "hold": 0.2, "hypothesis": "h"}, "standard rules"),
        ({"run_id": "r002", "hypothesis": "h"}, "name at least one setting"),
    ):
        refused = call(tools.trade_rules(args))
        assert refused["is_error"] and says in text(refused)
    assert session.budget.runs_used == 1


def test_the_prompt_describes_the_book_of_the_session(session, tmp_path):
    prompt = system_prompt(session)
    assert "This is a buy-only session" in prompt and "Nothing is ever sold short" in prompt
    assert (
        "holds the top 20% of the ranking; a held name stays until it leaves the top 40%" in prompt
    )
    assert "The bar is the market itself." in prompt and "its beta" in prompt
    assert "- trade_rules: trades the stored scores of a trained run by other rules" in prompt
    assert "# Trade rules" in prompt and "Every set of rules is a try." in prompt
    assert "the share of the ranking that is bought" in prompt
    assert "dollar-neutral" not in prompt
    assert f"reading the example strategy file ({BASELINE_FILE})" in kickoff_prompt(session)

    other = Session.create(make_config(tmp_path / "ls", start="2010-01-01"))
    prompt = system_prompt(other)
    assert "rank-weighted, dollar-neutral long-short book" in prompt
    assert "# Trade rules" in prompt and "buy-only" not in prompt
    assert "The bar is the market itself." not in prompt


def test_a_buy_only_run_next_to_the_market(session):
    runs = session.log.runs()
    record, baseline = runs["r002"], runs["r001"]
    found = against_market(session, record, baseline)
    ours = stored_returns(session, record, "dev")
    market = stored_returns(session, baseline, "dev")
    both = np.vstack([ours.to_numpy(), market.reindex(ours.index).to_numpy()])
    covariance = np.cov(both, ddof=1)
    beta = covariance[0, 1] / covariance[1, 1]
    assert found["beta"] == pytest.approx(beta)
    assert found["alpha"] == pytest.approx((both[0].mean() - beta * both[1].mean()) * 252)
    assert found["active_risk"] == pytest.approx((both[0] - both[1]).std(ddof=1) * np.sqrt(252))
    assert found["correlation"] == pytest.approx(np.corrcoef(both)[0, 1])
    # Two buy-only books move together, which is what the paired test of a lead rests on.
    assert found["correlation"] > 0.4
    assert against_market(session, baseline, baseline) is None
    assert against_market(session, record, None) is None
    assert cost_per_year(record) == pytest.approx(
        record.metrics["cagr_gross"] - record.metrics["cagr"]
    )
    assert cost_per_year(record) > 0 and cost_per_year(record, "validation") is None
    lines = book_lines(session, record, baseline)
    assert len(lines) == 2 and lines[0].startswith("Trade rules: buy-only: holds the top 20%")
    assert "(the standard book). 2 names held on an average day" in lines[0]
    assert f"Beta {beta:.2f}" in lines[1]
    assert book_lines(session, record, baseline, "validation") == []


def test_the_bar_luck_sets_is_measured_on_leads_in_a_buy_only_session(session):
    signal(session, "m12")
    runs = session.log.runs()
    baseline = runs["r001"]
    tries = ("r002", "r003", "r004")
    errors = sorted(lead_test(session, runs[name], baseline, "dev")["se"] for name in tries)
    assert errors[0] < errors[1] < errors[2]
    # One error for the search: the middle one of the tries', whichever run is asked about.
    typical = typical_lead_error(session, list(runs.values()), baseline)
    assert typical == pytest.approx(errors[1])
    pair = [runs["r002"], runs["r003"]]
    two = sorted(lead_test(session, run, baseline, "dev")["se"] for run in pair)
    assert typical_lead_error(session, pair, baseline) == pytest.approx(sum(two) / 2)
    assert typical_lead_error(session, [baseline], baseline) is None
    assert typical_lead_error(session, list(runs.values()), None) is None
    days = int(runs["r002"].metric("n_days"))
    paired = luck_allowance(3, days, typical)
    assert paired == pytest.approx(expected_best_of(3) * typical)
    assert paired < luck_allowance(3, days)  # below the day-count yardstick
    # The researcher, the auditor and the count of earlier research: one figure for three tries.
    tools = ResearchTools(session)
    for name in tries:
        body = text(call(tools.evaluate({"run_id": name})))
        assert f"a Sharpe lead of about {paired:.2f} over the market is what luck alone" in body
        assert build_case(session, runs[name]).search.dev_allowance == pytest.approx(paired)
    attach(session)
    assert earlier_search(session).allowance == pytest.approx(paired)


def test_a_long_short_session_keeps_the_plain_yardstick(tmp_path):
    other = Session.create(make_config(tmp_path, start="2010-01-01"))
    baseline = ensure_baseline(other)
    record = signal(other, "m3")
    assert typical_lead_error(other, [record], baseline) is None
    tools = ResearchTools(other)
    # One try was not chosen from among anything: no allowance to speak of.
    assert "is what luck alone produces" not in text(call(tools.evaluate({"run_id": "r002"})))
    signal(other, "m12")
    days = int(record.metric("n_days"))
    body = text(call(tools.evaluate({"run_id": record.run_id})))
    assert (
        f"a Sharpe lead of about {luck_allowance(2, days):.2f} over the baseline or over your "
        "other runs is what luck alone produces" in body
    )


# --- the shortlist, the auditor, the report, the library --------------------------------


def test_one_set_of_rules_per_set_of_scores_reaches_validation_with_its_rules(session):
    wider = apply_rules(session, "r002", WIDER, "weekly").record
    ranked = apply_rules(session, "r002", {"hold": 0.5, "weighting": "rank"}, "more names").record
    bar = session.log.runs()["r001"].metric("sharpe")
    assert wider.metric("sharpe") > ranked.metric("sharpe") > bar
    assert validation_events(session) == []

    # The two are the same scores, so the same bet: only the better takes a place.
    assert [r.run_id for r in pick_shortlist(session)] == [wider.run_id]
    done = score_shortlist(session)
    assert done["shortlist"] == [wider.run_id] and done["errors"] == {}
    assert validation_events(session) == ["r001", wider.run_id]

    # Each was scored on validation by the rules it had on dev.
    runs = session.log.runs()
    assert runs[wider.run_id].validation["rules"] == wider.trade_rules
    assert runs["r001"].validation["rules"] == check_rules(MARKET_RULES)
    assert runs["r001"].validation["book"]["long_names"] == pytest.approx(len(TICKERS), abs=0.5)
    assert book_summary(runs[wider.run_id], "validation")["short_names"] == 0
    # A run without rules of its own gets the session's standard book there too.
    record, cached = validate_run(session, "r003")
    assert not cached and record.validation["rules"] == STANDARD

    report = build_report(session, done)
    assert "- Book: buy-only" in report
    assert "## How the scores are traded" in report
    assert "This is a buy-only session" in report and "It is not the S&P 500" in report
    assert f"| {wider.run_id} | dev | 5 |" in report
    assert f"| {wider.run_id} | validation | 5 |" in report
    assert f"- {wider.run_id}: buy-only: holds the top 40% of the ranking" in report
    assert "It trades the stored scores of r002." in report
    tried = f"3 sets of rules were tried on those scores (r002, {wider.run_id}, {ranked.run_id})"
    assert tried in report
    assert "2 of the configurations in this report are scores of another run" in report
    assert f"the baseline ({MARKET_LABEL}" in report
    assert "(12-1 momentum" not in report


def test_a_buy_only_session_cannot_be_ranked_by_ic(trained_config, tmp_path, capsys):
    # The market has no IC, and the IC of a run is the same under every set of
    # trade rules: ranked by it, the baseline drops out of every table and the
    # trade_rules tool compares a number with itself.
    shutil.copytree(trained_config.workdir, tmp_path / "ws")
    with pytest.raises(ValueError, match="cannot be ranked by ic"):
        Session.create(make_config(tmp_path, **SETTINGS, rank_by="ic"))
    arguments = ["--demo", "--workdir", str(tmp_path / "ws"), "--memory-dir", str(tmp_path / "m")]
    assert main([*arguments, "--report-only", "--rank-by", "ic"]) == 2
    assert "cannot be ranked by ic" in capsys.readouterr().err
    # A long-short session ranks by it as before.
    other = Session.create(make_config(tmp_path / "ls", **LONG_SHORT, rank_by="ic"))
    assert other.config.rank_by == "ic"
    # The bar itself still answers for a market baseline, for code that asks.
    baseline = Session.create(make_config(tmp_path, **SETTINGS)).log.runs()["r001"]
    assert baseline.metric("ic") is None and bar(baseline, "ic") == 0.0
    assert bar(baseline, "ic", "validation") is None  # not scored there yet


@pytest.mark.parametrize("metric", ["sharpe", "cagr"])
def test_the_shortlist_has_a_bar_whatever_the_session_ranks_by(trained_config, tmp_path, metric):
    shutil.copytree(trained_config.workdir, tmp_path / "ws")
    session = Session.create(make_config(tmp_path, **SETTINGS, rank_by=metric))
    apply_rules(session, "r002", WIDER, "weekly")
    runs = session.log.runs()
    baseline = runs["r001"]
    assert bar(baseline, metric) == baseline.metric(metric)
    assert bar(None, metric) is None and bar(runs["r002"], metric) == runs["r002"].metric(metric)
    ahead = [
        r.run_id
        for r in ranked(runs, metric)
        if not r.baseline and r.metric(metric) > bar(baseline, metric)
    ]
    qualified, reason = contenders(session)
    assert [r.run_id for r in qualified] == ahead
    assert reason in (None, "no configuration beat the baseline on dev")
    done = score_shortlist(session)
    assert done["errors"] == {} and set(done["shortlist"]) <= set(ahead)
    assert bool(done["shortlist"]) == bool(ahead)
    build_report(session, done)  # and the report can be written


def test_the_auditor_is_told_how_the_scores_were_traded(session, tmp_path):
    record = apply_rules(session, "r002", WIDER, "the secret reason").record
    case = build_case(session, record)
    assert "- How the scores are traded: buy-only: holds the top 40% of the ranking" in case.text
    assert "Nothing was trained for this run: it trades the stored scores of r002" in case.text
    assert "2 sets of trade rules were scored on dev for these scores (r002, r004)" in case.text
    assert f"- Baseline ({MARKET_LABEL}, run r001) on dev:" in case.text
    assert "- On dev. Trade rules: buy-only: holds the top 40%" in case.text
    assert "- On dev. Against the market (r001" in case.text
    assert "the secret reason" not in case.text
    # The search table tells the run from the one whose scores it trades.
    row = next(line for line in case.text.splitlines() if line.startswith("| r004 (this run)"))
    assert "trade rules: hold 0.4, keep 0.4, equal, every 5 days (scores of r002)" in row
    assert case.search.tries == 3 and "r002" in case.search.near_copies
    plain = build_case(session, session.log.runs()["r003"])
    assert "- How the scores are traded: buy-only: holds the top 20%" in plain.text
    assert "Nothing was trained" not in plain.text

    brief = auditor.system_prompt(session)
    assert "This was a buy-only session." in brief and "Nothing is sold short" in brief
    assert f"The baseline is {MARKET_LABEL}" in brief and "more market, not better picking" in brief
    assert "Every set of rules is a run of its own in the search table" in brief
    assert "dollar-neutral" not in brief
    other = Session.create(make_config(tmp_path / "ls", start="2010-01-01"))
    brief = auditor.system_prompt(other)
    assert "rank-weighted, dollar-neutral long-short book" in brief
    assert "Every set of rules is a run of its own in the search table" in brief
    assert "buy-only" not in brief


def test_the_library_keeps_the_book_and_the_rules(session):
    record = apply_rules(session, "r002", WIDER, "weekly").record
    snapshot = build_snapshot(session.config, session)
    (dataset,) = snapshot["datasets"].values()
    assert dataset["book"] == "long_only" and "buy-only book" in dataset_line(dataset)
    entries = {run["run_id"]: run for run in snapshot["runs"]}
    assert entries["r004"]["trade_rules"] == record.trade_rules
    assert entries["r004"]["based_on"] == "r002"
    assert entries["r002"]["trade_rules"] is None and entries["r002"]["based_on"] is None
    assert entries["r001"]["trade_rules"] == check_rules(MARKET_RULES)
    # Same code and settings, other rules: another idea, counted on its own.
    assert entries["r004"]["code"] == entries["r002"]["code"]
    assert entries["r004"]["idea"] != entries["r002"]["idea"]
    # In few words and before the parameters: the lists of earlier research cut
    # this line at 80 characters, and the rules are all that tells r004 from r002.
    line = settings_line(entries["r004"])
    assert "trade rules: hold 0.4, keep 0.4, equal, every 5 days (scores of r002)" in line
    assert line.index("trade rules") < line.index('{"weights"') and line.index("r002)") < 80
    assert "trade rules" not in settings_line(entries["r002"])
    assert "validation" not in json.dumps(entries["r004"])


def test_the_library_tells_the_two_kinds_of_book_apart(session, tmp_path):
    made = apply_rules(session, "r002", WIDER, "weekly").record
    assert score_shortlist(session)["shortlist"] == [made.run_id]  # one look at validation
    file_workspace(session.config, session)

    # A long-short session on the same prices, in another workspace with the same library.
    config = make_config(tmp_path / "ls", memory_dir=session.config.memory_dir, **LONG_SHORT)
    other = Session.create(config)
    assert other.data_tag() != session.data_tag()
    memory = attach(other)
    assert {p.run_id for p in memory.past} == {"r001", "r002", "r003", made.run_id}
    # Tries that count, on another scale: not "the same data", and marked as the other book.
    assert all(p.other_book and not p.same_data for p in memory.past)
    assert len(memory.scored()) == 3
    # A look at validation with another book is a look at the same years of the same stocks.
    assert [(same, count) for _, same, count in memory.looks] == [(True, 1)]
    tried = render_tried(memory)
    assert "buy-only book" in tried and OTHER_BOOK["long_only"] in tried
    assert OTHER_BOOK["long_short"] not in tried
    said = digest(other)
    assert "other data, buy-only book" in said
    assert "3 of these runs were made with the other kind of book." in said
    ensure_baseline(other)
    signal(other, "m3")
    report = build_report(other)
    assert "1 of those validation scores were made on these same prices" in report

    # Read from a buy-only session elsewhere, the same runs are its own kind of book.
    alike = make_config(tmp_path / "lo", memory_dir=session.config.memory_dir, **SETTINGS)
    memory = attach(Session.create(alike))
    assert memory.past and not any(p.other_book for p in memory.past)
    assert all(p.same_data for p in memory.past)


# --- blends in a buy-only session -------------------------------------------------------


def test_a_blend_in_a_buy_only_session_is_chosen_on_returns_over_the_market(session):
    runs = session.log.runs()
    members = {name: runs[name] for name in ("r002", "r003")}
    over = blend_module._member_returns(session, members)
    market = stored_returns(session, runs["r001"], "dev")
    for name, member in members.items():
        own = stored_returns(session, member, "dev")
        np.testing.assert_allclose(
            over[name].to_numpy(), (own - market.reindex(own.index)).to_numpy()
        )

    recipe = parse_recipe({"members": ["r002", "r003"]}, MAX_SMOOTH_HALFLIFE)
    outcome = make_blend(session, recipe, "two lookbacks")
    assert outcome.ok, outcome.message
    blend = outcome.record
    # The blend is traded by the session's standard book.
    assert blend.trade_rules is None and blend.metrics["rules"] == STANDARD

    # A run made by trade_rules is not a member (its scores are another run's), nor is the market.
    variant = apply_rules(session, "r002", WIDER, "weekly").record
    for pool, says in (
        (["r003", variant.run_id], "trades the stored scores of r002 by other rules"),
        (["r003", "r001"], "market baseline"),
    ):
        with pytest.raises(RequestError, match=says):
            make_blend(session, parse_recipe({"members": pool}, MAX_SMOOTH_HALFLIFE), "h")

    # A blend's scores can be traded by other rules. What comes out is still a blend,
    # and whether it may be shortlisted is found again under its own rules.
    made = apply_rules(session, blend.run_id, {"hold": 0.3}, "a wider blend").record
    assert made.based_on == blend.run_id and is_blend(made)
    info, before = made.blend, blend.blend
    rules = made.trade_rules
    assert info["checked_under"] == rules and info["check_problem"] is None
    for kept in ("members", "asked_for", "plain", "fell_back", "periods", "validation_weights"):
        assert info[kept] == before[kept]
    last = session.dev_periods()[-1]

    def under_rules(run_id):
        result = session.backend.evaluate(
            load_predictions(session, run_id), "dev", start=session.dev_start(), rules=rules
        )
        parts = result["periods"]
        early = [part["sharpe"] for part in parts if part["start"] < last.start]
        return sum(early) / len(early), parts[-1]["sharpe"]

    members = {name: under_rules(name) for name in ("r002", "r003")}
    best = max(members, key=lambda name: members[name][0])
    assert info["best_member"] == best
    assert info["best_member_early"] == pytest.approx(members[best][0], abs=1e-4)
    assert info["best_member_last"] == pytest.approx(members[best][1])
    assert info["blend_last"] == pytest.approx(made.metrics["periods"][-1]["sharpe"])
    ahead = info["blend_last"] > info["best_member_last"]
    assert info["confirmed_as_made"] == before["confirmed"]
    assert info["confirmed"] == (before["confirmed"] and ahead)
    assert confirmed(made) == info["confirmed"]
    # Not the blend's own figures, which were found under the standard rules.
    assert info["blend_last"] != pytest.approx(before["blend_last"])
    on_file = json.loads(
        (session.config.runs_dir / made.run_id / "blend.json").read_text(encoding="utf-8")
    )
    assert on_file["checked_under"] == rules and on_file["confirmed"] == info["confirmed"]
    said = "\n".join(blend_module.check_lines(made))
    assert f"This run trades the scores of the blend {blend.run_id} by other trade rules" in said
    assert "made again with every member's scores traded by this run's rules" in said
    assert f"{info['best_member_last']:.2f}" in said and f"{info['blend_last']:.2f}" in said
    assert "other trade rules" not in "\n".join(blend_module.check_lines(blend))
    with pytest.raises(RerunError, match="is a blend of other runs"):
        read_source(session.config.workdir, made.run_id)
    assert "it trades the stored scores of" in build_case(session, made).text
    # Every result of this buy-only session was made with a buy-only book.
    for record in session.log.runs().values():
        assert record.metrics["rules"]["side"] == "long_only", record.run_id


def test_a_blend_that_was_not_confirmed_gets_no_second_go_under_other_rules(session):
    recipe = parse_recipe({"members": ["r002", "r003"]}, MAX_SMOOTH_HALFLIFE)
    blend = make_blend(session, recipe, "two lookbacks").record
    tools = ResearchTools(session)

    def traded(source, args):
        made = call(tools.trade_rules({"run_id": source.run_id, **args, "hypothesis": "h"}))
        assert "is_error" not in made, text(made)
        return session.log.runs()[sorted(session.log.runs())[-1]], text(made)

    def with_answer(run, answer):
        """The same blend, had its check when it was made come out the other way."""
        train = json.loads(json.dumps(run.train))
        train["blend"]["confirmed"] = answer
        events = [e for e in session.log.events() if e.get("run_id") == run.run_id]
        entry = next(e for e in events if e["kind"] == "run")
        fields = {k: v for k, v in entry.items() if k not in ("kind", "ts", "session")}
        session.log.append("run", **{**fields, "train": train})
        dev = next(e for e in events if e["kind"] == "eval")
        session.log.append("eval", run_id=run.run_id, split="dev", metrics=dev["metrics"])
        return session.log.runs()[run.run_id]

    outcomes = {}
    for position, answer in enumerate((True, False)):
        source = with_answer(blend, answer)
        assert confirmed(source) is answer
        made, said = traded(source, {"hold": 0.3 + 0.1 * position})
        info = made.blend
        ahead = info["blend_last"] > info["best_member_last"]
        assert info["confirmed_as_made"] is answer
        # Both have to hold: ahead of the best member under these rules, and confirmed as made.
        assert info["confirmed"] == (answer and ahead) and confirmed(made) == info["confirmed"]
        # The tool's own answer says how the run stands, without waiting for evaluate.
        assert f"This run trades the scores of the blend {blend.run_id}" in said
        assert "Against its best member:" in said
        if not answer:
            assert "other trade rules do not give that check a second go" in said
            assert made.run_id not in [r.run_id for r in contenders(session)[0]]
        outcomes[answer] = ahead
    assert set(outcomes) == {True, False}


def test_a_blend_under_other_rules_that_cannot_be_checked_is_not_confirmed(session):
    recipe = parse_recipe({"members": ["r002", "r003"]}, MAX_SMOOTH_HALFLIFE)
    blend = make_blend(session, recipe, "two lookbacks").record
    (session.config.runs_dir / "r003" / DEV_PREDICTIONS).unlink()
    made = apply_rules(session, blend.run_id, {"hold": 0.3}, "a wider blend")
    assert made.ok and made.record.evaluated  # the try is made and counted
    info = made.record.blend
    assert info["confirmed"] is False and "FileNotFoundError" in info["check_problem"]
    assert not confirmed(made.record)
    assert "NOT CONFIRMED, the comparison could not be made" in "\n".join(
        blend_module.check_lines(made.record)
    )
    assert made.record.run_id not in [r.run_id for r in pick_shortlist(session)]


# --- commands that read a workspace -----------------------------------------------------


def test_the_book_of_a_workspace_is_read_from_its_log(session, tmp_path):
    log = session.log
    # No session recorded its settings here: the market baseline says the book.
    assert recorded_book(log) == "long_only" and recorded_book(log, "r002") == "long_only"
    assert recorded_book(ResearchLog(tmp_path / "none.jsonl")) is None

    path = tmp_path / "old.jsonl"
    old = ResearchLog(path, session="s1")
    add_run(old, "r001", 0.1, baseline=True)
    add_run(old, "r002", 0.4)
    assert recorded_book(old) == "long_short"  # from before there was a choice
    second = ResearchLog(path, session="s2")
    second.append("session", event="start", goal="g", data={"universe": "stocks"})
    assert recorded_book(second) == "long_short"
    third = ResearchLog(path, session="s3")
    third.append(
        "session", event="start", goal="g", data={"universe": "stocks", "book": "long_only"}
    )
    assert recorded_book(third) == "long_only"
    # A run is of the book of the baseline it was compared with, whatever came later.
    assert recorded_book(third, "r002") == "long_short"
    add_run(third, "r003", 0.1, baseline=True, data_tag="d2")
    market = next(e for e in reversed(third.events()) if e["kind"] == "run")
    third.append("run", **{**{k: v for k, v in market.items() if k in RUN_FIELDS}, **MARKET_RUN})
    add_run(third, "r004", 0.4, data_tag="d2")
    assert recorded_book(third, "r004") == "long_only"
    assert recorded_book(third, "r002") == "long_short"
    # The session that made a run recorded its book, and that is what counts:
    # a long-short session without a baseline, on data that has a market baseline beside it.
    fourth = ResearchLog(path, session="s4")
    fourth.append("session", event="start", goal="g", data={"book": "long_short"})
    add_run(fourth, "r005", 0.3, data_tag="d2")
    assert recorded_book(fourth, "r005") == "long_short"
    # And one from before sessions recorded a book, likewise.
    fifth = ResearchLog(path, session="s5")
    fifth.append("session", event="start", goal="g", data={"universe": "stocks"})
    add_run(fifth, "r006", 0.3, data_tag="d2")
    assert recorded_book(fifth, "r006") == "long_short"
    assert recorded_book(fifth, "r004") == "long_only"


def test_a_report_command_uses_the_book_the_workspace_was_made_with(
    trained_config, tmp_path, capsys
):
    shutil.copytree(trained_config.workdir, tmp_path / "ws")
    arguments = ["--workdir", str(tmp_path / "ws"), "--report-only", "--demo"]
    arguments += ["--tickers", ",".join(TICKERS), "--start", SETTINGS["start"]]
    # Asked with the other book in a settings file: the workspace's own is taken.
    settings = tmp_path / "mine.toml"
    settings.write_text('[trading]\nbook = "long_short"\n', encoding="utf-8")
    assert main([*arguments, "--settings", str(settings)]) == 0
    assert "book long_only" in capsys.readouterr().out
    report = (tmp_path / "ws" / "report.md").read_text(encoding="utf-8")
    assert "- Book: buy-only" in report and "r002" in report


def test_a_rerun_keeps_the_book_and_the_rules_of_the_run(trained_config, tmp_path, capsys):
    shutil.copytree(trained_config.workdir, tmp_path / "ws")
    session = Session.create(make_config(tmp_path, **SETTINGS))
    made = apply_rules(session, "r002", WIDER, "weekly").record
    source = read_source(session.config.workdir, made.run_id)
    assert source.matches_log and source.record.trade_rules == made.trade_rules

    new = tmp_path / "again"
    settings = tmp_path / "mine.toml"
    settings.write_text('[trading]\nbook = "long_short"\n', encoding="utf-8")
    arguments = ["--rerun", str(session.config.workdir), made.run_id, "--workdir", str(new)]
    arguments += ["--demo", "--tickers", ",".join(TICKERS), "--start", "2011-01-01"]
    arguments += ["--settings", str(settings), "--no-audit"]
    assert main(arguments) == 0
    assert "book of the workspace the run comes from: long_only" in capsys.readouterr().out
    runs = ResearchLog(new / "state" / "research_log.jsonl").runs()
    baseline, again = runs["r001"], runs["r002"]
    assert baseline.strategy_file == MARKET_FILE and again.trade_rules == made.trade_rules
    assert again.based_on is None  # it was trained here, on these prices
    assert again.metrics["rules"] == made.trade_rules
    assert again.validation["rules"] == made.trade_rules
    report = (new / "report.md").read_text(encoding="utf-8")
    assert "- Book: buy-only" in report and "holds the top 40%" in report

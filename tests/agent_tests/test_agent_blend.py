"""Blends made by the harness from real runs, on demo data (see agent/blend.py).

The arithmetic is tested on its own in test_agent_blendmath.py. Here a pool of
four trained runs is blended through the code the researcher's tool calls, and
the blend is followed to the shortlist, the auditor, the report and the library.
"""

import asyncio
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from agent import auditor
from agent import blend as blend_module
from agent.audit import build_case
from agent.blend import BLEND_FILE, check_lines, composition_lines, confirmed, make_blend
from agent.blendmath import blend_scores, parse_recipe
from agent.config import BLEND_MODEL, mcp_tool_name
from agent.hooks import GuardPolicy
from agent.library import build_snapshot, settings_line
from agent.report import build_report
from agent.rerun import RerunError, read_source
from agent.research_log import on_data, summarize
from agent.runner import DEV_PREDICTIONS, VALIDATION_PREDICTIONS
from agent.session import Session
from agent.shortlist import contenders, pick_shortlist, score_shortlist
from agent.tools import BLEND_SCHEMA, ResearchTools
from agent.training import (
    MAX_SMOOTH_HALFLIFE,
    RequestError,
    TrainRequest,
    ensure_baseline,
    evaluate_run,
    load_predictions,
    train,
)
from agent_tests.helpers import LOOKBACKS, make_config, write_strategy

# Prices from 2010 give three dev periods: one with nothing before it, one
# chosen on the first, and the last, which is the check.
SETTINGS = dict(start="2010-01-01", max_runs=30)
POOL = ["r002", "r003", "r004", "r005"]
SECRET = "the long lookbacks carry a premium"


def recipe(_session, **args):
    args.setdefault("members", POOL)
    return parse_recipe(args, MAX_SMOOTH_HALFLIFE)


def info(record):
    assert record.blend is not None
    return record.blend


def weights(record):
    return [part["weights"] for part in info(record)["periods"]]


@pytest.fixture(scope="module")
def pool_config(tmp_path_factory):
    """A workspace with the baseline (r001) and four single-factor runs, each scored on dev."""
    config = make_config(tmp_path_factory.mktemp("blend"), **SETTINGS)
    session = Session.create(config)
    ensure_baseline(session)
    relative = write_strategy(session, "look.py", LOOKBACKS)
    for name in ("m24", "m18", "m3", "m9"):  # r002 to r005
        outcome = train(
            session,
            TrainRequest(
                strategy_file=relative,
                model="signal",
                params={"weights": {name: 1.0}},
                hypothesis=SECRET,
            ),
        )
        assert outcome.ok, outcome.message
        evaluate_run(session, outcome.record.run_id)
    assert len(session.dev_periods()) == 3
    return config


@pytest.fixture
def session(pool_config, tmp_path):
    """A fresh session on a copy of that workspace, so the tests do not see each other's blends."""
    shutil.copytree(pool_config.workdir, tmp_path / "ws")
    return Session.create(make_config(tmp_path, **SETTINGS))


def steer(monkeypatch, good):
    """Give the pool made-up daily returns in which only the ``good`` members made money.

    What a recipe chooses then follows from the test, while the scores that
    are blended and the referee's results stay the real ones.
    """
    real = blend_module._member_returns

    def made_up(session, members):
        frame = real(session, members)
        rng = np.random.default_rng(0)
        noise = rng.normal(0.0, 0.01, size=frame.shape)
        drift = [0.002 if name in good else -0.002 for name in frame.columns]
        return pd.DataFrame(noise + drift, index=frame.index, columns=frame.columns)

    monkeypatch.setattr(blend_module, "_member_returns", made_up)


def test_a_plain_blend_is_a_run_like_any_other(session):
    used = session.budget.runs_used
    outcome = make_blend(session, recipe(session), "four lookbacks, averaged")
    assert outcome.ok and not outcome.reused, outcome.message
    record = outcome.record
    assert record.run_id == "r006" and record.model == BLEND_MODEL and record.evaluated
    assert record.strategy_file == "r002+r003+r004+r005"
    assert session.budget.runs_used == used + 1  # a blend is a try
    assert len(record.metrics["periods"]) == 3 and record.valid

    found = info(record)
    assert found["plain"] and not found["fell_back"] and found["members"] == POOL
    equal = dict.fromkeys(POOL, 0.25)
    assert weights(record) == [equal] * 3 and found["validation_weights"] == equal

    # Its scores are the mean of its members' places within each day.
    folder = session.config.runs_dir / record.run_id
    assert sorted(p.name for p in folder.iterdir()) == [
        BLEND_FILE,
        DEV_PREDICTIONS,
        VALIDATION_PREDICTIONS,
    ]
    assert json.loads((folder / BLEND_FILE).read_text()) == found
    stored = load_predictions(session, record.run_id, "dev")
    members = {name: load_predictions(session, name, "dev") for name in POOL}
    by_hand = pd.concat(
        [
            (scores.groupby(level="date").rank() - 0.5)
            / scores.groupby(level="date").transform("count")
            - 0.5
            for scores in members.values()
        ],
        axis=1,
    ).mean(axis=1)
    pd.testing.assert_series_equal(
        stored.sort_index(), by_hand.reindex(stored.sort_index().index), check_names=False
    )

    # Dev was scored and its daily returns kept; nothing was scored on validation.
    kept = sorted(p.name for p in session.config.returns_dir.iterdir())
    assert "r006_dev.parquet" in kept
    assert not [name for name in kept if "validation" in name or "plain" in name]
    assert not record.validated


def test_the_same_blend_again_costs_nothing(session):
    first = make_blend(session, recipe(session), "a")
    used = session.budget.runs_used
    for again in (
        recipe(session, members=POOL[::-1]),  # the order of the pool does not matter
        recipe(session, weights=dict.fromkeys(POOL, 2)),  # equal weights, spelled out
        recipe(session, top_k=4),  # keeping all four is not a selection
    ):
        outcome = make_blend(session, again, "b")
        assert outcome.ok and outcome.reused and outcome.record.run_id == first.record.run_id
    assert session.budget.runs_used == used
    other = make_blend(session, recipe(session, smooth_halflife=5), "c")
    assert other.ok and not other.reused and session.budget.runs_used == used + 1


def test_a_recipe_that_is_not_ahead_of_the_plain_mean_becomes_the_plain_mean(session):
    plain = make_blend(session, recipe(session), "plain").record
    # On their own results the best two of the early periods (three-month and
    # two-year momentum) do worse together in the last period than all four.
    outcome = make_blend(session, recipe(session, top_k=2), "the best two")
    assert outcome.ok, outcome.message
    record = outcome.record
    found = info(record)
    assert found["fell_back"] and not found["plain"]
    assert found["recipe_last"] <= found["plain_last"]
    equal = dict.fromkeys(POOL, 0.25)
    assert weights(record) == [equal] * 3 and found["validation_weights"] == equal
    assert record.metric("sharpe") == pytest.approx(plain.metric("sharpe"))
    for split in ("dev", "validation"):
        pd.testing.assert_series_equal(
            load_predictions(session, record.run_id, split),
            load_predictions(session, plain.run_id, split),
        )
    # What it asked for stays on record, and the researcher is told.
    assert record.params["top_k"] == 2
    assert "this run IS the plain mean" in " ".join(check_lines(record))
    assert "replaced by the plain mean" in summarize(session.log, "sharpe")
    # The spare returns file of the comparison is gone.
    assert not list(session.config.returns_dir.glob("*plain*"))


def test_members_are_chosen_before_each_period_from_the_periods_before_it(session, monkeypatch):
    steer(monkeypatch, good={"r002", "r003"})
    outcome = make_blend(session, recipe(session, top_k=2), "the best two")
    assert outcome.ok, outcome.message
    record = outcome.record
    found = info(record)
    first, second, last = weights(record)
    chosen = {"r002": 0.5, "r003": 0.5, "r004": 0.0, "r005": 0.0}
    assert first == dict.fromkeys(POOL, 0.25)  # nothing earlier to choose on
    assert second == chosen and last == chosen and found["validation_weights"] == chosen
    # The two long lookbacks did better in the last period than all four, so
    # the choice is kept.
    assert not found["fell_back"] and found["recipe_last"] > found["plain_last"]
    assert found["blend_last"] == found["recipe_last"]

    # The stored scores are the ones those weights give.
    periods = [
        (pd.Timestamp(part["start"]), pd.Timestamp(part["end"])) for part in found["periods"]
    ]
    members = {name: load_predictions(session, name, "dev") for name in POOL}
    expected = blend_scores(members, list(zip(periods, weights(record), strict=True)), "rank")
    pd.testing.assert_series_equal(
        load_predictions(session, record.run_id, "dev").sort_index(),
        expected.sort_index(),
        check_names=False,
    )
    # On validation only the chosen two are in it.
    validation = {name: load_predictions(session, name, "validation") for name in POOL}
    start, end = session.splits.validation_start, session.splits.validation_end
    window = (pd.Timestamp(start), pd.Timestamp(end))
    pd.testing.assert_series_equal(
        load_predictions(session, record.run_id, "validation").sort_index(),
        blend_scores(validation, [(window, chosen)], "rank").sort_index(),
        check_names=False,
    )
    lines = composition_lines(record)
    assert "nothing earlier to choose on" in lines[0] and "chosen on earlier periods" in lines[1]
    assert "chosen on all of dev" in lines[-1]


def test_fitted_weights_lean_to_the_members_that_made_money_before(session, monkeypatch):
    steer(monkeypatch, good={"r002"})
    outcome = make_blend(session, recipe(session, weights="fit"), "fitted")
    assert outcome.ok, outcome.message
    first, second, last = weights(outcome.record)
    assert first == dict.fromkeys(POOL, 0.25)
    for fitted in (second, last, info(outcome.record)["validation_weights"]):
        assert sum(fitted.values()) == pytest.approx(1.0, abs=1e-3)
        # Half the weight stays spread evenly, whatever the fit says.
        assert fitted["r002"] > 0.5 and min(fitted.values()) >= 0.125 - 1e-6


def test_a_blend_not_ahead_of_its_best_member_takes_no_place_on_the_shortlist(session):
    plain = make_blend(session, recipe(session), "all four").record
    # Three parts two-year momentum to one part of the 18-month kind: ahead of
    # their plain mean in the last period, but behind two-year momentum alone.
    stated = make_blend(
        session,
        recipe(session, members=["r002", "r003"], weights={"r002": 3, "r003": 1}),
        "mostly the long one",
    ).record
    assert confirmed(plain) and info(plain)["blend_last"] > info(plain)["best_member_last"]
    found = info(stated)
    assert not found["fell_back"] and found["fixed"]
    assert weights(stated) == [{"r002": 0.75, "r003": 0.25}] * 3  # as stated, in every period
    assert found["best_member"] == "r002" and not found["confirmed"] and not confirmed(stated)
    assert found["blend_last"] <= found["best_member_last"]
    assert "NOT CONFIRMED" in " ".join(check_lines(stated))

    # It ranks on dev above the plain blend, and still gets no look at validation.
    runs = on_data(session.log.runs(), session.data_tag())
    assert runs[stated.run_id].metric("sharpe") > runs[plain.run_id].metric("sharpe")
    allowed, _ = contenders(session)
    assert stated.run_id not in [r.run_id for r in allowed]
    assert plain.run_id in [r.run_id for r in allowed]
    assert stated.run_id not in [r.run_id for r in pick_shortlist(session)]
    outcome = score_shortlist(session)
    assert stated.run_id not in outcome["shortlist"]
    assert not session.log.runs()[stated.run_id].validated
    report = build_report(session)
    assert "## Blends" in report and "NOT CONFIRMED" in report


def test_a_member_cannot_be_put_in_the_pool_just_to_lower_the_bars(session):
    """Three-month momentum did best early and badly in the last period. In the pool with no
    weight it would become the yardstick and drag the plain mean down, and the two long
    lookbacks would pass both checks with unchanged scores."""
    tools = ResearchTools(session)
    used = session.budget.runs_used
    for decoy in (0, 0.001, 0.2):
        result = asyncio.run(
            tools.blend(
                {
                    "members": ["r002", "r003", "r004"],
                    "weights": {"r002": 1, "r003": 1, "r004": decoy},
                    "hypothesis": "h",
                }
            )
        )
        text = result["content"][0]["text"]
        assert result.get("is_error"), text
        assert "leave it out of members" in text or "left out of members" in text
    assert session.budget.runs_used == used and len(session.log.runs()) == 5
    # Without the decoy the same two are measured against the better of them, and fail.
    record = make_blend(session, recipe(session, members=["r002", "r003"]), "the long two").record
    assert info(record)["best_member"] == "r002" and not confirmed(record)


def test_the_plain_mean_a_recipe_fell_back_to_is_not_paid_for_twice(session):
    fell = make_blend(session, recipe(session, top_k=2), "the best two").record
    assert info(fell)["fell_back"]
    used = session.budget.runs_used
    outcome = make_blend(session, recipe(session), "all four, plainly")
    assert outcome.ok and outcome.reused and outcome.record.run_id == fell.run_id
    assert "No budget used" in outcome.message and session.budget.runs_used == used
    # Another scale or smoothing is another blend.
    other = make_blend(session, recipe(session, normalise="zscore"), "z-scores")
    assert other.ok and not other.reused


def test_a_blend_that_breaks_after_it_was_paid_for_is_logged_as_a_failed_run(session, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("the solver gave up")

    monkeypatch.setattr(blend_module, "compositions", broken)
    used = session.budget.runs_used
    outcome = make_blend(session, recipe(session, weights="fit"), "fitted")
    assert not outcome.ok and "the solver gave up" in outcome.message
    record = session.log.runs()["r006"]
    assert record.status == "failed" and record.model == BLEND_MODEL and not record.evaluated
    assert session.budget.runs_used == used + 1  # the try is counted, and it is on record
    assert "r006" in build_report(session)
    assert not list(session.config.returns_dir.glob("r006*"))


def test_a_failure_while_building_validation_scores_never_reaches_the_researcher(
    session, monkeypatch
):
    real = blend_module.blend_scores

    def broken_on_validation(members, weights_by_period, normalise):
        if len(weights_by_period) == 1:  # the single validation window
            raise RuntimeError("something unexpected")
        return real(members, weights_by_period, normalise)

    monkeypatch.setattr(blend_module, "blend_scores", broken_on_validation)
    tools = ResearchTools(session)
    result = asyncio.run(tools.blend({"members": POOL, "hypothesis": "h"}))
    text = result["content"][0]["text"]
    assert not result.get("is_error") and "something unexpected" not in text
    record = session.log.runs()["r006"]
    assert record.evaluated and record.train["validation_fit"]["ok"] is False
    assert "something unexpected" in record.train["validation_fit"]["error"]


def test_a_confirmed_blend_can_be_shortlisted_and_scored_on_validation(session):
    record = make_blend(session, recipe(session), "all four").record
    cfg = session.config
    # Leave the blend as the only run ahead of the baseline that is not one of its members.
    outcome = score_shortlist(Session.create(make_config(cfg.workdir.parent, **SETTINGS)))
    assert not outcome["errors"]
    scored = session.log.runs()[record.run_id]
    if record.run_id in outcome["shortlist"]:
        assert scored.validated and len(scored.validation["periods"]) == 2


def test_what_cannot_be_blended_is_refused_before_it_costs_a_run(session):
    used = session.budget.runs_used
    first = make_blend(session, recipe(session), "all four").record
    for members, reason in (
        (["r002", "r999"], "unknown run_id"),
        (["r002", first.run_id], "is a blend itself"),
    ):
        with pytest.raises(RequestError, match=reason):
            make_blend(session, recipe(session, members=members), "x")
    assert session.budget.runs_used == used + 1  # only the blend that was made

    session.budget.runs_used = session.config.max_runs
    outcome = make_blend(session, recipe(session, members=["r002", "r003"]), "x")
    assert not outcome.ok and "Run budget exhausted" in outcome.message
    assert outcome.record is None


def test_a_blend_needs_a_period_to_choose_on_and_one_to_check(tmp_path):
    # Prices from 2015 leave one dev period.
    session = Session.create(make_config(tmp_path))
    assert len(session.dev_periods()) == 1
    with pytest.raises(RequestError, match="at least two dev periods"):
        make_blend(session, recipe(session, members=["r001", "r002"]), "x")
    assert session.budget.runs_used == 0


def test_a_member_without_validation_scores_is_not_told_to_the_researcher(session):
    (session.config.runs_dir / "r003" / VALIDATION_PREDICTIONS).unlink()
    tools = ResearchTools(session)
    result = asyncio.run(tools.blend({"members": POOL, "hypothesis": "all four"}))
    text = result["content"][0]["text"]
    assert not result.get("is_error"), text
    record = session.log.runs()["r006"]
    # The harness knows, and the blend cannot be shortlisted ...
    assert record.train["validation_fit"]["ok"] is False
    assert "r003" in record.train["validation_fit"]["error"]
    assert not (session.config.runs_dir / "r006" / VALIDATION_PREDICTIONS).exists()
    assert "r006" not in [r.run_id for r in pick_shortlist(session)]
    # ... but nothing the researcher reads says so.
    shown = text + asyncio.run(tools.read_research_log({}))["content"][0]["text"]
    shown += asyncio.run(tools.evaluate({"run_id": "r006"}))["content"][0]["text"]
    assert "validation scores" not in shown and "validation_fit" not in shown
    # The human's report does.
    assert "member r003 has no validation scores" in build_report(session)


def test_the_tool_says_what_was_made_and_how_the_checks_came_out(session):
    tools = ResearchTools(session)

    def call(args):
        result = asyncio.run(tools.blend(args))
        return result["content"][0]["text"], bool(result.get("is_error"))

    text, failed = call(
        {"members": ["r002", "r003"], "weights": {"r002": 3, "r003": 1}, "hypothesis": "h"}
    )
    assert not failed, text
    assert "r006 on dev" in text and "Period by period" in text
    assert "r002 75%, r003 25% (as stated in the recipe)" in text
    assert "Against the plain mean" in text and "NOT CONFIRMED" in text
    assert "counts as a try" in text and "Budget:" in text
    # Dev only: no validation result is in it.
    assert "validation sharpe" not in text.lower()

    again, failed = call(
        {"members": ["r003", "r002"], "weights": {"r002": 0.75, "r003": 0.25}, "hypothesis": "h"}
    )
    assert not failed and "already made as r006; no budget used" in again

    for args, reason in (
        ({"members": ["r002"], "hypothesis": "h"}, "2 to 12 members"),
        ({"members": ["r002", "r002"], "hypothesis": "h"}, "same run twice"),
        (
            {"members": POOL, "top_k": 2, "weights": dict.fromkeys(POOL, 1), "hypothesis": "h"},
            "do not go together",
        ),
        ({"members": POOL, "weights": "best", "hypothesis": "h"}, "weights must be one of"),
        ({"members": POOL, "smooth_halflife": 500, "hypothesis": "h"}, "smooth_halflife"),
        ({"members": ["r002", "r404"], "hypothesis": "h"}, "unknown run_id"),
    ):
        text, failed = call(args)
        assert failed and reason in text, text
    assert session.budget.runs_used == 1  # of this session's runs, only the blend that was made

    log = asyncio.run(tools.read_research_log({}))["content"][0]["text"]
    assert "blend of r002+r003" in log and "NOT confirmed" in log
    evaluated = asyncio.run(tools.evaluate({"run_id": "r006"}))["content"][0]["text"]
    assert "already evaluated" in evaluated and "NOT CONFIRMED" in evaluated
    assert set(BLEND_SCHEMA["required"]) == {"members", "hypothesis"}
    assert BLEND_SCHEMA["additionalProperties"] is False


def test_the_guard_refuses_a_blend_once_the_budget_is_used_up(tmp_path):
    from agent.budget import BudgetTracker

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    budget = BudgetTracker(max_runs=2, max_usd=1.0)
    policy = GuardPolicy(sandbox, "2024-01-01", budget)
    name = mcp_tool_name("blend")
    assert policy.check(name, {"members": ["r001", "r002"]}) is None
    budget.runs_used = 2
    assert "budget" in policy.check(name, {"members": ["r001", "r002"]}).lower()


def test_the_auditor_reads_a_blend_through_its_members(session):
    record = make_blend(session, recipe(session, top_k=2), "the best two").record
    case = build_case(session, record)
    assert case.blend
    assert "Model: a blend. It has no code of its own." in case.text
    assert "## The members" in case.text and "## Strategy code" not in case.text
    for name in POOL:
        assert f"### Member {name}" in case.text
    # One file made all four members: its code is shown once, without the commentary.
    assert case.text.count("def build_features(prices)") == 1
    assert "the same as member r002's, shown there" in case.text
    assert case.code.startswith("# --- member r002 ---") and "build_features" in case.code
    # The recipe, what came of it and both checks are in it; the researcher's words are not.
    assert "the best 2 by mean over earlier periods" in case.text
    assert "this run IS the plain mean" in case.text and "Against its best member" in case.text
    assert SECRET not in case.text and "the best two" not in case.text
    assert "look.py" not in case.text
    # The other blends of the search are in the table as tries.
    assert f"| {record.run_id} (this run) | none | blend |" in case.text

    brief = auditor.system_prompt(session, blend=True)
    assert "# This run is a blend" in brief and "Leakage and bugs live in the members" in brief
    assert "# This run is a blend" not in auditor.system_prompt(session)
    single = build_case(session, session.log.runs()["r002"])
    assert not single.blend and "## Strategy code" in single.text


def test_the_report_and_the_library_describe_a_blend(session):
    record = make_blend(session, recipe(session, smooth_halflife=5), "smoothed").record
    report = build_report(session)
    assert "## Blends" in report
    assert f"- **{record.run_id}**: pool r002, r003, r004, r005; kept: all of them" in report
    assert f"`state/runs/{record.run_id}/{BLEND_FILE}`" in report
    assert f"`state/runs/{record.run_id}/strategy.py`" not in report
    assert "| r002+r003+r004+r005 | blend |" in report

    snapshot = build_snapshot(session.config, session)
    entry = next(run for run in snapshot["runs"] if run["run_id"] == record.run_id)
    assert entry["model"] == BLEND_MODEL and entry["code"] is None and entry["idea"] is None
    assert entry["dev"]["sharpe"] == pytest.approx(record.metric("sharpe"))
    assert settings_line(entry).startswith("blend of r002+r003+r004+r005, smooth 5")
    assert "validation" not in json.dumps(entry)


def test_a_blend_cannot_be_rerun_on_other_data(session):
    record = make_blend(session, recipe(session), "all four").record
    with pytest.raises(RerunError, match="is a blend of other runs"):
        read_source(session.config.workdir, record.run_id)

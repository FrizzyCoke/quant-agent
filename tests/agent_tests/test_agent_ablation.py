"""The ablation report (``python -m agent.ablation``).

Most tests share one made-up world (``ablation_world``): prices with company
financials of which one column says something true about returns, and events,
insider trades and announcement scores that are noise. A model that reads
them all is trained there, and the ablation has to find the one group it
leans on, leave the noise alone, touch nothing but dev, add no run to the
log, and have every variant it scored counted.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from agent import ablation
from agent import blend as blend_module
from agent.ablation import (
    ALL,
    VERDICT_FAILED,
    VERDICT_HELPS,
    VERDICT_UNCLEAR,
    VERDICT_UNUSED,
    AblationError,
    Part,
    donor_rows,
    holm,
    parts_of,
    run_ablation,
    scrambled,
)
from agent.audit import build_case
from agent.blend import make_blend
from agent.blendmath import parse_recipe
from agent.keepgoing import LOCK_FILE, SearchLock
from agent.library import Library, attach, describe_dataset, earlier_search, file_workspace
from agent.report import build_report
from agent.research_log import ABLATION_EVENT, ablation_tries, summarize
from agent.run import data_settings
from agent.runner import hide_labels
from agent.session import Session
from agent.shortlist import contenders
from agent.traderules import apply_rules
from agent.training import (
    MAX_SMOOTH_HALFLIFE,
    TrainRequest,
    ensure_baseline,
    evaluate_run,
    load_predictions,
    train,
)
from agent_tests.ablation_world import (
    MARKET_WIDE,
    PICKS_ONE,
    PRICES_ONLY,
    USES_EVERYTHING,
    write_world,
)
from agent_tests.helpers import make_config, write_strategy
from data import store
from referee.evaluate import read_log

NOISE_PARTS = ("events", "insiders", "announcements")


# --- the made-up world ---------------------------------------------------------------
@pytest.fixture(scope="module")
def cache(tmp_path_factory) -> Path:
    return write_world(tmp_path_factory.mktemp("ablation_world") / "cache")


@pytest.fixture
def in_world(cache, monkeypatch) -> Path:
    """Point the data layer and the referee at the made-up cache for one test."""
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(cache))
    return cache


def open_workspace(tmp_path: Path, **overrides) -> Session:
    """A buy-only session on the made-up cache, with every group of inputs, started as a
    research session starts: its data settings are in the log."""
    values = dict(
        demo=False,
        tickers=None,
        start="2010-01-01",  # three dev periods
        fundamentals=True,
        events=True,
        announcements=True,
        book="long_only",
        max_runs=30,
    )
    values.update(overrides)
    session = Session.create(make_config(tmp_path, **values))
    session.log.append(
        "session",
        event="start",
        goal=session.config.goal,
        data=data_settings(session.config),
        dataset=describe_dataset(session),
    )
    return session


def trained(session: Session, name: str, source: str, **settings) -> str:
    values = dict(model="ridge", params={"alpha": 10.0}, horizon=1)
    values.update(settings)
    request = TrainRequest(strategy_file=write_strategy(session, name, source), **values)
    outcome = train(session, request)
    assert outcome.ok, outcome.message
    evaluate_run(session, outcome.record.run_id)
    return outcome.record.run_id


def frozen(session: Session) -> str:
    """Everything the log says about its runs, as text."""
    runs = session.log.runs()
    return json.dumps({k: vars(v) for k, v in runs.items()}, sort_keys=True, default=str)


def files_below(folder: Path) -> set[str]:
    return {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def made(cache, tmp_path_factory):
    """One workspace with a baseline, two models, a blend and a run with other trade rules,
    and the ablation of the model that reads every group, made once."""
    before = os.environ.get(store.DATA_DIR_ENV_VAR)
    os.environ[store.DATA_DIR_ENV_VAR] = str(cache)
    try:
        tmp = tmp_path_factory.mktemp("ablation")
        session = open_workspace(tmp)
        ensure_baseline(session)
        everything = trained(session, "everything.py", USES_EVERYTHING)
        prices_only = trained(session, "prices_only.py", PRICES_ONLY)
        recipe = parse_recipe({"members": [everything, prices_only]}, MAX_SMOOTH_HALFLIFE)
        blend = make_blend(session, recipe, "the two, averaged")
        assert blend.ok, blend.message
        rules = apply_rules(session, everything, {"hold": 0.3}, "a wider book")
        assert rules.ok, rules.message

        runs_before = frozen(session)
        sandbox_before = files_below(session.config.sandbox_dir)
        looks_before = len(read_log())
        budget_before = session.budget.runs_used
        splits_scored: list[str] = []
        real = session.backend.evaluate_fn

        def spy(predictions, split, **extra):
            splits_scored.append(split)
            return real(predictions, split=split, **extra)

        session.backend.evaluate_fn = spy
        said: list[str] = []
        result = run_ablation(session, everything, say=said.append)
        session.backend.evaluate_fn = real
        yield SimpleNamespace(
            events=[e for e in session.log.events() if e["kind"] == ABLATION_EVENT],
            runs_after=frozen(session),
            sandbox_after=files_below(session.config.sandbox_dir),
            budget_after=session.budget.runs_used,
            report_text=result.report_path.read_text(encoding="utf-8"),
            tmp=tmp,
            session=session,
            result=result,
            rows={row.part: row for row in result.rows},
            everything=everything,
            prices_only=prices_only,
            blend=blend.record.run_id,
            rules=rules.record.run_id,
            runs_before=runs_before,
            sandbox_before=sandbox_before,
            looks_before=looks_before,
            budget_before=budget_before,
            splits_scored=splits_scored,
            said=said,
            folder=session.config.state_dir / ablation.FOLDER / everything,
        )
    finally:
        if before is None:
            os.environ.pop(store.DATA_DIR_ENV_VAR, None)
        else:
            os.environ[store.DATA_DIR_ENV_VAR] = before


# --- what it finds -------------------------------------------------------------------
def test_the_parts_are_the_groups_of_the_data_with_the_events_told_apart(made):
    assert list(made.rows) == [
        "fundamentals",
        "events",
        "insiders",
        "industries",
        "announcements",
        ALL,
    ]
    assert made.rows["fundamentals"].columns == ("revenue", "netinc")
    assert made.rows["events"].columns == ("filings_90d",)
    assert made.rows["insiders"].columns == ("insider_buyers_90d",)
    assert made.rows["industries"].columns == ("sector", "industry")
    assert made.rows["announcements"].columns == ("earn_text_tone",)
    assert len(made.rows[ALL].columns) == 7
    assert made.rows["fundamentals"].label == "company financials"


def test_the_input_that_carries_the_signal_is_found(made):
    row = made.rows["fundamentals"]
    assert row.verdict == VERDICT_HELPS
    # The ranking of all stocks loses most of its worth, in every dev period.
    assert row.ranking.drop > 1.0 and row.ranking.tstat > 3.5
    assert row.ranking.p_adjusted < 0.01
    assert len(row.ranking.by_period) == 3 and all(fall > 0 for fall in row.ranking.by_period)
    assert row.ranking.without == pytest.approx(row.ranking.with_it - row.ranking.drop)
    assert row.ic_without < 0.5 * row.ic_with
    # What is traded (the best fifth, bought) falls too.
    assert row.traded.drop > 0


def test_inputs_that_are_noise_are_not_called_a_finding(made):
    for part in NOISE_PARTS:
        row = made.rows[part]
        assert row.verdict == VERDICT_UNCLEAR, part
        for found in (row.traded, row.ranking):
            # A change there is, since the model gave the noise a small weight;
            # it is within what the days of dev can tell from zero.
            assert found.drop is not None and found.se > 0
            assert abs(found.tstat) < 3.0, (part, found.tstat)
            assert found.p_adjusted > ablation.CLEAR_P_VALUE
            assert abs(found.drop) < 0.3 * abs(made.rows["fundamentals"].ranking.drop)


def test_a_group_the_model_does_not_read_is_called_unused_and_costs_no_look(made):
    row = made.rows["industries"]
    assert row.verdict == VERDICT_UNUSED
    assert row.variants[0].unchanged and row.variants[0].book is None
    assert row.traded.drop is None and row.traded.p_adjusted is None
    assert not (made.folder / row.variants[0].name / "book.parquet").exists()


def test_everything_scrambled_at_once_leaves_the_prices_alone(made):
    row = made.rows[ALL]
    assert row.verdict == VERDICT_HELPS
    assert row.variants[0].trained == 1 and not row.variants[0].unchanged  # trained in full
    assert row.ranking.drop > 0.5 * made.rows["fundamentals"].ranking.drop


def test_the_tests_are_corrected_for_how_many_there_are(made):
    tests = [m for row in made.result.rows for m in (row.traded, row.ranking) if m.se is not None]
    assert len(tests) == 10  # five scored rows, two measures each
    assert all(m.p_adjusted >= m.p_two_sided for m in tests)
    assert [m.p_adjusted for m in tests] == pytest.approx(holm([m.p_two_sided for m in tests]))


def test_the_control_gives_the_logged_run_back_exactly(made):
    result = made.result
    assert result.reproduced is True
    assert result.control_gap == pytest.approx(0.0, abs=1e-9)
    logged = made.session.log.runs()[made.everything]
    assert result.control.book["sharpe"] == pytest.approx(logged.metric("sharpe"), abs=1e-9)
    pd.testing.assert_series_equal(
        result.control.scores, load_predictions(made.session, made.everything, "dev")
    )


def test_a_variant_is_trained_exactly_as_the_run_was(made):
    """The same job as the run's own, but for where it reads and writes."""
    run_dir = made.session.config.runs_dir / made.everything
    original = json.loads((run_dir / "job.json").read_text())
    for name in ("control", "fundamentals_0_0", "all_0_0"):
        job = json.loads((made.folder / name / made.everything / "job.json").read_text())
        differs = {key for key in original if job.get(key) != original[key]}
        assert job["phase"] == "dev"
        assert set(job) == set(original)
        assert differs <= {"prices_path", "strategy_path", "out_dir", "phase"}, differs
        assert (name == "control") == (job["prices_path"] == original["prices_path"])
        kept = (made.folder / name / made.everything / "strategy.py").read_text()
        assert kept == (run_dir / "strategy.py").read_text()


# --- what it leaves alone ------------------------------------------------------------
def test_only_dev_is_ever_fitted_or_scored(made, in_world):
    assert made.splits_scored and set(made.splits_scored) == {"dev"}
    # Control and five variants, each as the buy-only book and as the ranking book.
    assert len(made.splits_scored) == 12
    looks = read_log().iloc[made.looks_before :]
    assert len(looks) == 12 and set(looks["split"]) == {"dev"}
    jobs = list(made.folder.rglob("job.json"))
    assert len(jobs) == 7
    assert {json.loads(path.read_text())["phase"] for path in jobs} == {"dev"}
    names = {path.name for path in made.folder.rglob("*") if path.is_file()}
    assert "validation_predictions.parquet" not in names
    assert not any("validation" in name for name in names)
    # The scrambled copies of the data are gone once they have been trained on.
    assert not any((made.folder / "data").glob("*"))


def test_no_run_is_added_changed_or_made_selectable(made, in_world):
    session = made.session
    assert made.runs_after == made.runs_before
    assert made.budget_after == made.budget_before
    assert not any(r.validated for r in session.log.runs().values())
    assert made.sandbox_after == made.sandbox_before
    assert {r.run_id for r in contenders(session)[0]} <= set(session.log.runs())
    # What the researcher's log tool shows knows nothing of it.
    shown = summarize(session.log, "sharpe", data_tag=session.data_tag())
    assert "ablat" not in shown.lower() and "scrambl" not in shown.lower()
    assert f"Runs so far: {len(session.log.runs())}" in shown


def test_the_panel_of_the_session_is_put_back_exactly(made, in_world):
    fresh = open_workspace(made.tmp / "again", workdir=made.tmp / "again" / "ws")
    pd.testing.assert_frame_equal(made.session.prices(), fresh.prices())
    assert fresh.data_tag() == made.session.data_tag()


def test_every_scored_variant_is_counted_once(made):
    events = made.events  # as they stood when the first ablation was done
    assert sorted(e["part"] for e in events) == sorted(["fundamentals", *NOISE_PARTS, ALL])
    assert {e["run_id"] for e in events} == {made.everything}
    assert {e["draw"] for e in events} == {"0:0"}
    tag = made.session.data_tag()
    assert {e["data_tag"] for e in events} <= {tag}
    assert made.result.counted_now == 5
    # No result of a variant is in the log, only that it was made.
    assert all(
        set(e) <= {"kind", "ts", "session", "run_id", "fingerprint", "data_tag", "part", "draw"}
        for e in events
    )


def test_a_second_run_trains_nothing_scores_nothing_and_counts_nothing(made, in_world):
    session = made.session
    events_before = len(session.log.events())
    calls: list[str] = []
    real = session.backend.evaluate_fn
    session.backend.evaluate_fn = lambda *a, **k: calls.append("scored") or real(*a, **k)
    left_behind = made.folder / "data" / "all_0_0.parquet"  # what a killed command leaves
    left_behind.write_bytes(b"half a file")
    try:
        again = run_ablation(session, made.everything)
    finally:
        session.backend.evaluate_fn = real
    assert again.trained == 0 and calls == []
    assert again.counted_now == 0 and len(session.log.events()) == events_before
    assert not left_behind.exists()
    for row in again.rows:
        first = made.rows[row.part]
        assert row.verdict == first.verdict
        assert row.ranking.drop == pytest.approx(first.ranking.drop)
        assert row.traded.p_adjusted == pytest.approx(first.traded.p_adjusted)


# --- the report ----------------------------------------------------------------------
def test_the_report_says_what_was_found_and_how_to_read_it(made):
    path = made.session.config.workdir / f"ablation_{made.everything}.md"
    assert made.result.report_path == path
    text = made.report_text
    assert text.startswith(f"# Which input data helps: {made.everything}")
    for row in made.result.rows:
        assert f"**{row.label}**" in text and f"| {row.label} |" in text
    assert "**helps**" in text and "**no clear effect**" in text and "**not used**" in text
    assert "measured on **dev**" in text and "were not touched" in text
    assert "gave back the scores in the log exactly" in text
    assert "buy-only" in text and "long-short book over every stock" in text
    assert "is not proof that it adds nothing" in text
    assert "5 variant(s) were scored on dev for this table; 5 look(s) at dev" in text
    assert "count as tries" in text
    # The run was picked on the folds its inputs are judged on, and the report says so.
    assert made.result.tries == 4  # two models, a blend, a run with other trade rules
    assert "out of 4 configurations scored on these same dev periods" in text
    assert made.result.luck > 0 and f"about {made.result.luck:.2f} Sharpe above" in text
    assert "lean towards" in text
    # How large a fall must be allows for the number of tests: ten here.
    assert "(10 here; Holm's correction)" in text
    assert f"about {ablation._clear_at(10):.1f} times its noise" in text
    assert "It is also what you see when" in text  # what "not used" does not rule out
    assert "language model that may know how these years turned out" in text
    assert "unfinished" not in text
    stored = json.loads((made.folder / ablation.RESULT_FILE).read_text())
    assert stored["run_id"] == made.everything and stored["reproduced"] is True
    assert [row["part"] for row in stored["rows"]] == list(made.rows)
    assert stored["rows"][0]["ranking"]["drop"] == pytest.approx(
        made.rows["fundamentals"].ranking.drop
    )
    assert any("up to 7 training runs" in line for line in made.said)


# --- other kinds of run --------------------------------------------------------------
def test_a_blend_is_taken_apart_member_by_member_with_its_weights_as_they_were(made, in_world):
    session = made.session
    result = run_ablation(session, made.blend, only=["fundamentals"])
    assert result.reproduced is True  # the control is the blend's stored scores, to the digit
    assert [m.run_id for m in result.target.members] == [made.everything, made.prices_only]
    assert any("blend" in note for note in result.target.notes)
    row = result.rows[0]
    assert row.verdict == VERDICT_HELPS and row.ranking.drop > 0
    folder = session.config.state_dir / ablation.FOLDER / made.blend
    assert (folder / "control" / made.everything / "job.json").is_file()
    assert (folder / "control" / made.prices_only / "job.json").is_file()
    assert "a blend of" in result.report_path.read_text(encoding="utf-8")
    assert [row.part for row in result.rows] == ["fundamentals"]  # one part: no line for all


def test_a_run_with_trade_rules_of_its_own_is_scored_by_those_rules(made, in_world):
    session = made.session
    record = session.log.runs()[made.rules]
    result = run_ablation(session, made.rules, only=["fundamentals", "industries"])
    assert result.reproduced is True
    assert result.control.book["sharpe"] == pytest.approx(record.metric("sharpe"), abs=1e-9)
    assert result.control.book["rules"]["hold"] == 0.3
    assert [m.run_id for m in result.target.members] == [made.everything]
    assert "traded by other rules" in result.target.describe()
    assert {row.part: row.verdict for row in result.rows}["industries"] == VERDICT_UNUSED


def test_in_a_long_short_session_the_two_tables_are_one_book(in_world, tmp_path):
    session = open_workspace(tmp_path, book="long_short")
    ensure_baseline(session)
    run_id = trained(session, "everything.py", USES_EVERYTHING)
    calls: list[str] = []
    real = session.backend.evaluate_fn
    session.backend.evaluate_fn = lambda *a, **k: calls.append("scored") or real(*a, **k)
    result = run_ablation(session, run_id, only=["fundamentals"])
    assert len(calls) == 2  # the control and the variant, once each
    row = result.rows[0]
    assert row.verdict == VERDICT_HELPS
    # After costs and before: the same positions, so the same days are compared.
    assert row.traded.drop == pytest.approx(row.ranking.drop, rel=0.2)
    assert result.control.rank is result.control.book


def test_the_default_run_is_the_one_a_shortlist_would_put_first(made, in_world, monkeypatch):
    session = made.session
    runs = session.log.runs()
    # Nothing here beats the market by enough to be shortlisted: the best on dev it is.
    assert contenders(session)[0] == []
    best = max(
        (r for r in runs.values() if not r.baseline and r.valid),
        key=lambda r: r.metric(session.config.rank_by),
    )
    assert ablation.resolve(session, None).record.run_id == best.run_id
    # With a shortlist, its first.
    monkeypatch.setattr(
        "agent.shortlist.contenders", lambda session: ([runs[made.prices_only]], [])
    )
    assert ablation.resolve(session, None).record.run_id == made.prices_only


# --- repeats, failures and interruptions -----------------------------------------------
def test_more_draws_are_averaged_and_only_new_ones_are_counted(made, in_world):
    session = made.session
    result = run_ablation(session, made.everything, only=["fundamentals"], repeats=2)
    row = result.rows[0]
    assert len(row.variants) == 2 and len(row.ranking.draws) == 2
    assert row.ranking.drop == pytest.approx(np.mean(row.ranking.draws))
    assert row.ranking.draws[0] == pytest.approx(made.rows["fundamentals"].ranking.drop)
    assert row.ranking.draws[0] != pytest.approx(row.ranking.draws[1], abs=1e-6)
    assert result.counted_now == 1  # draw 0 was counted before
    assert result.trained == 1
    assert "Draw by draw" in result.report_path.read_text(encoding="utf-8")
    other_seed = run_ablation(session, made.everything, only=["fundamentals"], seed=7)
    assert other_seed.counted_now == 1 and other_seed.trained == 1  # not the control again
    assert other_seed.rows[0].ranking.drop != pytest.approx(row.ranking.draws[0], abs=1e-6)
    assert other_seed.rows[0].verdict == VERDICT_HELPS


def test_a_variant_that_cannot_be_trained_is_reported_and_not_counted(made, in_world, monkeypatch):
    session = made.session
    real = ablation._run_phase

    def fails_for_insiders(job, timeout_s, seed):
        if "insiders" in job["out_dir"]:
            return {"ok": False, "error": "training timed out after 1s"}, 1.0
        return real(job, timeout_s, seed)

    monkeypatch.setattr(ablation, "_run_phase", fails_for_insiders)
    events_before = len(session.log.events())
    result = run_ablation(session, made.everything, only=["insiders", "announcements"], seed=3)
    rows = {row.part: row for row in result.rows}
    assert rows["insiders"].verdict == VERDICT_FAILED
    assert "timed out" in rows["insiders"].detail
    assert rows["announcements"].verdict == VERDICT_UNCLEAR
    assert [row.part for row in result.failed] == ["insiders"]
    assert result.counted_now == 1 and len(session.log.events()) == events_before + 1
    assert "could not be measured" in result.report_path.read_text(encoding="utf-8")
    # Tried again without the fault, only what failed is trained.
    monkeypatch.setattr(ablation, "_run_phase", real)
    again = run_ablation(session, made.everything, only=["insiders", "announcements"], seed=3)
    assert again.trained == 1 and again.counted_now == 1 and not again.failed


def test_an_interrupted_ablation_keeps_what_it_finished(made, in_world, monkeypatch):
    session = made.session
    real = ablation._run_phase
    calls = {"n": 0}

    def interrupted(job, timeout_s, seed):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(job, timeout_s, seed)

    monkeypatch.setattr(ablation, "_run_phase", interrupted)
    result = run_ablation(session, made.everything, only=["events", "announcements"], seed=4)
    assert result.interrupted and result.trained == 1
    assert "unfinished" in result.report_path.read_text(encoding="utf-8")
    assert result.rows[0].verdict == VERDICT_UNCLEAR  # trained and scored before the key
    assert result.rows[1].verdict == VERDICT_FAILED
    assert not any((made.folder / "data").glob("*"))  # the scrambled copy was cleared away
    pd.testing.assert_frame_equal(session.prices(), Session.create(session.config).prices())
    monkeypatch.setattr(ablation, "_run_phase", real)
    again = run_ablation(session, made.everything, only=["events", "announcements"], seed=4)
    assert not again.interrupted and again.trained == 1 and not again.failed


def test_a_control_that_cannot_be_trained_stops_before_anything_is_scored(
    made, in_world, monkeypatch
):
    session = made.session
    monkeypatch.setattr(
        ablation, "_run_phase", lambda job, timeout_s, seed: ({"ok": False, "error": "boom"}, 0.1)
    )
    events_before = len(session.log.events())
    with pytest.raises(AblationError, match="could not be trained again as it was"):
        run_ablation(session, made.prices_only)
    assert len(session.log.events()) == events_before


def test_an_interrupt_between_the_two_scorings_leaves_no_look_uncounted(made, in_world):
    """Buy-only: a variant is scored twice. Stopped after the first, it has no result."""
    session = made.session
    real = session.backend.evaluate_fn
    calls = {"n": 0}

    def stopped_at_the_second(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    session.backend.evaluate_fn = stopped_at_the_second
    try:
        result = run_ablation(session, made.everything, only=["events"], seed=5)
    finally:
        session.backend.evaluate_fn = real
    row = result.rows[0]
    assert result.interrupted and row.verdict == VERDICT_FAILED
    assert row.variants[0].book is None and row.traded.drop is None  # nothing half shown
    assert "| company events | n/a |" in result.report_path.read_text(encoding="utf-8")
    assert result.counted_now == 1  # the look that did happen is on record
    again = run_ablation(session, made.everything, only=["events"], seed=5)
    assert not again.interrupted and again.rows[0].verdict == VERDICT_UNCLEAR
    assert again.trained == 0 and again.counted_now == 0  # scored now, counted then


def test_a_variant_the_referee_cannot_score_does_not_stop_the_others(made, in_world):
    session = made.session
    real = session.backend.evaluate_fn
    calls = {"n": 0}

    def refuses_the_first(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("scores for days the referee does not know")
        return real(*args, **kwargs)

    session.backend.evaluate_fn = refuses_the_first
    try:
        result = run_ablation(session, made.everything, only=["events", "insiders"], seed=6)
    finally:
        session.backend.evaluate_fn = real
    rows = {row.part: row for row in result.rows}
    assert rows["events"].verdict == VERDICT_FAILED
    assert "the referee could not score it" in rows["events"].detail
    assert rows["insiders"].verdict == VERDICT_UNCLEAR
    assert result.report_path.is_file() and [r.part for r in result.failed] == ["events"]
    # Both are on record: a look is counted before the referee is asked.
    assert result.counted_now == 2
    assert "or was counted and then could not be scored" in result.report_path.read_text("utf-8")
    again = run_ablation(session, made.everything, only=["events", "insiders"], seed=6)
    assert again.trained == 0 and not again.failed and again.counted_now == 0


def test_a_control_that_differs_from_the_run_is_said_and_counted(made, in_world, monkeypatch):
    session = made.session
    (made.folder / "control" / "scored.json").unlink()
    real = ablation.load_predictions
    monkeypatch.setattr(ablation, "load_predictions", lambda *a, **k: real(*a, **k) + 1e-3)
    result = run_ablation(session, made.everything, only=["industries"])
    assert result.reproduced is False and result.counted_now == 1
    events = [e for e in session.log.events() if e["kind"] == ABLATION_EVENT]
    assert events[-1]["part"] == ablation.CONTROL
    text = result.report_path.read_text(encoding="utf-8")
    assert "did **not** give back the logged scores exactly" in text
    assert "counted as one more" in text
    # Asked again, the same control is not counted again.
    assert run_ablation(session, made.everything, only=["industries"]).counted_now == 0
    monkeypatch.setattr(ablation, "load_predictions", real)
    assert run_ablation(session, made.everything, only=["industries"]).reproduced is True


def test_a_blend_with_fitted_weights_is_made_again_to_the_digit(made, in_world, monkeypatch):
    """Its record shows the weights to four decimals and keeps them in full beside that."""
    session = made.session
    third = trained(session, "wide.py", MARKET_WIDE)
    members = [made.everything, made.prices_only, third]
    # Made-up member returns in which one member made the money, so that the
    # fit leans to it: a sixth, a sixth and two thirds, which four decimals do not hold.
    real = blend_module._member_returns

    def made_up(session, members):
        frame = real(session, members)
        noise = np.random.default_rng(0).normal(0.0, 0.01, size=frame.shape)
        drift = [0.002 if name == made.everything else -0.002 for name in frame.columns]
        return pd.DataFrame(noise + drift, index=frame.index, columns=frame.columns)

    monkeypatch.setattr(blend_module, "_member_returns", made_up)
    recipe = parse_recipe({"members": members, "weights": "fit"}, MAX_SMOOTH_HALFLIFE)
    blend = make_blend(session, recipe, "fitted")
    assert blend.ok and not blend.record.blend["fell_back"], blend.message
    monkeypatch.setattr(blend_module, "_member_returns", real)
    last = blend.record.blend["periods"][-1]
    heavy = made.everything
    assert last["weights"][heavy] == round(last["weights_exact"][heavy], 4)
    assert last["weights"][heavy] != last["weights_exact"][heavy]
    target = ablation.resolve(session, blend.record.run_id)
    assert target.exact_weights and target.weights[-1][1] == last["weights_exact"]
    result = run_ablation(session, blend.record.run_id, only=["industries"])
    assert result.reproduced is True and result.control_gap == pytest.approx(0.0, abs=1e-12)

    # A blend from before the weights were kept in full: its control is made
    # with the four decimals on record, comes out a little off, and is
    # counted. The report says why, and does not blame the machine.
    monkeypatch.setattr(ablation, "EXACT_WEIGHTS", "not on record")
    older = ablation.resolve(session, blend.record.run_id)
    assert not older.exact_weights and older.weights[-1][1] == last["weights"]
    off = run_ablation(session, blend.record.run_id, only=["industries"])
    assert off.reproduced is False and off.counted_now == 1
    shown = off.report_path.read_text(encoding="utf-8")
    assert "on record to four decimals only" in shown and "not exactly repeatable" not in shown
    plain = ablation.render(dataclasses.replace(made.result, reproduced=False))
    assert "not exactly repeatable on this machine" in plain
    unknown = ablation.render(dataclasses.replace(made.result, reproduced=None))
    assert "could not be checked against the run's own scores" in unknown
    assert "did not give back the run's own scores" not in unknown


def test_a_scrambled_copy_that_cannot_be_deleted_does_not_spoil_the_variant(
    made, in_world, monkeypatch
):
    """On Windows a file can still be held when it is to be deleted."""
    session = made.session
    real = Path.unlink

    def held(self, *args, **kwargs):
        if self.parent.name == "data" and self.suffix == ".parquet":
            raise PermissionError(f"{self} is used by another process")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", held)
    result = run_ablation(session, made.everything, only=["announcements"], seed=8)
    assert not result.interrupted and not result.failed
    assert result.rows[0].verdict == VERDICT_UNCLEAR and result.trained == 1
    left = list((made.folder / "data").glob("*.parquet"))
    assert len(left) == 1
    # The next command clears it away.
    monkeypatch.setattr(Path, "unlink", real)
    run_ablation(session, made.everything, only=["announcements"], seed=8)
    assert not left[0].exists()


# --- groups that stand in for each other, and groups read as a whole ---------------------
@pytest.fixture(scope="module")
def two_signals(tmp_path_factory) -> Path:
    """Revenue says something true, and filings say the same thing less well."""
    return write_world(tmp_path_factory.mktemp("stand_in") / "cache", seed=5, second=0.02)


def test_a_group_held_in_reserve_shows_in_the_row_with_everything_scrambled(
    two_signals, monkeypatch, tmp_path
):
    """A model that picks its inputs passes the weaker group over while the better is there.

    Alone, the weaker group looks unused. With the better one scrambled the
    model falls back on it, so that fall is small. Only with both scrambled
    is everything gone: the last row has to be trained, never copied.
    """
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(two_signals))
    session = open_workspace(tmp_path, book="long_short", announcements=False)
    ensure_baseline(session)
    run_id = trained(session, "picks.py", PICKS_ONE, model="custom", params={})
    result = run_ablation(session, run_id)
    rows = {row.part: row for row in result.rows}
    assert result.reproduced is True
    assert rows["events"].verdict == VERDICT_UNUSED  # passed over, not unread
    assert rows["fundamentals"].ranking.drop > 0
    everything = rows[ALL]
    assert everything.variants[0].trained == 1 and not everything.variants[0].unchanged
    assert everything.verdict == VERDICT_HELPS
    assert everything.ranking.drop > 1.5 * rows["fundamentals"].ranking.drop
    # The same row whatever else the command was asked for.
    alone = run_ablation(session, run_id, only=["all"])
    assert alone.trained == 0 and alone.counted_now == 0
    assert alone.rows[0].ranking.drop == pytest.approx(everything.ranking.drop)
    text = result.report_path.read_text(encoding="utf-8")
    assert "passed them over because better ones were there" in text


def test_a_group_read_only_as_a_market_wide_figure_is_not_called_unread(in_world, tmp_path):
    session = open_workspace(tmp_path, book="long_short", events=False, announcements=False)
    ensure_baseline(session)
    run_id = trained(session, "wide.py", MARKET_WIDE)
    # One group in the data: asking for all of them is asking for that one.
    result = run_ablation(session, run_id, only=["all"])
    (row,) = result.rows
    assert row.part == "fundamentals" and row.verdict == VERDICT_UNUSED
    text = result.report_path.read_text(encoding="utf-8")
    assert "does not read it" not in text
    assert "scrambling it changed no score" in text
    assert "only as whole-market figures of a day" in text
    assert result.counted_now == 0


def test_how_large_a_fall_must_be_grows_with_the_number_of_tests():
    assert ablation._clear_at(1) == pytest.approx(1.96, abs=0.005)
    assert ablation._clear_at(2) == pytest.approx(2.24, abs=0.005)
    assert ablation._clear_at(12) == pytest.approx(2.87, abs=0.005)
    # The bar the report states is the one the verdicts are held to.
    adjusted = holm([2 * (1 - NormalDist().cdf(z)) for z in (5, 5, 5, 5, 2.70, 1, 1, 1, 1, 1)])
    assert adjusted[4] <= ablation.CLEAR_P_VALUE  # 2.70 is past the bar for six open tests
    assert ablation._clear_at(6) < 2.70 < ablation._clear_at(10)


def test_a_fall_smaller_than_the_luck_of_being_picked_is_said_to_be(made):
    row = made.rows["fundamentals"]
    marked = "having been picked on dev is worth by chance alone"
    small = ablation._finding(row, 10, luck=row.traded.drop + 0.5)
    assert marked in small and "does not show the input would help" in small
    assert marked not in ablation._finding(row, 10, luck=row.traded.drop / 2)
    # No scale to hold it against (a single try, or no error figure): no such sentence.
    assert marked not in ablation._finding(row, 10, luck=None)
    assert marked not in ablation._finding(row, 10, luck=0.0)
    alone = ablation.render(dataclasses.replace(made.result, tries=1, earlier=0, luck=0.0))
    assert marked not in alone and "The run was chosen with its dev result in view" not in alone
    with_scale = dataclasses.replace(made.result, luck=row.traded.drop + 0.5)
    assert marked in ablation.render(with_scale)
    # Holm takes the tests from the clearest down: with 4 of 10 already clear,
    # the next is held to 0.05 over 6, not over 10.
    held_to = ablation._finding(made.rows["events"], 10, n_clear=4, luck=1.0)
    assert "the 10 tests in this report, 4 of them clear" in held_to
    assert f"about {ablation._clear_at(6):.1f} times its noise" in held_to
    assert "Allowing for the 10 tests in this report, 4 of them clear" in made.report_text
    unclear = ablation._finding(made.rows["events"], 10, luck=1.0)
    need = ablation._clear_at(10)
    assert f"{need * made.rows['events'].traded.se:.2f} Sharpe in what you would trade" in unclear
    assert f"{need * made.rows['events'].ranking.se:.2f} Sharpe in the ranking" in unclear


# --- what is refused -----------------------------------------------------------------
def test_what_cannot_be_taken_apart_is_refused_before_anything_runs(made, in_world, tmp_path):
    session = made.session
    events_before = len(session.log.events())
    baseline = next(r.run_id for r in session.log.runs().values() if r.baseline)
    with pytest.raises(AblationError, match="is the baseline"):
        run_ablation(session, baseline)
    with pytest.raises(AblationError, match="has no run 'r999'"):
        run_ablation(session, "r999")
    with pytest.raises(AblationError, match="has no nonsense"):
        run_ablation(session, made.everything, only=["nonsense"])
    with pytest.raises(AblationError, match="at least 1"):
        run_ablation(session, made.everything, repeats=0)
    with pytest.raises(AblationError, match="0 or more"):
        run_ablation(session, made.everything, seed=-1)
    assert len(session.log.events()) == events_before

    # A workspace whose sessions had prices only has no group to take out.
    plain = open_workspace(
        tmp_path / "plain", fundamentals=False, events=False, announcements=False
    )
    ensure_baseline(plain)
    run_id = trained(plain, "prices_only.py", PRICES_ONLY)
    with pytest.raises(AblationError, match="prices only"):
        run_ablation(plain, run_id)

    # A run made on other data than the session has now cannot be trained like for like.
    other = Session.create(
        make_config(
            made.tmp,
            demo=False,
            tickers=None,
            start="2011-01-01",
            book="long_only",
            fundamentals=True,
            events=True,
            announcements=True,
        )
    )
    with pytest.raises(AblationError, match="other data"):
        run_ablation(other, made.everything)


def test_a_run_without_its_code_or_without_a_result_is_refused(in_world, tmp_path):
    session = open_workspace(tmp_path)
    ensure_baseline(session)
    request = TrainRequest(
        strategy_file=write_strategy(session, "a.py", USES_EVERYTHING),
        model="ridge",
        params={"alpha": 10.0},
        horizon=1,
    )
    run_id = train(session, request).record.run_id
    with pytest.raises(AblationError, match="no valid dev result"):
        run_ablation(session, run_id)
    evaluate_run(session, run_id)
    (session.config.runs_dir / run_id / "strategy.py").unlink()
    with pytest.raises(AblationError, match="was not kept"):
        run_ablation(session, run_id)


# --- the command line ----------------------------------------------------------------
def test_the_command_reads_the_data_settings_of_the_runs_own_session(made, in_world, capsys):
    cfg = made.session.config
    config = ablation.config_for(cfg.workdir, made.everything, memory_dir=cfg.memory_dir)
    assert (config.demo, config.start, config.tickers, config.book) == (
        False,
        "2010-01-01",
        None,
        "long_only",
    )
    assert config.fundamentals and config.events and config.announcements
    assert Session.create(config).data_tag() == made.session.data_tag()
    # As in a session, strategy code is kept from the file with the API key.
    assert config.protected_dirs == []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ablation, "env_file", lambda: Path("/somewhere/.env"))
        guarded = ablation.config_for(cfg.workdir, made.everything, memory_dir=cfg.memory_dir)
        assert guarded.protected_dirs == [Path("/somewhere/.env")]

    code = ablation.main(
        [
            "--workdir",
            str(cfg.workdir),
            "--run",
            made.everything,
            "--only",
            "fundamentals",
            "--memory-dir",
            str(cfg.memory_dir),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "company financials: helps" in out and f"ablation_{made.everything}.md" in out
    assert "up to 2 training runs" in out
    # The count is in the library, where later workspaces look for it.
    filed = Library(cfg.memory_dir).read()
    assert len(filed) == 1
    counted = ablation_tries(made.session.log.events())
    assert filed[0]["ablation_tries"] == counted and sum(counted.values()) >= 5


def test_the_command_says_plainly_what_it_cannot_do(made, in_world, tmp_path, capsys):
    cfg = made.session.config
    assert ablation.main(["--workdir", str(tmp_path / "nowhere")]) == 2
    assert "is not a workspace" in capsys.readouterr().err
    assert ablation.main(["--workdir", str(cfg.workdir), "--only", "nonsense"]) == 2
    assert "unknown --only" in capsys.readouterr().err
    assert ablation.main(["--workdir", str(cfg.workdir), "--run", "r999"]) == 2
    assert "has no run 'r999'" in capsys.readouterr().err
    # A search that keeps going owns its workspace.
    held = SearchLock(cfg.state_dir / LOCK_FILE)
    assert held.acquire()
    try:
        assert ablation.main(["--workdir", str(cfg.workdir), "--run", made.everything]) == 2
        assert "a search is running" in capsys.readouterr().err
    finally:
        held.release()


# --- counted where tries are counted -----------------------------------------------------
def test_the_variants_are_counted_in_the_report_and_the_auditors_brief(made, in_world):
    session = made.session
    attach(session)
    here = ablation_tries(session.log.events())[session.data_tag()]
    search = earlier_search(session)
    assert search.ablation_here == here and search.ablation_earlier == 0
    # They are not among the tries a result was picked from.
    tries = [r for r in session.log.runs().values() if not r.baseline and r.valid]
    assert search.here == len(tries) and search.total == len(tries)
    assert search.allowance_with_ablation > search.allowance

    report = build_report(session)
    line = next(text for text in report.splitlines() if text.startswith("- Input comparisons"))
    assert f"scored {here} variant(s)" in line and f"{here} in this workspace on this data" in line
    assert f"with them, {len(tries) + here} configurations" in line
    assert "None of them could be picked" in line

    case = build_case(session, session.log.runs()[made.everything])
    brief = next(text for text in case.text.splitlines() if text.startswith("- Input comparisons"))
    assert (
        f"{here} more configuration(s)" in brief and f"that is {len(tries) + here} tries" in brief
    )


def test_without_a_library_the_count_of_this_workspace_is_still_reported(made, in_world):
    session = Session.create(made.session.config)
    assert session.memory is None
    here = ablation_tries(session.log.events())[session.data_tag()]
    tries = [r for r in session.log.runs().values() if not r.baseline and r.valid]
    for text in (
        build_report(session),
        build_case(session, session.log.runs()[made.everything]).text,
    ):
        line = next(part for part in text.splitlines() if part.startswith("- Input comparisons"))
        assert f"{here} in this workspace on this data" in line
        assert f"{len(tries) + here}" in line
        assert "in earlier research" not in line  # nothing was looked up: not "0"


def test_a_later_workspace_on_other_inputs_counts_them_as_earlier_research(
    made, in_world, tmp_path
):
    """The reason they are counted: the next search, without a group, was chosen from the table."""
    first = made.session
    file_workspace(first.config, first)
    here = ablation_tries(first.log.events())[first.data_tag()]
    later = open_workspace(tmp_path, announcements=False, memory_dir=first.config.memory_dir)
    assert later.data_tag() != first.data_tag()
    ensure_baseline(later)
    trained(later, "prices_only.py", PRICES_ONLY)
    memory = attach(later)
    assert sum(count for _, count in memory.ablations) == here
    search = earlier_search(later)
    assert (search.ablation_here, search.ablation_earlier) == (0, here)
    # The search a run here was chosen in is this workspace's one try: the
    # researcher was never shown the earlier research, as the report says.
    assert search.earlier >= 3 and not search.builds_on_it
    tries, earlier, luck = ablation.chosen_among(later)
    assert (tries, earlier) == (1, 0) and not luck
    # A search that was shown the library built on it, and is counted with it.
    shown = Session.create(dataclasses.replace(later.config, recall=True))
    attach(shown)
    tries, earlier, luck = ablation.chosen_among(shown)
    assert (tries, earlier) == (1, search.earlier) and luck > 0
    text = ablation.render(dataclasses.replace(made.result, tries=1, earlier=earlier, luck=luck))
    assert "out of 1 configurations scored on these same dev periods, in a search" in text
    assert f"built on {earlier} more from earlier research" in text
    assert f"the best of {1 + earlier} configurations" in text
    report = build_report(later)
    line = next(text for text in report.splitlines() if text.startswith("- Input comparisons"))
    assert f"{here} in earlier research on file in the library" in line
    assert f"with them, {search.total + here} configurations" in line
    # What a researcher is shown of earlier research (--recall) has none of it.
    from agent.recall import render_notes, render_tried

    shown = render_tried(memory) + render_notes(memory)
    assert "ablat" not in shown.lower() and "scrambl" not in shown.lower()


def test_a_workspace_without_an_ablation_reports_nothing_about_one(in_world, tmp_path):
    session = open_workspace(tmp_path)
    ensure_baseline(session)
    trained(session, "prices_only.py", PRICES_ONLY)
    attach(session)
    assert earlier_search(session).ablation == 0
    assert "Input comparisons" not in build_report(session)
    assert file_workspace(session.config, session)["ablation_tries"] == {}


# --- the scramble itself -------------------------------------------------------------
def changing_index() -> tuple[pd.MultiIndex, np.ndarray]:
    """Eight tickers over thirty days: one comes late, one leaves, and the list keeps changing."""
    days = pd.bdate_range("2020-01-01", periods=30)
    rows = [
        (day, f"T{i}")
        for n, day in enumerate(days)
        for i in range(8)
        if not (i == 6 and n < 10) and not (i == 7 and n >= 20)
    ]
    index = pd.MultiIndex.from_tuples(rows, names=["date", "ticker"])
    number = np.array([int(t[1:]) for t in index.get_level_values("ticker")])
    day_no = pd.factorize(index.get_level_values("date"))[0]
    listed = (number + day_no // 10) % 4 != 0
    return index, listed


@pytest.mark.parametrize("with_list", [False, True])
def test_each_day_is_dealt_out_again_among_its_own_rows(with_list):
    index, listed = changing_index()
    listed = listed if with_list else None
    donor = donor_rows(index, listed, np.random.default_rng(1))
    days = index.get_level_values("date").to_numpy()
    assert (days[donor] == days).all()  # never from another day
    assert sorted(donor) == list(range(len(index)))  # one to one: every value is still there
    assert (donor != np.arange(len(index))).all()  # nobody keeps its own
    if with_list:
        assert (listed[donor] == listed).all()  # listed rows take from listed rows


def test_a_company_keeps_its_donor_for_as_long_as_both_are_there():
    index, _ = changing_index()
    donor = donor_rows(index, None, np.random.default_rng(2))
    tickers = index.get_level_values("ticker").to_numpy()
    days = pd.factorize(index.get_level_values("date"))[0]
    changes = 0
    for name in np.unique(tickers):
        own = tickers == name
        from_whom = pd.Series(tickers[donor][own], index=days[own])
        # Between day 10 and day 19 the same eight tickers are there every day.
        assert from_whom.loc[10:19].nunique() == 1
        changes += from_whom.nunique() - 1
    assert 1 <= changes <= 4  # a donor changes only where a ticker came or went


def test_the_draw_follows_the_seed_and_the_part_and_nothing_else():
    index, listed = changing_index()
    part, other = Part("a", "a", "g", ("x",)), Part("b", "b", "g", ("y",))
    one = donor_rows(index, listed, ablation.part_rng(0, 0, part))
    assert (one == donor_rows(index, listed, ablation.part_rng(0, 0, part))).all()
    assert (one != donor_rows(index, listed, ablation.part_rng(1, 0, part))).any()
    assert (one != donor_rows(index, listed, ablation.part_rng(0, 1, part))).any()
    assert (one != donor_rows(index, listed, ablation.part_rng(0, 0, other))).any()


def test_a_row_alone_in_its_day_keeps_its_values():
    index = pd.MultiIndex.from_tuples(
        [
            (pd.Timestamp("2020-01-01"), "A"),
            (pd.Timestamp("2020-01-02"), "A"),
            (pd.Timestamp("2020-01-02"), "B"),
        ],
        names=["date", "ticker"],
    )
    assert list(donor_rows(index, None, np.random.default_rng(0))) == [0, 2, 1]


def test_scrambling_changes_the_named_columns_only_and_is_undone_afterwards():
    index, listed = changing_index()
    rng = np.random.default_rng(5)
    panel = pd.DataFrame(
        {
            "close": rng.random(len(index)) + 1,
            "in_universe": listed,
            "x": rng.standard_normal(len(index)).astype("float32"),
            "y": rng.standard_normal(len(index)),
            "z": rng.standard_normal(len(index)),
        },
        index=index,
    )
    panel.loc[panel.index[::7], "x"] = np.nan
    before = panel.copy(deep=True)
    parts = [Part("a", "a", "g", ("x", "y"))]
    with scrambled(panel, parts, seed=0, draw=0) as changed:
        assert changed is panel
        pd.testing.assert_frame_equal(
            changed[["close", "in_universe", "z"]], before[["close", "in_universe", "z"]]
        )
        assert (changed.dtypes == before.dtypes).all()
        assert not np.allclose(changed["y"], before["y"])
        # The two columns of the part go to a row together, from one donor.
        pair = set(zip(changed["x"].fillna(9).round(6), changed["y"].round(6), strict=True))
        assert pair == set(zip(before["x"].fillna(9).round(6), before["y"].round(6), strict=True))
        for _, day in changed.groupby([changed.index.get_level_values("date"), "in_universe"]):
            was = before.loc[day.index]
            np.testing.assert_allclose(np.sort(day["y"]), np.sort(was["y"]))
            assert day["x"].isna().sum() == was["x"].isna().sum()
    pd.testing.assert_frame_equal(panel, before)
    with pytest.raises(RuntimeError), scrambled(panel, parts, seed=0, draw=0):
        raise RuntimeError("training fell over")
    pd.testing.assert_frame_equal(panel, before)


def test_holm_by_hand():
    assert holm([]) == []
    assert holm([0.03]) == [0.03]
    assert holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert holm([0.4, 0.5, 0.6]) == pytest.approx([1.0, 1.0, 1.0])


def test_variants_recorded_twice_count_once():
    def event(tag, part, draw, run="r002"):
        return {
            "kind": ABLATION_EVENT,
            "data_tag": tag,
            "fingerprint": run,
            "part": part,
            "draw": draw,
        }

    events = [
        event("d1", "events", "0:0"),
        event("d1", "events", "0:0"),
        event("d1", "events", "0:1"),
        event("d1", "insiders", "0:0"),
        event("d1", "events", "0:0", run="r005"),
        event("d2", "events", "0:0"),
        {"kind": "run", "data_tag": "d1", "run_id": "r001"},
        {"kind": ABLATION_EVENT, "part": "events"},  # no data: cannot be placed
    ]
    assert ablation_tries(events) == {"d1": 4, "d2": 1}
    assert ablation_tries([]) == {}


# --- on the demo's real groups ---------------------------------------------------------
def test_every_column_beside_the_prices_belongs_to_exactly_one_part(tmp_path):
    session = Session.create(
        make_config(tmp_path, tickers=None, fundamentals=True, events=True, announcements=True)
    )
    loaded: list[str] = []
    for key, group in list(session.backend.groups.items()):

        def spy(*args, _load=group.load_fn, _key=key, **kwargs):
            loaded.append(_key)
            return _load(*args, **kwargs)

        session.backend.groups[key] = dataclasses.replace(group, load_fn=spy)
    session.prices()
    loaded.clear()
    parts = parts_of(session)
    assert loaded == []  # the descriptions say it all: no table is read for this
    assert [part.key for part in parts] == [
        "fundamentals",
        "events",
        "insiders",
        "industries",
        "announcements",
    ]
    named = [name for part in parts for name in part.columns]
    assert len(named) == len(set(named))
    beside_prices = set(session.prices().columns) - {"open", "high", "low", "close", "volume"}
    assert set(named) == {str(name) for name in beside_prices}
    by_key = {part.key: part for part in parts}
    assert all(name.startswith("insider_") for name in by_key["insiders"].columns)
    assert by_key["industries"].columns == ("sector", "industry")
    assert "earnings_reaction" in by_key["events"].columns
    assert set(ablation.part_choices()) == {*by_key, ALL}

    # A cache built with a column its group's description does not name: the
    # data layer's own table is asked, and the column is still scrambled with its group.
    known = session.backend.groups["fundamentals"]
    session.backend.groups["fundamentals"] = dataclasses.replace(
        known, columns={k: v for k, v in known.columns.items() if k != "revenue"}
    )
    assert parts_of(session) == parts
    assert loaded == ["fundamentals", "events", "announcements"]
    session.backend.groups["fundamentals"] = known

    some = Session.create(make_config(tmp_path / "some", tickers=None, events=True))
    assert [part.key for part in parts_of(some)] == ["events", "insiders", "industries"]
    none = Session.create(make_config(tmp_path / "none", tickers=None))
    assert parts_of(none) == []


def test_the_columns_of_the_price_table_are_never_taken_for_a_group():
    """A real cache has a changing list and dollar volume among its price columns."""
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2020-01-01", periods=2), list("AB")], names=["date", "ticker"]
    )
    names = ["open", "high", "low", "close", "volume", "dollar_volume", "in_universe"]
    panel = pd.DataFrame(1.0, index=index, columns=[*names, "revenue", "filings_90d"])

    def never(**kwargs):
        raise AssertionError("no table should be read")

    groups = [
        SimpleNamespace(
            spec=SimpleNamespace(key="fundamentals"),
            columns={"revenue": "", "netinc": ""},
            load_fn=never,
        ),
        SimpleNamespace(
            spec=SimpleNamespace(key="events"), columns={"filings_90d": ""}, load_fn=never
        ),
    ]
    session = SimpleNamespace(
        prices=lambda: panel,
        backend=SimpleNamespace(active_groups=lambda keys: groups),
        config=SimpleNamespace(column_groups=lambda: ["fundamentals", "events"]),
    )
    assert ablation.group_columns(session) == {
        "fundamentals": ["revenue"],
        "events": ["filings_90d"],
    }


def test_sector_codes_are_reshuffled_whatever_type_the_column_has():
    """A float64 column is handed out as a read-only view by newer pandas."""
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2020-01-01", periods=3), list("ABCD")], names=["date", "ticker"]
    )
    for kind in ("float64", "float32"):
        frame = pd.DataFrame({"close": 1.0, "sector": np.tile([0, 1, 2, np.nan], 3)}, index=index)
        frame["sector"] = frame["sector"].astype(kind)
        hidden = hide_labels(frame, seed=3)
        assert hidden["sector"].dtype == kind
        assert hidden["sector"].isna().equals(frame["sector"].isna())
        assert hidden["sector"].nunique() == 3

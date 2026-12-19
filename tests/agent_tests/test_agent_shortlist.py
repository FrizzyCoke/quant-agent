"""Validation is scored by the harness only, for a shortlist, when a session ends."""

import pytest

import agent.shortlist as shortlist_module
from agent.report import build_report
from agent.research_log import summarize
from agent.run import _score_shortlist, main, run_research
from agent.runner import VALIDATION_PREDICTIONS
from agent.session import Session
from agent.shortlist import pick_shortlist, score_shortlist
from agent.training import TrainRequest, ensure_baseline, evaluate_run, train
from agent_tests.helpers import LOOKBACKS, add_run, make_config, write_strategy

# --- which runs are picked: log entries written by hand, no training ---


@pytest.fixture
def logged(session, monkeypatch):
    """Add hand-written runs to the session's log, each with a (dummy) validation score file."""
    monkeypatch.setattr(shortlist_module, "prediction_similarity", lambda *a: 0.0)

    def add(run_id, sharpe, *, has_file=True, **extra):
        add_run(session.log, run_id, sharpe, data_tag=session.data_tag(), **extra)
        if has_file:
            run_dir = session.config.runs_dir / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / VALIDATION_PREDICTIONS).write_bytes(b"")

    return add


def picked(session):
    return [record.run_id for record in pick_shortlist(session)]


def test_the_best_on_dev_are_picked_best_first(session, logged):
    logged("r001", 0.3, baseline=True)
    logged("r002", 0.5)
    logged("r003", 0.9)
    logged("r004", 0.7)
    logged("r005", 0.4)
    logged("r006", 0.2)  # worse than the baseline on dev
    assert session.config.shortlist == 3
    assert picked(session) == ["r003", "r004", "r002"]


def test_a_run_has_to_beat_the_baseline_on_dev(session, logged):
    logged("r001", 0.6, baseline=True)
    logged("r002", 0.5)
    logged("r003", 0.6)  # a tie is not a win
    assert picked(session) == []
    logged("r004", 0.61)
    assert picked(session) == ["r004"]


def test_without_a_baseline_run_nothing_is_picked(session, logged):
    """The baseline is switched on but has no result: there is no bar to clear."""
    logged("r001", -0.2)
    logged("r002", 0.1)
    assert picked(session) == []
    done = score_shortlist(session)
    assert done["shortlist"] == [] and done["newly_scored"] == []
    assert "the baseline has no valid dev result" in done["reason"]
    logged("r003", 0.5, baseline=True, valid=False)  # a flagged baseline is no bar either
    assert picked(session) == []


def test_with_the_baseline_switched_off_the_best_on_dev_are_picked(tmp_path, monkeypatch):
    monkeypatch.setattr(shortlist_module, "prediction_similarity", lambda *a: 0.0)
    session = Session.create(make_config(tmp_path, baseline=False))
    for run_id, sharpe in (("r001", -0.2), ("r002", 0.1)):
        add_run(session.log, run_id, sharpe, data_tag=session.data_tag())
        (session.config.runs_dir / run_id).mkdir(parents=True)
        (session.config.runs_dir / run_id / VALIDATION_PREDICTIONS).write_bytes(b"")
    assert picked(session) == ["r002", "r001"]


def test_the_reason_for_an_empty_shortlist_is_given(session, logged):
    assert "no configuration has a valid dev result" in score_shortlist(session)["reason"]
    logged("r001", 0.5, baseline=True)
    logged("r002", 0.4)
    assert score_shortlist(session)["reason"] == "no configuration beat the baseline on dev"
    logged("r003", 0.9, has_file=False)  # its refit on train failed
    assert "has validation scores stored" in score_shortlist(session)["reason"]
    assert all(event["kind"] != "shortlist" for event in session.log.events())


def test_runs_that_cannot_be_ranked_are_never_picked(session, logged):
    logged("r001", 0.1, baseline=True)
    logged("r002", None)  # trained, never evaluated on dev
    logged("r003", None, status="failed", error="boom")
    logged("r004", 5.0, valid=False)  # flagged by the referee on dev
    logged("r005", float("nan"))
    logged("r006", 0.8, has_file=False)  # its validation scores are missing
    add_run(session.log, "r007", 2.0, data_tag="another dataset")
    logged("r008", 0.4)
    assert picked(session) == ["r008"]


def test_two_runs_that_are_the_same_bet_take_one_place(session, logged, monkeypatch):
    logged("r001", 0.1, baseline=True)
    logged("r002", 0.9)
    logged("r003", 0.8)  # r002 again under another name
    logged("r004", 0.7)
    logged("r005", 0.6)
    twins = {frozenset({"r002", "r003"}): 0.99, frozenset({"r002", "r004"}): 0.94}
    monkeypatch.setattr(
        shortlist_module,
        "prediction_similarity",
        lambda session, a, b: twins.get(frozenset({a, b}), 0.1),
    )
    assert picked(session) == ["r002", "r004", "r005"]
    # A similarity that cannot be computed does not block a run.
    monkeypatch.setattr(shortlist_module, "prediction_similarity", lambda *a: None)
    assert picked(session) == ["r002", "r003", "r004"]


def test_the_size_of_the_shortlist_is_a_setting(tmp_path, monkeypatch):
    monkeypatch.setattr(shortlist_module, "prediction_similarity", lambda *a: 0.0)
    session = Session.create(make_config(tmp_path, shortlist=1, baseline=False))
    for run_id, sharpe in (("r001", 0.5), ("r002", 0.9)):
        add_run(session.log, run_id, sharpe, data_tag=session.data_tag())
        (session.config.runs_dir / run_id).mkdir(parents=True)
        (session.config.runs_dir / run_id / VALIDATION_PREDICTIONS).write_bytes(b"")
    assert picked(session) == ["r002"]
    with pytest.raises(ValueError, match="shortlist"):
        make_config(tmp_path, shortlist=-1)


def test_a_run_that_cannot_be_scored_is_reported_and_the_rest_go_on(session, logged, monkeypatch):
    logged("r001", 0.1, baseline=True)
    logged("r002", 0.9)
    logged("r003", 0.8)
    calls = []

    def fake_validate(session, run_id):
        calls.append(run_id)
        if run_id == "r002":
            raise ValueError("scores are empty")
        return None, False

    monkeypatch.setattr(shortlist_module, "validate_run", fake_validate)
    done = score_shortlist(session)
    assert calls == ["r001", "r002", "r003"]
    assert done["shortlist"] == ["r002", "r003"] and done["baseline"] == "r001"
    assert done["newly_scored"] == ["r001", "r003"]
    assert done["errors"] == {"r002": "ValueError: scores are empty"}
    assert done["reason"] is None


# --- the real thing: trained runs, the real referee ---


def signal(session, weights):
    request = TrainRequest(
        strategy_file=write_strategy(session, "lookbacks.py", LOOKBACKS),
        model="signal",
        params={"weights": weights},
        hypothesis="momentum over another lookback",
    )
    outcome = train(session, request)
    assert outcome.ok, outcome.message
    record, _ = evaluate_run(session, outcome.record.run_id)
    return record


def validation_events(session):
    return [
        event["run_id"]
        for event in session.log.events()
        if event["kind"] == "eval" and event.get("split") == "validation"
    ]


def test_shortlist_is_scored_once_and_the_researcher_never_sees_it(session):
    baseline = ensure_baseline(session)
    long = signal(session, {"m24": 1.0})
    twin = signal(session, {"m24": 2.0})  # the same bet under another name
    medium = signal(session, {"m18": 1.0})
    short = signal(session, {"m9": 1.0})
    loser = signal(session, {"m3": 1.0})
    bar = baseline.metric("sharpe")
    assert long.metric("sharpe") > medium.metric("sharpe") > short.metric("sharpe") > bar
    assert loser.metric("sharpe") < bar
    assert twin.metric("sharpe") == pytest.approx(long.metric("sharpe"))
    assert validation_events(session) == []  # training and dev scoring never touch validation

    done = score_shortlist(session)
    assert done["shortlist"] == [long.run_id, medium.run_id, short.run_id]
    assert done["baseline"] == baseline.run_id
    assert done["newly_scored"] == [baseline.run_id, *done["shortlist"]]
    assert done["errors"] == {}
    assert validation_events(session) == done["newly_scored"]
    event = session.log.events()[-1]
    assert event["kind"] == "shortlist" and event["shortlist"] == done["shortlist"]

    # A second pass adds no look at validation.
    again = score_shortlist(session)
    assert again["shortlist"] == done["shortlist"] and again["newly_scored"] == []
    assert validation_events(session) == done["newly_scored"]

    # The results are real referee results on the validation window.
    records = session.log.runs()
    for run_id in done["newly_scored"]:
        result = records[run_id].validation
        assert result["split"] == "validation" and result["n_days"] > 900
        assert records[run_id].metrics["split"] == "dev"
    assert not records[twin.run_id].validated and not records[loser.run_id].validated

    # What the researcher can read back holds dev numbers only.
    text = summarize(session.log, "sharpe", data_tag=session.data_tag())
    assert "Ranked by dev sharpe" in text
    for run_id in done["newly_scored"]:
        assert f"{records[run_id].validation['sharpe']:.3f}" not in text
        assert f"{records[run_id].validation['ic']:.4f}" not in text

    # The human's report has both, and names the best on dev as the pick.
    report = build_report(session, {"stop_reason": "test"})
    assert "## Shortlist on validation" in report and "## How much to trust this" in report
    assert f"The pick is **{long.run_id}**" in report
    for run_id in done["shortlist"]:
        assert f"{records[run_id].validation['sharpe']:.3f}" in report


def test_nothing_is_scored_when_nothing_beats_the_baseline(session):
    baseline = ensure_baseline(session)
    loser = signal(session, {"m3": 1.0})
    assert loser.metric("sharpe") < baseline.metric("sharpe")
    done = score_shortlist(session)
    assert done == {
        "shortlist": [],
        "baseline": None,
        "newly_scored": [],
        "errors": {},
        "reason": "no configuration beat the baseline on dev",
    }
    assert validation_events(session) == []
    assert all(event["kind"] != "shortlist" for event in session.log.events())
    report = build_report(session, {"stop_reason": "test"})
    assert "## Shortlist on validation" in report
    assert not session.log.runs()[baseline.run_id].validated


# --- the command line ---


def test_shortlist_zero_never_scores_validation(tmp_path, capsys):
    session = Session.create(make_config(tmp_path, shortlist=0, quiet=False))
    ensure_baseline(session)
    signal(session, {"m24": 1.0})
    from agent.run import Console

    outcome = {}
    _score_shortlist(session, outcome, Console(quiet=False))
    assert validation_events(session) == []
    assert "validation scoring is off" in capsys.readouterr().out
    assert "shortlist_errors" not in outcome


def test_score_shortlist_from_the_command_line(tmp_path, capsys):
    config = make_config(tmp_path)
    session = Session.create(config)
    ensure_baseline(session)
    signal(session, {"m24": 1.0})
    signal(session, {"m18": 1.0})
    expected = [r.run_id for r in pick_shortlist(session)]

    arguments = [
        "--workdir",
        str(config.workdir),
        "--demo",
        "--tickers",
        ",".join(config.tickers),
        "--start",
        config.start,
        "--quiet",
    ]
    # Rebuilding the report does not look at validation.
    assert main([*arguments, "--report-only"]) == 0
    assert validation_events(Session.create(config)) == []
    assert len(expected) == 2

    assert main([*arguments, "--score-shortlist"]) == 0
    fresh = Session.create(config)
    scored = validation_events(fresh)
    assert scored[1:] == expected and len(scored) == 3
    assert "## Shortlist on validation" in config.report_path.read_text()
    # Doing it again changes nothing.
    assert main([*arguments, "--score-shortlist"]) == 0
    assert validation_events(Session.create(config)) == scored
    capsys.readouterr()


def test_a_session_that_fails_does_not_spend_a_look_at_validation(tmp_path, monkeypatch):
    import agent.run as run_module

    async def broken(session, transport, console):
        # A run that would be shortlisted exists by the time the session breaks.
        signal(session, {"m24": 1.0})
        return {"stop_reason": "the API refused the key", "failed": True}

    monkeypatch.setattr(run_module, "run_session", broken)
    session, outcome = run_research(make_config(tmp_path))
    assert outcome["failed"]
    assert validation_events(session) == []
    assert session.config.report_path.is_file()

    async def fine(session, transport, console):
        return {"stop_reason": "end_turn"}

    monkeypatch.setattr(run_module, "run_session", fine)
    # The next session ends normally, and the run from the broken one gets its look.
    session, outcome = run_research(make_config(tmp_path))
    assert not outcome.get("failed") and outcome["shortlist_errors"] == {}
    assert len(validation_events(session)) == 2


def test_ctrl_c_does_not_spend_a_look_at_validation(tmp_path, monkeypatch):
    import agent.run as run_module

    async def interrupted(session, transport, console):
        signal(session, {"m24": 1.0})
        raise KeyboardInterrupt

    monkeypatch.setattr(run_module, "run_session", interrupted)
    session, outcome = run_research(make_config(tmp_path))
    assert outcome["interrupted"] and validation_events(session) == []
    report = session.config.report_path.read_text()
    assert "interrupted from the keyboard" in report and "it has not been scored yet" in report


def test_the_report_is_written_even_if_scoring_is_interrupted(tmp_path, monkeypatch):
    import agent.run as run_module

    async def fine(session, transport, console):
        return {"stop_reason": "end_turn"}

    def interrupted(session):
        raise KeyboardInterrupt

    monkeypatch.setattr(run_module, "run_session", fine)
    monkeypatch.setattr(run_module, "score_shortlist", interrupted)
    config = make_config(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        run_research(config)
    assert config.report_path.is_file()

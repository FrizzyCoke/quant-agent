"""The search that keeps going: its state, its stops, its waits and its loop.

The loop is driven here with a stand-in for the researcher session, so that a
round takes no time. Whole searches through the real Claude Code binary are
in test_agent_keepgoing_e2e.py.
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time

import pytest

import agent.keepgoing as keepgoing
import agent.run as driver
import agent.training as training
from agent.hooks import GuardPolicy, make_stop_hook
from agent.keepgoing import (
    HISTORY_FOLDER,
    SearchLock,
    StopRequest,
    cap_reached,
    classify,
    close_open_round,
    kickoff_note,
    read_stop_file,
    render_every_run,
    render_notes,
    render_tried,
    report_lines,
    request_stop,
    round_config,
    round_number,
    run_keep_going,
    save_checkpoint,
    so_far,
    stop_file,
    wait,
    wait_after,
    write_history,
)
from agent.library import describe_dataset
from agent.prompts import kickoff_prompt, system_prompt
from agent.report import build_report
from agent.research_log import ResearchLog
from agent.run import config_from, data_settings, main, parse_args
from agent.session import Session
from agent.settings import load_settings
from agent.training import CUT_SHORT, TrainRequest, evaluate_run, train
from agent_tests.helpers import LOOKBACKS, add_run, make_config, write_strategy


# --- helpers ---------------------------------------------------------------------
def start_round(log: ResearchLog, session_id: str, **fields) -> ResearchLog:
    own = ResearchLog(log.path, session=session_id)
    own.append("session", event="start", keep_going=True, **fields)
    return own


def end_round(log: ResearchLog, session_id: str, runs=0, usd=0.0, reported=None) -> None:
    ResearchLog(log.path, session=session_id).append(
        "session",
        event="end",
        stop_reason="the agent finished",
        runs_used=runs,
        estimated_usd=usd,
        reported_usd=reported,
    )


class Rounds:
    """Stands in for ``agent.run.run_session``: each round does what its step says.

    A step is a callable ``(session, stop) -> dict | None``; what it returns
    is merged into the round's outcome. The last step repeats.
    """

    def __init__(self, *steps) -> None:
        self.steps = steps
        self.sessions: list[Session] = []
        self.kickoffs: list[str] = []
        self.systems: list[str] = []

    async def __call__(self, session, transport=None, console=None, stop=None):
        step = self.steps[min(len(self.sessions), len(self.steps) - 1)]
        self.sessions.append(session)
        session.log.append(
            "session",
            event="start",
            keep_going=True,
            data=data_settings(session.config),
            dataset=describe_dataset(session),
        )
        self.systems.append(system_prompt(session))
        self.kickoffs.append(kickoff_prompt(session))
        outcome = {
            "stop_reason": "the agent finished",
            "final_text": None,
            "error": None,
            "failed": False,
        }
        outcome.update(step(session, stop) or {})
        if stop is not None and stop.requested and not outcome.get("failed"):
            outcome.update(stopped=True, stop_reason=stop.reason)
        session.log.append(
            "session",
            event="end",
            stop_reason=outcome["stop_reason"],
            runs_used=session.budget.runs_used,
            estimated_usd=0.0,
            reported_usd=session.budget.reported_usd,
        )
        return outcome


def tries(n: int, usd: float = 0.0, sharpe: float = 0.5):
    """A round that logs ``n`` scored configurations, as far as its budget allows."""

    def step(session, stop):
        for _ in range(n):
            if session.budget.training_blocked_reason():
                break
            session.budget.use_run()
            run_id = session.log.next_run_id()
            add_run(session.log, run_id, sharpe, data_tag=session.data_tag())
        if usd:
            session.budget.record_reported_cost(usd)

    return step


def nothing(session, stop):
    """A round in which the researcher answers, and ends it without training anything."""
    session.budget.record_reported_cost(0.01)
    return None


def failing(**fields):
    def step(session, stop):
        return {"failed": True, "stop_reason": "an API error ended the session", **fields}

    return step


@pytest.fixture
def rounds(monkeypatch, request):
    """Install a stand-in researcher; the test says what each round does.

    A search that waits (after a failure, at a limit) in a test that did not
    ask for ``no_waiting`` fails at once instead of sleeping through it.
    """

    def unexpected(seconds, stop, say=None, sleep=None):
        raise AssertionError(f"the search waited {seconds:.0f} s in a test that expected no wait")

    if "no_waiting" not in request.fixturenames:
        monkeypatch.setattr(keepgoing, "wait", unexpected)

    def install(*steps) -> Rounds:
        fake = Rounds(*steps)
        monkeypatch.setattr(driver, "run_session", fake)
        return fake

    return install


@pytest.fixture
def no_waiting(monkeypatch):
    """Record the waits a search asks for instead of sleeping through them."""
    waits: list[float] = []

    def fake_wait(seconds, stop, say=None, sleep=None):
        waits.append(seconds)
        return stop.requested

    monkeypatch.setattr(keepgoing, "wait", fake_wait)
    return waits


def search_config(tmp_path, **overrides):
    values = dict(keep_going=True, baseline=False, max_runs=2)
    values.update(overrides)
    return make_config(tmp_path, **values)


def events(config, kind="search"):
    return [e for e in ResearchLog(config.log_path).events() if e["kind"] == kind]


# --- the state of the search ---------------------------------------------------------
def test_the_state_of_a_search_is_read_from_the_log(tmp_path):
    log = ResearchLog(tmp_path / "log.jsonl")
    assert so_far(log).rounds == 0 and so_far(log).state == "running"
    # A session that was not a round of a search does not count.
    ResearchLog(log.path, session="plain").append("session", event="start")
    ResearchLog(log.path, session="plain").append(
        "session", event="end", runs_used=9, estimated_usd=9.0
    )
    start_round(log, "a")
    end_round(log, "a", runs=3, usd=1.0, reported=1.5)
    start_round(log, "b")
    end_round(log, "b", runs=2, usd=0.25)
    state = so_far(log)
    assert (state.rounds, state.runs, state.usd) == (2, 5, 1.75)
    assert state.round_of == {"a": 1, "b": 2} and state.open_round is None

    log.append("search", event="pause", reason="stopped by the person")
    assert so_far(log).state == "paused" and so_far(log).reason == "stopped by the person"
    log.append("search", event="finish", reason="a cap")
    assert so_far(log).state == "finished" and so_far(log).paused is None
    # A new round means the search is running again.
    start_round(log, "c")
    state = so_far(log)
    assert state.state == "running" and state.open_round == "c" and state.rounds == 3


def test_a_round_that_was_cut_off_gets_its_end_from_the_last_checkpoint(session):
    log = session.log
    start_round(log, session.session_id)
    session.budget.use_run()
    session.budget.use_run()
    session.budget.record_reported_cost(0.75)
    save_checkpoint(session)
    assert so_far(log).open_round == session.session_id

    assert close_open_round(session.config, log) is True
    state = so_far(log)
    assert state.open_round is None and (state.runs, state.usd) == (2, 0.75)
    assert close_open_round(session.config, log) is False
    ends = [e for e in log.events() if e["kind"] == "session" and e.get("event") == "end"]
    assert "closed while this round was running" in ends[-1]["stop_reason"]


def test_a_checkpoint_of_another_round_is_not_used(session):
    log = session.log
    save_checkpoint(session)  # names this session
    start_round(log, "other")
    assert close_open_round(session.config, log) is True
    assert (so_far(log).runs, so_far(log).usd) == (0, 0.0)


# --- how a round ended ----------------------------------------------------------------
@pytest.mark.parametrize(
    "outcome, kind",
    [
        ({"failed": False}, "ok"),
        ({"failed": True, "stopped": True}, "stopped"),
        ({"failed": True, "api_error_status": 429}, "limit"),
        ({"failed": True, "rate_limit": {"status": "rejected"}}, "limit"),
        ({"failed": True, "api_error": "rate_limit"}, "limit"),
        ({"failed": True, "error_text": "Claude AI usage limit reached"}, "limit"),
        ({"failed": True, "api_error_status": 529}, "transient"),
        ({"failed": True, "api_error": "server_error"}, "transient"),
        ({"failed": True, "stop_reason": "the session failed: connection reset"}, "transient"),
        ({"failed": True, "api_error_status": 401}, "fatal"),
        ({"failed": True, "api_error": "billing_error"}, "fatal"),
        ({"failed": True, "error": "CLINotFoundError: Claude Code not found"}, "fatal"),
        # A limit that was only warned about, in a round that ended well, is no failure.
        ({"failed": False, "rate_limit": {"status": "rejected"}}, "ok"),
    ],
)
def test_what_follows_a_round_depends_on_how_it_ended(outcome, kind):
    assert classify(outcome) == kind


def test_a_limit_that_names_its_reset_is_waited_out_until_then():
    now = 1_000_000.0
    outcome = {"rate_limit": {"status": "rejected", "resets_at": now + 3600}}
    assert wait_after("limit", outcome, 1, now) == (3660.0, True)
    # A reset time in the past says nothing: fall back on the steps.
    stale = {"rate_limit": {"status": "rejected", "resets_at": now - 5}}
    assert wait_after("limit", stale, 1, now) == (keepgoing.LIMIT_WAITS_MIN[0] * 60.0, False)
    # Never longer than the longest limit there is.
    far = {"rate_limit": {"status": "rejected", "resets_at": now + 1e9}}
    assert wait_after("limit", far, 1, now) == (keepgoing.MAX_LIMIT_WAIT_S, True)
    # The reset time of a limit that was not refusing anything is not when a
    # passing "too many requests" is over.
    untouched = {"rate_limit": {"status": "allowed_warning", "resets_at": now + 86400}}
    assert wait_after("limit", untouched, 1, now) == (keepgoing.LIMIT_WAITS_MIN[0] * 60.0, False)


@pytest.mark.parametrize(
    "outcome, trained, kind",
    [
        # Not reported as failed, but nothing was trained while a limit refused requests.
        ({"failed": False, "rate_limit": {"status": "rejected"}}, 0, "limit"),
        ({"failed": False, "final_text": "You've hit your limit - resets 3pm"}, 0, "limit"),
        # A round that got its runs in before the limit is a good round.
        ({"failed": False, "rate_limit": {"status": "rejected"}}, 2, "ok"),
        # A researcher's own closing summary is not the process's notice.
        (
            {"failed": False, "final_text": "No idea is left. " + "x" * 500 + " hit your limit"},
            0,
            "ok",
        ),
        ({"failed": False, "final_text": "The turn limit was near, so I stopped."}, 0, "ok"),
    ],
)
def test_a_round_that_trained_nothing_under_a_limit_is_a_limit(outcome, trained, kind):
    assert classify(outcome, trained) == kind


def test_waits_grow_with_the_failures_in_a_row():
    seconds = [wait_after("transient", {}, n, 0.0)[0] for n in range(1, 12)]
    assert seconds == sorted(seconds) and seconds[0] == 60.0
    assert seconds[-1] == keepgoing.TRANSIENT_WAITS_MIN[-1] * 60.0


# --- caps ------------------------------------------------------------------------------
def test_caps_cover_the_whole_search(tmp_path):
    config = search_config(tmp_path, max_runs=20, budget_usd=5.0, total_runs=30)
    state = keepgoing.SearchSoFar(rounds=1, runs=20, usd=4.0)
    assert cap_reached(state, config) is None
    # The next round gets what the cap leaves.
    assert round_config(config, state).max_runs == 10
    state.runs = 30
    assert "--total-runs" in cap_reached(state, config)

    config = search_config(tmp_path, max_runs=20, budget_usd=5.0, total_budget_usd=12.0)
    state = keepgoing.SearchSoFar(rounds=2, runs=40, usd=10.0)
    assert cap_reached(state, config) is None
    assert round_config(config, state).budget_usd == pytest.approx(2.0)
    state.usd = 11.9
    assert "--total-budget" in cap_reached(state, config)
    # Without caps the round's limits are the configured ones, untouched.
    plain = search_config(tmp_path)
    assert round_config(plain, state) is plain and cap_reached(state, plain) is None


@pytest.mark.parametrize("field", ["total_budget_usd", "total_runs", "max_hours", "min_free_gb"])
def test_caps_cannot_be_negative(tmp_path, field):
    with pytest.raises(ValueError, match=field):
        make_config(tmp_path, **{field: -1})


# --- being told to stop ---------------------------------------------------------------
def test_the_stop_file_says_finish_or_pause(tmp_path):
    path = tmp_path / "STOP"
    assert read_stop_file(path) is None
    stop = StopRequest(path)
    assert not stop.requested and stop.reason is None
    path.write_text("finish\n")
    stop = StopRequest(path)
    assert stop.requested and stop.finish is True and "--stop" in stop.reason
    path.write_text("pause\n")
    stop = StopRequest(path)
    assert stop.requested and stop.finish is False and "--pause" in stop.reason
    # A file made by hand asks for the choice that spends nothing.
    path.write_text("")
    stop = StopRequest(path)
    assert stop.requested and stop.finish is False
    stop.clear_file()
    assert not path.exists()
    # Something that cannot be read as a file is no request (looked for again later).
    path.mkdir()
    assert read_stop_file(path) is None and not StopRequest(path).requested


def test_the_careful_request_wins_when_several_follow_each_other(tmp_path):
    path = tmp_path / "STOP"
    # --stop, and then --pause while the run in progress is left to finish.
    path.write_text("finish\n")
    stop = StopRequest(path)
    assert stop.requested and stop.finish is True
    path.write_text("pause\n")
    stop.look(now=True)
    assert stop.finish is False and "--pause" in stop.reason
    # A pause is not turned back into a finish.
    path.write_text("finish\n")
    stop.look(now=True)
    assert stop.finish is False

    # Ctrl+C after --stop, or after the time limit: the person is there, so ask.
    path.write_text("finish\n")
    for stop in (StopRequest(path), StopRequest(deadline=time.time() - 1)):
        assert stop.requested and stop.finish is True
        stop.press()
        assert stop.finish is None and "Ctrl+C" in stop.reason
    # But Ctrl+C after --pause stays a pause.
    path.write_text("pause\n")
    stop = StopRequest(path)
    assert stop.requested
    stop.press()
    assert stop.finish is False


def test_a_request_to_terminate_leaves_like_a_third_ctrl_c():
    stop = StopRequest()
    with pytest.raises(KeyboardInterrupt):
        stop.leave()
    assert stop.hard and stop.requested


def test_the_time_limit_is_a_stop_that_finishes():
    stop = StopRequest(deadline=time.time() + 3600)
    assert not stop.requested
    stop = StopRequest(deadline=time.time() - 1)
    assert stop.requested and stop.finish is True and "--max-hours" in stop.reason


def test_ctrl_c_once_is_a_stop_twice_ends_the_run_and_a_third_interrupts():
    stop = StopRequest()
    assert not stop.requested and not stop.hard
    stop.press()
    assert stop.requested and not stop.hard and stop.finish is None
    assert "Ctrl+C" in stop.reason
    stop.press()
    assert stop.hard
    with pytest.raises(KeyboardInterrupt):
        stop.press()


@pytest.mark.skipif(os.name == "nt", reason="sends itself a POSIX signal")
def test_the_signal_is_taken_over_and_given_back():
    before = signal.getsignal(signal.SIGINT)
    stop = StopRequest()
    stop.install()
    try:
        os.kill(os.getpid(), signal.SIGINT)
        deadline = time.time() + 5
        while not stop.presses and time.time() < deadline:
            time.sleep(0.01)
        assert stop.presses == 1  # counted, and nothing was raised
    finally:
        stop.restore()
    assert signal.getsignal(signal.SIGINT) is before


def test_a_wait_ends_early_when_a_stop_comes(tmp_path):
    stop = StopRequest()
    slept: list[float] = []

    def sleep(seconds):
        slept.append(seconds)
        if len(slept) == 3:
            stop.press()

    assert wait(3600, stop, sleep=sleep) is True
    assert len(slept) == 3
    assert wait(0.05, StopRequest()) is False


def test_one_search_at_a_time_per_workspace(tmp_path, config):
    first = SearchLock(tmp_path / "lock")
    second = SearchLock(tmp_path / "lock")
    assert first.acquire() is True
    assert second.acquire() is False
    first.release()
    assert second.acquire() is True
    second.release()

    config.ensure_dirs()
    # Nothing runs: a request to stop says so and leaves no file behind.
    assert "No search is running" in request_stop(config, finish=True)
    assert not stop_file(config).exists()
    held = SearchLock(config.state_dir / keepgoing.LOCK_FILE)
    assert held.acquire()
    try:
        assert "Asked the search" in request_stop(config, finish=True)
        assert read_stop_file(stop_file(config)) == "finish"
        assert "Nothing is scored" in request_stop(config, finish=False)
        assert read_stop_file(stop_file(config)) == "pause"
        with pytest.raises(ValueError, match="already running"):
            run_keep_going(config)
    finally:
        held.release()


# --- the loop ----------------------------------------------------------------------
def test_rounds_follow_each_other_until_the_cap_on_runs(tmp_path, rounds):
    fake = rounds(tries(2))
    config = search_config(tmp_path, total_runs=5)
    session, outcome = run_keep_going(config)

    assert [s.config.max_runs for s in fake.sessions] == [2, 2, 1]  # the last gets what is left
    assert len({s.session_id for s in fake.sessions}) == 3
    assert all(s.budget is not fake.sessions[0].budget for s in fake.sessions[1:])
    state = so_far(session.log)
    assert (state.rounds, state.runs, state.state) == (3, 5, "finished")
    assert "--total-runs" in outcome["stop_reason"] and not outcome["failed"]
    assert [e["event"] for e in events(config)] == ["start", "finish"]
    # Every round is told which one it is, and what the earlier ones tried.
    assert "This is round 1 of a search" in fake.kickoffs[0]
    assert "This is round 3 of a search" in fake.kickoffs[2]
    assert "4 configuration(s) have a dev result" in fake.kickoffs[2]
    assert all("# A search that keeps going" in text for text in fake.systems)
    assert "Search that keeps going" in config.report_path.read_text()


def test_the_cap_on_spend_ends_the_search(tmp_path, rounds):
    fake = rounds(tries(1, usd=0.9))
    config = search_config(tmp_path, budget_usd=1.0, total_budget_usd=2.5)
    session, outcome = run_keep_going(config)
    assert "--total-budget" in outcome["stop_reason"]
    # 0.9, 0.9, then a round with the 0.7 that was left.
    assert [round(s.config.budget_usd, 2) for s in fake.sessions] == [1.0, 1.0, 0.7]
    assert so_far(session.log).state == "finished"


def test_the_search_ends_when_the_researcher_has_nothing_left_to_try(tmp_path, rounds):
    fake = rounds(tries(2), nothing)
    session, outcome = run_keep_going(search_config(tmp_path))
    assert len(fake.sessions) == 1 + keepgoing.MAX_DRY_ROUNDS
    assert "trained nothing in 2 rounds in a row" in outcome["stop_reason"]
    assert so_far(session.log).state == "finished"


def test_a_round_that_trains_resets_the_count_of_empty_ones(tmp_path, rounds):
    fake = rounds(nothing, tries(1), nothing, nothing)
    run_keep_going(search_config(tmp_path))
    assert len(fake.sessions) == 4


def test_a_usage_limit_is_waited_out_and_the_search_carries_on(tmp_path, rounds, no_waiting):
    resets = time.time() + 1800
    limited = failing(
        api_error_status=429,
        rate_limit={"status": "rejected", "resets_at": resets, "type": "five_hour"},
    )
    fake = rounds(tries(1), limited, limited, tries(1), nothing)
    config = search_config(tmp_path)
    session, outcome = run_keep_going(config)

    assert len(fake.sessions) == 6 and not outcome["failed"]
    assert len(no_waiting) == 2 and all(1700 < seconds < 1900 for seconds in no_waiting)
    waited = [e for e in events(config) if e["event"] == "wait"]
    assert [e["why"] for e in waited] == ["limit", "limit"]
    assert [e["failures"] for e in waited] == [1, 2]  # limits in a row, for the record
    assert so_far(session.log).state == "finished"  # by the two empty rounds at the end


def test_failures_in_a_row_pause_the_search_without_scoring(tmp_path, rounds, no_waiting):
    fake = rounds(tries(1), failing(api_error_status=529))
    config = search_config(tmp_path)
    session, outcome = run_keep_going(config)

    assert len(fake.sessions) == 1 + keepgoing.MAX_FAILURES
    assert len(no_waiting) == keepgoing.MAX_FAILURES - 1 and no_waiting == sorted(no_waiting)
    assert outcome["failed"] and "rounds in a row failed" in outcome["stop_reason"]
    state = so_far(session.log)
    assert state.state == "paused"
    assert not any(e.get("split") == "validation" for e in events(config, "eval"))
    assert "Paused" in config.report_path.read_text()


def test_a_usage_limit_without_a_reset_time_is_waited_out_all_the_same(
    tmp_path, rounds, no_waiting, monkeypatch
):
    limited = failing(api_error_status=429)
    many = keepgoing.MAX_FAILURES + 4
    fake = rounds(*[limited] * many, tries(1), nothing)
    session, outcome = run_keep_going(search_config(tmp_path))
    # More refusals in a row than a failing API would be allowed, and it carried on.
    assert len(fake.sessions) == many + 3 and not outcome["failed"]
    assert no_waiting[:4] == [m * 60.0 for m in keepgoing.LIMIT_WAITS_MIN[:4]]
    assert max(no_waiting) == keepgoing.LIMIT_WAITS_MIN[-1] * 60.0
    assert so_far(session.log).state == "finished"

    # But not for ever: longer than the longest limit there is, and it pauses.
    monkeypatch.setattr(keepgoing, "MAX_LIMIT_WAIT_S", -1)
    fake = rounds(limited)
    session, outcome = run_keep_going(search_config(tmp_path / "second"))
    assert len(fake.sessions) == 1 and outcome["failed"]
    assert "usage limit has been refusing" in outcome["stop_reason"]
    assert so_far(session.log).state == "paused"


def test_a_round_that_breaks_off_unexpectedly_is_waited_out(tmp_path, rounds, no_waiting):
    def broken(session, stop):
        raise RuntimeError("Control request timeout: initialize")

    fake = rounds(tries(1), broken, broken, tries(1), nothing)
    config = search_config(tmp_path)
    session, outcome = run_keep_going(config)
    assert len(fake.sessions) == 6 and not outcome["failed"]
    assert no_waiting == [m * 60.0 for m in keepgoing.TRANSIENT_WAITS_MIN[:2]]
    state = so_far(session.log)
    # The rounds that broke off are closed in the log, and the search finished.
    assert state.open_round is None and state.state == "finished" and state.runs == 2
    assert [e["why"] for e in events(config) if e["event"] == "wait"] == ["transient"] * 2


def test_rounds_that_run_out_before_their_first_run_pause_the_search(tmp_path, rounds):
    def out_of_budget(session, stop):
        session.budget.record_reported_cost(session.config.budget_usd)
        return {"stop_reason": "the dollar budget was reached"}

    fake = rounds(out_of_budget)
    config = search_config(tmp_path)
    session, outcome = run_keep_going(config)
    # Not "nothing is left to try": the researcher never got as far as a run.
    assert len(fake.sessions) == keepgoing.MAX_IDLE_ROUNDS and outcome["failed"]
    assert "raise --budget" in outcome["stop_reason"]
    assert so_far(session.log).state == "paused"
    assert not any(e.get("split") == "validation" for e in events(config, "eval"))


def test_a_limit_met_by_a_round_that_did_not_fail_is_not_a_researcher_out_of_ideas(
    tmp_path, rounds, no_waiting
):
    def refused(session, stop):
        return {"rate_limit": {"status": "rejected", "resets_at": time.time() + 600}}

    fake = rounds(refused, refused, refused, tries(1), nothing)
    config = search_config(tmp_path)
    session, _ = run_keep_going(config)
    assert len(fake.sessions) == 6 and len(no_waiting) == 3
    assert "trained nothing in 2 rounds" in so_far(session.log).reason


def test_rounds_in_which_the_model_never_answered_do_not_end_the_search(
    tmp_path, rounds, no_waiting
):
    def silent(session, stop):
        return None  # "the agent finished", with no run, no tokens and no spend

    fake = rounds(silent, silent, silent, tries(1), nothing)
    config = search_config(tmp_path, baseline=True)
    session, _ = run_keep_going(config)
    assert not any(r.validated for r in session.log.runs().values()) or len(fake.sessions) == 6
    # Waited out like a usage limit; had they counted as "nothing left to try",
    # the search would have finished after the second and scored validation.
    assert len(fake.sessions) == 6
    assert no_waiting == [m * 60.0 for m in keepgoing.LIMIT_WAITS_MIN[:3]]
    assert [e["why"] for e in events(config) if e["event"] == "wait"] == ["limit"] * 3


def test_a_failure_that_waiting_does_not_cure_pauses_at_once(tmp_path, rounds, no_waiting):
    fake = rounds(failing(api_error="authentication_failed", api_error_status=401))
    session, outcome = run_keep_going(search_config(tmp_path))
    assert len(fake.sessions) == 1 and no_waiting == []
    assert outcome["failed"] and so_far(session.log).state == "paused"


def test_a_pause_spends_no_look_and_the_same_command_carries_on(tmp_path, rounds):
    def pause_in_round_two(session, stop):
        tries(1)(session, stop)
        if round_number(session) == 2:
            stop_file(session.config).write_text("pause\n")
            time.sleep(1.1)  # the file is looked for once a second

    rounds(pause_in_round_two)
    config = search_config(tmp_path)
    session, outcome = run_keep_going(config)
    state = so_far(session.log)
    assert (state.rounds, state.state) == (2, "paused") and "--pause" in state.reason
    assert outcome["stopped"] and not outcome["failed"]
    assert not stop_file(config).exists()
    assert not any(e.get("split") == "validation" for e in events(config, "eval"))

    # The same command again: the search carries on where the log stands.
    fake = rounds(tries(1), nothing)
    session, _ = run_keep_going(search_config(tmp_path))
    assert "This is round 3 of a search" in fake.kickoffs[0]
    assert so_far(session.log).rounds == 5 and so_far(session.log).runs == 3


def test_a_stop_request_left_over_does_not_stop_the_next_search(tmp_path, rounds):
    config = search_config(tmp_path, total_runs=2)
    config.ensure_dirs()
    stop_file(config).write_text("finish\n")
    fake = rounds(tries(2))
    run_keep_going(config)
    assert len(fake.sessions) == 1 and not stop_file(config).exists()


def test_ctrl_c_pauses_unless_the_person_says_finish(tmp_path, rounds, monkeypatch):
    def press(session, stop):
        tries(1)(session, stop)
        stop.press()

    rounds(press)
    # Nobody to ask (not a terminal): the choice that spends nothing.
    session, _ = run_keep_going(search_config(tmp_path, workdir=tmp_path / "a"))
    assert so_far(session.log).state == "paused"

    class Terminal:
        def isatty(self):
            return True

    answers = iter(["maybe", "y"])
    monkeypatch.setattr(keepgoing.sys, "stdin", Terminal())
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    config = search_config(tmp_path, workdir=tmp_path / "b", quiet=False)
    session, _ = run_keep_going(config)
    state = so_far(session.log)
    assert state.state == "finished" and "Ctrl+C" in state.reason

    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    config = search_config(tmp_path, workdir=tmp_path / "c", quiet=False)
    session, _ = run_keep_going(config)
    assert so_far(session.log).state == "paused"


def test_a_full_disk_pauses_the_search_before_the_next_round(tmp_path, rounds, monkeypatch):
    fake = rounds(tries(1))
    usage = type("Usage", (), {"free": 1e9})()
    monkeypatch.setattr(keepgoing.shutil, "disk_usage", lambda path: usage)
    session, outcome = run_keep_going(search_config(tmp_path, min_free_gb=5.0))
    assert fake.sessions == [] and outcome["failed"]
    assert "GB free" in outcome["stop_reason"] and so_far(session.log).state == "paused"
    # 0 switches the check off.
    fake = rounds(tries(1))
    run_keep_going(search_config(tmp_path, min_free_gb=0.0, total_runs=1))
    assert len(fake.sessions) == 1


def test_the_time_limit_finishes_the_search(tmp_path, rounds, monkeypatch):
    clock = {"now": time.time()}
    monkeypatch.setattr(keepgoing.time, "time", lambda: clock["now"])

    def an_hour(session, stop):
        tries(1)(session, stop)
        clock["now"] += 3600

    fake = rounds(an_hour)
    session, outcome = run_keep_going(search_config(tmp_path, max_hours=2.5))
    assert len(fake.sessions) == 3 and "--max-hours" in outcome["stop_reason"]
    assert so_far(session.log).state == "finished"


def test_a_round_cut_off_by_a_crash_is_closed_on_the_next_start(tmp_path, rounds):
    config = search_config(tmp_path)

    class WindowClosed(BaseException):
        """Stands in for the process being killed: nothing in the search catches it."""

    def crash(session, stop):
        tries(1)(session, stop)
        session.budget.record_reported_cost(0.4)
        save_checkpoint(session)
        raise WindowClosed

    rounds(crash)
    with pytest.raises(WindowClosed):
        run_keep_going(config)
    assert so_far(ResearchLog(config.log_path)).open_round is not None

    fake = rounds(nothing)
    session, _ = run_keep_going(search_config(tmp_path))
    state = so_far(session.log)
    # The cut-off round's run and spend are in the totals, and the lock was free.
    # (0.4 from the cut-off round, and a cent for each of the two that followed.)
    assert state.open_round is None and state.runs == 1 and state.usd == pytest.approx(0.42)
    assert "This is round 2" in fake.kickoffs[0]


# --- validation: once, at the end, and never where the researcher can see it ----------
def real_tries(weights):
    def step(session, stop):
        for weight in weights:
            request = TrainRequest(
                strategy_file=write_strategy(session, "look.py", LOOKBACKS),
                model="signal",
                params={"weights": weight},
                hypothesis="long momentum",
            )
            outcome = train(session, request)
            assert outcome.ok, outcome.message
            evaluate_run(session, outcome.record.run_id)
            session.log.append("note", text="handover: nothing yet", run_id=outcome.record.run_id)

    return step


def test_validation_is_scored_once_when_the_search_ends(tmp_path, rounds):
    looks: list[int] = []

    def watched(step):
        def run(session, stop):
            step(session, stop)
            # Nothing has been scored on validation while the search runs.
            looks.append(sum(1 for r in session.log.runs().values() if r.validated))

        return run

    fake = rounds(
        watched(real_tries([{"m24": 1.0}, {"m18": 1.0}])),
        watched(real_tries([{"m9": 1.0}])),
    )
    config = search_config(tmp_path, baseline=True, total_runs=3)
    session, _ = run_keep_going(config)

    assert looks == [0, 0]
    runs = session.log.runs()
    validated = [r for r in runs.values() if r.validated]
    assert validated and so_far(session.log).state == "finished"
    assert [e["kind"] for e in session.log.events()].count("shortlist") == 1
    report = config.report_path.read_text()
    assert "## Shortlist on validation" in report and "Finished" in report

    # What the researcher of a later round is given holds dev results only.
    numbers = [f"{r.metric('sharpe', 'validation'):.3f}" for r in validated]
    later = session.successor()
    folder = write_history(later)
    files = {p.name: p.read_text() for p in folder.iterdir()}
    shown = "\n".join([*files.values(), kickoff_note(later), kickoff_prompt(later)])
    assert all(number not in shown for number in numbers)
    assert "validation" not in (files["tried.md"] + files["every_run.md"]).lower()
    for text in (files["tried.md"], files["every_run.md"]):
        assert all(r.run_id in text for r in runs.values() if not r.baseline)
    assert len(fake.sessions) == 2


def test_searching_on_after_a_finish_says_that_it_is_another_look(tmp_path, rounds, capsys):
    rounds(real_tries([{"m24": 1.0}]))
    run_keep_going(search_config(tmp_path, baseline=True, total_runs=1))
    rounds(real_tries([{"m18": 1.0}]))
    capsys.readouterr()
    run_keep_going(search_config(tmp_path, baseline=True, total_runs=2, quiet=False))
    assert "already scored on validation" in capsys.readouterr().out


# --- the record of earlier rounds ---------------------------------------------------
def test_history_lists_every_try_of_every_round(session):
    log = session.log
    tag = session.data_tag()
    first = start_round(log, "one")
    add_run(first, "r001", 0.2, baseline=True, data_tag=tag)
    add_run(first, "r002", 0.9, validation=1.2345, data_tag=tag)
    add_run(first, "r003", status="failed", error="boom", data_tag=tag)
    first.append("note", text="momentum is tired", run_id="r002", verdict="refuted")
    end_round(log, "one", runs=2)
    second = start_round(log, "two")
    add_run(second, "r004", 0.4, data_tag=tag)
    add_run(second, "r005", 0.7, valid=False, data_tag=tag)
    add_run(second, "r006", 0.3, data_tag="other data")
    second.append("note", text="handover: try volume")

    every = render_every_run(session)
    assert "| r002 | 1 | 0.900 | +0.70 |" in every and "| r004 | 2 | 0.400 | +0.20 |" in every
    assert every.index("| r002 |") < every.index("| r004 |")  # best first
    assert "refuted" in every and "r003" in every and "boom" in every
    assert "r005" in every and "suspected look-ahead" in every
    assert "r006" not in every  # made on other data
    assert "1.2345" not in every and "1.234" not in every

    # The summary page: the count, each strategy file, and the best of the tries.
    tried = render_tried(session)
    assert "2 configuration(s) have a dev result, 1 run(s) failed and 1 were flagged" in tried
    assert "strategies/r002.py: 1 run(s), best r002" in tried
    assert "| r002 | 1 | 0.900 | +0.70 |" in tried and "| r004 | 2 | 0.400 | +0.20 |" in tried
    assert "every_run.md" in tried and "boom" not in tried
    assert "r006" not in tried and "1.234" not in tried

    notes = render_notes(session)
    assert "[round 1 r002, hypothesis refuted]: momentum is tired" in notes
    assert "[round 2]: handover: try volume" in notes

    folder = write_history(session)
    assert sorted(p.name for p in folder.iterdir()) == [
        keepgoing.MARK,
        "every_run.md",
        "notes.md",
        "tried.md",
    ]
    # Written again before the next round, over the earlier copy.
    (folder / "tried.md").write_text("scribbled over")
    assert "r002" in (write_history(session) / "tried.md").read_text()


def test_the_summary_page_stops_growing_and_the_full_list_does_not(session):
    log = session.log
    tag = session.data_tag()
    first = start_round(log, "one")
    add_run(first, "r001", 0.2, baseline=True, data_tag=tag)
    for number in range(2, 302):
        add_run(first, f"r{number:03d}", number / 1000, data_tag=tag)
    end_round(log, "one", runs=300)

    tried, every = render_tried(session), render_every_run(session)
    assert "300 configuration(s) have a dev result" in tried
    # The best thirty and the latest thirty, which here are the same runs.
    rows = [line for line in tried.splitlines() if line.startswith("| r")]
    assert len(rows) == keepgoing.PAGE_BEST + keepgoing.PAGE_LATEST
    assert rows[0].startswith("| r301 |") and rows[keepgoing.PAGE_BEST].startswith("| r301 |")
    assert "| r002 |" not in tried and "(and 240 more files, in every_run.md)" in tried
    assert sum(line.startswith("| r") for line in every.splitlines()) == 300
    assert "| r002 |" in every and "strategies/r002.py: 1 run(s)" in every
    assert len(tried) < 40_000


def test_blends_share_one_line_of_the_summary(session):
    log = session.log
    tag = session.data_tag()
    first = start_round(log, "one")
    add_run(first, "r001", 0.2, baseline=True, data_tag=tag)
    add_run(first, "r002", 0.5, data_tag=tag)
    add_run(first, "r003", 0.6, data_tag=tag)
    for run_id, sharpe in (("r004", 0.7), ("r005", 0.65)):
        add_run(first, run_id, sharpe, model="blend", data_tag=tag)
    tried = render_tried(session)
    assert f"- {keepgoing.BLENDS}: 2 run(s), best r004" in tried
    assert "strategies/r004.py: 1 run(s)" not in tried and "| r005 |" in tried


def test_a_history_folder_of_the_researchers_own_is_moved_aside(session):
    own = session.config.sandbox_dir / HISTORY_FOLDER
    own.mkdir(parents=True)
    (own / "mine.md").write_text("my own notes")
    write_history(session)
    assert (session.config.sandbox_dir / "history_own" / "mine.md").read_text() == "my own notes"
    assert (own / "tried.md").is_file()
    # A session that is not a round clears away what the harness wrote, and only that.
    keepgoing.clear_history(session.config)
    assert not own.exists() and (session.config.sandbox_dir / "history_own").exists()


def test_the_prompt_speaks_of_rounds_only_in_a_search_that_keeps_going(tmp_path):
    plain = Session.create(make_config(tmp_path, workdir=tmp_path / "a"))
    assert "A search that keeps going" not in system_prompt(plain)
    assert "This is round" not in kickoff_prompt(plain)
    going = Session.create(make_config(tmp_path, workdir=tmp_path / "b", keep_going=True))
    assert "# A search that keeps going" in system_prompt(going)
    assert "history/tried.md" in system_prompt(going)
    assert "This is round 1 of a search" in kickoff_prompt(going)
    # A round is told one thing about when validation is scored: at the end of
    # the search, not of its own session.
    assert "When the session ends, the harness takes the best" in system_prompt(plain)
    assert "When the session ends" not in system_prompt(going)
    assert "When the person ends the search, the harness takes the best" in system_prompt(going)


def test_the_report_says_where_the_search_stands(session):
    assert report_lines(session) == []
    start_round(session.log, "a")
    end_round(session.log, "a", runs=4, usd=1.25)
    assert "validation is scored when the search is finished" in report_lines(session)[0]
    assert "1 round(s) so far, 4 training run(s) and about $1.25" in report_lines(session)[0]
    session.log.append("search", event="pause", reason="stopped by the person")
    assert "Paused" in report_lines(session)[0] and "--finish" in report_lines(session)[0]
    session.log.append("search", event="finish", reason="a cap was reached")
    line = report_lines(session)[0]
    assert "Finished" in line and "a cap was reached" in line
    assert line in build_report(session)


# --- a stop and the training run in progress ---------------------------------------
def test_a_stop_refuses_new_training_whatever_asks(session):
    budget = session.budget
    policy = GuardPolicy(session.config.sandbox_dir, session.splits.test_start, budget)
    tool_input = {"strategy_file": "strategies/x.py", "model": "ridge", "hypothesis": "h"}
    assert policy.check("mcp__quant__train_model", tool_input) is None
    budget.stop_requested = True
    assert "being stopped" in budget.training_blocked_reason()
    assert "being stopped" in policy.check("mcp__quant__train_model", tool_input)
    outcome = train(
        session,
        TrainRequest(
            strategy_file=write_strategy(session, "look.py", LOOKBACKS),
            model="signal",
            params={"weights": {"m24": 1.0}},
            hypothesis="h",
        ),
    )
    assert not outcome.ok and "being stopped" in outcome.message
    assert session.log.runs() == {}


def test_the_stop_hook_lets_the_agent_go_once_a_stop_is_requested(session):
    import anyio

    hook = make_stop_hook(session)
    session.budget.stop_requested = True
    assert anyio.run(hook, {}, None, None) == {}


SLOW = (
    LOOKBACKS
    + """

def build_model(params):
    import numpy as np

    class Slow:
        def fit(self, X, y):
            total = 0.0
            for _ in range(3000):
                total += float(np.linalg.norm(np.random.default_rng(0).normal(size=(300, 300))))
            return self

        def predict(self, X):
            return np.zeros(len(X))

    return Slow()
"""
)


def test_an_agent_that_does_not_end_its_turn_when_asked_is_closed(session, monkeypatch):
    import anyio

    monkeypatch.setattr(driver, "STOP_GRACE_S", 0.05)
    monkeypatch.setattr(driver, "STOP_POLL_S", 0.01)

    class Client:
        interrupts = 0

        async def interrupt(self):
            self.interrupts += 1

    class Idle:
        def busy(self):
            return False

    client, closed = Client(), []
    stop = StopRequest()
    stop.press()
    state = {"client": client, "stop": None}
    anyio.run(
        driver._stop_when_asked,
        stop,
        session,
        Idle(),
        state,
        driver.Console(True),
        lambda: closed.append(True),
    )
    assert session.budget.stop_requested and state["stop"].startswith(driver.STOPPED)
    assert client.interrupts == 1 and closed == [True]


def test_a_stop_that_comes_while_the_agent_starts_is_passed_on_when_it_is_there(
    session, monkeypatch
):
    import anyio

    monkeypatch.setattr(driver, "STOP_GRACE_S", 5.0)
    monkeypatch.setattr(driver, "STOP_POLL_S", 0.01)

    class Client:
        interrupts = 0

        async def interrupt(self):
            self.interrupts += 1

    class Idle:
        def busy(self):
            return False

    client = Client()
    stop = StopRequest()
    stop.press()
    state = {"client": None, "stop": None}

    async def scene():
        async with anyio.create_task_group() as group:
            group.start_soon(
                driver._stop_when_asked, stop, session, Idle(), state, driver.Console(True)
            )
            await anyio.sleep(0.1)
            assert client.interrupts == 0  # nobody to tell yet
            state["client"] = client
            await anyio.sleep(0.1)
            group.cancel_scope.cancel()

    anyio.run(scene)
    assert client.interrupts == 1


def test_a_run_that_is_cut_short_fails_cleanly_and_can_be_trained_again(session, monkeypatch):
    request = TrainRequest(
        strategy_file=write_strategy(session, "slow.py", SLOW),
        model="custom",
        hypothesis="takes a while",
    )
    results = []
    worker = threading.Thread(target=lambda: results.append(train(session, request)))
    training.allow_training()
    worker.start()
    try:
        deadline = time.time() + 60
        while not training.training_in_flight() and time.time() < deadline:
            time.sleep(0.05)
        assert training.training_in_flight()
        time.sleep(0.5)
        assert training.stop_training() == 1
        worker.join(timeout=60)
        assert not worker.is_alive() and not training.training_in_flight()
        outcome = results[0]
        assert not outcome.ok and outcome.record.status == "failed"
        assert outcome.record.error == CUT_SHORT

        # Until training is allowed again, nothing starts.
        again = train(session, request)
        assert not again.ok and again.record.error == CUT_SHORT
    finally:
        training.allow_training()
    # The configuration is not held to be tried: it trains from scratch.
    quick = LOOKBACKS + "\n\ndef build_model(params):\n    from sklearn.linear_model import Ridge\n"
    quick += "    return Ridge()\n"
    fine = train(
        session,
        TrainRequest(
            strategy_file=write_strategy(session, "quick.py", quick), model="custom", hypothesis="h"
        ),
    )
    assert fine.ok and not fine.reused, fine.message


def test_a_run_cut_short_in_its_second_part_is_not_kept_as_trained(session, monkeypatch):
    real = training._validation_phase

    def cut(dev_job, source, timeout_s, seed):
        real(dev_job, source, timeout_s, seed)
        return {"ok": False, "error": CUT_SHORT, "duration_s": 0.0, training.CUT_SHORT_KEY: True}

    monkeypatch.setattr(training, "_validation_phase", cut)
    request = TrainRequest(
        strategy_file=write_strategy(session, "look.py", LOOKBACKS),
        model="signal",
        params={"weights": {"m24": 1.0}},
        hypothesis="h",
    )
    outcome = train(session, request)
    assert not outcome.ok and outcome.record.status == "failed"
    assert outcome.record.error == CUT_SHORT
    monkeypatch.setattr(training, "_validation_phase", real)
    again = train(session, request)
    assert again.ok and not again.reused  # not answered from the log as a repeat


def test_training_is_shielded_from_ctrl_c_only_while_a_search_keeps_going(tmp_path, rounds):
    assert training._apart_from_the_console() == {}
    seen = []

    def look(session, stop):
        seen.append(training._apart_from_the_console())
        nothing(session, stop)

    rounds(look)
    run_keep_going(search_config(tmp_path))
    assert seen[0] in ({"start_new_session": True}, {"creationflags": 0x200})
    assert training._apart_from_the_console() == {}


# --- a session of a later round ----------------------------------------------------
def test_a_round_shares_the_loaded_prices_and_nothing_else(session):
    prices = session.prices()
    tag = session.data_tag()
    path = session.prices_file()
    written = path.stat().st_mtime_ns
    config = make_config(session.config.workdir.parent, max_runs=3, budget_usd=0.5)
    later = session.successor(config)
    assert later.session_id != session.session_id and later.log.session == later.session_id
    assert later.budget is not session.budget and later.budget.max_runs == 3
    assert later.prices() is prices and later.data_tag() == tag
    assert later.stop_nudges == 0
    # The copy of the prices on disk is the same panel: it is not written again.
    assert later.prices_file() == path and path.stat().st_mtime_ns == written
    assert later.successor().prices_file() == path and path.stat().st_mtime_ns == written


# --- settings and flags -----------------------------------------------------------
def test_the_settings_file_has_a_section_for_it(tmp_path):
    path = tmp_path / "s.toml"
    path.write_text(
        "[keep_going]\nenabled = true\ntotal_budget_usd = 40\ntotal_runs = 300\n"
        "max_hours = 8.5\nmin_free_gb = 2\n"
    )
    assert load_settings(path) == {
        "keep_going": True,
        "total_budget_usd": 40.0,
        "total_runs": 300,
        "max_hours": 8.5,
        "min_free_gb": 2.0,
    }
    config = config_from(parse_args(["--settings", str(path), "--goal", "g"]))
    assert config.keep_going and config.total_runs == 300
    # A flag wins over the file, also to switch it off.
    config = config_from(
        parse_args(["--settings", str(path), "--goal", "g", "--keep-going", "--total-runs", "9"])
    )
    assert config.keep_going and config.total_runs == 9
    assert not config_from(
        parse_args(["--settings", str(path), "--goal", "g", "--no-keep-going"])
    ).keep_going
    # A cap on the whole search, given to a command that is not one, is a mistake.
    for flags in (["--total-runs", "9"], ["--total-budget", "5"], ["--max-hours", "2"]):
        with pytest.raises(ValueError, match="add --keep-going"):
            config_from(parse_args(["--goal", "g", *flags]))
    # Commands that never run the researcher are not turned into a search by the file.
    assert not config_from(parse_args(["--settings", str(path), "--report-only"])).keep_going


def test_the_flags(tmp_path):
    config = config_from(
        parse_args(["--goal", "g", "--keep-going", "--total-budget", "25", "--max-hours", "6"])
    )
    assert config.keep_going and config.total_budget_usd == 25.0 and config.max_hours == 6.0
    assert not config_from(parse_args(["--goal", "g"])).keep_going

    finish = parse_args(["--finish"])
    assert finish.score_shortlist and not finish.keep_going
    config_from(finish)
    assert finish.audit_shortlist  # the audit follows, since it is on by default
    without = parse_args(["--finish", "--no-audit"])
    config_from(without)
    assert without.score_shortlist and not without.audit_shortlist

    for wrong in (
        ["--stop", "--pause"],
        ["--stop", "--keep-going", "--goal", "g"],
        ["--pause", "--report-only"],
        ["--keep-going", "--goal", "g", "--finish"],
        ["--keep-going", "--goal", "g", "--rerun", "runs/a", "r002"],
        ["--keep-going"],  # a search needs a goal
    ):
        with pytest.raises(SystemExit):
            parse_args(wrong)
    assert parse_args(["--stop"]).signal and parse_args(["--pause"]).signal


def test_stop_and_pause_from_the_command_line(tmp_path, capsys):
    config = make_config(tmp_path)
    workdir = ["--workdir", str(config.workdir)]
    # Nothing runs there: said so, with an exit code a script can see, and nothing is made.
    assert main(["--stop", *workdir]) == 1
    assert "No search is running" in capsys.readouterr().out
    assert not (config.state_dir / keepgoing.LOCK_FILE).exists() and not stop_file(config).exists()
    assert main(["--pause", "--workdir", str(tmp_path / "mistyped")]) == 1
    assert not (tmp_path / "mistyped").exists()
    capsys.readouterr()
    held = SearchLock(config.state_dir / keepgoing.LOCK_FILE)
    assert held.acquire()
    try:
        assert main(["--stop", *workdir]) == 0
        assert "Asked the search" in capsys.readouterr().out
        assert read_stop_file(stop_file(config)) == "finish"
        # A pause after a stop takes the stop back.
        assert main(["--pause", *workdir]) == 0
        assert "Nothing is scored" in capsys.readouterr().out
        assert read_stop_file(stop_file(config)) == "pause"
        # A stop after a pause does not undo the pause.
        assert main(["--stop", *workdir]) == 0
        assert "already been asked to pause" in capsys.readouterr().out
        assert read_stop_file(stop_file(config)) == "pause"
        assert not list(config.workdir.glob("STOP.tmp"))
        # Finishing from outside while the search works is refused.
        assert main(["--finish", "--demo", *workdir]) == 2
        assert "a search is running" in capsys.readouterr().err
    finally:
        held.release()


def test_other_commands_are_refused_in_a_workspace_a_search_is_using(tmp_path, capsys):
    config = make_config(tmp_path, baseline=False)
    held = SearchLock(config.state_dir / keepgoing.LOCK_FILE)
    assert held.acquire()
    try:
        with pytest.raises(ValueError, match="a search is running"):
            driver.run_research(config)
        with pytest.raises(ValueError, match="a search is running"):
            driver.run_rerun(config, tmp_path / "elsewhere", "r002")
        workdir = ["--workdir", str(config.workdir), "--demo"]
        assert main(["--audit-shortlist", *workdir]) == 2
        assert main(["--goal", "g", *workdir]) == 2
        assert capsys.readouterr().err.count("a search is running") == 2
        with pytest.raises(ValueError, match="already running"):
            run_keep_going(search_config(tmp_path))
    finally:
        held.release()
    assert not ResearchLog(config.log_path).events()  # none of them touched the workspace


def test_a_pause_sent_after_a_stop_is_honoured(tmp_path, rounds):
    def stop_then_pause(session, stop):
        real_tries([{"m24": 1.0}])(session, stop)
        request_stop(session.config, finish=True)
        stop.look(now=True)
        assert stop.finish is True
        # The person thinks again while the run in progress is left to finish.
        request_stop(session.config, finish=False)

    rounds(stop_then_pause)
    config = search_config(tmp_path, baseline=True)
    session, _ = run_keep_going(config)
    state = so_far(session.log)
    assert state.state == "paused" and "--pause" in state.reason
    assert not any(r.validated for r in session.log.runs().values())
    assert not stop_file(config).exists()


def test_finish_scores_a_paused_search_and_marks_it_finished(tmp_path, rounds, capsys):
    def then_pause(session, stop):
        real_tries([{"m24": 1.0}])(session, stop)
        stop_file(session.config).write_text("pause\n")
        time.sleep(1.1)

    rounds(then_pause)
    config = search_config(tmp_path, baseline=True)
    session, _ = run_keep_going(config)
    assert so_far(session.log).state == "paused"
    assert not any(r.validated for r in session.log.runs().values())

    capsys.readouterr()
    code = main(
        ["--finish", "--no-audit", "--workdir", str(config.workdir), "--memory-dir",
         str(config.memory_dir)]
    )  # fmt: skip
    assert code == 0, capsys.readouterr().err
    log = ResearchLog(config.log_path)
    assert so_far(log).state == "finished"
    assert any(r.validated for r in log.runs().values())
    assert "Finished" in config.report_path.read_text()


def test_a_plain_session_afterwards_is_not_a_round(tmp_path, rounds, monkeypatch):
    rounds(tries(1))
    config = search_config(tmp_path, total_runs=1)
    run_keep_going(config)
    assert (config.sandbox_dir / HISTORY_FOLDER / "tried.md").is_file()

    async def plain(session, transport=None, console=None, stop=None):
        assert stop is None
        return {"stop_reason": "the agent finished", "failed": False}

    monkeypatch.setattr(driver, "run_session", plain)
    driver.run_research(make_config(tmp_path, baseline=False))
    assert not (config.sandbox_dir / HISTORY_FOLDER).exists()


# --- what a later command takes over from the search -------------------------------
def paused_after(step):
    """A round that does ``step`` and is then paused from outside."""

    def run(session, stop):
        step(session, stop)
        stop_file(session.config).write_text("pause\n")
        time.sleep(1.1)  # the file is looked for once a second

    return run


def test_finish_ranks_and_scores_as_the_search_did(tmp_path, rounds, capsys):
    rounds(paused_after(real_tries([{"m24": 1.0}, {"m18": 1.0}, {"m12": 1.0, "m24": 0.5}])))
    config = search_config(
        tmp_path,
        baseline=True,
        max_runs=3,
        rank_by="cagr",
        shortlist=1,
        memory_dir=tmp_path / "shelf",
    )
    run_keep_going(config)
    assert so_far(ResearchLog(config.log_path)).state == "paused"

    # What the search itself says to type: the workspace and --finish, nothing more.
    capsys.readouterr()
    assert main(["--finish", "--workdir", str(config.workdir)]) == 0
    out = capsys.readouterr().out
    assert "ranked by cagr" in out and "shortlist of 1" in out
    (chosen,) = events(config, "shortlist")
    # One configuration, the best by cagr: not three by sharpe, which are the defaults.
    assert chosen["metric"] == "cagr" and len(chosen["shortlist"]) == 1
    log = ResearchLog(config.log_path)
    assert [r.run_id for r in log.runs().values() if r.validated and not r.baseline] == (
        chosen["shortlist"]
    )
    assert "ranked on dev by cagr" in config.report_path.read_text()
    # The library is the search's own, not the default one, and the audit
    # stays off as the search had it.
    assert f"library: {tmp_path / 'shelf'}," in out and not (tmp_path / "library").exists()
    assert "[auditor]" not in out and "the audit could not be run" not in out

    # A flag that is given still wins, and the difference is said.
    capsys.readouterr()
    assert main(["--report-only", "--rank-by", "sharpe", "--workdir", str(config.workdir)]) == 0
    out = capsys.readouterr().out
    assert "--rank-by here says ranked by sharpe" in out and "had ranked by cagr" in out
    assert "shortlist of 1" in out
    assert "ranked on dev by sharpe" in config.report_path.read_text()


def test_a_workspace_from_before_the_judging_was_recorded_is_finished_as_before(
    tmp_path, rounds, capsys
):
    rounds(paused_after(tries(1)))
    config = search_config(tmp_path, rank_by="cagr", shortlist=1)
    run_keep_going(config)
    # As sessions wrote their start before: the data settings and the book, nothing else.
    since = ("rank_by", "shortlist", "baseline", "audit", "audit_model", "audit_budget_usd")
    lines = []
    for line in config.log_path.read_text().splitlines():
        event = json.loads(line)
        if event["kind"] == "session" and isinstance(event.get("data"), dict):
            for key in (*since, "memory_dir"):
                del event["data"][key]
        lines.append(json.dumps(event))
    config.log_path.write_text("\n".join(lines) + "\n")

    capsys.readouterr()
    assert main(["--report-only", "--workdir", str(config.workdir)]) == 0
    out = capsys.readouterr().out
    # The command's own settings stand, which without flags are the defaults.
    assert "ranked by" not in out and "shortlist of" not in out
    assert "ranked on dev by sharpe" in config.report_path.read_text()


def test_finish_marks_a_search_finished_only_by_a_look_that_was_taken(
    tmp_path, rounds, monkeypatch, capsys
):
    rounds(paused_after(tries(1)))
    config = search_config(tmp_path)
    run_keep_going(config)
    finish = ["--finish", "--workdir", str(config.workdir)]

    def broken(session):
        raise OSError("the scores could not be read")

    # The scoring breaks off: the look was not taken, and the search is not finished.
    real = driver.score_shortlist
    monkeypatch.setattr(driver, "score_shortlist", broken)
    capsys.readouterr()
    assert main(finish) == 0
    assert "not finished by this" in capsys.readouterr().out
    assert so_far(ResearchLog(config.log_path)).state == "paused"
    report = config.report_path.read_text()
    assert "Paused" in report and "The shortlist was scored on validation" not in report

    # The same command again. The one run here has no validation scores stored,
    # so there is nothing to score: the search is finished, and the report says that.
    monkeypatch.setattr(driver, "score_shortlist", real)
    assert main(finish) == 0
    state = so_far(ResearchLog(config.log_path))
    assert state.state == "finished" and state.scored == [] and state.nothing
    report = config.report_path.read_text()
    assert "Nothing was scored on validation then: " + state.nothing in report
    assert "The shortlist was scored on validation then" not in report


def test_a_finish_says_what_the_look_came_to(session):
    start_round(session.log, "a")
    end_round(session.log, "a", runs=1)
    session.log.append("search", event="finish", reason="a cap", scored=["r002"], nothing=None)
    assert "The shortlist was scored on validation then." in report_lines(session)[0]
    start_round(session.log, "b")
    end_round(session.log, "b", runs=1)
    session.log.append(
        "search",
        event="finish",
        reason="a cap",
        scored=[],
        nothing="no configuration beat the baseline on dev",
    )
    line = report_lines(session)[0]
    assert "Nothing was scored on validation then: no configuration beat the baseline" in line
    assert "The shortlist was scored" not in line


def test_finish_closes_a_round_that_was_cut_off(tmp_path, rounds, capsys):
    config = search_config(tmp_path)

    class WindowClosed(BaseException):
        """Stands in for the process being killed: nothing in the search catches it."""

    def crash(session, stop):
        tries(1)(session, stop)
        session.budget.record_reported_cost(0.4)
        save_checkpoint(session)
        raise WindowClosed

    rounds(crash)
    with pytest.raises(WindowClosed):
        run_keep_going(config)
    before = so_far(ResearchLog(config.log_path))
    assert before.open_round is not None and (before.runs, before.usd) == (0, 0.0)

    # Finished without being carried on first: the round's run and spend are counted.
    capsys.readouterr()
    assert main(["--finish", "--workdir", str(config.workdir)]) == 0
    assert "was cut off" in capsys.readouterr().out
    state = so_far(ResearchLog(config.log_path))
    assert state.open_round is None and state.state == "finished"
    assert (state.runs, state.usd) == (1, pytest.approx(0.4))
    assert "1 training run(s) and about $0.40" in config.report_path.read_text()


# --- a search whose dollars run out before a run ------------------------------------
def test_a_round_told_to_finish_for_want_of_dollars_is_not_out_of_ideas(tmp_path, rounds):
    def told_to_finish(session, stop):
        # Reading what was tried took the round's dollars. The training tool
        # refuses and says "finish", and the researcher ends its turn as told.
        session.budget.record_reported_cost(session.config.budget_usd * 0.96)
        assert "Dollar budget nearly exhausted" in session.budget.training_blocked_reason()
        return None  # "the agent finished"

    fake = rounds(tries(1), told_to_finish)
    config = search_config(tmp_path)
    session, outcome = run_keep_going(config)
    # Two such rounds are not "nothing left worth a run": that would end the
    # search and spend its look at validation. They are rounds that could not work.
    assert len(fake.sessions) == 1 + keepgoing.MAX_IDLE_ROUNDS and outcome["failed"]
    state = so_far(session.log)
    assert state.state == "paused" and "raise --budget" in state.reason
    assert "dollars were nearly used before its first training run" in state.reason
    assert not any(e.get("split") == "validation" for e in events(config, "eval"))
    assert events(config, "shortlist") == []


# --- a session that is not a round, beside a search that is not finished --------------
def test_a_plain_session_is_refused_beside_a_paused_search(tmp_path, rounds, monkeypatch, capsys):
    rounds(paused_after(real_tries([{"m24": 1.0}])))
    config = search_config(tmp_path, baseline=True)
    run_keep_going(config)
    written = config.log_path.read_text()

    async def plain(session, transport=None, console=None, stop=None):
        raise AssertionError("the researcher was started beside a paused search")

    monkeypatch.setattr(driver, "run_session", plain)
    # The same command without --keep-going. At its end it would score the
    # shortlist: the search's one look, taken without anybody finishing it.
    with pytest.raises(ValueError, match="not finished") as refused:
        driver.run_research(make_config(tmp_path))
    message = str(refused.value)
    assert "paused" in message and "--keep-going" in message
    assert f"--workdir {config.workdir} --finish" in message
    with pytest.raises(ValueError, match="A rerun there would score"):
        driver.run_rerun(make_config(tmp_path), tmp_path / "elsewhere", "r002")
    flags = ["--goal", "g", "--workdir", str(config.workdir), "--demo", "--book", "long_short"]
    flags += ["--tickers", ",".join(config.tickers), "--start", config.start]
    assert main(flags) == 2
    assert "holds a search that keeps going and is not finished" in capsys.readouterr().err
    # Nothing was scored, and nothing was written.
    assert config.log_path.read_text() == written
    assert not any(r.validated for r in ResearchLog(config.log_path).runs().values())

    # Finished, the workspace takes a plain session again.
    assert main(["--finish", "--workdir", str(config.workdir)]) == 0

    async def quiet(session, transport=None, console=None, stop=None):
        return {"stop_reason": "the agent finished", "failed": False}

    monkeypatch.setattr(driver, "run_session", quiet)
    driver.run_research(make_config(tmp_path))


def test_a_paused_search_on_earlier_data_does_not_stand_in_the_way(tmp_path, rounds, monkeypatch):
    rounds(paused_after(tries(1)))
    run_keep_going(search_config(tmp_path))

    async def quiet(session, transport=None, console=None, stop=None):
        return {"stop_reason": "the agent finished", "failed": False}

    monkeypatch.setattr(driver, "run_session", quiet)
    # Other prices than the rounds were made on: that search can be neither
    # carried on from its runs nor finished, and a new session must be possible.
    other = make_config(tmp_path, baseline=False, start="2014-01-01")
    session, outcome = driver.run_research(other)
    assert not outcome.get("failed")
    state = so_far(session.log)
    assert state.on_other_data(session.data_tag())[0] == state.rounds == 1


def test_finish_goes_by_the_rounds_and_not_by_a_later_session_on_other_data(
    tmp_path, rounds, monkeypatch, capsys
):
    rounds(paused_after(real_tries([{"m24": 1.0}])))
    config = search_config(tmp_path, baseline=True)
    searched, _ = run_keep_going(config)

    async def quiet(session, transport=None, console=None, stop=None):
        session.log.append("session", event="start", data=driver.data_settings(session.config))
        session.log.append("session", event="end", stop_reason="the agent finished")
        return {"stop_reason": "the agent finished", "failed": False}

    monkeypatch.setattr(driver, "run_session", quiet)
    other, _ = driver.run_research(make_config(tmp_path, start="2014-01-01"))
    assert other.data_tag() != searched.data_tag()
    # What that session scored, if anything, is no finish of the search.
    log = ResearchLog(config.log_path)
    assert so_far(log).state == "paused"
    before = {r.run_id for r in log.runs().values() if r.validated}

    capsys.readouterr()
    assert main(["--finish", "--workdir", str(config.workdir)]) == 0
    assert "not finished by this" not in capsys.readouterr().out
    state = so_far(ResearchLog(config.log_path))
    assert state.state == "finished" and state.scored
    runs = ResearchLog(config.log_path).runs()
    newly = {run_id for run_id, r in runs.items() if r.validated} - before
    assert newly and {runs[run_id].data_tag for run_id in newly} == {searched.data_tag()}


def test_rounds_out_of_ideas_count_only_in_a_row(tmp_path, rounds):
    def out_of_dollars(session, stop):
        session.budget.record_reported_cost(session.config.budget_usd * 0.96)

    # Between the two rounds that chose to stop lies one that could not work.
    fake = rounds(tries(1), nothing, out_of_dollars, nothing, nothing)
    session, _ = run_keep_going(search_config(tmp_path))
    assert len(fake.sessions) == 5
    assert so_far(session.log).state == "finished"


def test_a_shortlist_scored_in_part_says_which_run_is_left_and_how_to_try_again(
    tmp_path, rounds, monkeypatch, capsys
):
    from agent import shortlist

    rounds(paused_after(real_tries([{"m24": 1.0}, {"m18": 1.0}])))
    config = search_config(tmp_path, baseline=True)
    session, _ = run_keep_going(config)
    picked = [r.run_id for r in shortlist.pick_shortlist(session)]
    assert len(picked) == 2
    real = shortlist.validate_run

    def in_use(session, run_id):
        if run_id == picked[0]:
            raise OSError("the file is in use")
        return real(session, run_id)

    monkeypatch.setattr(shortlist, "validate_run", in_use)
    capsys.readouterr()
    assert main(["--finish", "--workdir", str(config.workdir)]) == 0
    out = capsys.readouterr().out
    assert f"shortlist scored on validation: {picked[1]} (" in out
    assert f"{picked[0]} could not be scored" in out and "--score-shortlist" in out

    # The command it names scores the one that is left.
    monkeypatch.setattr(shortlist, "validate_run", real)
    assert main(["--score-shortlist", "--workdir", str(config.workdir)]) == 0
    runs = ResearchLog(config.log_path).runs()
    assert all(runs[run_id].validated for run_id in picked)
    looks = [e["run_id"] for e in events(config, "eval") if e.get("split") == "validation"]
    assert sorted(set(looks)) == sorted(looks)


def test_the_report_says_where_a_search_stands_that_did_not_end(session):
    start_round(session.log, "a")
    assert "cut off in the middle of a round" in report_lines(session)[0]
    end_round(session.log, "a", runs=1)
    assert "Between two rounds" in report_lines(session)[0]


def test_a_search_carried_on_after_a_finish_does_not_say_validation_is_untouched(tmp_path, rounds):
    rounds(real_tries([{"m24": 1.0}]))
    session, _ = run_keep_going(search_config(tmp_path, baseline=True, total_runs=1))
    assert any(r.validated and not r.baseline for r in session.log.runs().values())
    assert "The shortlist was scored on validation then." in report_lines(session)[0]

    rounds(paused_after(real_tries([{"m18": 1.0}])))
    session, _ = run_keep_going(search_config(tmp_path, baseline=True))
    line = report_lines(session)[0]
    # The report has a shortlist on validation in it, from the first finish.
    assert "Paused" in line and "1 configuration(s) here were scored on validation" in line
    assert "another look at the same years" in line and "not before" not in line
    assert line in session.config.report_path.read_text()


# --- rounds made on earlier data ------------------------------------------------------
def test_totals_that_include_rounds_on_earlier_data_say_so(session):
    log, tag = session.log, session.data_tag()
    start_round(log, "old", dataset={"tag": "other-prices"})
    end_round(log, "old", runs=4, usd=1.5)
    start_round(log, "new", dataset={"tag": tag})
    end_round(log, "new", runs=2, usd=0.5)
    start_round(log, "unrecorded")  # a start that recorded no data counts as this data
    end_round(log, "unrecorded", runs=1, usd=0.25)
    state = so_far(log)
    # What is counted is as it was: money spent is spent.
    assert (state.rounds, state.runs, state.usd) == (3, 7, 2.25)
    assert state.on_other_data(tag) == (1, 4, 1.5) and state.on_other_data(None) == (0, 0, 0.0)

    line = report_lines(session)[0]
    assert "3 round(s) so far, 7 training run(s) and about $2.25" in line
    assert "1 of the 3 round(s), with 4 training run(s) and about $1.50, were made on" in line
    assert "earlier data" in line and line in build_report(session)

    config = search_config(session.config.workdir.parent, total_runs=7)
    reached = cap_reached(state, config, tag)
    assert "7 of 7, --total-runs" in reached and "were made on earlier data" in reached
    assert "--workdir of its own" in reached
    config = search_config(session.config.workdir.parent, total_budget_usd=2.25)
    assert "were made on earlier data" in cap_reached(state, config, tag)
    assert keepgoing.natural_end(state, config, 0, tag).reason == cap_reached(state, config, tag)
    # Nothing on other data: the reason is the plain one.
    only_new = keepgoing.SearchSoFar(rounds=1, runs=7, usd=3.0, data_of={"new": tag})
    assert "earlier data" not in cap_reached(only_new, config, tag)


# --- the wait for a run in flight, after the conversation is over -----------------------
class StillTraining:
    """Stands in for the session's tools while a training run is in flight."""

    def __init__(self, seconds: float) -> None:
        self.until = time.monotonic() + seconds

    def busy(self) -> bool:
        return time.monotonic() < self.until


def gone_agent(stop=None):
    """An agent's process that dies the moment it is spoken to, as after Ctrl+C on a console."""
    from claude_agent_sdk import ProcessError

    class Gone:
        def __init__(self, options=None, transport=None) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def query(self, prompt) -> None:
            pass

        async def interrupt(self) -> None:
            pass

        async def receive_response(self):
            if stop is not None:
                stop.press()  # Ctrl+C reaches this program and the agent's process alike
            raise ProcessError("Command failed with exit code 130", exit_code=130)
            yield

    return Gone


class Heard(driver.Console):
    def __init__(self) -> None:
        super().__init__(quiet=True)
        self.lines: list[str] = []

    def say(self, text: str) -> None:
        self.lines.append(text)


def test_the_wait_for_a_run_in_flight_is_not_silent(session, monkeypatch):
    import anyio

    monkeypatch.setattr(driver, "STOP_POLL_S", 0.01)
    real = driver.build_server
    monkeypatch.setattr(driver, "build_server", lambda s: (real(s)[0], StillTraining(0.3)))

    # One Ctrl+C. The conversation ends at once, and with it the task that
    # speaks for a stop; the run in flight is left to finish, which can take
    # as long as a training run may. The person must be told what is going on.
    stop = StopRequest()
    monkeypatch.setattr(driver, "ClaudeSDKClient", gone_agent(stop))
    console = Heard()
    outcome = anyio.run(driver.run_session, session, None, console, stop)
    assert outcome["stopped"] and not outcome["failed"]
    said = [line for line in console.lines if "letting the training run in progress" in line]
    assert len(said) == 1 and "Ctrl+C again ends it now" in said[0]
    assert f"{session.config.train_timeout_s} seconds for each of its two parts" in said[0]
    assert sum("stop requested" in line for line in console.lines) == 1

    # The agent's process gone by itself, with a run in flight: said too.
    later = session.successor()
    monkeypatch.setattr(driver, "build_server", lambda s: (real(s)[0], StillTraining(0.3)))
    monkeypatch.setattr(driver, "ClaudeSDKClient", gone_agent())
    console = Heard()
    outcome = anyio.run(driver.run_session, later, None, console, StopRequest())
    assert outcome["failed"]
    assert sum("has ended while a training run was in progress" in x for x in console.lines) == 1


# --- a console that cannot show every character ---------------------------------------
def test_a_console_that_cannot_show_a_character_does_not_stop_the_command(tmp_path, monkeypatch):
    """Output piped or written to a file on Windows is in the console's code page.

    A character outside it used to raise from ``print``, in the middle of a
    session: before its shortlist was scored, and in every round of a search.
    """
    import io
    import sys

    raw = io.BytesIO()
    narrow = io.TextIOWrapper(raw, encoding="cp1252", errors="strict", write_through=True)
    monkeypatch.setattr(sys, "stdout", narrow)
    # Any command: the stream is put right when the program starts.
    assert main(["--stop", "--workdir", str(tmp_path / "nowhere")]) == 1
    driver.Console(quiet=False).say("[agent] Sharpe \u2265 1 \u2192 \u7814\u7a76, as hoped")
    assert b"[agent] Sharpe ? 1 ? ??, as hoped" in raw.getvalue()


def test_every_command_that_prints_puts_its_output_right_first(tmp_path, monkeypatch, capsys):
    import agent.ablation as ablation
    import agent.dashboard as dashboard
    import agent.library as library
    import agent.sanity as sanity
    import data.edgar as edgar

    calls: list[str] = []
    monkeypatch.setattr(edgar, "plain_output", lambda: calls.append("called"))
    nowhere = str(tmp_path / "nowhere")
    # Each with arguments it refuses at once, after the stream was seen to.
    assert dashboard.main([nowhere, "--no-open"]) == 2
    assert sanity.main(["--demo", "--workdir", nowhere, "--models", "no-such-model"]) == 2
    assert ablation.main(["--workdir", nowhere, "--only", "no-such-group"]) == 2
    assert library.main(["--memory-dir", nowhere, "show"]) == 0
    assert main(["--stop", "--workdir", nowhere]) == 1
    assert calls == ["called"] * 5
    capsys.readouterr()

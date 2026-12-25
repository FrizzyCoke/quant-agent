"""Whole searches that keep going, through the real Claude Code binary, against a mock API.

Like test_agent_e2e.py: no API key and no network. The researcher is a small
scripted state machine (keepgoing_driver.py) that trains, scores and notes,
round after round, until the harness stops it. These show that the loop, the
stops and the waits hold with the real agent process, which is where Ctrl+C
and an API failure actually arrive. Set AGENT_SKIP_E2E=1 to skip.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent.training import CUT_SHORT
from agent_tests.test_agent_e2e import PASS_THROUGH, _bundled_cli

HERE = Path(__file__).resolve().parent

pytestmark = pytest.mark.skipif(
    os.environ.get("AGENT_SKIP_E2E") == "1" or _bundled_cli() is None,
    reason="end-to-end tests skipped (AGENT_SKIP_E2E=1 or no bundled Claude Code binary)",
)


def clean_env(tmp_path: Path) -> dict:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {key: os.environ[key] for key in PASS_THROUGH if key in os.environ}
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        ANTHROPIC_API_KEY="sk-ant-mock-not-a-real-key",
        DISABLE_TELEMETRY="1",
        DISABLE_AUTOUPDATER="1",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        NO_PROXY="127.0.0.1,localhost",
    )
    return env


def command(scenario: str, tmp_path: Path, *extra: str) -> list[str]:
    return [sys.executable, str(HERE / "keepgoing_driver.py"), scenario, str(tmp_path / "work"),
            *extra]  # fmt: skip


def summary_of(done) -> dict:
    lines = [line for line in done.stdout.splitlines() if line.startswith("E2E_SUMMARY ")]
    assert done.returncode == 0 and lines, (
        f"driver failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
    )
    return json.loads(lines[-1][len("E2E_SUMMARY ") :])


def run_scenario(scenario: str, tmp_path: Path, *extra: str) -> dict:
    done = subprocess.run(
        command(scenario, tmp_path, *extra),
        env=clean_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=600,
    )
    return summary_of(done)


def validation_evals(summary: dict) -> list:
    return [run_id for run_id, split in summary["evals"] if split == "validation"]


def test_rounds_until_the_cap_then_one_look_at_validation(tmp_path):
    summary = run_scenario("rounds", tmp_path)

    # Two runs a round and a cap of five: three rounds, the last with one run.
    assert summary["rounds"] == 3 and summary["total_runs"] == 5
    assert summary["state"] == "finished" and "--total-runs" in summary["reason"]
    assert summary["session_ends"] == ["the agent finished"] * 3
    assert list(summary["runs"]) == ["r001", "r002", "r003", "r004", "r005", "r006"]
    assert set(summary["runs"].values()) == {"trained"}
    assert [e["event"] for e in summary["search_events"]] == ["start", "finish"]

    # Validation was scored after the last round, and at no time before.
    splits = [split for _, split in summary["evals"]]
    assert splits.index("validation") == 6 and set(splits[:6]) == {"dev"}
    assert validation_evals(summary) and summary["validation_sharpes"]
    # No round was sent anything about validation results. (That a round
    # started after a look is not shown its numbers is tested with the resume.)
    assert "Validation Sharpe" not in summary["seen"]

    # Each round began afresh, was told which round it was and what came before.
    kickoffs = summary["kickoffs"]
    assert len(kickoffs) == 3
    assert "This is round 1 of a search" in kickoffs[0]
    assert "This is round 2 of a search" in kickoffs[1] and "Handover:" in kickoffs[1]
    assert "2 training runs" in kickoffs[1] and "1 training runs" in kickoffs[2]
    assert "strategies/lookbacks.py: 4 run(s)" in kickoffs[2]
    assert "# A search that keeps going" in summary["first_system"]
    assert "| r005 | 2 |" in summary["tried"] and "| r002 | 1 |" in summary["tried"]

    report = summary["report"]
    assert (
        "Search that keeps going (`--keep-going`): 3 round(s) so far, 5 training run(s)" in report
    )
    assert "## Shortlist on validation" in report and "Finished" in report


def test_a_stop_from_another_window_finishes_the_search(tmp_path):
    summary = run_scenario("stopfile", tmp_path)
    # The stop file was written when the third configuration (r004) had trained.
    # The harness looks for it once a second, so one more run may have
    # started by then; it is left to finish. The cap of 12 is never reached.
    assert summary["runs"]["r004"] == "trained" and summary["total_runs"] <= 4
    assert all(status == "trained" for status in summary["runs"].values())
    assert summary["state"] == "finished" and "--stop" in summary["reason"]
    assert summary["session_ends"][-1].startswith("stopped by the person")
    assert validation_evals(summary) and not summary["stop_file_left"]
    assert not summary["outcome"]["failed"]


def test_an_api_failure_is_waited_out_and_the_search_carries_on(tmp_path):
    summary = run_scenario("limit", tmp_path)
    # The second round's first request was answered with HTTP 429.
    assert summary["session_ends"][1] == "an API error ended the session (status 429)"
    waits = [e for e in summary["search_events"] if e["event"] == "wait"]
    assert len(waits) == 1 and waits[0]["why"] == "limit"
    # Then the search went on to its cap as if nothing had happened.
    assert summary["rounds"] == 4 and summary["total_runs"] == 5
    assert summary["state"] == "finished" and not summary["outcome"]["failed"]


def test_a_researcher_with_nothing_to_try_ends_the_search(tmp_path):
    summary = run_scenario("dry", tmp_path)
    assert summary["rounds"] == 2 and summary["total_runs"] == 0
    assert summary["state"] == "finished" and "trained nothing" in summary["reason"]
    assert list(summary["runs"]) == ["r001"] and not validation_evals(summary)


def test_the_same_command_carries_a_search_on(tmp_path):
    first = run_scenario("resume", tmp_path, "2")
    assert first["rounds"] == 1 and first["total_runs"] == 2 and first["state"] == "finished"
    looked = validation_evals(first)
    second = run_scenario("resume", tmp_path, "4")
    assert second["rounds"] == 2 and second["total_runs"] == 4
    assert "This is round 2 of a search" in second["kickoffs"][0]
    assert list(second["runs"]) == ["r001", "r002", "r003", "r004", "r005"]
    # A run that already had its look at validation is not scored there again.
    again = validation_evals(second)
    assert again[: len(looked)] == looked and len(again) == len(set(again))
    # The round that ran after the first look was shown none of its numbers:
    # not in its prompts, not in its tool results, not in the history folder.
    assert first["validation_sharpes"] and second["n_requests"] > 3
    for sharpe in first["validation_sharpes"]:
        assert sharpe not in second["seen"]
        assert sharpe not in second["tried"]
    assert "Validation Sharpe" not in second["seen"]


def press_ctrl_c(tmp_path: Path, presses: int) -> dict:
    """Start a search, wait until a slow run is training, and press Ctrl+C on its group."""
    marker = tmp_path / "marker"
    process = subprocess.Popen(
        command("sigint", tmp_path),
        env=clean_env(tmp_path),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,  # a terminal of its own, as far as signals go
    )
    try:
        deadline = time.time() + 240
        while not marker.exists() and time.time() < deadline and process.poll() is None:
            time.sleep(0.1)
        assert marker.exists(), "the slow run never started"
        time.sleep(1.5)  # let the training process get going
        for _ in range(presses):
            # As a terminal does it: to every process of the group at once,
            # the agent's own process included.
            os.killpg(process.pid, signal.SIGINT)
            time.sleep(0.7)
        stdout, stderr = process.communicate(timeout=300)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
    done = subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)
    return summary_of(done)


@pytest.mark.skipif(os.name == "nt", reason="sends POSIX signals to a process group")
def test_ctrl_c_lets_the_training_run_in_progress_finish(tmp_path):
    summary = press_ctrl_c(tmp_path, presses=1)
    # The run that was training when the key was pressed is whole.
    assert summary["runs"]["r003"] == "trained" and not summary["errors"]
    # Nobody at the keyboard to say finish: paused, and nothing scored on validation.
    assert summary["state"] == "paused" and "Ctrl+C" in summary["reason"]
    assert not validation_evals(summary) and not summary["outcome"]["failed"]
    assert summary["session_ends"] == ["stopped by the person running it (Ctrl+C)"]


@pytest.mark.skipif(os.name == "nt", reason="sends POSIX signals to a process group")
def test_ctrl_c_twice_ends_the_run_and_records_it_as_cut_short(tmp_path):
    summary = press_ctrl_c(tmp_path, presses=2)
    assert summary["runs"]["r003"] == "failed" and summary["errors"] == {"r003": CUT_SHORT}
    assert summary["state"] == "paused" and not validation_evals(summary)

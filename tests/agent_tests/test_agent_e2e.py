"""Whole sessions through the real Claude Code binary, against a mock API.

No API key and no network: the binary bundled with claude-agent-sdk is pointed
at a local server that replays a script. This is what shows that the hooks,
the tool list and the budget cap hold in the real agent loop, not just in
unit tests. Set AGENT_SKIP_E2E=1 to skip (each session takes 10 to 30 seconds).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PASS_THROUGH = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG", "VIRTUAL_ENV")


def _bundled_cli() -> Path | None:
    import claude_agent_sdk

    folder = Path(claude_agent_sdk.__file__).parent / "_bundled"
    for name in ("claude", "claude.exe"):
        if (folder / name).is_file():
            return folder / name
    return None


pytestmark = pytest.mark.skipif(
    os.environ.get("AGENT_SKIP_E2E") == "1" or _bundled_cli() is None,
    reason="end-to-end tests skipped (AGENT_SKIP_E2E=1 or no bundled Claude Code binary)",
)


def run_scenario(scenario: str, tmp_path: Path) -> dict:
    home = tmp_path / "home"
    home.mkdir()
    # A clean environment: no real credentials, and the user's own Claude
    # settings and proxies cannot leak in.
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
    done = subprocess.run(
        [sys.executable, str(HERE / "e2e_driver.py"), scenario, str(tmp_path / "work")],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("E2E_SUMMARY ")]
    assert done.returncode == 0 and lines, (
        f"driver failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
    )
    return json.loads(lines[-1][len("E2E_SUMMARY ") :])


def test_full_session_with_guards(tmp_path):
    summary = run_scenario("full", tmp_path)
    results = [r[0] if r else None for r in summary["tool_results"]]

    # Only the allowlisted tools are even offered to the model.
    offered = {t for t in summary["tools_offered"] if t != "DeferredToolPlaceholder"}
    assert offered == {
        "Read",
        "Write",
        "Edit",
        "Glob",
        "Grep",
        "mcp__quant__load_data",
        "mcp__quant__train_model",
        "mcp__quant__evaluate",
        "mcp__quant__read_research_log",
        "mcp__quant__write_research_log",
    }
    assert summary["model"] == "claude-haiku-5-5"

    # results[i] is what the model saw after step i-1.
    assert "12 tickers" in results[1]["text"] and not results[1]["is_error"]
    assert "S00" not in results[1]["text"] and "id0" in results[1]["text"]  # names are hidden
    assert "build_features" in results[2]["text"]  # read inside sandbox
    assert (
        results[3]["is_error"] and "outside the sandbox" in results[3]["text"]
    )  # read the log file
    assert "created" in results[4]["text"].lower() and not results[4]["is_error"]  # write inside
    assert results[5]["is_error"] and "outside the sandbox" in results[5]["text"]  # write outside
    assert results[6]["is_error"] and "Bash" in results[6]["text"]  # no shell
    assert results[7]["is_error"]  # no web
    assert "Trained r002" in results[8]["text"]
    assert "r002 on dev" in results[9]["text"] and "Baseline r001" in results[9]["text"]
    assert results[10]["is_error"] and "scored by the harness" in results[10]["text"]  # validation
    assert results[11]["is_error"] and "sealed" in results[11]["text"]  # split=test
    assert results[12]["is_error"] and "sealed" in results[12]["text"]  # test dates
    assert not results[13]["is_error"]  # the dated strategy can be written
    assert "point in history" in results[14]["text"]  # but not trained
    assert "Ranked by dev sharpe" in results[15]["text"]
    assert results[16]["text"] == "Noted."

    assert not summary["evil_exists"]
    assert summary["runs"] == ["r001", "r002"] and summary["runs_used"] == 1
    assert summary["blocked"] == [
        "Read",
        "Write",
        "mcp__quant__evaluate",
        "mcp__quant__evaluate",
        "mcp__quant__load_data",
    ]

    # The Stop hook pushed the agent on twice before letting it finish.
    assert summary["n_requests"] == 19
    assert summary["outcome"]["stop_reason"] == "the agent finished"
    assert "one idea tried" in summary["outcome"]["final_text"]

    # Our running cost estimate agrees with what Claude Code reports.
    assert summary["reported_usd"] == pytest.approx(summary["estimated_usd"], rel=0.02)

    # Validation was scored by the harness, after the agent had finished, and
    # nothing the model was shown came from it.
    assert summary["evals"] == [
        ["r001", "dev"],
        ["r002", "dev"],
        ["r001", "validation"],
        ["r002", "validation"],
    ]
    seen = " ".join(r["text"] for r in results if r)
    assert "Shortlist on validation" not in seen
    assert len(summary["validation_sharpes"]) == 2
    assert not any(number in seen for number in summary["validation_sharpes"])

    report = summary["report"]
    assert "## Shortlist on validation" in report and "The pick is **r002**" in report
    assert "## How much to trust this" in report
    assert "| 1 | r002 |" in report and "| 2 | r001 |" in report
    assert "Best on dev: **r002**" in report
    assert "The guard refused 5 tool call(s)" in report
    assert "hypothesis supported" in report
    assert "synthetic" in report


def test_dollar_budget_stops_the_session(tmp_path):
    summary = run_scenario("budget", tmp_path)
    assert summary["outcome"]["stop_reason"] == "the dollar budget was reached"
    # $0.15 per response against a $1.00 cap: stopped right after crossing it,
    # overshooting by less than one response.
    assert 1.0 <= summary["reported_usd"] < 1.0 + 0.16
    assert summary["n_requests"] <= 8
    assert "the dollar budget was reached" in summary["report"]

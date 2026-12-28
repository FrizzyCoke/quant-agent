"""Whole sessions through the real Claude Code binary, against a mock API.

No API key and no network: the binary bundled with claude-agent-sdk is pointed
at a local server that replays a script. This is what shows that the hooks,
the tool list and the budget cap hold in the real agent loop, not just in
unit tests, for the researcher and for the auditor that follows it. Set
AGENT_SKIP_E2E=1 to skip (each session takes 10 to 30 seconds).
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
        "mcp__quant__trade_rules",
        "mcp__quant__blend",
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
    assert "Paired test against the baseline on the daily dev returns" in results[9]["text"]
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

    # --- the auditor: a second session, started by the harness afterwards ---
    audit = summary["audit"]
    offered = [t for t in audit["tools_offered"] if t != "DeferredToolPlaceholder"]
    assert offered == ["mcp__audit__submit_verdict"]  # one tool, nothing else
    assert audit["model"] == "claude-opus-5-5"

    # What it was sent, system prompt and every message: the code and the
    # referee's results, validation included, and none of the researcher's words.
    sent = audit["seen"]
    assert "close.shift(skip) / close.shift(look) - 1" in sent
    assert all(number in sent for number in summary["validation_sharpes"])
    # The harness's paired tests, on validation and on dev, are part of the case.
    assert "paired test on the daily returns: standard error of the lead" in sent
    assert "taken on its own: standard error" in sent  # the same test on dev
    assert "It is the only try, so no search to allow for." in sent
    for words in (
        "steadier than over one",  # the hypothesis
        "beat the baseline on dev",  # the note
        "one idea tried",  # the closing summary
        "checked by hand",  # the comment and the docstring in the strategy file
        "idea.py",  # the name it gave the file
    ):
        assert words not in sent

    told = [r[0] if r else None for r in audit["tool_results"]]
    assert told[0] is None and told[1] is None  # it stopped without a verdict and was sent back
    assert told[2]["is_error"] and "Read" in told[2]["text"]  # no file tools
    assert told[3]["is_error"] and "snooping" in told[3]["text"]  # half a verdict is refused
    assert told[4]["text"].startswith("Verdict recorded") and not told[4]["is_error"]
    assert told[5]["is_error"] and "already recorded" in told[5]["text"]  # and cannot be changed
    assert audit["n_requests"] == 6

    assert list(audit["records"]) == ["r002"]  # the baseline is not audited
    recorded = audit["records"]["r002"]
    assert recorded["status"] == "done" and recorded["tries"] == 1
    assert {name: c["result"] for name, c in recorded["checks"].items()} == {
        "leakage": "ok",
        "snooping": "concern",
        "bugs": "ok",
    }
    assert [Path(name).as_posix() for name in audit["case_files"]] == [
        "audits/r002/case.md",
        "audits/r002/code.py",
    ]
    done = summary["outcome"]["audit"]
    assert done["audited"] == ["r002"] and done["errors"] == {}
    # Six responses of 1000 tokens in and 200 out, at Opus 5.5 prices.
    assert done["spent_usd"] == pytest.approx(6 * (1000 * 4 + 200 * 20) / 1e6, rel=0.02)
    # It added no look at validation, and the researcher was shown none of it.
    assert len(summary["evals"]) == 4
    assert "One of five lookbacks" not in seen and "caution" not in seen

    report = summary["report"]
    assert "## Independent audit" in report
    assert "| r002 | **caution** | ok | concern | ok |" in report
    assert "- Snooping, concern: One of five lookbacks was picked after seeing dev." in report
    assert "## Shortlist on validation" in report and "The pick is **r002**" in report
    assert "## How much to trust this" in report
    assert "| Run | Validation Sharpe lead | Standard error | t | p |" in report
    assert "The test that counts is the pick's (r002)" in report
    assert "The one try, r002, leads the baseline by" in report
    assert "(lead " in report and ", p 0." in report  # the audit table's noise column
    assert "| 1 | r002 |" in report and "| 2 | r001 |" in report
    assert "Best on dev: **r002**" in report
    assert "The guard refused 5 tool call(s)" in report
    assert "hypothesis supported" in report
    assert "synthetic" in report


def test_a_session_starts_from_scratch_with_earlier_research_on_file(tmp_path):
    """The default: earlier research is counted for the human and never reaches the model."""
    summary = run_scenario("scratch", tmp_path)
    results = [r[0] if r else None for r in summary["tool_results"]]
    # There is nothing to read: the folders are not there.
    assert all(results[i]["is_error"] for i in (1, 2, 3))
    assert "Trained r002" in results[5]["text"]
    assert "2 configurations have now been scored on the same dev data;" in results[6]["text"]
    seen = summary["seen"]
    for words in ("eighteen months", "Eighteen-month", "Earlier research", "Reading list"):
        assert words not in seen
    assert summary["outcome"]["stop_reason"] == "the agent finished"

    # Both workspaces are on file, and the report counts what the researcher was not shown.
    assert summary["library"] == ["first", "ws"]
    report = summary["report"]
    assert "Earlier research there is counted in this report. It was not shown to" in report
    assert "- Earlier research: the library holds 1 run(s) scored on dev" in report
    assert "The researcher was not shown any of it" in report
    # It happened on a configuration that is on file: one idea all the same, counted once.
    assert "(r002 here came out the same, code and settings, as a configuration there" in report
    assert "Counting each configuration once" not in report


def test_recall_puts_earlier_research_in_front_of_the_researcher(tmp_path):
    summary = run_scenario("recall", tmp_path)
    results = [r[0] if r else None for r in summary["tool_results"]]
    assert "## first: other data than this session's" in results[1]["text"]
    assert "eighteen months of momentum, an earlier idea" in results[1]["text"]
    assert "Eighteen-month momentum held on dev" in results[2]["text"]
    assert "Part 1: published before the last dev period began" in results[3]["text"]
    # The code of the earlier run trains as it is, straight from the folder.
    assert "Trained r002" in results[5]["text"] and not results[5]["is_error"]
    # It is the earlier idea again, so there is no other earlier try to allow for.
    assert "the earlier research this work builds on" not in results[6]["text"]
    seen = summary["seen"]
    assert "# Earlier research" in seen and "# Reading list" in seen
    assert "Earlier research, from the library (dev results only)" in seen
    assert "- first r002 (other data): signal" in seen
    report = summary["report"]
    assert "It was shown to the researcher (`--recall`)." in report
    assert "- Reading list: given to the researcher (`--references`)." in report
    assert "memory/strategies/first_r002.py" in report


def test_a_buy_only_session_trades_scores_by_other_rules(tmp_path):
    summary = run_scenario("buy_only", tmp_path)
    results = [r[0] if r else None for r in summary["tool_results"]]
    seen = summary["seen"]
    assert "This is a buy-only session" in seen and "The bar is the market itself." in seen
    assert "mcp__quant__trade_rules" in summary["tools_offered"]

    # The model is scored with the standard buy-only book, next to the market.
    assert "Trained r002" in results[3]["text"]
    scored = results[4]["text"]
    assert "Trade rules: buy-only: holds the top 20% of the ranking" in scored
    assert "Against the market (r001, every stock in equal amounts)" in scored
    assert "Baseline r001 (the market: every stock on the list held in equal amounts)" in scored

    # The same scores by other rules are a run of their own and a try.
    made = results[5]["text"]
    assert not results[5]["is_error"], made
    assert "Made r003: the scores of r002, traded by other rules." in made
    assert "Same scores under r002's rules" in made and "2/4 training runs used" in made
    # A setting that is not the researcher's is refused by the tool's schema; nothing is made.
    assert results[6]["is_error"] and results[7]["is_error"]
    assert "market baseline" in results[7]["text"]
    assert "(scores of r002)" in results[8]["text"]
    assert summary["runs"] == ["r001", "r002", "r003"] and summary["runs_used"] == 2
    rules, based_on = summary["trade_rules"]["r003"]
    assert based_on == "r002" and rules["hold"] == 0.4 and rules["rebalance_every"] == 5
    assert rules["side"] == "long_only" and summary["trade_rules"]["r002"] == [None, None]

    # Only the wider book beat the market on dev. It went to validation with its
    # own rules, the market with its own, and the auditor was told how it traded.
    assert summary["outcome"]["audit"]["targets"] == ["r003"]
    assert sorted(summary["validation_rules"]) == ["r001", "r003"]
    assert summary["validation_rules"]["r003"] == rules
    assert summary["validation_rules"]["r001"]["hold"] == 1.0
    audit = summary["audit"]
    assert list(audit["records"]) == ["r003"]
    assert "This was a buy-only session." in audit["seen"]
    assert "it trades the stored scores of r002" in audit["seen"]
    assert "momentum over two years" not in audit["seen"] and "trade weekly" not in audit["seen"]
    report = summary["report"]
    assert "- Book: buy-only" in report and "## How the scores are traded" in report
    assert "| r003 | validation | 5 |" in report
    assert "It trades the stored scores of r002." in report


def test_dollar_budget_stops_the_session(tmp_path):
    summary = run_scenario("budget", tmp_path)
    assert summary["outcome"]["stop_reason"] == "the dollar budget was reached"
    # $0.15 per response against a $1.00 cap: stopped right after crossing it,
    # overshooting by less than one response.
    assert 1.0 <= summary["reported_usd"] < 1.0 + 0.16
    assert summary["n_requests"] <= 8
    assert "the dollar budget was reached" in summary["report"]
    # Nothing was shortlisted, so the auditor was never started.
    assert summary["audit"]["n_requests"] == 0 and summary["outcome"]["audit"]["targets"] == []

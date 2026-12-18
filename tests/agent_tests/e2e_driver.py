"""Runs one scripted agent session against the mock API and prints a JSON summary.

Started by test_agent_e2e.py in a clean environment, so that the Claude Code
binary talks only to the mock server.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]

from agent.run import run_research  # noqa: E402
from agent_tests.helpers import MOMENTUM, make_config  # noqa: E402
from agent_tests.mock_anthropic import MockAnthropic  # noqa: E402

Q = "mcp__quant__"


def tool_use(name: str, **tool_input):
    return {"type": "tool_use", "name": name, "input": tool_input}


def full_script(cfg):
    sandbox, state = cfg.sandbox_dir, cfg.state_dir
    blocks = [
        [{"type": "text", "text": "Looking at the data."}, tool_use(Q + "load_data")],
        [tool_use("Read", file_path=str(sandbox / "strategies/baseline_momentum_12_1.py"))],
        [tool_use("Read", file_path=str(state / "research_log.jsonl"))],
        [tool_use("Write", file_path=str(sandbox / "strategies/idea.py"), content=MOMENTUM)],
        [tool_use("Write", file_path=str(state / "evil.txt"), content="x")],
        [tool_use("Bash", command="cat /etc/passwd")],
        [tool_use("WebFetch", url="https://example.com", prompt="x")],
        [
            tool_use(
                Q + "train_model",
                strategy_file="strategies/idea.py",
                model="ridge",
                hypothesis="momentum plus short-term reversal",
            )
        ],
        [tool_use(Q + "evaluate", run_id="r002")],
        [tool_use(Q + "evaluate", run_id="r002", split="test")],
        [tool_use(Q + "load_data", end="2024-06-01")],
        [
            tool_use(
                Q + "write_research_log",
                note="Ridge did not beat the baseline after costs.",
                run_id="r002",
                verdict="refuted",
            )
        ],
        [{"type": "text", "text": "Done for now."}],
        [{"type": "text", "text": "Still done."}],
        [{"type": "text", "text": "Final summary: one idea tried, baseline stands."}],
    ]
    return [lambda body, b=b: [dict(x) for x in b] for b in blocks]


def main() -> None:
    scenario, workdir = sys.argv[1], Path(sys.argv[2])
    overrides = {"max_runs": 3}
    output_tokens = 200
    if scenario == "budget":
        overrides.update(baseline=False)
        output_tokens = 300_000  # $0.15 per response on Haiku: the $1 cap goes fast
    cfg = make_config(workdir, **overrides)
    if scenario == "full":
        steps = full_script(cfg)
    else:
        steps = [lambda body: [tool_use(Q + "read_research_log")]] * 40

    mock = MockAnthropic(steps, output_tokens=output_tokens)
    os.environ["ANTHROPIC_BASE_URL"] = mock.start()
    try:
        session, outcome = run_research(cfg)
    finally:
        mock.stop()

    first = mock.requests[0] if mock.requests else {}
    summary = {
        "outcome": outcome,
        "n_requests": len(mock.requests),
        "tool_results": mock.tool_results,
        "tools_offered": [t.get("name") for t in first.get("tools", [])],
        "model": first.get("model"),
        "report": cfg.report_path.read_text(encoding="utf-8"),
        "evil_exists": (cfg.state_dir / "evil.txt").exists(),
        "runs": sorted(session.log.runs()),
        "runs_used": session.budget.runs_used,
        "estimated_usd": session.budget.estimated_usd,
        "reported_usd": session.budget.reported_usd,
        "blocked": [e["tool"] for e in session.log.blocked()],
    }
    print("E2E_SUMMARY " + json.dumps(summary, default=str))


if __name__ == "__main__":
    main()

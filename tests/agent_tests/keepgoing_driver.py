"""Runs one scripted search that keeps going against the mock API and prints a JSON summary.

Started by test_agent_keepgoing_e2e.py in a clean environment, like
e2e_driver.py. The researcher here is a small state machine instead of a
fixed script, because a search has as many rounds as its limits allow: every
round it trains one new configuration after another, scores each and notes a
verdict, until the harness refuses more training.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]

import agent.keepgoing as keepgoing  # noqa: E402
from agent.keepgoing import so_far  # noqa: E402
from agent.run import run_research  # noqa: E402
from agent_tests.helpers import LOOKBACKS, make_config  # noqa: E402
from agent_tests.mock_anthropic import MockAnthropic, last_tool_results  # noqa: E402

Q = "mcp__quant__"
STRATEGY = "strategies/lookbacks.py"
HANDOVER = "Handover: long lookbacks lead, short ones do not. Next: skip-month variants."


def tool_use(name: str, **tool_input):
    return {"type": "tool_use", "name": name, "input": tool_input}


class Researcher:
    """Answers each request from what the last tool result said."""

    def __init__(self, cfg, scenario: str, marker: Path) -> None:
        self.cfg = cfg
        self.scenario = scenario
        self.marker = marker
        self.trained = 0  # configurations asked for, over all rounds
        self.kickoffs: list[str] = []
        self.failed_once = False
        self.handed_over = False

    def _train(self) -> list[dict]:
        self.trained += 1
        model, params = "signal", {"weights": {"m24": 1.0, "m18": self.trained / 10}}
        if self.scenario == "sigint" and self.trained == 2:
            # A run that takes a few seconds, so that the stop arrives while it trains.
            model, params = "mlp", {"hidden_layer_sizes": [64, 64], "max_iter": 60}
            self.marker.write_text("training", encoding="utf-8")
        return [
            tool_use(
                Q + "train_model",
                strategy_file=STRATEGY,
                model=model,
                params=params,
                hypothesis=f"variation {self.trained} of long momentum",
            )
        ]

    def __call__(self, body: dict) -> list[dict]:
        messages = body.get("messages", [])
        results = last_tool_results(body)
        if not any(message.get("role") == "assistant" for message in messages):
            # The first request of a round: nothing has been answered yet.
            self.kickoffs.append(json.dumps(messages[0].get("content"), default=str))
            self.handed_over = False
            if self.scenario == "limit" and len(self.kickoffs) == 2 and not self.failed_once:
                self.failed_once = True
                return [{"type": "http_error", "status": 429, "kind": "rate_limit_error"}]
            if self.scenario == "dry":
                return [{"type": "text", "text": "Nothing is left worth a run."}]
            return [tool_use("Read", file_path=str(self.cfg.sandbox_dir / "history/tried.md"))]
        text = results[0]["text"] if results else ""
        if not results:
            return [{"type": "text", "text": "Round done."}]
        if self.handed_over:
            return [{"type": "text", "text": "Round done."}]
        if "No more training is possible" in text:
            self.handed_over = True
            return [tool_use(Q + "write_research_log", note=HANDOVER)]
        trained = re.search(r"Trained (r\d+)", text)
        if trained and self.scenario == "stopfile" and trained.group(1) == "r004":
            # Somebody runs `python -m agent.run --stop` in another window,
            # just after the third configuration (the first of round 2) has trained.
            (self.cfg.workdir / "STOP").write_text("finish\n", encoding="utf-8")
        if trained:
            return [tool_use(Q + "evaluate", run_id=trained.group(1))]
        scored = re.match(r"(r\d+) on dev", text)
        if scored:
            return [
                tool_use(
                    Q + "write_research_log",
                    note=f"{scored.group(1)}: nothing new.",
                    run_id=scored.group(1),
                    verdict="inconclusive",
                )
            ]
        return self._train()


def main() -> None:
    scenario, workdir = sys.argv[1], Path(sys.argv[2])
    marker = workdir.parent / "marker"
    overrides: dict = {"keep_going": True, "max_runs": 2, "audit": False, "start": "2010-01-01"}
    if scenario in ("rounds", "limit"):
        overrides.update(total_runs=5)
    if scenario == "stopfile":
        # Far beyond where the stop arrives: only so that a stop that is missed ends the test.
        overrides.update(total_runs=12)
    if scenario == "resume":
        overrides.update(total_runs=int(sys.argv[3]))
    if scenario == "limit":
        # Wait a moment, not five minutes, after the failed round.
        keepgoing.LIMIT_WAITS_MIN = (0.02,) * 8
        keepgoing.TRANSIENT_WAITS_MIN = (0.02,) * 8
    cfg = make_config(workdir, **overrides)
    (cfg.sandbox_dir / "strategies").mkdir(parents=True, exist_ok=True)
    (cfg.sandbox_dir / STRATEGY).write_text(LOOKBACKS, encoding="utf-8")

    researcher = Researcher(cfg, scenario, marker)
    mock = MockAnthropic([researcher] * 2000)
    os.environ["ANTHROPIC_BASE_URL"] = mock.start()
    started = time.monotonic()
    try:
        session, outcome = run_research(cfg)
    finally:
        mock.stop()

    events = session.log.events()
    state = so_far(session.log)
    runs = session.log.runs()
    summary = {
        "outcome": outcome,
        "seconds": round(time.monotonic() - started, 1),
        "rounds": state.rounds,
        "state": state.state,
        "reason": state.reason,
        "total_runs": state.runs,
        "usd": state.usd,
        "runs": {run_id: record.status for run_id, record in runs.items()},
        "errors": {run_id: record.error for run_id, record in runs.items() if record.error},
        "evals": [(e["run_id"], e.get("split")) for e in events if e["kind"] == "eval"],
        "search_events": [
            {k: v for k, v in e.items() if k not in ("ts", "session")}
            for e in events
            if e["kind"] == "search"
        ],
        "session_ends": [
            e.get("stop_reason")
            for e in events
            if e["kind"] == "session" and e.get("event") == "end"
        ],
        "kickoffs": researcher.kickoffs,
        "n_requests": len(mock.requests),
        "first_system": json.dumps(mock.requests[0].get("system"), default=str)
        if mock.requests
        else "",
        # Everything the researcher was ever sent: system prompt and messages.
        "seen": json.dumps(
            [[r.get("system"), r.get("messages")] for r in mock.requests], default=str
        ),
        "validation_sharpes": [
            f"{r.validation['sharpe']:.3f}" for r in runs.values() if r.validated
        ],
        "report": cfg.report_path.read_text(encoding="utf-8"),
        "history": sorted(p.name for p in (cfg.sandbox_dir / "history").glob("*")),
        "tried": (cfg.sandbox_dir / "history" / "tried.md").read_text(encoding="utf-8")
        if (cfg.sandbox_dir / "history" / "tried.md").is_file()
        else "",
        "stop_file_left": (cfg.workdir / "STOP").exists(),
    }
    print("E2E_SUMMARY " + json.dumps(summary, default=str))


if __name__ == "__main__":
    main()

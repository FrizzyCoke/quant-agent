"""Command line entry point.

    python -m agent.run --goal "beat 12-1 momentum on validation" --budget 2

Starts one unattended research session and writes a ranked report at the end,
whether the session finished, ran out of budget, or failed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import anyio
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ClaudeSDKError,
    HookMatcher,
    ResultMessage,
    StreamEvent,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from .config import (
    ALLOWED_TOOLS,
    DEFAULT_MODEL,
    FILE_TOOLS,
    MAX_HORIZON,
    MCP_SERVER,
    RANK_METRICS,
    AgentConfig,
)
from .hooks import GuardPolicy, make_pre_tool_use_hook, make_stop_hook
from .interfaces import BackendError
from .prompts import kickoff_prompt, system_prompt
from .report import write_report
from .session import Session
from .tools import build_server
from .training import ensure_baseline

# Built-in tools that must never be available, even if a default changes.
NEVER_TOOLS = [
    "Bash",
    "BashOutput",
    "KillShell",
    "WebFetch",
    "WebSearch",
    "Task",
    "Agent",
    "NotebookEdit",
    "Skill",
]

STOP_REASONS = {
    "success": "the agent finished",
    "error_max_turns": "the turn limit was reached",
    "error_max_budget_usd": "the dollar budget was reached",
    "error_during_execution": "an error interrupted the session",
}


def build_options(session: Session, server: Any) -> ClaudeAgentOptions:
    """Everything that defines what the agent can and cannot do."""
    cfg = session.config
    policy = GuardPolicy(cfg.sandbox_dir, session.splits.test_start, session.budget)
    return ClaudeAgentOptions(
        model=cfg.model,
        system_prompt=system_prompt(session),
        # Only these built-in tools exist; no shell, no web, no sub-agents.
        tools=list(FILE_TOOLS),
        disallowed_tools=list(NEVER_TOOLS),
        mcp_servers={MCP_SERVER: server},
        strict_mcp_config=True,
        allowed_tools=list(ALLOWED_TOOLS),
        # Nothing is ever asked of a human: a call is pre-approved or refused.
        permission_mode="dontAsk",
        # Ignore the user's own Claude Code settings, CLAUDE.md files and hooks.
        setting_sources=[],
        cwd=str(cfg.sandbox_dir),
        max_turns=cfg.max_turns,
        max_budget_usd=cfg.budget_usd,
        hooks={
            "PreToolUse": [
                HookMatcher(
                    matcher=None,
                    hooks=[make_pre_tool_use_hook(policy, session.log)],
                    on_failure="block",
                )
            ],
            "Stop": [HookMatcher(matcher=None, hooks=[make_stop_hook(session)])],
        },
        # Raw API stream events carry the final token counts used for budgeting.
        include_partial_messages=True,
        # Give a training call time to finish before Claude Code gives up on it.
        env={"MCP_TOOL_TIMEOUT": str((cfg.train_timeout_s + 120) * 1000)},
    )


def _short(text: Any, limit: int = 200) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _tool_result_text(block: ToolResultBlock) -> str:
    content = block.content
    if isinstance(content, list):
        content = " ".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    return str(content or "")


class Console:
    """Progress lines for a human watching the terminal."""

    def __init__(self, quiet: bool) -> None:
        self.quiet = quiet

    def say(self, text: str) -> None:
        if not self.quiet:
            print(text, flush=True)

    def show(self, message: Any, session: Session) -> None:
        if self.quiet:
            return
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock) and block.text.strip():
                    self.say(f"\n[agent] {block.text.strip()}")
                elif isinstance(block, ToolUseBlock):
                    name = block.name.replace(f"mcp__{MCP_SERVER}__", "")
                    self.say(f"  -> {name} {_short(block.input, 160)}")
        elif isinstance(message, UserMessage) and isinstance(message.content, list):
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    mark = "!!" if block.is_error else "<-"
                    self.say(f"  {mark} {_short(_tool_result_text(block))}")
                    self.say(f"     ({session.budget.status_line()})")


async def run_session(
    session: Session, transport: Any = None, console: Console | None = None
) -> dict[str, Any]:
    """Run the agent loop to its end. Returns how it ended and its closing text."""
    console = console or Console(session.config.quiet)
    budget = session.budget
    server, _ = build_server(session)
    options = build_options(session, server)
    outcome: dict[str, Any] = {
        "stop_reason": None,
        "final_text": None,
        "error": None,
        "failed": False,
    }
    interrupted = False

    session.log.append(
        "session",
        event="start",
        goal=session.config.goal,
        model=session.config.model,
        max_runs=budget.max_runs,
        budget_usd=budget.max_usd,
    )
    try:
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            await client.query(kickoff_prompt(session))
            async for message in client.receive_response():
                console.show(message, session)
                if isinstance(message, StreamEvent):
                    budget.record_stream_event(message.event)
                elif isinstance(message, AssistantMessage):
                    budget.record_usage(message.message_id, message.model, message.usage)
                elif isinstance(message, ResultMessage):
                    budget.record_reported_cost(message.total_cost_usd)
                    reason = STOP_REASONS.get(message.subtype, message.subtype)
                    if interrupted:
                        reason = "the dollar budget was reached"
                    elif message.is_error and message.subtype == "success":
                        reason = (
                            f"an API error ended the session (status {message.api_error_status})"
                        )
                        outcome["failed"] = True
                    elif message.subtype not in (
                        "success",
                        "error_max_turns",
                        "error_max_budget_usd",
                    ):
                        outcome["failed"] = True
                    outcome["stop_reason"] = reason
                    if message.subtype == "success" and not message.is_error:
                        outcome["final_text"] = message.result
                    continue
                if budget.dollars_exhausted and not interrupted:
                    # Our own count says the money is gone: stop now rather
                    # than wait for Claude Code's cap to notice.
                    interrupted = True
                    console.say("\n[harness] dollar budget reached, stopping the agent")
                    await client.interrupt()
    except ClaudeSDKError as exc:
        # The CLI exits non-zero after an error result (budget, turn limit,
        # API failure). What it reported is already in the outcome.
        outcome["error"] = f"{type(exc).__name__}: {exc}"
        if outcome["stop_reason"] is None:
            outcome["stop_reason"] = f"the session failed: {_short(exc, 300)}"
            outcome["failed"] = True
    finally:
        session.log.append(
            "session",
            event="end",
            stop_reason=outcome["stop_reason"],
            runs_used=budget.runs_used,
            estimated_usd=round(budget.estimated_usd, 6),
            reported_usd=budget.reported_usd,
        )
    return outcome


def run_research(config: AgentConfig, transport: Any = None) -> tuple[Session, dict[str, Any]]:
    """Whole workflow: baseline, agent loop, report. Blocking."""
    console = Console(config.quiet)
    session = Session.create(config)
    session.prices()  # fail here, with a clear message, if there is no price cache
    console.say(f"[harness] data: {session.backend.name}")
    console.say(f"[harness] splits: {session.splits.describe()}")
    console.say(f"[harness] workspace: {config.workdir}")

    outcome: dict[str, Any] = {}
    try:
        if config.baseline:
            console.say("[harness] training the 12-1 momentum baseline (not counted in the budget)")
            record = ensure_baseline(session)
            if record is not None and record.evaluated:
                console.say(
                    f"[harness] baseline {record.run_id}: sharpe {record.metric('sharpe')}, "
                    f"ic {record.metric('ic')}"
                )
            else:
                console.say("[harness] the baseline could not be trained; see the report")
        outcome = anyio.run(run_session, session, transport, console)
    except KeyboardInterrupt:
        outcome = {"stop_reason": "interrupted from the keyboard"}
        console.say("\n[harness] interrupted, writing the report")
    finally:
        write_report(session, outcome)
        console.say(f"\n[harness] {session.budget.status_line()}")
        console.say(f"[harness] ended: {outcome.get('stop_reason') or 'before the agent started'}")
        console.say(f"[harness] report: {config.report_path}")
    return session, outcome


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m agent.run",
        description="Run an unattended LLM research session and write a ranked report.",
    )
    parser.add_argument("--goal", help="What the agent should try to achieve, in plain words.")
    parser.add_argument(
        "--budget",
        type=float,
        default=2.0,
        help="Hard cap on model spend in US dollars (default 2).",
    )
    parser.add_argument(
        "--max-runs", type=int, default=20, help="Hard cap on training runs (default 20)."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Claude model for the researcher (default {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("agent_workspace"),
        help="Where the sandbox, research log and report live.",
    )
    parser.add_argument(
        "--rank-by",
        choices=RANK_METRICS,
        default="sharpe",
        help="Validation metric used to rank configurations.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=MAX_HORIZON,
        help=f"Default label horizon in trading days, 1 to {MAX_HORIZON}.",
    )
    parser.add_argument(
        "--max-turns", type=int, default=200, help="Safety cap on agent turns (default 200)."
    )
    parser.add_argument(
        "--train-timeout",
        type=int,
        default=300,
        help="Seconds allowed per training run (default 300).",
    )
    parser.add_argument("--tickers", help="Comma-separated tickers. Default: all the loader has.")
    parser.add_argument("--start", help="First date to load, YYYY-MM-DD. Default: all history.")
    parser.add_argument(
        "--no-baseline", action="store_true", help="Skip training the 12-1 momentum baseline first."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use simulated prices instead of the downloaded price cache. "
        "The loader and the referee are the real ones.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rewrite the report from the existing research log and exit.",
    )
    parser.add_argument("--quiet", action="store_true", help="Print nothing but errors.")
    args = parser.parse_args(argv)
    if not args.goal and not args.report_only:
        parser.error("--goal is required (unless --report-only)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = AgentConfig(
            goal=args.goal or "(report only)",
            workdir=args.workdir,
            model=args.model,
            budget_usd=args.budget,
            max_runs=args.max_runs,
            max_turns=args.max_turns,
            horizon=args.horizon,
            rank_by=args.rank_by,
            train_timeout_s=args.train_timeout,
            tickers=[t.strip() for t in args.tickers.split(",") if t.strip()]
            if args.tickers
            else None,
            start=args.start,
            baseline=not args.no_baseline,
            demo=args.demo,
            quiet=args.quiet,
        )
        if args.report_only:
            session = Session.create(config)
            write_report(session, {"stop_reason": "report rebuilt from the log; no agent was run"})
            print(f"report: {config.report_path}")
            return 0
        _, outcome = run_research(config)
    except FileNotFoundError as exc:
        print(
            f"error: {exc}\nThe agent needs the price cache. Download it as the message says, "
            "or pass --demo to try the agent on simulated prices.",
            file=sys.stderr,
        )
        return 2
    except (BackendError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    # A budget or turn limit is a normal ending. A session that could not run
    # (bad key, API failure, crash) is not.
    return 1 if outcome.get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())

"""Command line entry point.

    python -m agent.run --goal "beat 12-1 momentum after costs" --budget 2

Starts one unattended research session. When it ends, whether it finished or
ran out of budget, the harness scores the shortlist on validation, has the
auditor review it, and writes the report. A session that failed gets its
report but no look at validation and no audit.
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

from .audit import overall_verdict, validation_noise
from .auditor import audit_shortlist, describe
from .config import (
    ALLOWED_TOOLS,
    DEFAULT_AUDIT_BUDGET_USD,
    DEFAULT_AUDIT_MODEL,
    DEFAULT_MODEL,
    DEFAULT_SHORTLIST,
    DEFAULT_UNIVERSE,
    FILE_TOOLS,
    MAX_HORIZON,
    MCP_SERVER,
    NEVER_TOOLS,
    RANK_METRICS,
    UNIVERSE_CHOICES,
    AgentConfig,
)
from .hooks import GuardPolicy, make_pre_tool_use_hook, make_stop_hook
from .interfaces import BackendError
from .prompts import kickoff_prompt, system_prompt
from .report import write_report
from .research_log import ResearchLog, latest_baseline, on_data
from .session import Session
from .shortlist import score_shortlist
from .tools import build_server
from .training import ensure_baseline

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
        # Which data the session ran on, so that a later command on this
        # workspace that does not say can pick up the same.
        data=data_settings(session.config),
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


def _score_shortlist(session: Session, outcome: dict[str, Any], console: Console) -> None:
    """Score the shortlist on validation. A failure here must not cost the report."""
    if session.config.shortlist == 0:
        console.say("[harness] validation scoring is off (--shortlist 0)")
        return
    try:
        done = score_shortlist(session)
    except Exception as exc:  # the report is still worth writing
        outcome["shortlist_errors"] = {"shortlist": f"{type(exc).__name__}: {exc}"}
        console.say(f"[harness] the shortlist could not be scored: {exc}")
        return
    outcome["shortlist_errors"] = done["errors"]
    if done["shortlist"]:
        console.say(
            f"[harness] shortlist scored on validation: {', '.join(done['shortlist'])} "
            f"({len(done['newly_scored'])} new look(s) at validation)"
        )
    else:
        console.say(f"[harness] nothing was scored on validation: {done['reason']}")


def _audit_shortlist(session: Session, outcome: dict[str, Any], console: Console) -> None:
    """Have the auditor review the shortlist. A failure here must not cost the report."""
    try:
        done = audit_shortlist(session, say=console.say)
    except Exception as exc:  # the report is still worth writing
        outcome["audit"] = {"errors": {"audit": f"{type(exc).__name__}: {exc}"}}
        console.say(f"[harness] the audit could not be run: {exc}")
        return
    outcome["audit"] = done
    if not done["targets"]:
        console.say("[harness] nothing to audit: no configuration has a validation result")
        return
    runs = on_data(session.log.runs(), session.data_tag())
    baseline = latest_baseline(runs)
    for run_id in done["audited"]:
        noise = validation_noise(session, runs[run_id], baseline)
        verdict = overall_verdict(runs[run_id], noise)
        console.say(f"[auditor] {describe(runs[run_id], verdict)}")
    for run_id, error in done["errors"].items():
        console.say(f"[auditor] {run_id} was not audited: {error}")
    console.say(
        f"[harness] audit: {len(done['audited'])} reviewed now, {len(done['kept'])} reviewed "
        f"earlier, about ${done['spent_usd']:.3f} of ${session.config.audit_budget_usd:.2f}"
    )


def run_research(config: AgentConfig, transport: Any = None) -> tuple[Session, dict[str, Any]]:
    """Whole workflow: baseline, agent loop, shortlist on validation, audit, report. Blocking."""
    console = Console(config.quiet)
    session = Session.create(config)
    session.prices()  # fail here, with a clear message, if there is no price cache
    console.say(f"[harness] data: {session.backend.name}")
    console.say(f"[harness] universe: {config.universe}")
    console.say(f"[harness] splits: {session.splits.describe()}")
    console.say(f"[harness] workspace: {config.workdir}")

    outcome: dict[str, Any] = {}
    try:
        if config.baseline:
            console.say("[harness] training the 12-1 momentum baseline (not counted in the budget)")
            record = ensure_baseline(session)
            if record is not None and record.evaluated:
                console.say(
                    f"[harness] baseline {record.run_id} on dev: sharpe "
                    f"{record.metric('sharpe')}, ic {record.metric('ic')}"
                )
            else:
                console.say("[harness] the baseline could not be trained; see the report")
        outcome = anyio.run(run_session, session, transport, console)
    except KeyboardInterrupt:
        outcome = {"stop_reason": "interrupted from the keyboard", "interrupted": True}
        console.say("\n[harness] interrupted, writing the report")
    finally:
        try:
            if outcome and not (outcome.get("failed") or outcome.get("interrupted")):
                _score_shortlist(session, outcome, console)
                if config.audit:
                    _audit_shortlist(session, outcome, console)
                else:
                    console.say("[harness] the audit is off (--no-audit)")
            else:
                # A look at validation is spent only when a session ran to its
                # end: not after a failure, and not after Ctrl-C, where the
                # human may want to carry on first. The audit follows the
                # scoring, so it waits too.
                console.say(
                    "[harness] the session did not run to an end, so validation was not "
                    "scored and nothing was audited (`--score-shortlist --audit-shortlist` "
                    "does both without running the agent)"
                )
        finally:
            # Also reached when the scoring itself is interrupted.
            write_report(session, outcome)
        console.say(f"\n[harness] {session.budget.status_line()}")
        console.say(f"[harness] ended: {outcome.get('stop_reason') or 'before the agent started'}")
        console.say(f"[harness] report: {config.report_path}")
    return session, outcome


def data_settings(config: AgentConfig) -> dict[str, Any]:
    """The settings that decide which prices a session works on."""
    return {
        "universe": config.universe,
        "tickers": config.tickers,
        "start": config.start,
        "demo": config.demo,
    }


def recorded_data_settings(log: ResearchLog) -> dict[str, Any]:
    """The data settings of the last session started in this workspace, or {}."""
    for event in reversed(log.events()):
        if event["kind"] == "session" and event.get("event") == "start":
            data = event.get("data")
            return data if isinstance(data, dict) else {}
    return {}


def use_recorded_data_settings(config: AgentConfig, args: argparse.Namespace) -> list[str]:
    """Point a command that only reads a workspace at the data its last session used.

    ``--report-only``, ``--score-shortlist`` and ``--audit-shortlist`` work on
    the runs already in the log, and runs are only ever matched with the data
    they were made on. Run with other data settings than the session had, the
    command would match none of them and write an empty report over the real
    one. So each data setting that was not given on the command line is taken
    from the log. Returns what was taken over, for the console.
    """
    recorded = recorded_data_settings(ResearchLog(config.log_path))
    taken: list[str] = []
    universe = recorded.get("universe")
    if args.universe is None and universe in UNIVERSE_CHOICES and universe != config.universe:
        config.universe = universe
        taken.append(f"universe {universe}")
    tickers = recorded.get("tickers")
    if args.tickers is None and isinstance(tickers, list) and tickers:
        config.tickers = [str(ticker) for ticker in tickers]
        taken.append(f"{len(tickers)} tickers")
    start = recorded.get("start")
    if args.start is None and isinstance(start, str) and start:
        config.start = start
        taken.append(f"start {start}")
    if not args.demo and recorded.get("demo") is True:
        config.demo = True
        taken.append("demo prices")
    return taken


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m agent.run",
        description="Run an unattended LLM research session and write a report.",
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
        help="Metric used to rank configurations on dev and to choose the shortlist.",
    )
    parser.add_argument(
        "--shortlist",
        type=int,
        default=DEFAULT_SHORTLIST,
        help="How many configurations, the best on dev, are scored on validation when the "
        f"session ends (default {DEFAULT_SHORTLIST}; 0 scores none).",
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
    parser.add_argument(
        "--universe",
        choices=UNIVERSE_CHOICES,
        default=None,
        help="What is ranked: individual stocks, or the ETFs. One session ranks one kind; "
        f"stocks and ETFs are never ranked against each other (default {DEFAULT_UNIVERSE}).",
    )
    parser.add_argument(
        "--tickers",
        help="Comma-separated tickers, all from the chosen universe. "
        "Default: every ticker of that universe in the price cache.",
    )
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
    parser.add_argument(
        "--score-shortlist",
        action="store_true",
        help="Score the current shortlist on validation, rewrite the report and exit, "
        "without running the agent. For after a session that was cut short.",
    )
    parser.add_argument(
        "--no-audit",
        action="store_true",
        help="Skip the independent audit of the shortlist when the session ends.",
    )
    parser.add_argument(
        "--audit-model",
        default=DEFAULT_AUDIT_MODEL,
        help=f"Claude model for the auditor (default {DEFAULT_AUDIT_MODEL}).",
    )
    parser.add_argument(
        "--audit-budget",
        type=float,
        default=DEFAULT_AUDIT_BUDGET_USD,
        help="Hard cap on the auditor's spend in US dollars, on top of --budget "
        f"(default {DEFAULT_AUDIT_BUDGET_USD:g}).",
    )
    parser.add_argument(
        "--audit-shortlist",
        action="store_true",
        help="Have the auditor review the configurations already scored on validation, "
        "rewrite the report and exit, without running the agent. Goes with "
        "--score-shortlist to do both.",
    )
    parser.add_argument("--quiet", action="store_true", help="Print nothing but errors.")
    args = parser.parse_args(argv)
    offline = args.report_only or args.score_shortlist or args.audit_shortlist
    if not args.goal and not offline:
        parser.error(
            "--goal is required (unless --report-only, --score-shortlist or --audit-shortlist)"
        )
    if args.no_audit and args.audit_shortlist:
        parser.error("--no-audit and --audit-shortlist contradict each other")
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
            shortlist=args.shortlist,
            train_timeout_s=args.train_timeout,
            universe=args.universe or DEFAULT_UNIVERSE,
            tickers=[t.strip() for t in args.tickers.split(",") if t.strip()]
            if args.tickers
            else None,
            start=args.start,
            baseline=not args.no_baseline,
            demo=args.demo,
            quiet=args.quiet,
            audit=not args.no_audit,
            audit_model=args.audit_model,
            audit_budget_usd=args.audit_budget,
        )
        if args.report_only or args.score_shortlist or args.audit_shortlist:
            taken = use_recorded_data_settings(config, args)
            if taken and not config.quiet:
                print(
                    f"[harness] data settings of this workspace's last session: {', '.join(taken)}"
                )
            session = Session.create(config)
            outcome: dict[str, Any] = {
                "stop_reason": "report rebuilt from the log; the researcher was not run"
            }
            console = Console(config.quiet)
            try:
                if args.score_shortlist:
                    _score_shortlist(session, outcome, console)
                if args.audit_shortlist:
                    _audit_shortlist(session, outcome, console)
            finally:
                write_report(session, outcome)
            print(f"report: {config.report_path}")
            # An audit that was asked for and reviewed nothing it should have
            # (no key, API failure) is a failure of this command.
            audit = outcome.get("audit") or {}
            return 1 if args.audit_shortlist and audit.get("errors") else 0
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

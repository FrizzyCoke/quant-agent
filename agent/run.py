"""Command line entry point.

    python -m agent.run --goal "beat holding the market after costs" --budget 2

Settings not given on the command line come from ``settings.toml`` in the
current directory, if there is one, and otherwise from the built-in defaults.
The API key comes from the environment or from ``.env`` (see agent/settings.py).

Starts one unattended research session. When it ends, whether it finished or
ran out of budget, the harness scores the shortlist on validation, has the
auditor review it, and writes the report. A session that failed gets its
report but no look at validation and no audit.

    python -m agent.run --rerun runs/real1 r014 --workdir runs/sharadar1

trains one earlier configuration again, unchanged, on the data now in the
cache, next to the baseline, without running the researcher (agent/rerun.py).
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path
from typing import Any

import anyio
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ClaudeSDKError,
    HookMatcher,
    RateLimitEvent,
    ResultMessage,
    StreamEvent,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from . import config as config_module
from .audit import overall_verdict, validation_noise
from .auditor import audit_shortlist, describe
from .book import baseline_label, book_of_baseline, rules_text
from .column_groups import SPECS
from .config import (
    ALLOWED_TOOLS,
    BOOK_CHOICES,
    COLUMN_GROUPS,
    DEFAULT_BOOK,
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
from .keepgoing import (
    clear_history,
    close_open_round,
    mark_finished,
    request_stop,
    search_is_running,
    shown,
    unfinished_search,
)
from .library import attach, describe_dataset, file_workspace
from .prompts import kickoff_prompt, system_prompt
from .recall import prepare_sandbox
from .report import runs_on_other_data_only, set_aside_report, write_report
from .rerun import read_source, score, train_again
from .research_log import ResearchLog, latest_baseline, on_data
from .session import Session
from .settings import (
    DEFAULT_SETTINGS_FILE,
    SettingsError,
    describe_api_key,
    env_file,
    find_settings,
    load_api_key,
    load_settings,
)
from .shortlist import score_shortlist
from .tools import build_server, dev_periods_line
from .training import ensure_baseline, stop_training

STOP_REASONS = {
    "success": "the agent finished",
    "error_max_turns": "the turn limit was reached",
    "error_max_budget_usd": "the dollar budget was reached",
    "error_during_execution": "an error interrupted the session",
}


def tool_timeout_ms(cfg: AgentConfig) -> int:
    """How long Claude Code waits for one tool call, in milliseconds.

    One training call runs the dev phase and then the validation phase, and
    each may use the whole of `train_timeout_s`, so the wait covers both plus
    two minutes for loading and scoring. With a shorter wait a slow model
    that stays inside its limits would still be given up on.
    """
    return (2 * cfg.train_timeout_s + 120) * 1000


def build_options(session: Session, server: Any) -> ClaudeAgentOptions:
    """Everything that defines what the agent can and cannot do."""
    cfg = session.config
    policy = GuardPolicy(cfg.sandbox_dir, session.splits.test_start, session.budget)
    return ClaudeAgentOptions(
        model=cfg.model,
        system_prompt=session.prompt_file("researcher", system_prompt(session)),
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
        # Give a training call time to finish before Claude Code gives up on
        # it: one call runs two phases (dev, then validation), each with the
        # whole limit to itself.
        env={"MCP_TOOL_TIMEOUT": str(tool_timeout_ms(cfg))},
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


STOPPED = "stopped by the person running it"

# How often a session looks whether it has been asked to stop, in seconds.
STOP_POLL_S = 0.25
# How long the agent's process is given to end its turn once it was told to,
# before the conversation is closed over its head.
STOP_GRACE_S = 60.0


def _left_to_finish(session: Session) -> str:
    """What the person is told while a stop waits for the training run in progress."""
    return (
        "[harness] letting the training run in progress finish first (it has up to "
        f"{session.config.train_timeout_s} seconds for each of its two parts). Ctrl+C "
        "again ends it now; it is then recorded as cut short and can be trained again."
    )


async def _stop_when_asked(
    stop: Any,
    session: Session,
    tools: Any,
    state: dict[str, Any],
    console: Console,
    close: Any = None,
) -> None:
    """Wait for a stop request, then end the researcher's turn at a clean point.

    From the request on, nothing new is trained. A training run or a scoring
    that is in flight is allowed to finish, unless the person asks a second
    time, in which case the training process is ended. Then the agent is
    interrupted. Runs beside the conversation, for as long as it lasts, and
    is cancelled when it ends. An agent that has not ended its turn
    ``STOP_GRACE_S`` after it was told to is not waited for: ``close`` ends
    the conversation.
    """
    while not stop.requested:
        await anyio.sleep(STOP_POLL_S)
    session.budget.stop_requested = True
    state["stop"] = stop.reason or STOPPED
    console.say(f"\n[harness] stop requested ({state['stop']})")
    told = cut = False
    while tools.busy():
        if stop.hard and not cut:
            cut = True
            if stop_training():
                console.say("[harness] ending the training run in progress")
        elif not told and not cut:
            told = state["told"] = True  # the wait after the conversation does not repeat it
            console.say(_left_to_finish(session))
        await anyio.sleep(STOP_POLL_S)
    # The agent's process may still be starting: it is told as soon as it is there.
    waited = 0.0
    while state.get("client") is None and waited < STOP_GRACE_S:
        await anyio.sleep(STOP_POLL_S)
        waited += STOP_POLL_S
    client = state.get("client")
    if client is not None:
        try:
            await client.interrupt()
        except Exception:  # the agent's process is already gone; that is a stop too
            pass
    if close is not None:
        await anyio.sleep(max(STOP_GRACE_S - waited, 0.0))
        console.say("[harness] the agent did not end its turn when asked; closing it")
        close()


async def run_session(
    session: Session, transport: Any = None, console: Console | None = None, stop: Any = None
) -> dict[str, Any]:
    """Run the agent loop to its end. Returns how it ended and its closing text.

    ``stop`` is how a search that keeps going is told to stop from outside
    (``agent.keepgoing.StopRequest``). Without it a session runs until it
    finishes, reaches a limit or fails.
    """
    console = console or Console(session.config.quiet)
    budget = session.budget
    server, tools = build_server(session)
    options = build_options(session, server)
    outcome: dict[str, Any] = {
        "stop_reason": None,
        "final_text": None,
        "error": None,
        "failed": False,
    }
    interrupted = False
    # Shared with the task that watches for a stop request.
    state: dict[str, Any] = {"client": None, "stop": None, "told": False}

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
        # And what that data was, for the library (agent/library.py).
        dataset=describe_dataset(session),
        # What the researcher was given to read besides its own log.
        recall=bool(session.config.recall and session.memory is not None),
        references=bool(session.config.references),
        # A round of a search that keeps going (agent/keepgoing.py).
        keep_going=bool(session.config.keep_going),
    )

    async def converse() -> None:
        nonlocal interrupted
        async with ClaudeSDKClient(options=options, transport=transport) as client:
            state["client"] = client
            try:
                if stop is not None and stop.requested:
                    return  # asked to stop while the agent's process was starting
                await client.query(kickoff_prompt(session))
                async for message in client.receive_response():
                    console.show(message, session)
                    if isinstance(message, StreamEvent):
                        budget.record_stream_event(message.event)
                    elif isinstance(message, RateLimitEvent):
                        # A usage limit of a Claude subscription: kept, so that
                        # a search that keeps going knows how long to wait.
                        info = message.rate_limit_info
                        outcome["rate_limit"] = {
                            "status": info.status,
                            "resets_at": info.resets_at,
                            "type": info.rate_limit_type,
                        }
                    elif isinstance(message, AssistantMessage):
                        budget.record_usage(message.message_id, message.model, message.usage)
                        if message.error:
                            outcome["api_error"] = str(message.error)
                    elif isinstance(message, ResultMessage):
                        budget.record_reported_cost(message.total_cost_usd)
                        outcome["api_error_status"] = message.api_error_status
                        reason = STOP_REASONS.get(message.subtype, message.subtype)
                        if state["stop"]:
                            reason = state["stop"]
                        elif interrupted:
                            reason = "the dollar budget was reached"
                        elif message.is_error and message.subtype == "success":
                            reason = (
                                "an API error ended the session "
                                f"(status {message.api_error_status})"
                            )
                            outcome["failed"] = True
                            outcome["error_text"] = _short(message.result or "", 300)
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
                    if budget.dollars_exhausted and not interrupted and not state["stop"]:
                        # Our own count says the money is gone: stop now rather
                        # than wait for Claude Code's cap to notice.
                        interrupted = True
                        console.say("\n[harness] dollar budget reached, stopping the agent")
                        await client.interrupt()
            finally:
                state["client"] = None

    try:
        if stop is None:
            await converse()
        else:
            crash: list[BaseException] = []

            async def conversation() -> None:
                # Errors are carried out by hand: raised inside a task group
                # they would arrive wrapped, and miss the handlers below.
                try:
                    await converse()
                except Exception as exc:
                    crash.append(exc)
                finally:
                    watch.cancel_scope.cancel()

            async with anyio.create_task_group() as watch:
                watch.start_soon(
                    _stop_when_asked,
                    stop,
                    session,
                    tools,
                    state,
                    console,
                    watch.cancel_scope.cancel,
                )
                await conversation()
            if crash:
                raise crash[0]
    except ClaudeSDKError as exc:
        # The CLI exits non-zero after an error result (budget, turn limit,
        # API failure). What it reported is already in the outcome.
        outcome["error"] = f"{type(exc).__name__}: {exc}"
        if outcome["stop_reason"] is None:
            outcome["stop_reason"] = f"the session failed: {_short(exc, 300)}"
            outcome["failed"] = True
    finally:
        leaving: KeyboardInterrupt | None = None
        if stop is not None:
            # A training run can outlive the conversation that asked for it
            # (Ctrl+C also ends the agent's process). The round is over when
            # the run is: recorded, or ended by a second Ctrl+C. A third one
            # still leaves, after the round's end is in the log.
            #
            # This wait can last as long as a training run may (two parts,
            # each with the whole time limit), and the task that speaks for a
            # stop (_stop_when_asked) ended with the conversation, which on a
            # real console is at once. So the wait says what it is waiting
            # for itself, once, unless that task already has.
            try:
                told, alone, cut = bool(state.get("told")), False, False
                while tools.busy():
                    if stop.hard:
                        if stop_training() and not cut:
                            cut = True
                            console.say("[harness] ending the training run in progress")
                    elif stop.requested:
                        if not told:
                            told = True
                            if not state["stop"]:  # the request came too late for that task
                                console.say(
                                    f"\n[harness] stop requested ({stop.reason or STOPPED})"
                                )
                            console.say(_left_to_finish(session))
                    elif not alone:
                        # Nobody asked for a stop: the agent's process went by itself.
                        alone = True
                        console.say(
                            "[harness] the agent's process has ended while a training run was "
                            "in progress. The run is left to finish (it has up to "
                            f"{session.config.train_timeout_s} seconds for each of its two "
                            "parts), and the round ends then. Ctrl+C stops the search; a second "
                            "one ends the run now."
                        )
                    time.sleep(STOP_POLL_S)
            except KeyboardInterrupt as exc:
                stop_training()
                leaving = exc
        if state["stop"] or (stop is not None and stop.requested):
            # However the agent's process took it, a stop is not a failure.
            asked = stop.reason if stop is not None else None
            outcome["stop_reason"] = asked or state["stop"] or STOPPED
            outcome["failed"] = False
            outcome["stopped"] = True
        elif outcome["stop_reason"] is None and stop is not None:
            outcome["stop_reason"] = "the session ended without a result"
            outcome["failed"] = True
        session.log.append(
            "session",
            event="end",
            stop_reason=outcome["stop_reason"],
            runs_used=budget.runs_used,
            estimated_usd=round(budget.estimated_usd, 6),
            reported_usd=budget.reported_usd,
        )
        if leaving is not None:
            raise leaving
    return outcome


def _score_shortlist(
    session: Session, outcome: dict[str, Any], console: Console
) -> dict[str, Any] | None:
    """Score the shortlist on validation. A failure here must not cost the report.

    Returns what the look came to, as a search records it when it is finished
    by it: ``scored``, the shortlisted runs that have a validation result
    now, and ``nothing``, the reason when there are none because there was
    nothing to score. None when the look could not be taken (the scoring
    broke off, or failed for every run of the shortlist): a search is not
    finished by that, and the look is still to come.
    """
    if session.config.shortlist == 0:
        console.say("[harness] validation scoring is off (--shortlist 0)")
        return {"scored": [], "nothing": "validation scoring is off (--shortlist 0)"}
    try:
        done = score_shortlist(session)
    except Exception as exc:  # the report is still worth writing
        outcome["shortlist_errors"] = {"shortlist": f"{type(exc).__name__}: {exc}"}
        console.say(f"[harness] the shortlist could not be scored: {exc}")
        return None
    outcome["shortlist_errors"] = done["errors"]
    if not done["shortlist"]:
        console.say(f"[harness] nothing was scored on validation: {done['reason']}")
        return {"scored": [], "nothing": str(done["reason"])}
    scored = [run_id for run_id in done["shortlist"] if run_id not in done["errors"]]
    if not scored:
        console.say(
            f"[harness] none of the shortlist ({', '.join(done['shortlist'])}) could be scored "
            "on validation; the report says why"
        )
        return None
    console.say(
        f"[harness] shortlist scored on validation: {', '.join(scored)} "
        f"({len(done['newly_scored'])} new look(s) at validation)"
    )
    failed = [run_id for run_id in done["shortlist"] if run_id in done["errors"]]
    if failed:
        console.say(
            f"[harness] {', '.join(failed)} could not be scored; the report says why. "
            f"`python -m agent.run --workdir {shown(session.config.workdir)} --score-shortlist` "
            "tries again, and scores nothing a second time"
        )
    return {"scored": scored, "nothing": None}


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


def _attach_library(session: Session, console: Console) -> None:
    """File this workspace and read the library. A failure here must not cost the session."""
    cfg = session.config
    try:
        memory = attach(session)
    except Exception as exc:
        session.memory_error = f"{type(exc).__name__}: {exc}"
        console.say(
            f"[harness] the library at {cfg.memory_dir} could not be read ({exc}). This "
            "session counts only its own tries."
        )
        return
    shown = (
        "shown to the researcher (--recall)"
        if cfg.recall
        else "counted, not shown to the researcher (--recall shows them)"
    )
    older = len(memory.scored_the_earlier_way())
    console.say(
        f"[harness] library: {cfg.memory_dir}, {len(memory.scored())} earlier run(s) scored "
        f"on dev over these years: {shown}"
        + (
            f". {older} of them were scored the earlier way (one fit, one dev window): they "
            "count as tries, and their dev numbers are not comparable with this session's"
            if older
            else ""
        )
    )
    if memory.withheld:
        console.say(
            f"[harness] {memory.withheld} more run(s) on file do not bear on this session "
            "(another kind of asset, simulated prices, other period boundaries, or data nobody "
            "recorded)"
        )


def _file_in_library(session: Session, console: Console) -> None:
    """Put this workspace, as it now stands, on file for later sessions."""
    try:
        file_workspace(session.config, session)
    except Exception as exc:
        console.say(
            f"[harness] this workspace could not be filed in the library ({exc}). "
            f"`python -m agent.library add {session.config.workdir}` files it later."
        )


def say_column_groups(console: Console, config: AgentConfig) -> None:
    """One line per group of columns: whether this session's panel has it."""
    for key, spec in SPECS.items():
        console.say(f"[harness] {spec.label}: {'yes' if getattr(config, key) else 'no'}")


def open_session(config: AgentConfig, console: Console) -> Session:
    """Create the session, load its prices and say what it will work on."""
    session = Session.create(config)
    session.prices()  # fail here, with a clear message, if there is no price cache
    console.say(f"[harness] data: {session.backend.name}")
    console.say(f"[harness] universe: {config.universe}")
    console.say(f"[harness] book: {rules_text(config.book, None)}")
    say_column_groups(console, config)
    console.say(f"[harness] splits: {session.splits.describe()}")
    console.say(f"[harness] dev periods: {dev_periods_line(session)}")
    console.say(f"[harness] workspace: {config.workdir}")
    stranded = runs_on_other_data_only(session)
    if stranded:
        kept = set_aside_report(session)
        console.say(
            f"[harness] the {stranded} earlier run(s) in this workspace were made on other data "
            "(a new download of the prices, an earlier version of the code, other data "
            "settings, or the other kind of book: buy-only against long-short). They stay in "
            "the log but are not ranked or reused."
            + (f" Their report is kept as {kept.name}." if kept else "")
        )
    _attach_library(session, console)
    for written in prepare_sandbox(session):
        console.say(f"[harness] written for the researcher: {written}")
    return session


def train_baseline(session: Session, console: Console) -> None:
    """Train the session's baseline, unless the session goes without one."""
    config = session.config
    if not config.baseline:
        return
    console.say(
        f"[harness] training the baseline ({baseline_label(book=config.book)}), not "
        "counted in the budget"
    )
    record = ensure_baseline(session)
    if record is not None and record.evaluated:
        console.say(
            f"[harness] baseline {record.run_id} on dev: sharpe "
            f"{record.metric('sharpe')}, ic {record.metric('ic')}"
        )
    else:
        console.say("[harness] the baseline could not be trained; see the report")


def score_and_audit(
    session: Session, outcome: dict[str, Any], console: Console
) -> dict[str, Any] | None:
    """The one look at validation: score the shortlist, then have it audited.

    Returns what the scoring came to (see ``_score_shortlist``).
    """
    scoring = _score_shortlist(session, outcome, console)
    if session.config.audit:
        _audit_shortlist(session, outcome, console)
    else:
        console.say("[harness] the audit is off (--no-audit)")
    return scoring


def refuse_beside_a_search(config: AgentConfig, what: str) -> None:
    """Raise if a search that keeps going is at work in this workspace.

    It owns the workspace while it runs: a second command there would take
    run numbers from the same log, rewrite the files its round is reading,
    and, where it scores the shortlist, look at validation in mid-search.
    """
    if search_is_running(config):
        raise ValueError(
            f"a search is running in {config.workdir} (--keep-going), so this command cannot "
            f"{what} there now. `python -m agent.run --stop` or `--pause`, with the same "
            "--workdir, stops it; another --workdir runs beside it."
        )


def refuse_beside_an_unfinished_search(config: AgentConfig, what: str, instead: str) -> None:
    """Raise if this workspace holds a search that keeps going and was not finished.

    A search gets one look at validation, when it is finished. A session that
    is not one of its rounds, or a rerun, scores validation when it ends, in
    the same workspace and on the same runs: the look would be taken without
    anybody having asked for the search to be finished, and the log would
    still call the search paused. ``what`` is what was asked for and
    ``instead`` what else can be done, both for the message.
    """
    if not config.log_path.is_file():
        return
    if unfinished_search(ResearchLog(config.log_path)) is None:
        return  # no search here, or a finished one: nothing more to read
    # Only a search on the data this command selects. One whose rounds were
    # all made on earlier data cannot be carried on or finished any more.
    probe = Session.create(config)
    probe.prices()
    state = unfinished_search(probe.log, probe.data_tag())
    if state is None:
        return
    if state.paused:
        stands = f"paused ({state.reason})"
    elif state.open_round:
        stands = "cut off in the middle of a round"
    else:
        stands = "cut off between two rounds, or before its shortlist was scored"
    where = shown(config.workdir)
    raise ValueError(
        f"{config.workdir} holds a search that keeps going and is not finished: "
        f"{state.rounds} round(s), {stands}. {what} there would score the shortlist on "
        "validation when it ends, which is the one look that search takes when it is "
        "finished. Either carry the search on (the same command with --keep-going), or "
        f"finish it first (`python -m agent.run --workdir {where} --finish`), or {instead}."
    )


def run_research(config: AgentConfig, transport: Any = None) -> tuple[Session, dict[str, Any]]:
    """Whole workflow: baseline, agent loop, shortlist on validation, audit, report. Blocking.

    With ``config.keep_going`` the agent loop is run again and again until
    the search is stopped, and validation is scored once, at that point (see
    ``agent.keepgoing``).
    """
    if config.keep_going:
        from .keepgoing import run_keep_going

        return run_keep_going(config, transport)
    refuse_beside_a_search(config, "start a session")
    refuse_beside_an_unfinished_search(
        config, "A session that is not one of its rounds", "give this session another --workdir"
    )
    console = Console(config.quiet)
    session = open_session(config, console)
    # The record of a search that kept going is written for its rounds only.
    clear_history(config)

    outcome: dict[str, Any] = {}
    try:
        train_baseline(session, console)
        outcome = anyio.run(run_session, session, transport, console)
    except KeyboardInterrupt:
        outcome = {"stop_reason": "interrupted from the keyboard", "interrupted": True}
        console.say("\n[harness] interrupted, writing the report")
    finally:
        try:
            if outcome and not (outcome.get("failed") or outcome.get("interrupted")):
                score_and_audit(session, outcome, console)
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
            _file_in_library(session, console)
        console.say(f"\n[harness] {session.budget.status_line()}")
        console.say(f"[harness] ended: {outcome.get('stop_reason') or 'before the agent started'}")
        console.say(f"[harness] report: {config.report_path}")
    return session, outcome


def _results_line(label: str, record: Any, metric: str) -> str:
    dev, validation = record.metric(metric), record.metric(metric, "validation")
    shown = [f"dev {metric} {dev:.3f}" if dev is not None else f"no dev {metric}"]
    if validation is not None:
        shown.append(f"validation {validation:.3f}")
    return f"[harness] {label}: {', '.join(shown)}"


def run_rerun(config: AgentConfig, source_workdir: Path, run_id: str) -> tuple[Session, dict]:
    """Baseline and one earlier configuration, unchanged, on the current data. Blocking.

    No researcher runs. The auditor does, unless it is switched off.
    """
    refuse_beside_a_search(config, "rerun a configuration")
    # A rerun scores what it trains on validation, and the baseline with it.
    refuse_beside_an_unfinished_search(
        config, "A rerun", "give the rerun a --workdir of its own, as it is meant to have"
    )
    console = Console(config.quiet)
    source = read_source(source_workdir, run_id)  # fails here, before anything is written
    session = Session.create(config)
    session.prices()
    if source.record.data_tag == session.data_tag():
        raise ValueError(
            f"{run_id} was made on exactly the data this command selects, so training it again "
            "would only repeat its result. A rerun is for new data: build the new price cache "
            "first, or give the --universe, --tickers, --start, --fundamentals, --events or "
            "--announcements of the data to test on."
        )
    console.say(f"[harness] rerun of {run_id} from {source.workdir}, unchanged")
    console.say(f"[harness] data: {session.backend.name}")
    console.say(f"[harness] universe: {session.backend.universe_note(config.universe)}")
    console.say(f"[harness] book: {rules_text(config.book, source.record.trade_rules)}")
    say_column_groups(console, config)
    console.say(f"[harness] splits: {session.splits.describe()}")
    console.say(f"[harness] dev periods: {dev_periods_line(session)}")
    console.say(f"[harness] workspace: {config.workdir}")
    if not source.matches_log:
        console.say(
            "[harness] note: the stored code of the run could not be matched with the "
            "fingerprint in its log, which a log from an earlier version of this program can "
            "cause. The code is used as it was stored."
        )
    stranded = runs_on_other_data_only(session)
    if stranded:
        kept = set_aside_report(session)
        console.say(
            f"[harness] the {stranded} earlier run(s) in this workspace were made on other data. "
            "They stay in the log but are not ranked or reused."
            + (f" Their report is kept as {kept.name}." if kept else "")
        )
    # The run being repeated was chosen from the tries of its own workspace.
    # Putting that workspace on file is what lets this report count them.
    try:
        file_workspace(
            AgentConfig(goal="(library)", workdir=source.workdir, memory_dir=config.memory_dir)
        )
    except Exception as exc:
        console.say(
            f"[harness] {source.workdir} could not be filed in the library ({exc}), so the "
            "tries made there are not counted in this report"
        )
    _attach_library(session, console)

    metric = config.rank_by
    outcome: dict[str, Any] = {
        "stop_reason": f"rerun of {run_id} from {source.workdir}; the researcher was not run",
        "failed": True,
    }
    session.log.append(
        "session",
        event="start",
        goal=config.goal,
        model="(none: rerun)",
        max_runs=session.budget.max_runs,
        budget_usd=session.budget.max_usd,
        data=data_settings(config),
        dataset=describe_dataset(session),
    )
    try:
        baseline = None
        if config.baseline:
            console.say(f"[harness] training the baseline ({baseline_label(book=config.book)})")
            baseline = ensure_baseline(session)
            if baseline is None or not baseline.valid:
                baseline = None
                console.say("[harness] the baseline could not be trained; see the report")
        console.say(f"[harness] training {run_id} again ({source.record.model})")
        trained = train_again(session, source)
        if not trained.ok or trained.record is None:
            console.say(f"[harness] {trained.message}")
            return session, outcome
        new_id = trained.record.run_id
        outcome["shortlist_errors"] = score(session, source, new_id, baseline)
        outcome["failed"] = False
        runs = session.log.runs()
        if any(r.validated and not r.baseline for r in runs.values()) and config.audit:
            _audit_shortlist(session, outcome, console)
        elif not config.audit:
            console.say("[harness] the audit is off (--no-audit)")

        runs = session.log.runs()
        console.say("")
        console.say(_results_line(f"{run_id} on the earlier data", source.record, metric))
        if source.baseline is not None:
            console.say(_results_line("  baseline there", source.baseline, metric))
        console.say(_results_line(f"{new_id} (the rerun) on this data", runs[new_id], metric))
        if baseline is not None:
            console.say(_results_line("  baseline here", runs[baseline.run_id], metric))
        for failed_id, error in outcome["shortlist_errors"].items():
            console.say(f"[harness] {failed_id} could not be scored on validation: {error}")
    except KeyboardInterrupt:
        outcome["stop_reason"] = "interrupted from the keyboard"
        outcome["interrupted"] = True
        console.say("\n[harness] interrupted, writing the report")
    finally:
        session.log.append(
            "session",
            event="end",
            stop_reason=outcome["stop_reason"],
            runs_used=session.budget.runs_used,
        )
        write_report(session, outcome)
        _file_in_library(session, console)
        console.say(f"[harness] report: {config.report_path}")
    return session, outcome


def data_settings(config: AgentConfig) -> dict[str, Any]:
    """The settings that decide which prices a session works on, and how it judges its runs.

    Written into the log when a session starts. A later command on the
    workspace that does not say otherwise takes them over
    (``use_recorded_data_settings``).
    """
    return {
        "universe": config.universe,
        "tickers": config.tickers,
        "start": config.start,
        "demo": config.demo,
        **{key: getattr(config, key) for key in COLUMN_GROUPS},
        # Not data, but it decides which runs a later command can compare
        # just as the data does: a buy-only result is never set beside a
        # long-short one.
        "book": config.book,
        # Not data either: how the session ranks its runs, how many of them it
        # means to score on validation, against what, and who reviews them. A
        # command that finishes a search later (--finish) with the defaults
        # in their place would choose another shortlist, by another metric,
        # and spend looks at validation the search never asked for.
        "rank_by": config.rank_by,
        "shortlist": config.shortlist,
        "baseline": config.baseline,
        "audit": config.audit,
        "audit_model": config.audit_model,
        "audit_budget_usd": config.audit_budget_usd,
        # The library the workspace is filed in, which the count of tries is
        # read from. Absolute, so that it means the same from another folder.
        "memory_dir": str(Path(config.memory_dir).resolve()),
    }


def recorded_book(log: ResearchLog, run_id: str | None = None) -> str | None:
    """The book a workspace's runs were scored with, or None when nothing tells.

    With ``run_id``, the book of that run: a workspace can hold sessions of
    both kinds. The session that made the run recorded its book when it
    started (one from before there was a choice recorded none, and built the
    long-short book). Failing that, the baseline the run was compared with
    says which it was: the market for a buy-only session, 12-1 momentum for a
    long-short one. Without ``run_id``, the book of the last session.
    """
    runs = log.runs()
    baselines = [record for record in runs.values() if record.baseline]
    if run_id is not None and run_id in runs:
        record = runs[run_id]
        for event in log.events():
            started = event["kind"] == "session" and event.get("event") == "start"
            if started and record.session and event.get("session") == record.session:
                data = event.get("data")
                book = data.get("book") if isinstance(data, dict) else None
                return book if book in BOOK_CHOICES else "long_short"
        beside = [r for r in baselines if r.data_tag == record.data_tag]
        if beside:
            return book_of_baseline(beside[-1])
    book = recorded_data_settings(log).get("book")
    if book in BOOK_CHOICES:
        return book
    if baselines:
        return book_of_baseline(baselines[-1])
    return "long_short" if runs else None


def recorded_data_settings(log: ResearchLog, rounds_only: bool = False) -> dict[str, Any]:
    """The data settings of the last session started in this workspace, or {}.

    ``rounds_only`` looks at the rounds of a search that keeps going and at
    no other session.
    """
    for event in reversed(log.events()):
        if event["kind"] == "session" and event.get("event") == "start":
            if rounds_only and event.get("keep_going") is not True:
                continue
            data = event.get("data")
            return data if isinstance(data, dict) else {}
    return {}


def _valid_recorded(key: str, value: Any) -> bool:
    """Whether a judging setting read from a log is one a session could have had."""
    if key == "rank_by":
        return value in RANK_METRICS
    if key == "shortlist":
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0
    if key in ("baseline", "audit"):
        return isinstance(value, bool)
    if key == "audit_budget_usd":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0
    return isinstance(value, str) and bool(value.strip())  # audit_model, memory_dir


# The judging settings a session records (data_settings), by the flag that
# sets each: (flag as typed, attribute of the parsed arguments, config field).
JUDGING_FLAGS = (
    ("--rank-by", "rank_by", "rank_by"),
    ("--shortlist", "shortlist", "shortlist"),
    ("--baseline", "baseline", "baseline"),
    ("--audit", "audit", "audit"),
    ("--audit-model", "audit_model", "audit_model"),
    ("--audit-budget", "audit_budget", "audit_budget_usd"),
    ("--memory-dir", "memory_dir", "memory_dir"),
)


def _judging_words(field: str, value: Any) -> str:
    """One judging setting as the console names it."""
    if field == "rank_by":
        return f"ranked by {value}"
    if field == "shortlist":
        return f"shortlist of {value}"
    if field == "baseline":
        return "with the baseline" if value else "without a baseline"
    if field == "audit":
        return "the audit on" if value else "the audit off"
    if field == "audit_model":
        return f"auditor {value}"
    if field == "audit_budget_usd":
        return f"audit budget ${float(value):g}"
    return f"library {value}"


def use_recorded_judging(
    config: AgentConfig, args: argparse.Namespace, recorded: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """Take over how the workspace's last session judged its runs, where no flag says.

    The metric it ranked by, the length of its shortlist, whether it had a
    baseline, its audit switches and its library. ``--finish`` on a search
    that ranked by cagr with a shortlist of one must score one configuration,
    the best by cagr, and not three by sharpe because those are the defaults.
    A flag given on the command line still wins. Returns what was taken over,
    and a note for every flag that was given and differs from what the
    session had. A log from before sessions recorded these changes nothing.
    """
    taken: list[str] = []
    differs: list[str] = []
    # --audit-shortlist names the audit as much as --audit does. (--finish
    # switches it on by itself, which is not the person naming it.)
    named = {"audit": args.audit is not None or bool(getattr(args, "audit_named", False))}
    for flag, attribute, field in JUDGING_FLAGS:
        was = recorded.get(field)
        if not _valid_recorded(field, was):
            continue  # not recorded, or not readable: as before
        now = getattr(config, field)
        if field == "memory_dir":
            was, now = Path(was), Path(now).resolve()
            if was != now and not was.is_dir():
                # A workspace that was moved, or a library that was: a folder
                # that is not there is not made anew under the old name.
                differs.append(
                    f"the library the last session of this workspace used ({was}) is not "
                    f"there, so the tries are counted from {now}"
                )
                continue
        elif field == "audit_budget_usd":
            was = float(was)
        if named.get(field, getattr(args, attribute) is not None):
            if was != now:
                differs.append(
                    f"{flag} here says {_judging_words(field, now)}; the last session of this "
                    f"workspace had {_judging_words(field, was)}. The flag is used"
                )
            continue
        if was != now:
            taken.append(_judging_words(field, was))
        setattr(config, field, was)
    if args.finish and not named["audit"]:
        # --finish audits unless the audit is off, and whether it is has just
        # been read from the session (config_from decided by the defaults).
        args.audit_shortlist = bool(config.audit)
    return taken, differs


def use_recorded_data_settings(
    config: AgentConfig, args: argparse.Namespace
) -> tuple[list[str], list[str]]:
    """Point a command that only reads a workspace at the data its last session used.

    ``--report-only``, ``--score-shortlist`` and ``--audit-shortlist`` work on
    the runs already in the log, and runs are only ever matched with the data
    they were made on. Run with other data settings than the session had, the
    command would match none of them and write an empty report over the real
    one. So each data setting that was not given on the command line is taken
    from the log, and so is how the session judged its runs
    (``use_recorded_judging``). Returns what was taken over, and what was
    given on the command line against the record, both for the console.
    """
    taken: list[str] = []
    log = ResearchLog(config.log_path)
    # --finish is about the search. A session on other data may have run here
    # since it was paused, and with that one's settings the command would
    # score the wrong runs.
    of_search = bool(args.finish) and unfinished_search(log) is not None
    recorded = recorded_data_settings(log, rounds_only=of_search)
    book = recorded.get("book") if of_search else None
    if book not in BOOK_CHOICES:
        book = recorded_book(log)
    if args.book is None and book is not None:
        if book != config.book:
            taken.append(f"book {book}")
        config.book = book
    if not recorded:
        return taken, []  # a log from before sessions recorded this, or no session yet
    universe = recorded.get("universe")
    if args.universe is None and universe in UNIVERSE_CHOICES:
        if universe != config.universe:
            taken.append(f"universe {universe}")
        config.universe = universe
    # Tickers and start belong to the recorded universe. With another one
    # asked for, they would be the wrong kind of ticker.
    if config.universe == universe:
        # "All tickers" and "all history" are recorded as None and are taken
        # over as such: a narrower setting in the settings file, added since,
        # must not stand in for what the session ran on.
        tickers = recorded.get("tickers")
        if not args.tickers and (tickers is None or isinstance(tickers, list)):
            tickers = [str(ticker) for ticker in tickers] if tickers else None
            if tickers != config.tickers:
                taken.append(f"{len(tickers)} tickers" if tickers else "all tickers")
            config.tickers = tickers
        start = recorded.get("start")
        if args.start is None and (start is None or isinstance(start, str)):
            start = start or None
            if start != config.start:
                taken.append(f"start {start}" if start else "all history")
            config.start = start
    if not args.demo and recorded.get("demo") is True:
        config.demo = True
        taken.append("demo prices")
    # A log from before sessions recorded a group had none of it in its panel.
    for key, spec in SPECS.items():
        was = recorded.get(key, False)
        if getattr(args, key) is None and isinstance(was, bool):
            if was != getattr(config, key):
                taken.append(f"with {spec.label}" if was else f"without {spec.label}")
            setattr(config, key, was)
    judged, differs = use_recorded_judging(config, args, recorded)
    if args.score_shortlist and not ("rank_by" in recorded and "shortlist" in recorded):
        # A look at validation cannot be taken back, so it is said what it goes by.
        differs.append(
            "the last session of this workspace is from before sessions recorded how they "
            f"rank, so this uses --rank-by {config.rank_by} --shortlist {config.shortlist}"
        )
    return taken + judged, differs


# What each flag sets in AgentConfig. A flag that was not given is None, so
# the settings file, and after it the built-in default, decides.
FLAG_FIELDS = {
    "goal": "goal",
    "workdir": "workdir",
    "model": "model",
    "budget": "budget_usd",
    "max_runs": "max_runs",
    "max_turns": "max_turns",
    "horizon": "horizon",
    "rank_by": "rank_by",
    "shortlist": "shortlist",
    "train_timeout": "train_timeout_s",
    "universe": "universe",
    "book": "book",
    "start": "start",
    **{key: key for key in COLUMN_GROUPS},
    "baseline": "baseline",
    "audit": "audit",
    "audit_model": "audit_model",
    "audit_budget": "audit_budget_usd",
    "memory_dir": "memory_dir",
    "recall": "recall",
    "references": "references",
    "keep_going": "keep_going",
    "total_budget": "total_budget_usd",
    "total_runs": "total_runs",
    "max_hours": "max_hours",
}

_DEFAULTS = {f.name: f.default for f in dataclasses.fields(AgentConfig)}


def _default(field: str) -> str:
    """How a help text states a built-in default."""
    value = _DEFAULTS[field]
    return f"{value:g}" if isinstance(value, float) else str(value)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m agent.run",
        description="Run an unattended LLM research session and write a report.",
        epilog=f"Settings not given here are read from {DEFAULT_SETTINGS_FILE} in the current "
        "directory, when there is one. The defaults named above are the built-in ones, used "
        "when neither says.",
    )
    parser.add_argument("--goal", help="What the agent should try to achieve, in plain words.")
    parser.add_argument(
        "--settings",
        type=Path,
        help=f"Settings file to use (default: {DEFAULT_SETTINGS_FILE} in the current directory, "
        "if it exists). A flag given here wins over the file.",
    )
    parser.add_argument(
        "--budget",
        type=float,
        help=f"Hard cap on model spend in US dollars (default {_default('budget_usd')}).",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        help=f"Hard cap on training runs (default {_default('max_runs')}).",
    )
    parser.add_argument(
        "--model", help=f"Claude model for the researcher (default {_default('model')})."
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        help=f"Where the sandbox, research log and report live (default {_default('workdir')}).",
    )
    parser.add_argument(
        "--rank-by",
        choices=RANK_METRICS,
        help="Metric used to rank configurations on dev and to choose the shortlist "
        f"(default {_default('rank_by')}).",
    )
    parser.add_argument(
        "--shortlist",
        type=int,
        help="How many configurations, the best on dev, are scored on validation when the "
        f"session ends (default {_default('shortlist')}; 0 scores none).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        help=f"Default label horizon in trading days, 1 to {MAX_HORIZON} "
        f"(default {_default('horizon')}).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        help=f"Safety cap on agent turns (default {_default('max_turns')}).",
    )
    parser.add_argument(
        "--train-timeout",
        type=int,
        help=(
            "Seconds allowed for each of the two phases of a training run "
            f"(default {_default('train_timeout_s')})."
        ),
    )
    parser.add_argument(
        "--universe",
        choices=UNIVERSE_CHOICES,
        help="What is ranked: individual stocks, or the ETFs. One session ranks one kind; "
        f"stocks and ETFs are never ranked against each other (default {DEFAULT_UNIVERSE}).",
    )
    parser.add_argument(
        "--book",
        choices=BOOK_CHOICES,
        help="What the scores are turned into. long_only: buy the best of the ranking, never "
        "sell short; the bar to beat is holding every stock on the list in equal amounts. "
        "long_short: every stock weighted by rank, the upper half bought and the lower half "
        f"sold short; the bar is 12-1 momentum (default {DEFAULT_BOOK}).",
    )
    parser.add_argument(
        "--tickers",
        help="Comma-separated tickers, all from the chosen universe. "
        "Default: every ticker of that universe in the price cache.",
    )
    parser.add_argument("--start", help="First date to load, YYYY-MM-DD. Default: all history.")
    for key, spec in SPECS.items():
        parser.add_argument(
            f"--{key}",
            action=argparse.BooleanOptionalAction,
            help=f"Give strategies the {spec.label} ({spec.examples}) next to the prices. "
            f"The cache must have them: {spec.build}. With --demo they are simulated "
            "(default: no).",
        )
    parser.add_argument(
        "--baseline",
        action=argparse.BooleanOptionalAction,
        help="Train the baseline first: the market in a buy-only session, 12-1 momentum in a "
        "long-short one (default: yes). --no-baseline skips it.",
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
        "--audit",
        action=argparse.BooleanOptionalAction,
        help="Have the auditor review the shortlist when the session ends (default: yes). "
        "--no-audit skips it.",
    )
    parser.add_argument(
        "--audit-model",
        help=f"Claude model for the auditor (default {_default('audit_model')}).",
    )
    parser.add_argument(
        "--audit-budget",
        type=float,
        help="Hard cap on the auditor's spend in US dollars, on top of --budget "
        f"(default {_default('audit_budget_usd')}).",
    )
    parser.add_argument(
        "--audit-shortlist",
        action="store_true",
        help="Have the auditor review the configurations already scored on validation, "
        "rewrite the report and exit, without running the agent. Goes with "
        "--score-shortlist to do both.",
    )
    parser.add_argument(
        "--memory-dir",
        type=Path,
        help="The library: the record of all research that every workspace is filed in, so "
        "that the count of tries carries over between workspaces and datasets "
        f"(default {_default('memory_dir')}). See `python -m agent.library --help`.",
    )
    parser.add_argument(
        "--recall",
        action=argparse.BooleanOptionalAction,
        help="Show the researcher what earlier research in the library tried: ideas, code, "
        "dev results and notes, never validation (default: no, it starts from scratch).",
    )
    parser.add_argument(
        "--references",
        action=argparse.BooleanOptionalAction,
        help="Give the researcher the reading list of published ideas in agent/references/ "
        "(default: no).",
    )
    parser.add_argument(
        "--rerun",
        nargs=2,
        metavar=("WORKDIR", "RUN"),
        help="Train one earlier configuration again, unchanged, on the data now in the price "
        "cache, with the baseline, score both on dev and validation, write the report and "
        "exit. WORKDIR is the workspace of the session that made it, RUN its id there (for "
        "example r014). The researcher is not run. Use a new --workdir for the result.",
    )
    parser.add_argument(
        "--keep-going",
        action=argparse.BooleanOptionalAction,
        help="Keep researching until stopped: when a session's budget is used, start the next "
        "one (a round), with a fresh context and the same limits (--max-runs, --budget and "
        "--max-turns are then per round). Only dev is used while it runs; the shortlist is "
        "scored on validation once, when the search ends. Stop it with Ctrl+C, or with --stop "
        "or --pause from another window. Run the same command again to carry on after a pause "
        "(default: no).",
    )
    parser.add_argument(
        "--total-budget",
        type=float,
        help="With --keep-going: cap on model spend over the whole search, every round and "
        "every restart in this workspace, in US dollars at API prices. The search finishes "
        "when it is reached (default: 0, no cap).",
    )
    parser.add_argument(
        "--total-runs",
        type=int,
        help="With --keep-going: cap on training runs over the whole search. The search "
        "finishes when it is reached (default: 0, no cap).",
    )
    parser.add_argument(
        "--max-hours",
        type=float,
        help="With --keep-going: finish the search this many hours after the command was "
        "started (default: 0, no limit).",
    )
    parser.add_argument(
        "--stop",
        action="store_true",
        help="Ask the search running in this workspace (--keep-going, in another window) to "
        "stop and finish: after the training run in progress, its shortlist is scored on "
        "validation and the final report is written. Give the same --workdir.",
    )
    parser.add_argument(
        "--pause",
        action="store_true",
        help="Ask the search running in this workspace to stop without finishing: nothing is "
        "scored on validation, and the same command carries on later.",
    )
    parser.add_argument(
        "--finish",
        action="store_true",
        help="Finish a paused search without running the agent: score its shortlist on "
        "validation, have it audited (unless the audit is off) and write the final report. "
        "The same as --score-shortlist --audit-shortlist.",
    )
    parser.add_argument("--quiet", action="store_true", help="Print nothing but errors.")
    args = parser.parse_args(argv)

    args.settings_file = find_settings(args.settings)
    try:
        args.file_settings = load_settings(args.settings_file) if args.settings_file else {}
    except SettingsError as exc:
        parser.error(str(exc))

    if args.stop and args.pause:
        parser.error("--stop and --pause contradict each other: finish the search, or pause it")
    args.signal = args.stop or args.pause
    # Kept apart from what --finish switches on below and in config_from.
    args.audit_named = bool(args.audit_shortlist)
    if args.finish:
        # Scoring always; the audit unless it was switched off (config_from,
        # and the session's own record in use_recorded_data_settings).
        args.score_shortlist = True
    offline = args.report_only or args.score_shortlist or args.audit_shortlist
    if args.signal and (offline or args.rerun or args.keep_going):
        parser.error(
            "--stop and --pause only send a request to a search that is running: give them "
            "with --workdir (or the settings file) and nothing else"
        )
    if args.rerun and offline:
        parser.error(
            "--rerun trains and scores by itself; it does not go with --report-only, "
            "--score-shortlist, --audit-shortlist or --finish"
        )
    if args.keep_going and (offline or args.rerun):
        parser.error(
            "--keep-going runs the researcher; it does not go with --report-only, "
            "--score-shortlist, --audit-shortlist, --finish or --rerun"
        )
    needs_goal = not (offline or args.rerun or args.signal)
    if not args.goal and not args.file_settings.get("goal") and needs_goal:
        parser.error(
            "--goal is required (unless --report-only, --score-shortlist, --audit-shortlist, "
            "--finish, --rerun, --stop or --pause). It can also be set as goal in the settings "
            "file."
        )
    if args.audit is False and args.audit_shortlist:
        parser.error("--no-audit and --audit-shortlist contradict each other")
    return args


def config_from(args: argparse.Namespace) -> AgentConfig:
    """Built-in defaults, then the settings file, then the flags that were given."""
    values: dict[str, Any] = dict(args.file_settings)
    for flag, field in FLAG_FIELDS.items():
        given = getattr(args, flag)
        if given is not None:
            values[field] = given
    if args.tickers:
        values["tickers"] = [t.strip() for t in args.tickers.split(",") if t.strip()]
    if args.rerun:
        # The goal of a rerun is the rerun, whatever goal the settings file has.
        values["goal"] = f"rerun of {args.rerun[1]} from {args.rerun[0]}, unchanged"
    values.setdefault("goal", "(report only)")
    # Read from the module when called, not bound when it was imported.
    values.setdefault("memory_dir", config_module.DEFAULT_MEMORY_DIR)
    if args.audit_shortlist:
        values["audit"] = True  # asked for by name, whatever the file says
    offline = args.report_only or args.score_shortlist or args.audit_shortlist
    if offline or args.rerun or args.signal:
        # These never run the researcher, whatever the settings file switches on.
        values["keep_going"] = False
    config = AgentConfig(**values, demo=args.demo, quiet=args.quiet)
    if args.finish and config.audit:
        args.audit_shortlist = True
    caps = [
        flag
        for flag, given in (
            ("--total-budget", args.total_budget),
            ("--total-runs", args.total_runs),
            ("--max-hours", args.max_hours),
        )
        if given is not None
    ]
    if caps and not config.keep_going:
        raise ValueError(
            f"{', '.join(caps)} cap a search that keeps going, and this command is not one: "
            "add --keep-going, or use --budget and --max-runs for a single session"
        )
    return config


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # A console that cannot show a character (a Windows code page, when the
    # output is piped or written to a file) must print "?" and carry on: an
    # error from a print would end a session before its shortlist is scored,
    # and every round of a search that keeps going.
    from data.edgar import plain_output

    plain_output()
    try:
        config = config_from(args)
        console = Console(config.quiet)
        if args.signal:
            running = search_is_running(config)
            print(request_stop(config, finish=args.stop))
            return 0 if running else 1
        if args.settings_file:
            console.say(f"[harness] settings: {args.settings_file.resolve()}")
        # The key goes into this process's environment only. Strategy code runs
        # with an environment of its own and is kept from reading the file.
        key_source, key_file = load_api_key()
        config.protected_dirs.extend(path for path in (env_file(),) if path is not None)
        # Said only when a model will be called: by a session, or by the auditor.
        offline = args.report_only or args.score_shortlist or (args.rerun and not config.audit)
        if args.audit_shortlist or not offline:
            console.say(f"[harness] {describe_api_key(key_source, key_file)}")
        if args.report_only or args.score_shortlist or args.audit_shortlist:
            taken, differs = use_recorded_data_settings(config, args)
            if taken:
                console.say(
                    f"[harness] settings of this workspace's last session: {', '.join(taken)}"
                )
            for note in differs:
                console.say(f"[harness] note: {note}.")
            session = Session.create(config)
            stranded = runs_on_other_data_only(session)
            if stranded:
                raise ValueError(
                    f"none of the {stranded} run(s) in {config.workdir} were made on the data "
                    "this command selects, so there is nothing to report or score and the "
                    "existing report was left as it is. Either the prices were downloaded "
                    "again since, or the runs were made by an earlier version of the code, or "
                    "the session used another --universe, --tickers, --start, --fundamentals, "
                    "--events, --announcements, --book or --demo: in "
                    "that last case, give the same flags. Results on other data cannot be "
                    "compared, so a new session is the way forward; it keeps the old report "
                    "as report_earlier_data.md."
                )
            if args.score_shortlist or args.audit_shortlist:
                # Scoring from here while it works would be a look at
                # validation in mid-search. --stop has it finish by itself.
                refuse_beside_a_search(config, "score or audit the shortlist")
            outcome: dict[str, Any] = {
                "stop_reason": "report rebuilt from the log; the researcher was not run"
            }
            if args.score_shortlist and close_open_round(config, session.log):
                # Its runs and spend go into the totals of the search from the
                # last note the round left, as when the search is carried on.
                console.say(
                    "[harness] the last round of the search in this workspace was cut off (the "
                    "program was closed while it ran). Its runs are in the log, and it is "
                    "closed now with what it had used."
                )
            _attach_library(session, console)
            try:
                if args.score_shortlist:
                    scoring = _score_shortlist(session, outcome, console)
                    if scoring is not None:
                        # A search that was paused is finished by this look,
                        # also when there was nothing for it to score.
                        mark_finished(
                            session, "finished from the command line, without the agent", scoring
                        )
                        if args.finish and unfinished_search(session.log) is not None:
                            console.say(
                                "[harness] note: the search in this workspace is not finished "
                                "by this: its rounds ran on other data than what was scored now."
                            )
                    elif unfinished_search(session.log) is not None:
                        console.say(
                            "[harness] the search in this workspace is not finished by this: "
                            "the look at validation could not be taken. The same command "
                            "tries again."
                        )
                if args.audit_shortlist:
                    _audit_shortlist(session, outcome, console)
            finally:
                write_report(session, outcome)
                _file_in_library(session, console)
            print(f"report: {config.report_path}")
            # An audit that was asked for and reviewed nothing it should have
            # (no key, API failure) is a failure of this command.
            audit = outcome.get("audit") or {}
            return 1 if args.audit_shortlist and audit.get("errors") else 0
        if args.rerun:
            if args.book is None:
                # "Unchanged" includes the kind of book the run was scored with.
                there = AgentConfig(goal="(rerun source)", workdir=Path(args.rerun[0]))
                book = None
                if there.log_path.is_file():
                    book = recorded_book(ResearchLog(there.log_path), args.rerun[1])
                if book is not None and book != config.book:
                    console.say(f"[harness] book of the workspace the run comes from: {book}")
                    config.book = book
            _, outcome = run_rerun(config, Path(args.rerun[0]), args.rerun[1])
        else:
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

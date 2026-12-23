"""Keep researching until stopped.

    python -m agent.run --goal "..." --keep-going

A normal session ends when its budget is used. With ``--keep-going`` the
harness then starts the next one, and goes on doing so until the search is
stopped. Each of these sessions is a *round*: an ordinary researcher session
with the ordinary limits (``--max-runs``, ``--budget``, ``--max-turns``) and
a fresh context, so that a search of hundreds of runs does not become one
conversation of a million tokens. What carries over from round to round is
the research log, the files in the sandbox, and ``history/``, a full record
of what was tried that the harness writes into the sandbox before each round.

What stays as it was:

* The researcher sees dev results and nothing else, in every round. Nothing
  is scored on validation while the search runs.
* The shortlist is scored on validation once, when the search ends: the
  person stops it and says finish, a cap they set is reached (``--total-budget``,
  ``--total-runs``, ``--max-hours``), or the researcher has nothing left to
  try. Never after a pause or a failure.
* Every configuration scored on dev counts as a try, over all rounds.

How it is stopped (see ``StopRequest``): Ctrl+C in its terminal, or
``python -m agent.run --stop`` (finish) or ``--pause`` from another one. A
stop lets the training run in progress finish; a second Ctrl+C ends it.

What it survives: a usage limit of a Claude subscription and API failures
are waited out and the search carries on; after a pause, a crash or a
restart of the computer, the same command carries on where the log stands.

Nothing here reads a validation result. The state of the search is kept in
the research log, as ``search`` events and as a flag on the ``session``
events of the rounds.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import signal
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import anyio

from .config import BLEND_MODEL, AgentConfig
from .library import flat, fmt, settings_line
from .paired import lead_test
from .recall import MARK
from .research_log import ResearchLog, RunRecord, latest_baseline, on_data, ranked
from .session import Session
from .training import allow_training, shield_from_console, stop_training

# The folder in the sandbox that holds the record of every round so far.
HISTORY_FOLDER = "history"
# A file with this name in the workspace asks a running search to stop.
STOP_FILE = "STOP"
LOCK_FILE = "keep_going.lock"
CHECKPOINT_FILE = "keep_going_round.json"

# Rounds in a row without a single training run after which the search ends
# by itself: the researcher has said twice that nothing is left worth a run.
MAX_DRY_ROUNDS = 2
# Rounds in a row that failed (usage limit, API error) without training
# anything, after which the search is paused for the person to look at.
MAX_FAILURES = 8
# Minutes to wait after a failure, by how many have come in a row. A usage
# limit that names its reset time is waited out until then instead.
LIMIT_WAITS_MIN = (5, 15, 30, 60, 60, 60, 60, 60)
TRANSIENT_WAITS_MIN = (1, 2, 5, 10, 20, 30, 30, 30)
# The longest wait for a usage limit to reset: a weekly limit, and a day.
MAX_LIMIT_WAIT_S = 8 * 24 * 3600
# A cap on spend counts as reached this close to it: what is left would not
# pay for a round's first message.
CAP_REACHED_FRACTION = 0.98
# How often a waiting search says that it is still there, in seconds.
HEARTBEAT_S = 30 * 60

# Failures that waiting does not cure.
FATAL_STATUSES = frozenset({400, 401, 403, 404})
FATAL_ERRORS = frozenset({"authentication_failed", "billing_error", "invalid_request"})
LIMIT_WORDS = ("usage limit", "rate limit", "rate_limit", "hit your limit", "limit reached")

# How much of the history the kickoff message carries. The files have it all.
MAX_KICKOFF_FILES = 30
MAX_HISTORY_NOTES = 600
# The files of the history folder. The summary page keeps its length however
# long the search runs, so that a round can read it whole.
TRIED_FILE = "tried.md"
EVERY_RUN_FILE = "every_run.md"
NOTES_FILE = "notes.md"
PAGE_FILES = 60  # strategy files on the summary page
BLENDS = "(blends of earlier runs)"  # the line that stands for all blends in "by strategy file"
PAGE_BEST = 30  # configurations in its table of the best
PAGE_LATEST = 30  # and in its table of the latest


# --- the state of the search, from the log ---------------------------------------
@dataclass
class SearchSoFar:
    """What the log says about the rounds of a search in this workspace."""

    rounds: int = 0  # researcher sessions started as rounds
    runs: int = 0  # training runs they used, failed ones included
    usd: float = 0.0  # their model spend, as best known
    # The session id of a round that has no end on record (the program was
    # closed while it ran), or None.
    open_round: str | None = None
    # Set by the last ``search`` event when no round was started after it.
    finished: str | None = None  # when the search was finished
    paused: str | None = None  # when it was paused
    reason: str | None = None  # why
    round_of: dict[str, int] = dataclasses.field(default_factory=dict)  # session id -> round

    @property
    def state(self) -> str:
        if self.finished:
            return "finished"
        return "paused" if self.paused else "running"


def _spend(event: dict[str, Any]) -> float:
    """The larger of our estimate and Claude Code's own total, as the budget counts it."""
    found = 0.0
    for key in ("estimated_usd", "reported_usd"):
        value = event.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > found:
            found = float(value)
    return found if math.isfinite(found) else 0.0


def so_far(log: ResearchLog) -> SearchSoFar:
    """Fold the log into the state of the search. Pure: reads nothing but the log."""
    found = SearchSoFar()
    ended: dict[str, bool] = {}
    for event in log.events():
        kind, what, session_id = event["kind"], event.get("event"), str(event.get("session"))
        if kind == "session" and what == "start" and event.get("keep_going") is True:
            found.rounds += 1
            found.round_of[session_id] = found.rounds
            ended[session_id] = False
            found.finished = found.paused = found.reason = None
        elif kind == "session" and what == "end" and ended.get(session_id) is False:
            ended[session_id] = True
            runs = event.get("runs_used")
            found.runs += runs if isinstance(runs, int) and not isinstance(runs, bool) else 0
            found.usd += _spend(event)
        elif kind == "search" and what in ("finish", "pause"):
            stamp, reason = str(event.get("ts") or ""), str(event.get("reason") or "")
            found.finished = stamp if what == "finish" else None
            found.paused = stamp if what == "pause" else None
            found.reason = reason
    still_open = [session_id for session_id, done in ended.items() if not done]
    found.open_round = still_open[-1] if still_open else None
    return found


def round_number(session: Session) -> int:
    """Which round of the search this session is, counting from 1."""
    state = so_far(session.log)
    return state.round_of.get(session.session_id, state.rounds + 1)


# --- a round that was cut off -----------------------------------------------------
def _checkpoint_path(config: AgentConfig) -> Path:
    return config.state_dir / CHECKPOINT_FILE


def save_checkpoint(session: Session) -> None:
    """Note what the round in progress has used, in case the program is closed.

    A round's runs and spend go into the log when it ends. A round that is
    cut off (the window is closed, the computer restarts) never gets there,
    and without this note its spend would be missing from the totals the
    caps are held against.
    """
    path = _checkpoint_path(session.config)
    budget = session.budget
    note = {
        "session": session.session_id,
        "runs_used": budget.runs_used,
        "estimated_usd": round(budget.estimated_usd, 6),
        "reported_usd": budget.reported_usd,
    }
    try:
        scratch = path.with_suffix(".tmp")
        scratch.write_text(json.dumps(note), encoding="utf-8")
        os.replace(scratch, path)
    except OSError:
        pass  # a note that could not be written costs a little accuracy, not the round


def close_open_round(config: AgentConfig, log: ResearchLog) -> bool:
    """Give a round that was cut off its end in the log, from the last checkpoint.

    Returns whether there was one.
    """
    state = so_far(log)
    if state.open_round is None:
        return False
    note: dict[str, Any] = {}
    try:
        loaded = json.loads(_checkpoint_path(config).read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and loaded.get("session") == state.open_round:
            note = loaded
    except (OSError, ValueError):
        pass
    runs = note.get("runs_used")
    ResearchLog(config.log_path, session=state.open_round).append(
        "session",
        event="end",
        stop_reason="the program was closed while this round was running",
        runs_used=runs if isinstance(runs, int) and not isinstance(runs, bool) else 0,
        estimated_usd=_spend(note),
        reported_usd=None,
    )
    return True


# --- one search at a time ----------------------------------------------------------
class SearchLock:
    """Held by the one search that runs in a workspace.

    Two searches in one workspace would hand out the same run numbers and
    count each other's spend wrongly. The lock is the operating system's, on
    an open file, so it is gone the moment its process is, however it ends.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._handle: Any = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+")  # kept open for as long as the lock is held
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            handle.close()


def search_is_running(config: AgentConfig) -> bool:
    """Whether a search holds this workspace right now."""
    lock = SearchLock(config.state_dir / LOCK_FILE)
    if lock.acquire():
        lock.release()
        return False
    return True


# --- being told to stop --------------------------------------------------------------
def stop_file(config: AgentConfig) -> Path:
    return config.workdir / STOP_FILE


def read_stop_file(path: Path) -> str | None:
    """ "finish" or "pause" when the file is there, None when it is not.

    A file somebody made by hand, with nothing in it or anything else, asks
    for a pause: the choice that spends nothing.
    """
    try:
        word = path.read_text(encoding="utf-8", errors="replace").strip().lower()
    except FileNotFoundError:
        return None
    except OSError:
        return "pause"
    return "finish" if word == "finish" else "pause"


def request_stop(config: AgentConfig, finish: bool) -> str:
    """Ask the search running in this workspace to stop. Returns what to tell the human."""
    if not search_is_running(config):
        return f"No search is running in {config.workdir}, so there is nothing to stop. " + (
            "To score the shortlist of a paused search on validation and write its final "
            "report, use --finish."
            if finish
            else "A paused search carries on when its command is run again."
        )
    path = stop_file(config)
    path.write_text("finish\n" if finish else "pause\n", encoding="utf-8")
    after = (
        "Its shortlist is then scored on validation and the final report is written."
        if finish
        else "Nothing is scored on validation. The same command carries on later."
    )
    return (
        f"Asked the search in {config.workdir} to stop. It lets the training run in progress "
        f"finish first, which can take some minutes. {after}"
    )


class StopRequest:
    """Whether the person has asked the search to stop, and how.

    Three ways in: Ctrl+C in the terminal (``install`` takes over the signal),
    the stop file (``--stop`` and ``--pause`` write it), and the time limit
    of ``--max-hours``. ``finish`` says what the stop asks for: True to score
    validation and write the final report, False to pause, None when it has
    to be asked (Ctrl+C).

    One Ctrl+C is a stop that lets the training run in progress finish. A
    second (``hard``) ends that run. A third gives up on stopping cleanly and
    interrupts the program as Ctrl+C usually does.
    """

    def __init__(self, path: Path | None = None, deadline: float | None = None) -> None:
        self.presses = 0
        self.path = path
        self.deadline = deadline  # a time.time() value
        self.finish: bool | None = None
        self._reason: str | None = None
        self._looked = -math.inf
        self._previous: dict[int, Any] = {}

    @property
    def requested(self) -> bool:
        if self._reason is not None or self.presses:
            return True
        if self.deadline is not None and time.time() >= self.deadline:
            self._reason, self.finish = "the time limit was reached (--max-hours)", True
            return True
        now = time.monotonic()
        if self.path is not None and now - self._looked >= 1.0:
            self._looked = now
            word = read_stop_file(self.path)
            if word is not None:
                self.finish = word == "finish"
                self._reason = (
                    "stopped by the person running it (--stop)"
                    if self.finish
                    else "paused by the person running it (--pause)"
                )
                return True
        return False

    @property
    def reason(self) -> str | None:
        if self._reason is None and self.presses:
            return "stopped by the person running it (Ctrl+C)"
        return self._reason

    @property
    def hard(self) -> bool:
        return self.presses >= 2

    def press(self, *_: Any) -> None:
        # Runs as a signal handler: it only counts. Printing from here could
        # land in the middle of another print.
        self.presses += 1
        if self.presses >= 3:
            self.restore()
            raise KeyboardInterrupt

    def install(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return  # signals belong to the main thread; the stop file still works
        for name in ("SIGINT", "SIGBREAK"):
            number = getattr(signal, name, None)
            if number is not None:
                self._previous[number] = signal.signal(number, self.press)

    def restore(self) -> None:
        previous, self._previous = self._previous, {}
        for number, handler in previous.items():
            try:
                signal.signal(number, handler)
            except (ValueError, OSError):
                pass

    def clear_file(self) -> None:
        if self.path is not None:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass


def wait(seconds: float, stop: StopRequest, say: Any = None, sleep: Any = time.sleep) -> bool:
    """Sleep, waking for a stop request. Returns whether one came.

    By the clock on the wall, so that a wait for a limit to reset ends on
    time also when the computer slept through part of it.
    """
    until = time.time() + seconds
    next_word = time.time() + HEARTBEAT_S
    while True:
        if stop.requested:
            return True
        left = until - time.time()
        if left <= 0:
            return False
        if say is not None and time.time() >= next_word:
            next_word = time.time() + HEARTBEAT_S
            say(f"[harness] still waiting, {_duration(left)} to go. Ctrl+C stops the search.")
        sleep(min(0.5, left))


# --- how a round ended ------------------------------------------------------------
def classify(outcome: dict[str, Any]) -> str:
    """ "stopped", "ok", "limit", "transient" or "fatal": what to do after a round.

    ok: it ran to an end (finished, or used its budget or its turns).
    limit: a usage or rate limit; wait for it to reset.
    transient: an API or connection failure that waiting usually cures.
    fatal: one that it does not (no login, no credit, a refused request).
    """
    if outcome.get("stopped"):
        return "stopped"
    if not outcome.get("failed"):
        return "ok"
    status, error = outcome.get("api_error_status"), outcome.get("api_error")
    limit = outcome.get("rate_limit") or {}
    text = " ".join(
        str(outcome.get(key) or "") for key in ("error_text", "error", "stop_reason")
    ).lower()
    if (
        limit.get("status") == "rejected"
        or status == 429
        or error == "rate_limit"
        or any(word in text for word in LIMIT_WORDS)
    ):
        return "limit"
    if status in FATAL_STATUSES or error in FATAL_ERRORS or "clinotfounderror" in text:
        return "fatal"
    return "transient"


def wait_after(kind: str, outcome: dict[str, Any], failures: int, now: float) -> tuple[float, bool]:
    """(seconds to wait before the next round, whether the reset time was given).

    ``failures`` is how many rounds in a row have failed, this one included.
    """
    if kind == "limit":
        resets = (outcome.get("rate_limit") or {}).get("resets_at")
        if isinstance(resets, (int, float)) and not isinstance(resets, bool) and resets > now:
            return min(float(resets) - now + 60.0, MAX_LIMIT_WAIT_S), True
        schedule = LIMIT_WAITS_MIN
    else:
        schedule = TRANSIENT_WAITS_MIN
    return schedule[max(0, min(failures, len(schedule)) - 1)] * 60.0, False


def _duration(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    if minutes < 90:
        return f"{minutes} minute(s)"
    return f"{minutes / 60:.1f} hours"


def _clock(epoch: float) -> str:
    """A point in time as the person's own clock shows it."""
    return datetime.fromtimestamp(epoch).strftime("%a %H:%M")


# --- caps ----------------------------------------------------------------------------
def cap_reached(state: SearchSoFar, config: AgentConfig) -> str | None:
    """Why the search has reached a cap the person set, or None."""
    if config.total_runs and state.runs >= config.total_runs:
        return (
            f"the cap on training runs was reached ({state.runs} of {config.total_runs}, "
            "--total-runs)"
        )
    if config.total_budget_usd and state.usd >= config.total_budget_usd * CAP_REACHED_FRACTION:
        return (
            f"the cap on spend was reached (about ${state.usd:.2f} of "
            f"${config.total_budget_usd:.2f}, --total-budget)"
        )
    return None


def round_config(config: AgentConfig, state: SearchSoFar) -> AgentConfig:
    """The limits of the next round: the usual ones, or what the caps leave if that is less."""
    max_runs, budget_usd = config.max_runs, config.budget_usd
    if config.total_runs:
        max_runs = max(1, min(max_runs, config.total_runs - state.runs))
    if config.total_budget_usd:
        budget_usd = min(budget_usd, config.total_budget_usd - state.usd)
        budget_usd = max(budget_usd, 0.01)
    if (max_runs, budget_usd) == (config.max_runs, config.budget_usd):
        return config
    return dataclasses.replace(config, max_runs=max_runs, budget_usd=budget_usd)


def disk_problem(config: AgentConfig) -> str | None:
    """Why the search should not start another round for want of disk space, or None."""
    if not config.min_free_gb:
        return None
    try:
        free = shutil.disk_usage(config.workdir).free / 1e9
    except OSError:
        return None
    if free >= config.min_free_gb:
        return None
    return (
        f"the disk holding {config.workdir} has {free:.1f} GB free, less than the "
        f"{config.min_free_gb:g} GB asked for (min_free_gb). Every run keeps its scores; make "
        "room, or lower the setting, and run the command again"
    )


# --- what the researcher is given of the earlier rounds -------------------------------
def _verdicts(log: ResearchLog) -> dict[str, str]:
    """The last verdict the researcher gave on each run's hypothesis."""
    found: dict[str, str] = {}
    for note in log.notes():
        if note.get("run_id") and note.get("verdict"):
            found[str(note["run_id"])] = str(note["verdict"])
    return found


def _settings(record: RunRecord) -> str:
    return settings_line(
        {
            "model": record.model,
            "target": record.target,
            "horizon": record.horizon,
            "smooth_halflife": record.smooth_halflife,
            "params": record.params,
        }
    )


@dataclass
class FileSummary:
    """What was done with one strategy file over the whole search."""

    name: str
    runs: int = 0
    scored: int = 0
    best: RunRecord | None = None
    verdicts: Counter = dataclasses.field(default_factory=Counter)
    last_round: int = 0


def by_file(session: Session) -> list[FileSummary]:
    """One entry per strategy file tried on this data, the best on dev first."""
    metric = session.config.rank_by
    runs = on_data(session.log.runs(), session.data_tag())
    verdicts = _verdicts(session.log)
    rounds = so_far(session.log).round_of
    found: dict[str, FileSummary] = {}
    for record in runs.values():
        if record.baseline:
            continue
        # A blend has no file of its own: its "file" names its members.
        name = BLENDS if record.model == BLEND_MODEL else record.strategy_file
        entry = found.setdefault(name, FileSummary(name))
        entry.runs += 1
        entry.last_round = max(entry.last_round, rounds.get(record.session, 0))
        if record.run_id in verdicts:
            entry.verdicts[verdicts[record.run_id]] += 1
        value = record.metric(metric) if record.valid else None
        if value is None:
            continue
        entry.scored += 1
        if entry.best is None or value > entry.best.metric(metric):
            entry.best = record

    def strength(entry: FileSummary) -> float:
        return entry.best.metric(metric) if entry.best is not None else -math.inf

    return sorted(found.values(), key=strength, reverse=True)


def _file_line(session: Session, entry: FileSummary, baseline: RunRecord | None) -> str:
    metric = session.config.rank_by
    text = f"- {entry.name}: {entry.runs} run(s)"
    if entry.best is not None:
        value = entry.best.metric(metric)
        text += f", best {entry.best.run_id} with dev {metric} {fmt(value)}"
        base = baseline.metric(metric) if baseline is not None else None
        if base is not None:
            text += f" (lead {fmt(value - base, 2, True)}"
            test = lead_test(session, entry.best, baseline, "dev")
            text += f", paired t {test['tstat']:.2f})" if test else ")"
    else:
        text += ", none with a dev result"
    if entry.verdicts:
        said = ", ".join(f"{count} {verdict}" for verdict, count in entry.verdicts.items())
        text += f"; hypotheses: {said}"
    if entry.last_round:
        text += f"; last touched in round {entry.last_round}"
    return text


class _Tried:
    """What the two files on the tries are written from, gathered once."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.metric = session.config.rank_by
        self.runs = on_data(session.log.runs(), session.data_tag())
        self.baseline = latest_baseline(self.runs)
        self.base = self.baseline.metric(self.metric) if self.baseline is not None else None
        self.verdicts = _verdicts(session.log)
        self.rounds = so_far(session.log).round_of
        self.best_first = [r for r in ranked(self.runs, self.metric) if not r.baseline]
        self.flagged = [r for r in self.runs.values() if r.evaluated and not r.valid]
        self.failed = [r for r in self.runs.values() if r.status == "failed"]

    def table(self, records: list[RunRecord]) -> list[str]:
        if not records:
            return ["None yet.", ""]
        lines = [
            f"| Run | Round | Dev {self.metric} | Lead over baseline | Paired t | IC | Turnover | "
            "Strategy file | Model and settings | Hypothesis | It held? |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for record in records:
            value = record.metric(self.metric)
            lead = value - self.base if self.base is not None else None
            test = (
                lead_test(self.session, record, self.baseline, "dev")
                if self.baseline is not None
                else None
            )
            lines.append(
                f"| {record.run_id} | {self.rounds.get(record.session, '-')} | {fmt(value)} | "
                f"{fmt(lead, 2, True)} | {fmt(test['tstat'], 2) if test else 'n/a'} | "
                f"{fmt(record.metric('ic'), 4)} | {fmt(record.metric('turnover'), 1)} | "
                f"{flat(record.strategy_file, 80)} | {flat(_settings(record), 200)} | "
                f"{flat(record.hypothesis, 300)} | "
                f"{self.verdicts.get(record.run_id, 'not said')} |"
            )
        return [*lines, ""]


def render_tried(session: Session) -> str:
    """The search so far on one page, as text for the researcher.

    What was done with each strategy file, the best configurations and the
    latest ones. The page stays about the same length however long the search
    runs; every configuration is in ``every_run.md``. Dev results only:
    nothing here is read from a validation result or from the auditor's review.
    """
    found = _Tried(session)
    tries = found.best_first
    lines = [
        "# What this search has tried so far",
        "",
        "Written by the harness from the research log before each round. Dev results only. "
        f"{len(tries)} configuration(s) have a dev result, {len(found.failed)} run(s) failed "
        f"and {len(found.flagged)} were flagged invalid by the referee. Every configuration "
        "with a dev result is a try that counts: the more of them, the more the best of them "
        "is overfitted to dev.",
        "",
        f"This page is a summary. {EVERY_RUN_FILE} in this folder has every configuration, "
        "flagged run and failed run. It grows with the search, so search it (Grep for a "
        "feature name, a model or a strategy file) instead of reading it whole.",
        "",
    ]
    if found.baseline is not None:
        lines += [
            f"The 12-1 momentum baseline ({found.baseline.run_id}): "
            f"dev {found.metric} {fmt(found.base)}.",
            "",
        ]
    files = by_file(session)
    if files:
        lines += [f"## By strategy file, best first ({len(files)})", ""]
        lines += [_file_line(session, entry, found.baseline) for entry in files[:PAGE_FILES]]
        if len(files) > PAGE_FILES:
            lines.append(f"(and {len(files) - PAGE_FILES} more files, in {EVERY_RUN_FILE})")
        lines.append("")
    lines += [f"## The best on dev ({min(len(tries), PAGE_BEST)} of {len(tries)})", ""]
    lines += found.table(tries[:PAGE_BEST])
    if len(tries) > PAGE_BEST:
        have_result = {r.run_id for r in tries}
        in_log_order = [r for r in found.runs.values() if r.run_id in have_result]
        latest = in_log_order[-PAGE_LATEST:][::-1]
        lines += [f"## The latest {len(latest)} with a dev result, newest first", ""]
        lines += found.table(latest)
    return "\n".join(lines)


def render_every_run(session: Session) -> str:
    """Every configuration of this workspace on this data, as text for the researcher.

    Dev results only, like ``render_tried``.
    """
    found = _Tried(session)
    tries = found.best_first
    lines = [
        "# Every run of this search",
        "",
        "Written by the harness from the research log before each round. Dev results only. "
        "This file grows with the search: search it (Grep) instead of reading it whole. "
        f"The summary is in {TRIED_FILE}.",
        "",
    ]
    files = by_file(session)
    if len(files) > PAGE_FILES:
        lines += [f"## By strategy file, best first ({len(files)})", ""]
        lines += [_file_line(session, entry, found.baseline) for entry in files]
        lines.append("")
    lines += [f"## Every configuration with a dev result, best first ({len(tries)})", ""]
    lines += found.table(tries)
    if found.flagged:
        lines += [f"## Flagged invalid by the referee ({len(found.flagged)})", ""]
        for record in found.flagged:
            flags = (record.metrics or {}).get("flags") or []
            lines.append(
                f"- {record.run_id} ({flat(record.strategy_file, 80)}): {flat(flags, 200)} | "
                f"{flat(record.hypothesis, 200)}"
            )
        lines.append("")
    if found.failed:
        lines += [f"## Failed or rejected runs ({len(found.failed)})", ""]
        for record in found.failed:
            reason = (record.error or "").strip().splitlines()[0] if record.error else "unknown"
            lines.append(
                f"- {record.run_id} ({flat(_settings(record), 80)} on "
                f"{flat(record.strategy_file, 80)}): {flat(reason, 240)}"
            )
        lines.append("")
    return "\n".join(lines)


def render_notes(session: Session) -> str:
    """Every note the researcher left, oldest first, by round."""
    rounds = so_far(session.log).round_of
    notes = session.log.notes()
    lines = [
        "# Notes from every round of this search",
        "",
        "Written by the researcher of each round as it worked: reasoning, not verified "
        "results. The last note of a round is usually its handover. The newest notes are at "
        "the end. This file grows with the search: search it (Grep) or read its end.",
        "",
    ]
    if not notes:
        lines += ["No notes yet.", ""]
    shown = notes[-MAX_HISTORY_NOTES:]
    if len(notes) > len(shown):
        lines += [f"(the {len(notes) - len(shown)} oldest notes are not shown)", ""]
    for note in shown:
        ref = f" {note['run_id']}" if note.get("run_id") else ""
        if note.get("verdict"):
            ref += f", hypothesis {note['verdict']}"
        which = rounds.get(str(note.get("session")))
        where = f"round {which}" if which else "before the search"
        lines.append(f"- {str(note.get('ts', ''))[:16]} [{where}{ref}]: {note.get('text', '')}")
    lines.append("")
    return "\n".join(lines)


def write_history(session: Session) -> Path | None:
    """Write ``history/`` into the sandbox for the round about to start.

    The folder is the harness's: it is made afresh before every round, and a
    folder of that name the researcher made itself is moved aside, not
    deleted. A failure to write it must not cost the round.
    """
    folder = session.config.sandbox_dir / HISTORY_FOLDER
    try:
        if (folder / MARK).is_file():
            shutil.rmtree(folder, ignore_errors=True)
        if folder.exists():
            kept, number = folder.with_name(f"{folder.name}_own"), 2
            while kept.exists():
                kept, number = folder.with_name(f"{folder.name}_own_{number}"), number + 1
            folder.rename(kept)
        folder.mkdir(parents=True)
        (folder / MARK).write_text("Rewritten before every round. Changes here are lost.\n")
        (folder / TRIED_FILE).write_text(render_tried(session), encoding="utf-8")
        (folder / EVERY_RUN_FILE).write_text(render_every_run(session), encoding="utf-8")
        (folder / NOTES_FILE).write_text(render_notes(session), encoding="utf-8")
    except OSError:
        return None
    return folder


def clear_history(config: AgentConfig) -> None:
    """Remove a ``history/`` the harness wrote, for a session that is not a round."""
    folder = config.sandbox_dir / HISTORY_FOLDER
    if (folder / MARK).is_file():
        shutil.rmtree(folder, ignore_errors=True)


def kickoff_note(session: Session) -> str:
    """What the first message of a round says about the search it belongs to."""
    metric = session.config.rank_by
    runs = on_data(session.log.runs(), session.data_tag())
    baseline = latest_baseline(runs)
    tries = [r for r in ranked(runs, metric) if not r.baseline]
    failed = sum(1 for r in runs.values() if r.status == "failed")
    number = round_number(session)
    lines = [
        f"This is round {number} of a search that keeps going until the person running it "
        f"stops it. Over all rounds so far, {len(tries)} configuration(s) have a dev result "
        f"and {failed} run(s) failed."
    ]
    files = by_file(session)
    if files:
        lines.append(
            f"What was tried, by strategy file, best first (the summary is in "
            f"{HISTORY_FOLDER}/{TRIED_FILE}, every run in {HISTORY_FOLDER}/{EVERY_RUN_FILE}, "
            f"every note in {HISTORY_FOLDER}/{NOTES_FILE}):"
        )
        lines += [_file_line(session, entry, baseline) for entry in files[:MAX_KICKOFF_FILES]]
        if len(files) > MAX_KICKOFF_FILES:
            lines.append(f"(and {len(files) - MAX_KICKOFF_FILES} more files)")
    if number > 1:
        lines.append(
            "Read the last handover note in the log above, then choose what this round tests."
        )
    return "\n".join(lines)


# --- the report --------------------------------------------------------------------
def report_lines(session: Session) -> list[str]:
    """The line of the report on the search this workspace's rounds belong to, if any."""
    state = so_far(session.log)
    if not state.rounds:
        return []
    text = (
        f"- Search that keeps going (`--keep-going`): {state.rounds} round(s) so far, "
        f"{state.runs} training run(s) and about ${state.usd:.2f} of model spend over all of "
        "them, at API prices. "
    )
    if state.finished:
        text += (
            f"Finished {state.finished[:16].replace('T', ' ')} UTC: {state.reason}. The "
            "shortlist was scored on validation then."
        )
    elif state.paused:
        text += (
            f"Paused {state.paused[:16].replace('T', ' ')} UTC: {state.reason}. Validation is "
            "scored when the search is finished (`--finish`), not before."
        )
    else:
        text += (
            "Still running when this was written: validation is scored when the search ends, "
            "not before."
        )
    return [text]


def mark_finished(session: Session, reason: str) -> None:
    """Record that a search was finished by a command other than its own loop."""
    state = so_far(session.log)
    if state.rounds and not state.finished:
        session.log.append("search", event="finish", reason=reason)


# --- the loop -------------------------------------------------------------------------
@dataclass
class Ending:
    """How a search came to stop: finish (score validation), pause, or ask (None)."""

    finish: bool | None
    reason: str
    failed: bool = False


def natural_end(state: SearchSoFar, config: AgentConfig, dry: int) -> Ending | None:
    """The search has reached a cap, or the researcher has run out of ideas."""
    reached = cap_reached(state, config)
    if reached:
        return Ending(True, reached)
    if dry >= MAX_DRY_ROUNDS:
        return Ending(
            True,
            f"the researcher trained nothing in {dry} rounds in a row: it found nothing left "
            "worth a run",
        )
    return None


def ask_whether_to_finish(session: Session, console: Any) -> bool:
    """After Ctrl+C: finish (score validation) or pause? Pause unless the person says yes."""
    cfg, state = session.config, so_far(session.log)
    if cfg.quiet or not sys.stdin or not sys.stdin.isatty():
        return False
    splits = session.splits
    shortlist = (
        f"The best {cfg.shortlist} on dev are then scored on validation "
        f"({splits.validation_start} to {splits.validation_end}), the one look this search "
        "gets, and the final report is written."
        if cfg.shortlist
        else "Validation scoring is off (shortlist 0), so only the final report is written."
    )
    print(
        f"\n[harness] The search is stopped after {state.rounds} round(s) and {state.runs} "
        f"training run(s).\n          Finish it now? {shortlist}\n"
        "            y = finish\n"
        "            n = pause: nothing is scored, and the same command carries on later",
        flush=True,
    )
    for _ in range(3):
        try:
            answer = input("          [y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print(flush=True)
            return False
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
    return False


def _round_header(session: Session, number: int, state: SearchSoFar) -> str:
    metric = session.config.rank_by
    runs = on_data(session.log.runs(), session.data_tag())
    order = [r for r in ranked(runs, metric) if not r.baseline]
    baseline = latest_baseline(runs)
    text = (
        f"\n[harness] round {number} begins ({datetime.now().strftime('%a %H:%M')}). So far: "
        f"{len(order)} configuration(s) scored on dev, {state.runs} training run(s), about "
        f"${state.usd:.2f}"
    )
    if order:
        best = order[0]
        text += f". Best on dev: {best.run_id}, {metric} {fmt(best.metric(metric))}"
        if baseline is not None:
            text += f" (baseline {fmt(baseline.metric(metric))})"
    cfg = session.config
    return text + f". This round: up to {cfg.max_runs} runs and ${cfg.budget_usd:.2f}."


def _how_to_stop(config: AgentConfig) -> str:
    return (
        "[harness] to stop: Ctrl+C in this window (it then asks whether to finish or pause), "
        f"or from another window `python -m agent.run --workdir {config.workdir} --stop` to "
        "finish and the same with `--pause` to pause"
    )


def run_keep_going(config: AgentConfig, transport: Any = None) -> tuple[Session, dict[str, Any]]:
    """Run rounds until the search is stopped, then finish or pause it. Blocking.

    ``transport`` is for tests: a callable that makes a transport for each round.
    """
    config.ensure_dirs()
    lock = SearchLock(config.state_dir / LOCK_FILE)
    if not lock.acquire():
        raise ValueError(
            f"a search is already running in {config.workdir}. One workspace takes one search "
            "at a time: stop that one first (`python -m agent.run --stop`), or give this one "
            "another --workdir."
        )
    # Ctrl+C is a request here, so it must not kill the training run in
    # progress by itself (see agent/training.py).
    shield_from_console(True)
    try:
        return _search(config, transport)
    finally:
        shield_from_console(False)
        allow_training()
        lock.release()


def _search(config: AgentConfig, transport: Any) -> tuple[Session, dict[str, Any]]:
    from . import run as driver  # the driver imports this module too

    class RoundConsole(driver.Console):
        """Also notes, after every step, what the round has used so far."""

        def show(self, message: Any, session: Session) -> None:
            super().show(message, session)
            if isinstance(message, (driver.UserMessage, driver.ResultMessage)):
                save_checkpoint(session)

    console = RoundConsole(config.quiet)
    started = time.time()
    if read_stop_file(stop_file(config)) is not None:
        stop_file(config).unlink(missing_ok=True)
        console.say("[harness] a stop request left over from an earlier search was cleared")
    base = driver.open_session(config, console)
    log = base.log
    if close_open_round(config, log):
        console.say(
            "[harness] the last round of this search was cut off (the program was closed "
            "while it ran). Its runs are in the log, and the search carries on from there."
        )
    before = so_far(log)
    if before.rounds:
        console.say(
            f"[harness] carrying on a search of {before.rounds} round(s), {before.runs} "
            f"training run(s) and about ${before.usd:.2f} so far"
            + (f" ({before.state}: {before.reason})" if before.reason else "")
        )
    looked = [
        r for r in on_data(log.runs(), base.data_tag()).values() if r.validated and not r.baseline
    ]
    if looked:
        console.say(
            f"[harness] note: {len(looked)} configuration(s) in this workspace were already "
            "scored on validation. Searching on and scoring again when this search ends is "
            "another look at the same years; the report counts every one, and a result found "
            "by looking until it is good is worth less each time."
        )
    caps = [
        f"${config.total_budget_usd:.2f} in all" if config.total_budget_usd else "",
        f"{config.total_runs} training runs in all" if config.total_runs else "",
        f"{config.max_hours:g} hours from now" if config.max_hours else "",
    ]
    caps = [cap for cap in caps if cap]
    console.say(
        "[harness] keeps going until stopped. Each round: up to "
        f"{config.max_runs} runs, ${config.budget_usd:.2f} and {config.max_turns} turns. "
        + (f"Caps on the whole search: {', '.join(caps)}." if caps else "No cap on the whole.")
    )
    console.say(_how_to_stop(config))
    log.append(
        "search",
        event="start",
        total_budget_usd=config.total_budget_usd,
        total_runs=config.total_runs,
        max_hours=config.max_hours,
    )

    deadline = started + config.max_hours * 3600 if config.max_hours else None
    stop = StopRequest(stop_file(config), deadline)
    current = base
    outcome: dict[str, Any] = {}
    ending: Ending | None = None
    failures = dry = 0
    try:
        driver.train_baseline(base, console)
        stop.install()
        while True:
            state = so_far(log)
            # What the person asked for comes first: a pause asked for while
            # the search waited is a pause, also when a cap has been reached.
            if stop.requested:
                ending = Ending(stop.finish, stop.reason or driver.STOPPED)
                break
            ending = natural_end(state, config, dry)
            if ending is not None:
                break
            problem = disk_problem(config)
            if problem:
                ending = Ending(False, problem, failed=True)
                break

            current = base.successor(round_config(config, state))
            allow_training()
            write_history(current)
            console.say(_round_header(current, state.rounds + 1, state))
            outcome = anyio.run(
                driver.run_session,
                current,
                transport() if callable(transport) else transport,
                console,
                stop,
            )
            save_checkpoint(current)
            kind = classify(outcome)
            trained = current.budget.runs_used
            console.say(
                f"[harness] round {state.rounds + 1} ended: {outcome.get('stop_reason')} "
                f"({current.budget.status_line()})"
            )
            # The report on disk follows the search. No validation is scored here.
            driver.write_report(current, outcome)
            driver._file_in_library(current, console)

            if kind == "stopped":
                ending = Ending(stop.finish, stop.reason or driver.STOPPED)
                break
            if kind == "ok":
                failures = 0
                dry = dry + 1 if trained == 0 else 0
                continue
            if kind == "fatal":
                ending = Ending(
                    False,
                    f"a round could not run: {outcome.get('stop_reason')}. Waiting does not "
                    "cure this kind of failure (the login, the API key or its credit)",
                    failed=True,
                )
                break
            failures = 1 if trained else failures + 1
            if failures > MAX_FAILURES:
                ending = Ending(
                    False,
                    f"{MAX_FAILURES} rounds in a row failed, the last with: "
                    f"{outcome.get('stop_reason')}",
                    failed=True,
                )
                break
            seconds, named = wait_after(kind, outcome, failures, time.time())
            if named:
                failures = 0  # a limit that says when it resets is not a failure to count
            what = "a usage limit was reached" if kind == "limit" else "the round failed"
            limit = (outcome.get("rate_limit") or {}).get("type")
            console.say(
                f"[harness] {what}"
                + (f" ({limit})" if kind == "limit" and limit else "")
                + f": {outcome.get('stop_reason')}. Waiting {_duration(seconds)}, until "
                f"{_clock(time.time() + seconds)}"
                + (", when the limit resets" if named else "")
                + ", then carrying on. Ctrl+C stops the search."
            )
            log.append("search", event="wait", why=kind, seconds=round(seconds), failures=failures)
            wait(seconds, stop, console.say)
    except KeyboardInterrupt:
        # A third Ctrl+C, or one before the search was listening for it.
        stop_training()
        ending = Ending(False, "interrupted from the keyboard")
        console.say("\n[harness] interrupted")
    finally:
        stop.restore()
    return _end(current, outcome, ending, stop, console, driver)


def _end(
    session: Session,
    outcome: dict[str, Any],
    ending: Ending,
    stop: StopRequest,
    console: Any,
    driver: Any,
) -> tuple[Session, dict[str, Any]]:
    """Finish the search (the one look at validation) or pause it, and write the report."""
    stop.clear_file()
    cfg, log = session.config, session.log
    finish = ending.finish
    if finish is None:
        finish = ask_whether_to_finish(session, console)
    outcome = {k: v for k, v in outcome.items() if k not in ("shortlist_errors", "audit")}
    outcome["stop_reason"] = ending.reason
    outcome["failed"] = ending.failed
    try:
        if finish:
            console.say(
                f"\n[harness] the search ends: {ending.reason}. Scoring the shortlist on "
                "validation now, once"
            )
            driver.score_and_audit(session, outcome, console)
            log.append("search", event="finish", reason=ending.reason)
        else:
            log.append("search", event="pause", reason=ending.reason)
            console.say(
                f"\n[harness] the search is paused: {ending.reason}. Validation was not "
                "scored and nothing was audited."
            )
    finally:
        # Also reached when the scoring itself is interrupted.
        driver.write_report(session, outcome)
        driver._file_in_library(session, console)
    state = so_far(log)
    console.say(
        f"[harness] the search so far: {state.rounds} round(s), {state.runs} training run(s), "
        f"about ${state.usd:.2f}"
    )
    console.say(f"[harness] report: {cfg.report_path}")
    if not finish:
        console.say(
            "[harness] to carry on, run the same command again. To finish instead (score the "
            f"shortlist on validation, final report): python -m agent.run --workdir "
            f"{cfg.workdir} --finish"
        )
    return session, outcome


__all__ = [
    "HISTORY_FOLDER",
    "SearchLock",
    "SearchSoFar",
    "StopRequest",
    "classify",
    "kickoff_note",
    "mark_finished",
    "render_every_run",
    "render_notes",
    "render_tried",
    "report_lines",
    "request_stop",
    "run_keep_going",
    "so_far",
    "wait_after",
    "write_history",
]

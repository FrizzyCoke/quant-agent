"""Daily predictions: what the model you follow would hold next, written down beforehand.

    python -m agent.predict --workdir runs\\w1 --run r012 --update    (the first time)
    python -m agent.predict --workdir runs\\w1 --update               (every day after)

A backtest scores a model on days it could, in principle, have been tuned
on. This command starts the one record that cannot have that flaw. Each day
it takes the model you chose, makes its scores from prices up to the last
close, and saves the ranking and the book it implies **before** the close at
which that book would be traded. A model, a researcher or a later version of
this code can no more have seen those days than you could have: they had not
happened. Nothing is bought or sold, and nothing here talks to a broker.

What it does, in order
----------------------
1. Reads the latest prices (with ``--update`` it downloads them first, into a
   folder of its own, so that the cache your research runs on is not touched
   and the results in your workspace stay comparable).
2. Fits the chosen run's recipe the way it was tested: on everything from the
   start of train up to 35 days before the start of the current two-year
   period (``referee.splits.live_period``), and scores the last day with it.
   A blend fits each member and combines them with the weights it was given
   for the time after dev; a run made by the ``trade_rules`` tool uses the
   scores of the run it is based on and its own rules.
3. Turns the scores into the book of the run's trade rules, given the books
   of the days before (a stock that is held is kept until it has left the
   keep zone, so yesterday's book matters).
4. Writes ``predictions/picks/<date>.csv`` and ``predictions/latest.md`` and
   adds one line to ``predictions/record.jsonl``.

The sealed test period
----------------------
Prices from 2024 on are the test period, which no research code can read. A
prediction for tomorrow needs them, as inputs. So this command reads them
through a door of its own (``data.store.read_sealed_inputs``), which logs
every read and leaves the seal where it is, and it keeps to three rules:

* It never scores anything. No return of any pick is worked out here, not
  for today and not for an earlier day; the referee is never called; no
  figure of how a fit did is computed or printed.
* It keeps the scores of the latest day only. The scores of earlier days
  that a fit makes in passing (to warm up a smoothing) are deleted with the
  rest of the working files, so no ranking of a day that has already
  happened is ever stored.
* Its copy of the prices lives only as long as the command runs.

So the test period stays what it was, and the record grows next to it, one
day at a time, from the day you start. Scoring the record (the step towards
trading with pretend money) is not part of this command.

The record
----------
``record.jsonl`` is only ever added to. Every line carries the fingerprint
(SHA-256) of the line before it and of the picks file it stands for, so an
edit, a day taken out of the middle or a changed file shows up with
``--verify`` (the end does not: days taken off it, or a last line
written again before another follows it. ``--status`` prints the
fingerprint of the last line, to keep somewhere else). A day has
one entry: the first that was saved (``--repair`` can take off the last
day's entry when a crash left it unfinished, and says so in the record). An
entry saved after the close it was
meant for says ``"on_time": false``, stays in the record, and takes no part
in the books of later days. A day without an on-time entry is a day on
which the book of the day before is simply kept; whoever scores the record
later has to read it the same way.

This protects against accidents and against fooling yourself. It proves
nothing to somebody else: whoever can write the folder can write it all
again. ``--status`` prints the fingerprint of the last line; send it to
yourself now and then if you want a record others could trust.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data.edgar import plain_output
from referee.engine import long_short_weights
from referee.portfolio import build_book, describe_rules, trailing_volatility

from . import market_days
from .blendmath import NORMALISE_CHOICES, blend_scores
from .book import book_of_baseline, is_market, rules_of, standard_rules
from .config import BOOK_CHOICES, COLUMN_GROUPS, UNIVERSE_CHOICES, AgentConfig, Period
from .interfaces import BackendError, load_backend
from .research_log import ResearchLog, RunRecord
from .runner import (
    LIVE_PHASE,
    LIVE_PREDICTIONS,
    OLD_ID_ORDER,
    SMOOTH_WARMUP_HALFLIVES,
    VALIDATION_PREDICTIONS,
    smooth_scores,
)
from .session import Session
from .settings import SettingsError, find_settings, load_settings
from .training import (
    CUT_SHORT,
    PACKAGE_PARENT,
    RequestError,
    _private_dirs,
    _run_phase,
    isolation_setting,
    ran_out_of_time,
    ticker_seed,
    was_cut_short,
)

RECORD_FILE = "record.jsonl"
FOLLOWING_FILE = "following.json"
LATEST_FILE = "latest.md"
PICKS_DIR = "picks"
MODEL_DIR = "model"
EARLIER_DIR = "earlier"
# Under the workspace's state folder: the copy of the prices the fits read and
# their working files. Removed when the command ends, however it ends.
WORK_DIR = "live"
PENDING_DIR = "pending"  # a choice of model on its way into the record
PRICE_FOLDERS_FILE = "price_folders.txt"
LOCK_FILE = "predict.lock"
PICKS_COLUMNS = ("ticker", "score", "rank", "weight", "previous_weight", "action")
FORMAT_VERSION = 1

# The day's data counts as incomplete when it has fewer than this share of the
# tradable stocks of the day before: a download that caught the vendor halfway
# through its update. Nothing is saved from such a day. (A stock list changes
# by a few names in a hundred at a month end, never by this much.)
MIN_SHARE_OF_YESTERDAY = 0.95
# ... nor for a few names: a short list can lose one or two in a day.
MAX_GONE_NAMES = 2
# The check made when a model is chosen (see ``self_check``): the least rank
# correlation with the run's stored scores, and the least share of the stocks
# that have a stored score for which there must be a new one.
CHECK_MIN_CORRELATION = 0.98
CHECK_MIN_COVERAGE = 0.9
# Calendar days of closing prices kept from before the first day of the
# record, for the volatility that risk="inverse_vol" weighs by.
VOLATILITY_LEAD_DAYS = 130
# The time a demo run pretends it is, on the day given with --as-of: late in
# the evening in New York, after that day's close and before the next.
PRETEND_HOUR_UTC = 23


class PredictError(Exception):
    """The command cannot go on. The message is for the person at the console."""


# --- small tools ------------------------------------------------------------------
def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _iso(day: Any) -> str:
    return pd.Timestamp(day).date().isoformat()


def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _write(path: Path, data: bytes) -> None:
    """Write a whole file or nothing: a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    spare = path.with_name(path.name + ".part")
    with spare.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    spare.replace(path)


@contextlib.contextmanager
def data_dir(path: Path | None):
    """Point the data layer at another price cache while the command runs."""
    from data import store

    before = os.environ.get(store.DATA_DIR_ENV_VAR)
    if path is not None:
        os.environ[store.DATA_DIR_ENV_VAR] = str(path)
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(store.DATA_DIR_ENV_VAR, None)
        else:
            os.environ[store.DATA_DIR_ENV_VAR] = before


# --- the record -------------------------------------------------------------------
def read_record(pred_dir: Path) -> list[dict[str, Any]]:
    """Every entry of the record, oldest first. Raises when a line cannot be read."""
    path = pred_dir / RECORD_FILE
    if not path.is_file():
        return []
    entries = []
    for number, line in enumerate(path.read_bytes().split(b"\n"), start=1):
        if not line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        if not isinstance(entry, dict):
            raise PredictError(
                f"line {number} of {path} is not an entry of the record. Nothing was changed; "
                "see `python -m agent.predict --verify`."
            )
        entries.append(entry)
    return entries


def record_head(pred_dir: Path) -> str:
    """The fingerprint of the last line of the record: '' for an empty one."""
    path = pred_dir / RECORD_FILE
    if not path.is_file():
        return ""
    lines = [line for line in path.read_bytes().split(b"\n") if line]
    return sha256(lines[-1]) if lines else ""


def append_entry(pred_dir: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Add one line to the record, chained to the line before it."""
    path = pred_dir / RECORD_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {**entry, "prev": record_head(pred_dir)}
    line = json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    # Bytes, so that the line ends the same way on every system and its
    # fingerprint is the same wherever it is checked.
    with path.open("ab") as handle:
        handle.write(line + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    return entry


def verify_record(pred_dir: Path) -> tuple[list[str], list[str]]:
    """Check the record against itself and its files. Returns (problems, remarks).

    A problem means the record is not what was written at the time: a line
    was changed, removed or put in, a picks file no longer has the content
    its entry names, or the description of the model that is followed (its
    settings, rules and code) is not the one written down when it was
    chosen. A remark is something to know that breaks nothing.

    What this cannot see is the end of the record taken off cleanly: its
    last days removed, lines and files both. Nothing that is left points
    past the end. The fingerprint ``--status`` prints is what pins the end.
    """
    problems: list[str] = []
    remarks: list[str] = []
    if (pred_dir / PENDING_DIR).is_dir():
        remarks.append(
            "a change of model was interrupted (the computer stopped in the middle of it). "
            "`python -m agent.predict --repair`, or the next daily run, finishes or drops it; "
            "until then the description of the model may not match the record"
        )
    path = pred_dir / RECORD_FILE
    if not path.is_file():
        if (pred_dir / FOLLOWING_FILE).is_file():
            problems.append(f"{FOLLOWING_FILE} is there, but no line of the record chose a model")
        return problems, ["there is no record yet"]
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        problems.append(
            "the last line of the record is cut off (if the computer stopped while it was "
            "being written, `python -m agent.predict --repair` takes that line off)"
        )
    previous = ""
    seen: dict[str, int] = {}
    last_date = ""
    named: set[str] = set()
    follows: list[tuple[int, dict[str, Any]]] = []
    for number, line in enumerate([part for part in raw.split(b"\n") if part], start=1):
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        if not isinstance(entry, dict):
            problems.append(f"line {number} cannot be read")
            previous = sha256(line)
            continue
        if entry.get("prev") != previous:
            problems.append(
                f"line {number} does not follow the line before it: a line was changed, "
                "removed or put in at or before this place"
            )
        previous = sha256(line)
        if entry.get("kind") == "follow":
            follows.append((number, entry))
        if entry.get("kind") != "picks":
            continue
        day = str(entry.get("signal_date"))
        if day in seen:
            problems.append(f"{day} has two entries (lines {seen[day]} and {number})")
        seen[day] = number
        if day < last_date:
            problems.append(f"line {number} ({day}) comes after a later day ({last_date})")
        last_date = max(last_date, day)
        name = str(entry.get("picks_file"))
        named.add(Path(name).name)
        if name != f"{PICKS_DIR}/{day}.csv":
            problems.append(f"line {number}: {name} is not where the picks of {day} are kept")
            continue
        file = pred_dir / name
        if not file.is_file():
            problems.append(f"line {number}: the picks file {name} is missing")
        elif sha256(file.read_bytes()) != entry.get("picks_sha256"):
            problems.append(f"line {number}: {name} is not the file that was saved on the day")
    picks = pred_dir / PICKS_DIR
    if picks.is_dir():
        for file in sorted(picks.glob("*.csv")):
            if file.name not in named:
                remarks.append(
                    f"{PICKS_DIR}/{file.name} has no entry in the record and is not part of it"
                )
    # The model that is followed, and the ones followed before it: each is
    # described in a file whose fingerprint its "follow" line carries, and
    # that file carries the fingerprints of the code.
    for position, (number, entry) in enumerate(follows):
        current = position == len(follows) - 1
        folder = (
            pred_dir
            if current
            else pred_dir / EARLIER_DIR / f"{int(entry.get('segment') or 0):02d}-{entry.get('run')}"
        )
        where = folder.relative_to(pred_dir).as_posix()
        name = FOLLOWING_FILE if current else f"{where}/{FOLLOWING_FILE}"
        file = folder / FOLLOWING_FILE
        if not file.is_file():
            if current:
                problems.append(f"line {number}: {name} is missing")
            else:
                remarks.append(f"{name}, the model followed earlier, is no longer there")
            continue
        data = file.read_bytes()
        if sha256(data) != entry.get("following_sha256"):
            problems.append(
                f"line {number}: {name} is not the description that was written when "
                f"{entry.get('run')} was chosen (its settings, rules or weights were changed)"
            )
            continue
        for part in json.loads(data)["recipe"]["components"]:
            code = folder / MODEL_DIR / part["file"]
            if not code.is_file() or sha256(code.read_bytes()) != part["sha256"]:
                text = f"{(folder / MODEL_DIR).relative_to(pred_dir).as_posix()}/{part['file']}"
                problems.append(f"line {number}: {text} is not the code that was followed")
    if not follows and (pred_dir / FOLLOWING_FILE).is_file():
        problems.append(f"{FOLLOWING_FILE} is there, but no line of the record chose a model")
    return problems, remarks


def repair_record(pred_dir: Path, now: datetime) -> tuple[list[str], bool]:
    """Take off the end of a record that a crash left unfinished.

    Returns what was done, in words, and whether the record is whole after it.

    Two things a power cut can leave: a last line that was not written to
    its end, and a last entry whose picks file never reached the disk whole.
    Each is taken off, nothing else is touched, and a line saying so is
    added, so that the record shows it was repaired. What is taken off is
    kept beside the record: the lines, and the picks file if there was one.

    At most ONE day's entry goes, the last. A crash cannot leave more than
    that, so more than that is not a repair, and a record with an earlier
    day's file missing or changed stays a record with a problem.
    """
    path = pred_dir / RECORD_FILE
    if not path.is_file():
        return ["There is no record to repair."], not verify_record(pred_dir)[0]
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    tail = lines.pop()  # what follows the last end of line: nothing, in a whole record
    lines = [line for line in lines if line]
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    removed: list[bytes] = []
    why: list[str] = []
    set_aside: Path | None = None
    if tail:
        removed.append(tail)
        why.append("an unfinished last line")
    while lines:
        try:
            entry = json.loads(lines[-1])
        except ValueError:
            entry = None
        if not isinstance(entry, dict):
            removed.append(lines.pop())
            why.append("a last line that could not be read")
            continue
        day = str(entry.get("signal_date"))
        name = f"{PICKS_DIR}/{day}.csv"
        # Only a file in the place this command keeps picks in is ever looked
        # at or moved, whatever the line says.
        if entry.get("kind") == "picks" and entry.get("picks_file") == name and _is_day(day):
            file = pred_dir / name
            whole = file.is_file() and sha256(file.read_bytes()) == entry.get("picks_sha256")
            if not whole:
                removed.append(lines.pop())
                why.append(f"the entry of {day}, whose picks file is not whole")
                if file.is_file():
                    set_aside = pred_dir / f"record.removed-{stamp}.{day}.csv"
                    os.replace(file, set_aside)
        break
    if not removed:
        problems, _ = verify_record(pred_dir)
        if problems:
            return [
                "The end of the record is whole, so nothing was taken off.",
                f"The record has problems this cannot repair: {problems[0]}",
            ], False
        return ["The end of the record is whole: nothing was taken off."], True
    kept = pred_dir / f"record.removed-{stamp}.txt"
    kept.write_bytes(b"\n".join(reversed(removed)) + b"\n")
    _write(path, b"".join(line + b"\n" for line in lines))
    append_entry(
        pred_dir,
        {
            "kind": "repair",
            "saved_utc": _utc(now),
            "taken_off": why,
            "kept_in": kept.name,
            "picks_kept_in": None if set_aside is None else set_aside.name,
        },
    )
    done = [f"Taken off the record: {text}." for text in why]
    done.append(f"What was taken off is kept in {kept}.")
    if set_aside is not None:
        done.append(f"The picks file that did not match its entry is kept as {set_aside}.")
    problems, _ = verify_record(pred_dir)
    done.append(
        "The record is as it was written again."
        if not problems
        else f"The record still has problems that this cannot repair: {problems[0]}"
    )
    return done, not problems


def _is_day(text: str) -> bool:
    try:
        return pd.Timestamp(text).strftime("%Y-%m-%d") == text
    except (TypeError, ValueError):
        return False


def picks_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [entry for entry in entries if entry.get("kind") == "picks"]


# --- what is followed ---------------------------------------------------------------
def read_following(pred_dir: Path) -> dict[str, Any] | None:
    path = pred_dir / FOLLOWING_FILE
    if not path.is_file():
        return None
    try:
        following = json.loads(path.read_bytes())
    except ValueError:
        following = None
    if not isinstance(following, dict) or following.get("version") != FORMAT_VERSION:
        raise PredictError(
            f"{path} is not a description this version of the command wrote. Move the "
            f"{pred_dir.name} folder away to start a new record."
        )
    return following


def read_sources(pred_dir: Path, following: dict[str, Any]) -> dict[str, str]:
    """The code of the model that is followed, checked against its fingerprints."""
    sources: dict[str, str] = {}
    for part in following["recipe"]["components"]:
        path = pred_dir / MODEL_DIR / part["file"]
        if not path.is_file():
            raise PredictError(f"the code of the model that is followed is missing: {path}")
        data = path.read_bytes()
        if sha256(data) != part["sha256"]:
            raise PredictError(
                f"{path} is not the code that was followed when the record began. Put the "
                "file back, or choose the model again with --run and --switch."
            )
        sources[part["run"]] = data.decode("utf-8")
    return sources


def session_settings(log: ResearchLog, record: RunRecord) -> tuple[dict[str, Any], str]:
    """The data settings of the session that made a run, and where they were found.

    Every session writes them to the log when it starts. For a run whose
    session start is not in the log, the settings of the workspace's last
    session stand in, and the second value says so.
    """
    last: dict[str, Any] | None = None
    for event in log.events():
        if event["kind"] != "session" or event.get("event") != "start":
            continue
        data = event.get("data")
        if not isinstance(data, dict):
            continue
        if record.session and event.get("session") == record.session:
            return data, "the run's session"
        last = data
    if last is None:
        raise PredictError(
            f"the log of this workspace does not say which data {record.run_id} was made on "
            "(no session recorded its settings), so its predictions cannot be made on the "
            "same stocks. Runs made by `python -m agent.run` can be followed."
        )
    return last, "the last session of the workspace"


def book_for(runs: dict[str, RunRecord], record: RunRecord, settings: dict[str, Any]) -> str:
    """The book of the session that made a run (see ``agent.run.recorded_book``)."""
    book = settings.get("book")
    if book in BOOK_CHOICES:
        return book
    beside = [r for r in runs.values() if r.baseline and r.data_tag == record.data_tag]
    return book_of_baseline(beside[-1]) if beside else "long_short"


def candidates(runs: dict[str, RunRecord]) -> list[RunRecord]:
    """Runs a person would sensibly follow: those that were scored on validation."""
    return [r for r in runs.values() if r.status == "trained" and not r.baseline and r.validation]


def _candidates_text(runs: dict[str, RunRecord]) -> str:
    found = candidates(runs)
    if not found:
        return (
            "No run of this workspace has been scored on validation yet. Any trained run "
            "can be followed, but only a shortlisted one has shown anything outside dev."
        )
    lines = ["Runs of this workspace that were scored on validation (see its report.md):"]
    lines += [f"  {r.run_id}  {r.model}  {r.strategy_file}" for r in found]
    return "\n".join(lines)


def prepare_following(
    config: AgentConfig, run_id: str, segment: int
) -> tuple[dict[str, Any], dict[str, str]]:
    """Describe the model to follow from a run of the workspace. Writes nothing.

    Returns the description (what goes into ``following.json``) and the code
    of each run it needs, by run id.
    """
    log = ResearchLog(config.log_path)
    runs = log.runs()
    record = runs.get(run_id)
    if record is None:
        raise PredictError(
            f"there is no run {run_id!r} in {config.workdir}.\n{_candidates_text(runs)}"
        )
    if record.status != "trained":
        raise PredictError(f"{run_id} failed in training, so it has no model to follow")
    if is_market(record):
        raise PredictError(
            f"{run_id} is the market baseline: it gives every stock the same score, so it "
            "picks nothing"
        )
    if record.evaluated and not record.valid:
        raise PredictError(f"{run_id} was flagged as invalid by the referee")
    owner = record
    if record.based_on:
        owner = runs.get(record.based_on)
        if owner is None or owner.status != "trained":
            raise PredictError(
                f"{run_id} trades the scores of {record.based_on}, which is not in the log"
            )
    blend = None
    members = [owner]
    if owner.blend is not None:
        info = owner.blend
        weights = {
            str(name): float(weight)
            for name, weight in (info.get("validation_weights") or {}).items()
            if isinstance(weight, int | float) and weight > 0
        }
        # The log keeps the weights to four decimals. A fitted blend's
        # validation scores were made with a few digits more.
        normalise = owner.params.get("normalise")
        if not weights or normalise not in NORMALISE_CHOICES:
            raise PredictError(
                f"the log does not say how the blend {owner.run_id} combines its members"
            )
        missing = [name for name in weights if name not in runs]
        if missing:
            raise PredictError(f"members of the blend {owner.run_id} are not in the log: {missing}")
        members = [runs[name] for name in weights]
        blend = {
            "weights": weights,
            "normalise": normalise,
            "smooth_halflife": float(owner.smooth_halflife or 0.0),
        }
    components = []
    sources: dict[str, str] = {}
    for member in members:
        path = config.runs_dir / member.run_id / "strategy.py"
        if not path.is_file():
            raise PredictError(
                f"the code of {member.run_id} is no longer in the workspace ({path})"
            )
        source = path.read_text(encoding="utf-8")
        sources[member.run_id] = source
        components.append(
            {
                "run": member.run_id,
                "file": f"{member.run_id}.py",
                "sha256": sha256(source.encode("utf-8")),
                "strategy_file": member.strategy_file,
                "model": member.model,
                "params": member.params,
                "target": member.target,
                "horizon": int(member.horizon),
                "smooth_halflife": float(member.smooth_halflife or 0.0),
                # How the hidden ticker ids were dealt out when it was trained
                # (agent/runner.py): the rows of a fit are in that order.
                "id_order": str((member.train or {}).get("id_order") or OLD_ID_ORDER),
            }
        )
    settings, settings_from = session_settings(log, record)
    book = book_for(runs, record, settings)
    universe = settings.get("universe")
    tickers = settings.get("tickers")
    rules = record.trade_rules or standard_rules(book)
    following = {
        "version": FORMAT_VERSION,
        "run": run_id,
        "segment": segment,
        "strategy_file": record.strategy_file,
        "based_on": record.based_on,
        "scored_on_validation": bool(record.validation),
        "settings_from": settings_from,
        "data": {
            "universe": universe if universe in UNIVERSE_CHOICES else "stocks",
            "tickers": tickers if isinstance(tickers, list) else None,
            "start": settings.get("start") if isinstance(settings.get("start"), str) else None,
            "demo": bool(settings.get("demo")),
            "groups": [key for key in COLUMN_GROUPS if settings.get(key)],
        },
        "book": book,
        # None: the referee's own long-short book, which has no rules to name.
        "rules": rules,
        "rules_text": describe_rules(rules_of(book, record.trade_rules)),
        "recipe": {"components": components, "blend": blend},
    }
    return following, sources


def commit_following(
    pred_dir: Path,
    following: dict[str, Any],
    sources: dict[str, str],
    now: datetime,
) -> None:
    """Make ``following`` the model of the record from here on.

    In three steps, so that a crash at any point leaves a folder the next
    start can put right (``settle_pending``): the description and the code
    are written to ``pending/``; the "follow" line is added to the record,
    which is the moment the choice is made; then they are moved into place.
    """
    old = read_following(pred_dir)
    pending = pred_dir / PENDING_DIR
    shutil.rmtree(pending, ignore_errors=True)
    for part in following["recipe"]["components"]:
        _write(pending / MODEL_DIR / part["file"], sources[part["run"]].encode("utf-8"))
    following = {**following, "followed_since_utc": _utc(now)}
    # Keys in the order they were put in: a blend's members are combined in
    # the order of its weights, and the last digit of a sum depends on it.
    data = (json.dumps(following, indent=2) + "\n").encode()
    _write(pending / FOLLOWING_FILE, data)  # last: with it, what is pending is whole
    if old is not None:
        # A copy of the model followed so far goes aside, under its number.
        aside = pred_dir / EARLIER_DIR / f"{int(old['segment']):02d}-{old['run']}"
        shutil.rmtree(aside, ignore_errors=True)
        aside.mkdir(parents=True)
        if (pred_dir / MODEL_DIR).is_dir():
            shutil.copytree(pred_dir / MODEL_DIR, aside / MODEL_DIR)
        shutil.copyfile(pred_dir / FOLLOWING_FILE, aside / FOLLOWING_FILE)
    append_entry(
        pred_dir,
        {
            "kind": "follow",
            "segment": following["segment"],
            "run": following["run"],
            "saved_utc": _utc(now),
            "following_sha256": sha256(data),
            "replaces": None if old is None else old["run"],
        },
    )
    settle_pending(pred_dir)


def settle_pending(pred_dir: Path) -> str | None:
    """Finish, or undo, a choice of model that a crash interrupted. Says which, if any.

    What is in ``pending/`` becomes the followed model if the record's last
    "follow" line names it by its fingerprint (the choice was made; only the
    moving was left). Otherwise the choice never reached the record, and
    what is pending is thrown away.
    """
    pending = pred_dir / PENDING_DIR
    if not pending.is_dir():
        return None
    staged = pending / FOLLOWING_FILE
    chosen = None
    record = pred_dir / RECORD_FILE
    if staged.is_file() and record.is_file():
        for line in record.read_bytes().split(b"\n"):
            try:
                entry = json.loads(line) if line else None
            except ValueError:
                entry = None
            if isinstance(entry, dict) and entry.get("kind") == "follow":
                chosen = entry
    done = None
    if chosen is not None and chosen.get("following_sha256") == sha256(staged.read_bytes()):
        if (pending / MODEL_DIR).is_dir():
            shutil.rmtree(pred_dir / MODEL_DIR, ignore_errors=True)
            os.replace(pending / MODEL_DIR, pred_dir / MODEL_DIR)
        os.replace(staged, pred_dir / FOLLOWING_FILE)
        done = f"the choice of {chosen.get('run')} was in the record and is now in place"
    elif staged.is_file() or any(pending.iterdir()):
        done = "a choice of model that never reached the record was dropped"
    shutil.rmtree(pending, ignore_errors=True)
    return done


# --- the prices ---------------------------------------------------------------------
@dataclass
class Facts:
    """What the command keeps of the price panel once the panel itself is let go."""

    signal_date: pd.Timestamp
    days: pd.DatetimeIndex
    # Tradable tickers with a price on the signal date: the ones a score counts for.
    allowed: list[str]
    rows_today: int
    rows_before: int
    closes: pd.DataFrame | None = field(default=None, repr=False)


def _tradable_rows(panel: pd.DataFrame, day: pd.Timestamp) -> pd.Index:
    from data import store

    rows = panel.xs(day, level="date")
    keep = rows["close"].notna()
    if store.UNIVERSE_COLUMN in rows.columns:
        keep &= rows[store.UNIVERSE_COLUMN].fillna(False).astype(bool)
    return rows.index[keep.to_numpy()]


def facts_of(panel: pd.DataFrame, closes_from: pd.Timestamp | None) -> Facts:
    days = panel.index.get_level_values("date").unique().sort_values()
    today = days[-1]
    allowed = _tradable_rows(panel, today)
    before = _tradable_rows(panel, days[-2]) if len(days) > 1 else allowed
    closes = None
    if closes_from is not None:
        dates = panel.index.get_level_values("date")
        closes = panel.loc[dates >= closes_from, "close"].unstack("ticker").sort_index()
    return Facts(today, days, sorted(map(str, allowed)), len(allowed), len(before), closes)


def update_live_data(live_dir: Path, research_dir: Path, groups: list[str]) -> list[str]:
    """Download today's files and build the price cache predictions are made from.

    The cache is built in ``live_dir`` with the stock list settings of the
    research cache, which is left as it is. Returns remarks for the record.
    """
    from data import sharadar, store

    if not sharadar.is_sharadar_cache(research_dir):
        raise PredictError(
            f"--update builds the prices with the Sharadar loader, and the price cache at "
            f"{research_dir} was not built by it. Build a cache with today's prices yourself "
            "and name its folder with --data-dir."
        )
    if "announcements" in groups:
        raise PredictError(
            "the model that is followed reads the announcement scores, and those cannot be "
            "brought up to date by --update: new announcements have to be fetched and scored "
            "by the language model first. Following such a model day by day is not built yet."
        )
    meta = store.read_meta(research_dir)
    cache = live_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "data.sharadar",
        "--start",
        str(meta["start"]),
        "--size",
        str(int(meta["universe_size"])),
        "--watchlist",
        str(int(meta["watchlist_size"])),
        "--raw-dir",
        str(live_dir / "raw"),
    ]
    command += ["--fundamentals"] if "fundamentals" in groups else []
    command += ["--events"] if "events" in groups else []
    print(f"Downloading the latest prices into {live_dir} (the research cache is not touched).")
    print("This fetches the whole price table again and takes as long as the first download.")
    sys.stdout.flush()
    env = {**os.environ, store.DATA_DIR_ENV_VAR: str(cache)}
    started = pd.Timestamp.now(tz="UTC").floor("s")
    code = subprocess.run(command, cwd=PACKAGE_PARENT, env=env, check=False).returncode
    # The loader ends with 1 when it wrote the cache and its checks found
    # problems. Python ends with 1 as well when the loader crashed. What
    # tells them apart is whether a cache was written in this run.
    new_meta = store.read_meta(cache)
    built = built_at(cache)
    fresh = built is not None and built >= started
    if code not in (0, 1) or not fresh:
        raise PredictError(
            "the download or the build of the latest prices failed (see above), and the "
            f"prices in {cache} are not from this run. Nothing was saved for today."
        )
    if code == 1 and new_meta.get("checks_ok") is not False:
        # The prices were written and their checks passed, and the loader
        # still ended with an error: it stopped in a later step.
        raise PredictError(
            "the loader stopped with an error after it had written the prices (see above). "
            "Nothing was saved for today."
        )
    if code == 1:
        return ["the loader's checks found problems in the downloaded prices"]
    return []


def built_at(cache: Path) -> pd.Timestamp | None:
    """When a price cache was built (UTC), if it says."""
    from data import store

    try:
        built = pd.Timestamp(store.read_meta(cache).get("built_at_utc"))
    except (TypeError, ValueError, OSError):
        return None
    if built is pd.NaT:
        return None
    return built.tz_localize("UTC") if built.tzinfo is None else built.tz_convert("UTC")


def note_price_folder(pred_dir: Path, folder: Path) -> None:
    """Remember where the latest prices are kept, for the sandbox of later research.

    ``Session.protected_dirs`` reads this list: strategy code of a research
    session in this workspace is kept out of these folders, wherever they are.
    """
    path = pred_dir / PRICE_FOLDERS_FILE
    known = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    if str(folder) not in known:
        _write(path, ("\n".join([*known, str(folder)]) + "\n").encode("utf-8"))


# --- scores -------------------------------------------------------------------------
def _warmup_days(following: dict[str, Any]) -> int:
    blend = following["recipe"]["blend"]
    halflife = float(blend["smooth_halflife"]) if blend else 0.0
    return math.ceil(SMOOTH_WARMUP_HALFLIVES * halflife) if halflife > 0 else 0


def _score_component(
    session: Session,
    part: dict[str, Any],
    source: str,
    prices_path: Path,
    period: Period,
    extra_protected: list[Path],
) -> tuple[pd.Series, dict[str, Any]]:
    """Fit one run's recipe for ``period`` and return its scores from the period's start."""
    out_dir = session.config.state_dir / WORK_DIR / f"{part['run']}-{period.start}"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    snapshot = out_dir / "strategy.py"
    snapshot.write_text(source, encoding="utf-8")
    splits = session.splits
    job = {
        "phase": LIVE_PHASE,
        "prices_path": str(prices_path),
        "strategy_path": str(snapshot),
        "out_dir": str(out_dir),
        "model": part["model"],
        "params": part["params"],
        "target": part["target"],
        "horizon": part["horizon"],
        "smooth_halflife": part["smooth_halflife"],
        "id_order": part.get("id_order") or OLD_ID_ORDER,
        "seed": 0,
        "n_jobs": max(1, min(4, os.cpu_count() or 1)),
        "splits": {
            "train_start": splits.train_start,
            "fit_end": splits.fit_end,
            "dev_start": splits.dev_start,
            "train_end": splits.train_end,
            "validation_start": splits.validation_start,
            "validation_end": splits.validation_end,
        },
        "periods": {LIVE_PHASE: [period._asdict()]},
        "protected_dirs": [str(p) for p in [*session.protected_dirs(), *extra_protected]],
        "private_dirs": [str(p) for p in _private_dirs()],
    }
    # The features are computed in a process of their own, as in a session
    # (agent/isolated.py), unless QUANT_AGENT_ISOLATION says otherwise.
    try:
        isolation = isolation_setting()
    except RequestError as exc:
        raise PredictError(str(exc)) from exc
    if isolation:
        job["isolation"] = isolation
    timeout_s = session.config.train_timeout_s
    result, _ = _run_phase(job, timeout_s, ticker_seed(session, source))
    path = out_dir / LIVE_PREDICTIONS
    if not result.get("ok") or not path.is_file() or path.is_symlink():
        raise PredictError(
            f"the model of {part['run']} could not be fitted: {_why_no_scores(result, timeout_s)}"
        )
    frame = pd.read_parquet(path)
    if list(frame.columns) != ["date", "ticker", "score"]:
        # The names are not shown: the file lay where the strategy code could write.
        raise PredictError(f"the scores of {part['run']} are not in the columns they should be")
    frame["date"] = pd.to_datetime(frame["date"])
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce").astype("float64")
    return frame.set_index(["date", "ticker"])["score"].sort_index(), result


# The kinds of error whose name is shown when a fit on the latest prices
# fails: the harness's own word for code it refused, and Python's and numpy's
# own errors. The name of any other kind is a text the strategy code chose
# (``type("any words at all", (Exception,), {})`` makes one), so it could
# carry whatever the code had worked out from the latest prices.
SHOWN_ERROR_KINDS = frozenset(
    {
        "rejected",
        "StrategyError",
        "ValueError",
        "KeyError",
        "TypeError",
        "IndexError",
        "AttributeError",
        "ZeroDivisionError",
        "FloatingPointError",
        "OverflowError",
        "MemoryError",
        "RuntimeError",
        "RecursionError",
        "ImportError",
        "ModuleNotFoundError",
        "NameError",
        "AssertionError",
        "NotImplementedError",
        "LinAlgError",
    }
)


def _why_no_scores(result: dict[str, Any], timeout_s: int) -> str:
    """Why a fit on the latest prices gave no scores, in words that are all the harness's own.

    The result was written by a process that ran strategy code with the
    latest prices in front of it. Its error text is, or may quote, that
    code's words, and so is the name of the error, so neither is shown and
    neither is trusted to say what happened: that a stop or the time limit
    ended the fit is taken from what ``_run_phase`` saw. Of the name, only
    one out of a fixed list is passed on.
    """
    if was_cut_short(result):
        return CUT_SHORT
    if ran_out_of_time(result):
        return f"training timed out after {timeout_s}s"
    if not result.get("error"):
        return "no scores were written"
    kind = result.get("error_type")
    if kind is None:
        shown = "a process that ended without a result"
    elif isinstance(kind, str) and kind in SHOWN_ERROR_KINDS:
        shown = kind
    else:
        shown = "an error of the strategy code's own kind"
    return (
        f"the fit stopped ({shown}). The message is not shown, because the code "
        "was looking at the latest prices. `python -m agent.run --rerun` runs the "
        "same code on the research data, where its messages can be read."
    )


def period_of(session: Session, day: pd.Timestamp) -> tuple[Period, pd.Timestamp]:
    """The walk-forward period whose model scores ``day``, and where that walk begins.

    After validation the periods are those of ``referee.splits.live_period``
    and the walk begins with the test period. A day of validation has the
    period it was tested in (for the check made when a model is chosen).
    """
    splits = session.splits
    if day >= pd.Timestamp(splits.test_start):
        return session.backend.live_period(day), pd.Timestamp(splits.test_start)
    for period in splits.validation_periods:
        if pd.Timestamp(period.start) <= day <= pd.Timestamp(period.end):
            return period, pd.Timestamp(splits.validation_start)
    raise PredictError(f"{_iso(day)} lies in no period a model makes scores for")


def make_scores(
    session: Session,
    following: dict[str, Any],
    sources: dict[str, str],
    prices_path: Path,
    days: pd.DatetimeIndex,
    day: pd.Timestamp,
    extra_protected: list[Path] | None = None,
) -> tuple[pd.Series, list[dict[str, Any]]]:
    """The followed model's scores for ``day``, made the way a walk-forward test makes them.

    Each run of the recipe is fitted on everything up to the ``fit_end`` of
    the period ``day`` lies in, and scores that period from its start up to
    ``day``. That is the runner's own walk, so a run's scores, its smoothing
    included, are the ones a test of this period would store.

    A blend smooths its combined scores over time, and in a test that
    average runs on across the day a new period begins, over scores the
    earlier period's model made. So when ``day`` is within
    ``SMOOTH_WARMUP_HALFLIVES`` half-lives of its period's start, the earlier
    period's model is fitted too and scores the days before the start. The
    average is never taken back past the first day of the walk (the start of
    the test period, or of validation for the check): a test starts cold
    there as well.

    The result holds every day that was needed; the caller keeps ``day`` and
    drops the rest. Also returned: one line per fit, for the record.
    """
    recipe = following["recipe"]
    day = pd.Timestamp(day)
    current, walk_start = period_of(session, day)
    start = pd.Timestamp(current.start)
    jobs = [Period(current.fit_end, current.start, _iso(day))]
    warm = _warmup_days(following)
    wanted = start
    if warm:
        wanted = max(days[max(0, int(days.searchsorted(day)) - warm)], walk_start)
        before = days[days < start]
        if wanted < start and len(before) and before[-1] >= walk_start:
            earlier, _ = period_of(session, before[-1])
            jobs.insert(0, Period(earlier.fit_end, earlier.start, _iso(before[-1])))
    scores: dict[str, pd.Series] = {}
    fits: list[dict[str, Any]] = []
    for part in recipe["components"]:
        pieces = []
        for job in jobs:
            piece, result = _score_component(
                session, part, sources[part["run"]], prices_path, job, extra_protected or []
            )
            pieces.append(piece)
            fits.append(
                {
                    "run": part["run"],
                    "fit_end": job.fit_end,
                    "n_train_rows": _count(result.get("n_train_rows")),
                    "n_features": _count(result.get("n_features")),
                }
            )
        joined = pd.concat(pieces).sort_index()
        scores[part["run"]] = joined[joined.index.get_level_values("date") >= min(wanted, start)]
    blend = recipe["blend"]
    if blend is None:
        return scores[recipe["components"][0]["run"]], fits
    first = min(series.index.get_level_values("date").min() for series in scores.values())
    combined = blend_scores(scores, [((first, day), blend["weights"])], blend["normalise"])
    return smooth_scores(combined, float(blend["smooth_halflife"])).rename("score"), fits


def _count(value: Any) -> int | None:
    """A count from a fit's result for the record, and nothing but a count."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def scores_on(scores: pd.Series, day: pd.Timestamp) -> pd.Series:
    """One day's scores by ticker, without the missing ones."""
    dates = scores.index.get_level_values("date")
    found = scores[dates == day]
    return found.droplevel("date").dropna().astype("float64")


def self_check(
    session: Session,
    following: dict[str, Any],
    sources: dict[str, str],
    prices_path: Path,
    days: pd.DatetimeIndex,
    extra_protected: list[Path] | None = None,
) -> dict[str, Any]:
    """Whether this command makes the scores the run was tested with.

    The path that will make tomorrow's scores is run for the last day of
    validation, on the prices predictions are made from, and what comes out
    is set beside the scores the run stored for that day when it was trained.
    Scores against scores: no return is involved, so this is not a look at
    how the run did in validation. On the prices it was trained on the two
    are the same. On prices downloaded since, earlier dividends have moved
    the adjusted history a little, so the ranking is asked to agree almost
    everywhere, and the two sets of stocks to be nearly the same. A miss
    means the predictions would come from other data, another stock list or
    another model than the one that was tested.
    """
    stored_path = session.config.runs_dir / following["run"] / VALIDATION_PREDICTIONS
    if not stored_path.is_file():
        return {"status": "skipped", "why": "the run has no stored validation scores"}
    stored = pd.read_parquet(stored_path)
    stored["date"] = pd.to_datetime(stored["date"])
    last = session.splits.validation_periods[-1]
    inside = days[(days >= pd.Timestamp(last.start)) & (days <= pd.Timestamp(last.end))]
    common = inside.intersection(pd.DatetimeIndex(stored["date"].unique()))
    if not len(common):
        return {
            "status": "skipped",
            "why": "the prices predictions are made from do not cover the end of validation",
        }
    day = common[-1]
    made, _ = make_scores(session, following, sources, prices_path, days, day, extra_protected)
    new = scores_on(made, day)
    old = stored[stored["date"] == day].set_index("ticker")["score"].astype("float64").dropna()
    both = new.index.intersection(old.index)
    correlation = float("nan")
    if len(both) >= 3:
        correlation = float(new[both].rank().corr(old[both].rank()))
    # Both ways: the stocks that were scored then must be scored now, and no
    # crowd of others with them (a wider stock list than the run was tested on).
    coverage = len(both) / max(len(old), len(new), 1)
    passed = (
        math.isfinite(correlation)
        and correlation >= CHECK_MIN_CORRELATION
        and coverage >= CHECK_MIN_COVERAGE
    )
    return {
        "status": "passed" if passed else "failed",
        "day": _iso(day),
        "rank_correlation": None if not math.isfinite(correlation) else round(correlation, 6),
        "stocks_compared": len(both),
        "stocks_stored": len(old),
        "stocks_made": len(new),
    }


# --- the book -----------------------------------------------------------------------
def read_picks(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"ticker": str, "action": str}, keep_default_na=False)
    if tuple(frame.columns) != PICKS_COLUMNS:
        raise PredictError(f"{path} does not have the columns of a picks file")
    for name in ("score", "rank", "weight", "previous_weight"):
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame


def earlier_scores(
    pred_dir: Path, entries: list[dict[str, Any]], segment: int, before: pd.Timestamp
) -> dict[pd.Timestamp, pd.Series]:
    """The saved scores of this model's earlier days that were written down in time."""
    found: dict[pd.Timestamp, pd.Series] = {}
    for entry in picks_entries(entries):
        day = pd.Timestamp(entry["signal_date"])
        if entry.get("segment") != segment or not entry.get("on_time") or day >= before:
            continue
        path = pred_dir / str(entry["picks_file"])
        if not path.is_file() or sha256(path.read_bytes()) != entry.get("picks_sha256"):
            raise PredictError(
                f"{path} is not the file the record names for {_iso(day)}. Nothing was "
                "saved; see `python -m agent.predict --verify`."
            )
        picks = read_picks(path)
        found[day] = picks.set_index("ticker")["score"].dropna()
    return found


def book_today(
    rules: dict[str, Any] | None,
    history: dict[pd.Timestamp, pd.Series],
    today: pd.Series,
    facts: Facts,
) -> pd.DataFrame:
    """Today's weights and those of the day before, from the scores written down so far.

    The referee's own rules (``referee.portfolio.build_book``) are run over
    the days of the record. A day with no entry saved in time repeats the
    scores of the day before, which leaves the book as it was. Prices do not
    come into it: weights are not let drift with what the stocks did, so no
    return of a pick is worked out here. For rules that look at the ranking
    every day, as the standard ones do, the result is the book the referee
    would build; with ``rebalance_every`` above 1 or a ``band`` it is the
    book as it was last set, without the drift in between.
    """
    day = facts.signal_date
    first = min(history) if history else day
    calendar = facts.days[(facts.days >= first) & (facts.days <= day)]
    calendar = calendar.union(pd.DatetimeIndex(list(history))).union(pd.DatetimeIndex([day]))
    rows = {**history, day: today}
    names = sorted(set().union(*(series.index for series in rows.values())))
    table = pd.DataFrame(np.nan, index=calendar, columns=names)
    last: pd.Series | None = None
    for when in calendar:
        last = rows.get(when, last)
        if last is not None:
            table.loc[when, last.index] = last.to_numpy()
    if rules is None:
        weights = long_short_weights(table)
    else:
        volatility = None
        if rules.get("risk") == "inverse_vol":
            if facts.closes is None:
                raise PredictError("the volatilities the trade rules weigh by were not kept")
            marks = facts.closes.where(np.isfinite(facts.closes) & (facts.closes > 0)).ffill()
            volatility = trailing_volatility(marks).reindex(index=calendar, columns=names)
        weights, _ = build_book(table, table.notna() * 0.0, rules, volatility)
    now = weights.iloc[-1]
    before = weights.iloc[-2] if len(weights) > 1 else now * 0.0
    return pd.DataFrame({"weight": now, "previous_weight": before})


def _action(weight: float, previous: float) -> str:
    if previous == 0 and weight == 0:
        return ""
    if previous == 0:
        return "buy" if weight > 0 else "short"
    if weight == 0:
        return "sell" if previous > 0 else "cover"
    if (weight > 0) != (previous > 0):
        return "buy" if weight > 0 else "short"
    return "hold"


def picks_table(today: pd.Series, book: pd.DataFrame) -> pd.DataFrame:
    """One row per stock that has a score today or was held yesterday, best first."""
    rank = today.rank(ascending=False, method="min")
    held = book[(book["weight"] != 0) | (book["previous_weight"] != 0)].index
    names = today.index.union(held)
    table = pd.DataFrame(
        {
            "score": today.reindex(names),
            "rank": rank.reindex(names),
            "weight": book["weight"].reindex(names).fillna(0.0),
            "previous_weight": book["previous_weight"].reindex(names).fillna(0.0),
        }
    )
    table["action"] = [
        _action(w, p) for w, p in zip(table["weight"], table["previous_weight"], strict=True)
    ]
    table.index.name = "ticker"
    table = table.reset_index()
    return table.sort_values(
        ["rank", "ticker"], na_position="last", ignore_index=True, kind="stable"
    )


def picks_csv(table: pd.DataFrame) -> bytes:
    lines = [",".join(PICKS_COLUMNS)]
    for row in table.itertuples(index=False):
        score = "" if pd.isna(row.score) else repr(float(row.score))
        rank = "" if pd.isna(row.rank) else str(int(row.rank))
        lines.append(
            f"{row.ticker},{score},{rank},{row.weight:.8f},{row.previous_weight:.8f},{row.action}"
        )
    return ("\n".join(lines) + "\n").encode("ascii")


# --- telling the person ------------------------------------------------------------
def _local(moment: datetime) -> str:
    return moment.astimezone().strftime("%Y-%m-%d %H:%M")


def latest_text(following: dict[str, Any], entry: dict[str, Any], table: pd.DataFrame) -> str:
    close = datetime.fromisoformat(entry["trade_close_utc"])
    new_york = close.astimezone(market_days.EXCHANGE_ZONE).strftime("%H:%M")
    held = table[table["weight"] != 0].sort_values(
        ["weight", "rank"], ascending=[False, True], kind="stable"
    )
    lines = [
        f"# Predictions from the close of {entry['signal_date']}",
        "",
        f"Model followed: {following['run']} ({following['strategy_file']}). "
        f"Trade rules: {following['rules_text']}.",
        "",
        f"These are for trading at the close of **{entry['trade_date']}** "
        f"({new_york} New York time, {_local(close)} on this computer's clock).",
        "",
    ]
    if entry["on_time"]:
        lines.append(f"Saved {_local(datetime.fromisoformat(entry['saved_utc']))}: in time.")
    else:
        lines.append(
            f"**Saved late** ({_local(datetime.fromisoformat(entry['saved_utc']))}, after that "
            "close). The entry is in the record and marked late; it does not count as a "
            "prediction made beforehand, and later books are built without it."
        )
    if entry.get("clock") != "real":
        lines.append("")
        lines.append(
            "Made-up prices and a pretended date (a demo): this shows how the record works, "
            "nothing else."
        )
    for remark in entry.get("remarks") or []:
        lines += ["", f"Note: {remark}."]
    lines += [
        "",
        f"{entry['n_scored']} stocks have a score; the book holds {entry['n_held']}.",
        "",
        "## Changes from the book of the day before",
        "",
    ]
    for word in ("buy", "sell", "short", "cover"):
        names = sorted(table.loc[table["action"] == word, "ticker"])
        if names:
            lines.append(f"- {word}: {', '.join(names)}")
    if not table["action"].isin(["buy", "sell", "short", "cover"]).any():
        lines.append("- none")
    lines += ["", "## The book", "", "| stock | weight | rank | score | |", "|---|---|---|---|---|"]
    for row in held.itertuples(index=False):
        rank = "" if pd.isna(row.rank) else str(int(row.rank))
        score = "" if pd.isna(row.score) else f"{row.score:.4g}"
        lines.append(f"| {row.ticker} | {row.weight:.2%} | {rank} | {score} | {row.action} |")
    lines += [
        "",
        f"Every stock with its score: `{entry['picks_file']}`.",
        "",
        "Nothing was bought or sold, and nothing here says how these picks will do or how "
        "earlier ones did: this command only writes predictions down before the fact.",
        "",
    ]
    return "\n".join(lines)


def status_text(pred_dir: Path) -> str:
    following = read_following(pred_dir)
    if following is None:
        return f"No model is followed in {pred_dir.parent} yet. Choose one with --run."
    entries = picks_entries(read_record(pred_dir))
    on_time = [entry for entry in entries if entry.get("on_time")]
    lines = [
        f"Following {following['run']} ({following['strategy_file']}) since "
        f"{following.get('followed_since_utc', '?')}.",
        f"Trade rules: {following['rules_text']}.",
        f"Days in the record: {len(entries)}, of which saved in time: {len(on_time)}.",
    ]
    if entries:
        last = entries[-1]
        word = "in time" if last.get("on_time") else "LATE"
        lines.append(
            f"Last entry: scores from the close of {last['signal_date']}, for trading at the "
            f"close of {last['trade_date']}, saved {last['saved_utc']} ({word})."
        )
    lines.append(f"Fingerprint of the record so far: {record_head(pred_dir) or '(empty)'}")
    return "\n".join(lines)


# --- the command --------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m agent.predict",
        description="Save what the model you follow would hold next, before the market "
        "moves. Builds a record of predictions nobody could have seen the outcome of. "
        "Nothing is bought or sold, nothing is scored, and the test period stays sealed.",
    )
    parser.add_argument(
        "--workdir", type=Path, help="The workspace whose run is followed (as for agent.run)."
    )
    parser.add_argument(
        "--run",
        help="The run to follow, for example r012. Needed the first time only; the choice "
        "is kept in the workspace's predictions folder.",
    )
    parser.add_argument(
        "--switch",
        action="store_true",
        help="With --run: follow another run from now on. The record keeps both, and the "
        "new model starts from an empty book.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Download the latest prices from Sharadar first, into the folder of --live-dir.",
    )
    parser.add_argument(
        "--live-dir",
        type=Path,
        help="Where the latest prices are kept, apart from the research cache "
        "(default: data/live in the repository).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Make the predictions from this price cache instead (one you built yourself).",
    )
    parser.add_argument(
        "--as-of",
        help="Demo workspaces only: pretend the made-up prices end on this day, YYYY-MM-DD.",
    )
    parser.add_argument(
        "--no-check",
        action="store_true",
        help="When choosing a run: skip the check that this command makes the scores the "
        "run was tested with (it costs one more fit).",
    )
    parser.add_argument(
        "--status", action="store_true", help="Say what is followed and how far the record goes."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check that the record and its files are as they were written.",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        help="After a crash or power cut: take an unfinished last line off the record, or a "
        "last entry whose picks file never reached the disk, and note it in the record.",
    )
    parser.add_argument(
        "--train-timeout", type=int, help="Seconds one fit may take (default: as in settings)."
    )
    parser.add_argument(
        "--settings",
        type=Path,
        help="Settings file to take the workdir and train_timeout_s from (default: "
        "settings.toml here, if there is one).",
    )
    return parser.parse_args(argv)


def base_config(args: argparse.Namespace) -> AgentConfig:
    file = find_settings(args.settings)
    found = load_settings(file) if file is not None else {}
    values = {
        key: found[key] for key in ("workdir", "train_timeout_s", "memory_dir") if key in found
    }
    if args.workdir is not None:
        values["workdir"] = args.workdir
    if args.train_timeout is not None:
        if args.train_timeout < 1:
            raise PredictError("--train-timeout must be at least 1 second")
        values["train_timeout_s"] = args.train_timeout
    return AgentConfig(goal="daily predictions", **values)


def session_config(base: AgentConfig, following: dict[str, Any]) -> AgentConfig:
    data = following["data"]
    return AgentConfig(
        goal=base.goal,
        workdir=base.workdir,
        memory_dir=base.memory_dir,
        train_timeout_s=base.train_timeout_s,
        universe=data["universe"],
        tickers=data["tickers"],
        start=data["start"],
        demo=bool(data["demo"]),
        book=following["book"],
        **{key: key in data["groups"] for key in COLUMN_GROUPS},
    )


def _default_live_dir() -> Path:
    from data import store

    return Path(store.__file__).resolve().parent / "live"


def _say(text: str = "") -> None:
    print(text)
    sys.stdout.flush()


def run(args: argparse.Namespace, now: datetime | None = None) -> int:
    """The command. Returns 0 (saved in time, or nothing to do) or 1 (see ``main``)."""

    base = base_config(args)
    pred_dir = base.predictions_dir
    if args.verify:
        problems, remarks = verify_record(pred_dir)
        for text in remarks:
            _say(f"note: {text}")
        for text in problems:
            _say(f"PROBLEM: {text}")
        if problems:
            _say(f"The record in {pred_dir} is NOT as it was written: {len(problems)} problems.")
            return 1
        _say(f"The record in {pred_dir} is as it was written.")
        _say(f"Fingerprint of the record so far: {record_head(pred_dir) or '(empty)'}")
        return 0
    if args.status:
        _say(status_text(pred_dir))
        return 0
    if args.switch and not args.run:
        raise PredictError("--switch goes with --run: name the run to follow from now on")
    if not base.log_path.is_file():
        raise PredictError(
            f"{base.workdir} is not a workspace with research in it (no research log). Name "
            "the folder you gave agent.run with --workdir."
        )
    lock = _lock(base)
    if lock is False:
        raise PredictError(
            "another `python -m agent.predict` is at work in this workspace. Nothing was "
            "done; start again when it has finished."
        )
    try:
        return _run_locked(args, base, pred_dir, now)
    finally:
        if lock is not None:
            lock.release()


def _lock(base: AgentConfig) -> Any:
    """One command at a time per workspace. None when the system offers no lock."""
    try:
        from .keepgoing import SearchLock
    except ImportError:  # the agent's extra packages are not installed
        return None
    lock = SearchLock(base.state_dir / LOCK_FILE)
    return lock if lock.acquire() else False


def _run_locked(
    args: argparse.Namespace, base: AgentConfig, pred_dir: Path, now: datetime | None
) -> int:
    from data import seal, store

    settled = settle_pending(pred_dir)
    if settled:
        _say(f"A change of model was interrupted last time: {settled}.")
    if args.repair:
        done, whole = repair_record(pred_dir, datetime.now(timezone.utc))
        for text in done:
            _say(text)
        return 0 if whole else 1
    # Before anything is downloaded or read: this command works with the seal on.
    if os.environ.get(seal.UNSEAL_ENV_VAR):
        raise PredictError(
            f"{seal.UNSEAL_ENV_VAR} is set, which opens the sealed test period. Daily "
            "predictions are made with the seal on. Unset it and start again."
        )
    # Working files of a run that was killed before it could tidy up.
    shutil.rmtree(base.state_dir / WORK_DIR, ignore_errors=True)

    following = read_following(pred_dir)
    pending: tuple[dict[str, Any], dict[str, str]] | None = None
    if args.run and (following is None or following["run"] != args.run):
        if following is not None and not args.switch:
            raise PredictError(
                f"this workspace's record follows {following['run']}. To follow {args.run} "
                "from now on, add --switch: the record keeps what was saved so far, and the "
                "new model starts from an empty book."
            )
        segment = 1 if following is None else int(following["segment"]) + 1
        pending = prepare_following(base, args.run, segment)
    elif following is None:
        raise PredictError(
            "no model is followed here yet. Choose one with --run.\n"
            + _candidates_text(ResearchLog(base.log_path).runs())
        )
    elif args.switch:
        _say(f"{args.run} is the run that is followed already: nothing to switch.")
    problems, _ = verify_record(pred_dir)
    if problems:
        raise PredictError(
            f"the record in {pred_dir} is not as it was written ({problems[0]}). Nothing was "
            "added to it; see `python -m agent.predict --verify`."
        )
    active, sources = (
        pending if pending is not None else (following, read_sources(pred_dir, following))
    )
    data = active["data"]
    if data["demo"]:
        if args.update or args.data_dir or args.live_dir:
            raise PredictError(
                "this workspace runs on made-up prices (--demo), which need no download: "
                "leave out --update, --data-dir and --live-dir"
            )
        if not args.as_of:
            raise PredictError(
                "this workspace runs on made-up prices (--demo), which end in 2025. Say "
                "which day to pretend it is, for example --as-of 2025-06-02, and a later "
                "day each time after."
            )
    elif args.as_of:
        raise PredictError(
            "--as-of is for demo workspaces only. On real prices a prediction is made from "
            "the latest day there is: one for an earlier day would be made after the fact."
        )

    research_dir = Path(store.data_dir()).resolve()
    remarks: list[str] = []
    kept_in: Path | None = None
    if data["demo"]:
        cache: Path | None = None
    elif args.data_dir is not None:
        if args.update:
            raise PredictError("--update fills the folder of --live-dir; leave out --data-dir")
        cache = kept_in = args.data_dir.resolve()
    else:
        live_dir = kept_in = (args.live_dir or _default_live_dir()).resolve()
        cache = live_dir / "cache"
        if args.update:
            remarks += update_live_data(live_dir, research_dir, data["groups"])
        elif not (cache / store.PRICES_FILE).is_file():
            raise PredictError(
                f"there are no prices to predict from in {live_dir} yet. Add --update to "
                "download them (a Sharadar key in .env, as for data.sharadar), or name a "
                "price cache you built yourself with --data-dir."
            )
    if cache is not None and not (cache / store.PRICES_FILE).is_file():
        raise PredictError(f"there is no price cache in {cache}")

    config = session_config(base, active)
    work = config.state_dir / WORK_DIR
    with data_dir(cache):
        try:
            backend = load_backend(
                config.state_dir / "demo_cache" if data["demo"] else None, with_recent=True
            )
            session = Session.create(config, backend)
            return _predict(
                args,
                session,
                pred_dir,
                active,
                sources,
                pending is not None,
                research_dir,
                remarks,
                now,
                None if cache is None else built_at(cache),
            )
        finally:
            if kept_in is not None and kept_in != research_dir and pred_dir.is_dir():
                # From now on research in this workspace is kept out of that folder.
                note_price_folder(pred_dir, kept_in)
            # The working copy of the prices holds the sealed period. It goes,
            # with every score of a day other than the one that was saved.
            shutil.rmtree(work, ignore_errors=True)
            if work.exists():
                print(
                    f"Could not delete {work} (a file in it is open elsewhere). It holds a "
                    "copy of the latest prices: delete it yourself.",
                    file=sys.stderr,
                )


def _predict(
    args: argparse.Namespace,
    session: Session,
    pred_dir: Path,
    following: dict[str, Any],
    sources: dict[str, str],
    is_new: bool,
    research_dir: Path,
    remarks: list[str],
    now: datetime | None,
    built: pd.Timestamp | None = None,
) -> int:
    config = session.config
    data = following["data"]
    entries = read_record(pred_dir)
    segment = int(following["segment"])
    mine = [e for e in picks_entries(entries) if e.get("segment") == segment and e.get("on_time")]
    rules = following["rules"]
    needs_closes = bool(rules) and rules.get("risk") == "inverse_vol"

    _say("Reading the prices ...")
    panel = session.backend.load_recent_prices(
        tickers=data["tickers"],
        start=data["start"],
        universe=data["universe"],
        groups=tuple(data["groups"]),
    )
    if panel.empty:
        raise PredictError("the price cache holds no prices for this workspace's settings")
    pretend = None
    if args.as_of:
        try:
            pretend = pd.Timestamp(args.as_of).normalize()
        except ValueError:
            raise PredictError(
                f"--as-of must be a date like 2025-06-30, got {args.as_of!r}"
            ) from None
        panel = panel[panel.index.get_level_values("date") <= pretend]
        if panel.empty:
            raise PredictError(f"the made-up prices hold nothing up to {args.as_of}")
    last_day = panel.index.get_level_values("date").max()
    first_mine = min((pd.Timestamp(e["signal_date"]) for e in mine), default=last_day)
    closes_from = (
        min(first_mine, last_day) - pd.Timedelta(days=VOLATILITY_LEAD_DAYS)
        if needs_closes
        else None
    )
    facts = facts_of(panel, closes_from)
    day = facts.signal_date
    how_to_update = "name a later day with --as-of" if data["demo"] else "add --update"
    test_start = pd.Timestamp(session.splits.test_start)
    if day < test_start:
        raise PredictError(
            f"the prices end on {_iso(day)}, inside the period research runs on. Daily "
            f"predictions are for days from {_iso(test_start)} on: bring the prices up to "
            f"date ({how_to_update})."
        )
    recorded = picks_entries(entries)
    if recorded and _iso(day) < str(recorded[-1]["signal_date"]):
        raise PredictError(
            f"the prices end on {_iso(day)}, and the record already has "
            f"{recorded[-1]['signal_date']}. Bring the prices up to date ({how_to_update})."
        )
    if not facts.allowed:
        raise PredictError(f"no stock is tradable on {_iso(day)} in these prices")
    gone = facts.rows_before - facts.rows_today
    if gone > max(MAX_GONE_NAMES, (1 - MIN_SHARE_OF_YESTERDAY) * facts.rows_before):
        raise PredictError(
            f"the last day in the prices, {_iso(day)}, looks unfinished: {facts.rows_today} "
            f"tradable stocks have a price, {facts.rows_before} had one the day before. "
            "Nothing was saved. Download again later (--update)."
        )

    real_now = datetime.now(timezone.utc)
    clock = "real"
    if now is not None:
        clock = "given"
    elif pretend is not None:
        now = datetime(day.year, day.month, day.day, PRETEND_HOUR_UTC, tzinfo=timezone.utc)
        clock = "pretended (demo)"
    else:
        now = real_now
    if (
        clock != "pretended (demo)"
        and market_days.is_trading_day(day)
        and now < market_days.close_utc(day)
    ):
        raise PredictError(
            f"the prices already hold {_iso(day)}, a day whose close is still to come "
            f"({_local(market_days.close_utc(day))} on this computer's clock). They are "
            "unfinished prices of a day in progress, and a prediction made from them could "
            "not be made again. Nothing was saved; run again after the close."
        )
    if built is not None and market_days.is_trading_day(day) and built < market_days.close_utc(day):
        raise PredictError(
            f"these prices were put together at {_local(built.to_pydatetime())}, before the "
            f"close of their last day, {_iso(day)}. That day's row is from a day in progress, "
            f"and a prediction made from it could not be made again. Nothing was saved; "
            f"{how_to_update}."
        )
    trade_date = market_days.next_trading_day(day)
    close = market_days.close_utc(trade_date)
    _say(
        f"The prices end on {_iso(day)}. Predictions from that close are for trading at the "
        f"close of {trade_date.isoformat()}."
    )

    def nothing_new() -> int:
        """The exit code when the day in the prices is one the record already has."""
        if now < close:
            return 0
        _say(
            f"MIND: the close they were for ({trade_date.isoformat()}) has passed and the "
            f"prices hold no later day, so nothing was saved for today. To bring the "
            f"prices up to date, {how_to_update}."
        )
        return 1

    already = next((e for e in recorded if e["signal_date"] == _iso(day)), None)
    if already is not None and not is_new:
        _say(
            f"The predictions of {_iso(day)} were already saved ({already['saved_utc']}, "
            f"{'in time' if already.get('on_time') else 'late'}). Nothing was changed."
        )
        _say(f"See {pred_dir / str(already['picks_file'])}")
        return nothing_new()

    prices_path = config.state_dir / WORK_DIR / "prices.parquet"
    shutil.rmtree(prices_path.parent, ignore_errors=True)
    prices_path.parent.mkdir(parents=True)
    panel.to_parquet(prices_path)
    del panel
    gc.collect()
    extra_protected = [research_dir]

    if is_new:
        if args.no_check:
            check = {"status": "skipped", "why": "--no-check"}
        else:
            _say(
                "Checking that this command makes the scores the run was tested with (a fit "
                "for the last day of validation) ..."
            )
            check = self_check(
                session, following, sources, prices_path, facts.days, extra_protected
            )
        if check["status"] == "failed":
            raise PredictError(
                "the check did not pass, so nothing was saved and no model is followed yet.\n"
                f"For {check['day']}, the last day of validation these prices have, "
                f"{following['run']} stored scores for {check['stocks_stored']} stocks when "
                f"it was trained and this command makes scores for {check['stocks_made']}. "
                f"{check['stocks_compared']} stocks are in both, and over those the two "
                f"rankings agree with a rank correlation of {check['rank_correlation']} "
                f"(needed: {CHECK_MIN_CORRELATION}, over at least {CHECK_MIN_COVERAGE:.0%} of "
                "the stocks on either side).\n"
                "So these prices, or the stock list built from them, are not the ones the "
                "run was tested on, or the fit does not repeat. If you know why and want to "
                "follow the run all the same, add --no-check."
            )
        following = {**following, "check": check}
        if check["status"] == "passed":
            _say(
                f"Check passed: rank correlation {check['rank_correlation']} with the stored "
                f"scores of {check['day']}."
            )
        else:
            _say(f"Check skipped: {check['why']}.")

    def follow_from_here() -> dict[str, Any]:
        """Write the choice of model down. Done only once its first scores exist."""
        commit_following(pred_dir, following, sources, real_now)
        chosen = read_following(pred_dir)
        _say(f"Now following {chosen['run']}: {chosen['rules_text']}.")
        if chosen.get("settings_from") != "the run's session":
            _say(
                f"Mind: the log does not say which session made {chosen['run']}, so the data "
                "settings of the workspace's last session were used. Check them in "
                f"{pred_dir / FOLLOWING_FILE}."
            )
        if not chosen["scored_on_validation"]:
            _say(
                "Mind: this run was never scored on validation, so nothing says yet that it "
                "works outside the dev period it was tuned on."
            )
        older = [
            part["run"]
            for part in chosen["recipe"]["components"]
            if part.get("id_order") == OLD_ID_ORDER
        ]
        if older:
            _say(
                f"Mind: {', '.join(older)} was trained before the hidden ticker ids were dealt "
                "out so that they stay put when a stock is added to the data. It is fitted "
                "here the way it was trained, so its scores can shift a little more than "
                "another run's on a day the stock list changes. A run trained from now on "
                "(`python -m agent.run --rerun`) does not have this."
            )
        return chosen

    period = session.backend.live_period(day)
    _say(
        f"Fitting on everything up to {period.fit_end} (the model is fitted on a new window "
        f"every two years; this one serves {period.start} to {period.end}) ..."
    )
    made, fits = make_scores(
        session, following, sources, prices_path, facts.days, day, extra_protected
    )
    today = scores_on(made, day)
    del made
    today = today[today.index.isin(facts.allowed)]
    if today.empty:
        raise PredictError(
            f"the model gave no score to any tradable stock on {_iso(day)}. Nothing was saved."
        )
    if is_new and already is not None:
        # The day has its entry, from the model followed before, and a day
        # has one entry. The new model was fitted and gave scores, which is
        # what it takes to be followed; its first entry is the next day's.
        following = follow_from_here()
        _say(
            f"The predictions of {_iso(day)} were already saved by the model followed "
            "before. The new model starts with the next day's prices."
        )
        return nothing_new()
    history = earlier_scores(pred_dir, entries, segment, day)
    book = book_today(rules, history, today, facts)
    table = picks_table(today, book)
    csv_bytes = picks_csv(table)
    if is_new:
        following = follow_from_here()

    # The clock is read again here, after the fits: what counts is when the
    # predictions were on disk, not when the command was started.
    if clock == "real":
        now = datetime.now(timezone.utc)
    on_time = now < close
    name = f"{PICKS_DIR}/{_iso(day)}.csv"
    # Somebody else may have saved the day while the fits ran.
    if any(e["signal_date"] == _iso(day) for e in picks_entries(read_record(pred_dir))):
        raise PredictError(f"the predictions of {_iso(day)} were saved by another run meanwhile")
    _write(pred_dir / name, csv_bytes)
    entry = append_entry(
        pred_dir,
        {
            "kind": "picks",
            "segment": segment,
            "run": following["run"],
            "signal_date": _iso(day),
            "trade_date": trade_date.isoformat(),
            "trade_close_utc": _utc(close),
            "saved_utc": _utc(now),
            "on_time": bool(on_time),
            "clock": clock,
            "fit_end": period.fit_end,
            "fits": fits,
            "n_scored": len(today),
            "n_held": int((table["weight"] != 0).sum()),
            "picks_file": name,
            "picks_sha256": sha256(csv_bytes),
            "remarks": remarks,
        },
    )
    try:
        _write(pred_dir / LATEST_FILE, latest_text(following, entry, table).encode("utf-8"))
    except OSError as exc:
        # The entry is in the record; only the page for reading could not be replaced.
        _say(f"Mind: {pred_dir / LATEST_FILE} could not be written ({exc}); it is out of date.")

    _say()
    _say(f"Saved: {pred_dir / name}")
    _say(f"Read:  {pred_dir / LATEST_FILE}")
    _say(f"{entry['n_scored']} stocks scored, {entry['n_held']} in the book.")
    for word in ("buy", "sell", "short", "cover"):
        names = sorted(table.loc[table["action"] == word, "ticker"])
        if names:
            shown = ", ".join(names[:15]) + (
                f" and {len(names) - 15} more" if len(names) > 15 else ""
            )
            _say(f"  {word}: {shown}")
    for remark in remarks:
        _say(f"Mind: {remark}.")
    if on_time:
        _say(
            f"In time: saved before the close of {trade_date.isoformat()} ({_local(close)} on "
            "this computer's clock)."
        )
        return 0
    _say(
        f"LATE: the close of {trade_date.isoformat()} these predictions were for has passed "
        f"({_local(close)} on this computer's clock). The entry is marked late and does not "
        f"count as made beforehand. The prices are out of date: {how_to_update}."
    )
    return 1


def main(argv: list[str] | None = None, now: datetime | None = None) -> int:
    """Run the command. ``now`` stands in for the clock (for tests).

    Exit codes: 0, the day's predictions were saved in time (or were already
    there, and are still ahead of their close); 1, something needs a look:
    they were saved late, the prices have no new day, or ``--verify`` found
    the record changed; 2, nothing was saved, with the reason.
    """
    # A terminal or a file that cannot show a character gets "?" in its place.
    # Left alone, Windows stops the command with UnicodeEncodeError in the
    # middle of its output whenever that is piped or sent to a file.
    plain_output()
    args = parse_args(argv)
    try:
        return run(args, now)
    except PredictError as exc:
        print(f"error: {exc}", file=sys.stderr)
    except FileNotFoundError as exc:
        print(f"error: {exc}\nThe command needs the price cache it predicts from.", file=sys.stderr)
    except (BackendError, SettingsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
    except OSError as exc:
        print(
            f"error: the predictions could not be made. {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
    except Exception:
        # Not expected. Still exit code 2: 1 means "saved, but look at it".
        traceback.print_exc()
        print("error: the command stopped on an error it did not expect (above).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())

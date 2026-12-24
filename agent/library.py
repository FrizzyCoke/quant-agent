"""The library: one record of all research, shared by every workspace.

    python -m agent.library add runs/real1 --note "40 of today's large stocks"
    python -m agent.library show
    python -m agent.library remove real1

A research log belongs to one workspace, and inside it results are only ever
matched with runs on the same data. So when the data changes (a new download,
a larger stock list) or a new workspace is started, the search so far drops
out of sight: the next report counts its own tries and nothing else. But a
configuration that was the best of fourteen tries on one stock list, tried
again on another list over the same years, is still the best of fourteen. The
library keeps that count honest. Every session and every rerun is filed here
when it starts and when it ends, and the report and the auditor are told how
many configurations were scored on dev over the same years before.

Showing the library to the researcher is a separate matter and is off unless
asked for (``--recall``). Left off, the researcher starts from scratch and
sees only its own workspace's log. Switched on, the harness writes what
earlier research tried into ``memory/`` in the sandbox, and the researcher is
told that those tries count as its own.

What is kept, and what is not
-----------------------------

The library holds what a researcher is allowed to see, and nothing else:
each run's code and settings, its hypothesis, its result on **dev**, why it
failed if it did, and the notes the researcher wrote. It never holds a
validation result, the shortlist, the auditor's review, or anything from a
report: all of those were written with validation in view. The one thing it
keeps about validation is a number per dataset, how many configurations were
scored there, and that number goes to the human's report only. The same goes
for the ablation report (``agent/ablation.py``): of the variants it scored on
dev the library keeps how many there were per dataset, for the human's report
and the auditor, and none of their results.

So a run that was picked, scored on validation and found wanting looks, in
the library, exactly like one that was picked and held up. That is on
purpose. "It failed on validation" is a validation result, and a researcher
that knew it would be tuning on validation one session at a time.

Results are matched by what was ranked (stocks or ETFs), by real or simulated
prices, and by the period boundaries. A run made with other boundaries is
kept but never shown or counted: its dev period could be another's validation.

There is one exception, for results from before dev was walked through in
periods. Then a model was fitted once and scored on one window (2017 to 2019),
and validation and test were where they are now. That window is the last part
of dev as it is today, so each of those results was a look at years dev still
covers, and nothing in them comes from validation. They are counted as
earlier tries, and wherever they are counted or shown they are marked as
scored the earlier way: their dev numbers are for one window and one fit, and
cannot be set against a result over all periods (see ``how_scored``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from referee.portfolio import check_rules

from . import config as config_module
from .book import LONG_ONLY_STANDARD, LONG_SHORT_PLAIN, fingerprint_with_rules
from .column_groups import SPECS
from .config import (
    BLEND_MODEL,
    COLUMN_GROUPS,
    DEFAULT_MEMORY_DIR,
    UNIVERSE_CHOICES,
    AgentConfig,
    Splits,
)
from .interfaces import BackendError
from .noise import luck_allowance
from .paired import lead_test, typical_lead_error
from .rerun import reruns_by_run
from .research_log import (
    ResearchLog,
    RunRecord,
    ablation_tries,
    fingerprint,
    latest_baseline,
    on_data,
    ranked,
    rules_note,
)
from .session import Session
from .settings import SettingsError, find_settings, load_settings
from .training import UNFITTED_HORIZON, UNFITTED_TARGET

SCHEMA = 1
# What is kept of a dev result. Chosen by name, so that nothing the referee
# may add to its results later finds its way in unread.
DEV_FIELDS = (
    "sharpe",
    "sharpe_gross",
    "ic",
    "ic_tstat",
    "cagr",
    "max_drawdown",
    "turnover",
    "n_days",
    "valid",
    "flags",
)
# And of each period of it (``periods`` in a dev result).
PERIOD_FIELDS = ("start", "end", "n_days", "sharpe", "sharpe_gross", "ic", "cagr", "turnover")
MAX_PERIODS = 24
MAX_CODE_CHARS = 40_000
MAX_ERROR_CHARS = 300
MAX_NOTE_CHARS = 2000
MAX_FEATURES = 40


class LibraryError(ValueError):
    """The workspace cannot be filed, or the library cannot be read."""


# --- how a dev result was made ----------------------------------------------------
# The period boundaries as sessions recorded them before dev was walked
# through in periods: one fit window, one dev window.
_SINGLE_WINDOW = re.compile(
    r"^fit (\S+) to (\S+), dev (\S+) to (\S+), validation (\S+) to (\S+), "
    r"test from (\S+) \(sealed\)$"
)
# What those boundaries were, for logs that did not record them. Every such
# log was written before the boundaries first moved.
SPLITS_BEFORE_PERIODS = (
    "fit 2010-01-01 to 2016-11-26, dev 2017-01-01 to 2019-11-26, "
    "validation 2020-01-01 to 2023-11-26, test from 2024-01-01 (sealed)"
)
SAME, EARLIER_WAY = "same", "earlier way"


def single_window(recorded: Any) -> dict[str, str] | None:
    """The windows of a result made with one fit and one dev window, or None."""
    match = _SINGLE_WINDOW.match(str(recorded or ""))
    if match is None:
        return None
    names = ("fit_start", "fit_end", "dev_start", "dev_end", "validation_start",
             "validation_end", "test_start")  # fmt: skip
    return dict(zip(names, match.groups(), strict=True))


def how_scored(recorded: Any, splits: Splits) -> str | None:
    """Whether results recorded with the boundaries ``recorded`` bear on a session with ``splits``.

    ``SAME``: the same boundaries, so the same dev. ``EARLIER_WAY``: one fit
    and one dev window, from before dev was walked through in periods, with
    that window inside today's train period and validation and test where
    they are now. Such a result was a look at years dev still covers, and
    counts as a try, but its numbers are not comparable with today's. None:
    anything else, which is never shown or counted, because its dev window
    could reach into this session's validation.
    """
    if recorded == splits.describe():
        return SAME
    old = single_window(recorded)
    if old is None or not splits.walk_forward:
        return None
    same_exam = (old["validation_start"], old["validation_end"], old["test_start"]) == (
        splits.validation_start,
        splits.validation_end,
        splits.test_start,
    )
    # ISO dates compare as text.
    inside_train = splits.train_start <= old["dev_start"] <= old["dev_end"] <= splits.train_end
    return EARLIER_WAY if same_exam and inside_train else None


# What has to agree for a dataset scored the earlier way to be taken as the
# prices a session has now.
_SAME_PRICES_FIELDS = ("universe", "demo", "tickers", "first", "last", "list")


def same_prices(dataset: dict[str, Any], now: dict[str, Any]) -> bool:
    """Whether a dataset scored the earlier way is, as far as can be told, today's prices.

    A data tag covers the period boundaries, so the same price cache has one
    tag before dev was walked through in periods and another after. For
    results from before, "the same data" is therefore judged by what a session
    recorded about its prices: the universe, the number of tickers, the first
    and last day, the rule for the stock list, and whether financials or
    company events were loaded. That cannot tell a newer download of the same list apart, which
    errs on the side of counting a look at validation.
    """
    if not dataset.get("exact"):
        return False
    # A dataset described before a group of columns existed had none of it.
    same_groups = all(bool(dataset.get(key)) == bool(now.get(key)) for key in COLUMN_GROUPS)
    return same_groups and all(dataset.get(name) == now.get(name) for name in _SAME_PRICES_FIELDS)


def earlier_way_note(dataset: dict[str, Any]) -> str:
    """One sentence on how a dataset's results were scored, when it was the earlier way."""
    old = single_window(dataset.get("splits"))
    if old is None:
        return ""
    return (
        f"scored the earlier way: one model, fitted on {old['fit_start']} to {old['fit_end']} "
        f"and scored on {old['dev_start']} to {old['dev_end']} only, never fitted again"
    )


# --- one workspace, as the library keeps it -------------------------------------
def workspace_id(events: list[dict[str, Any]]) -> str | None:
    """A name for a workspace that survives moving or renaming its folder.

    It is made from the first event of the research log, which never changes
    because the log is only ever added to. Nothing is written into the
    workspace, so filing one leaves it exactly as it was. A copy of a
    workspace has the same first event and is taken for the same workspace:
    whichever of the two is filed last is the one the library holds.
    """
    if not events:
        return None
    first = json.dumps(events[0], sort_keys=True, default=str)
    return hashlib.sha256(first.encode("utf-8")).hexdigest()[:12]


def _plain_numbers(value: Any) -> Any:
    """``value`` with every number as a float, so that 1 and 1.0 are the same setting.

    A setting passes through JSON on its way from the model, and which of the
    two comes out depends on who wrote it.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        return {str(key): _plain_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_numbers(item) for item in value]
    return value


def idea_key(record: RunRecord, code: str) -> str:
    """Identity of a configuration whatever data it ran on: its code and its settings.

    The same key on two datasets is one idea tried twice, and counts once.
    """
    fitted = record.model != "signal"
    key = fingerprint(
        code,
        record.model,
        _plain_numbers(record.params),
        record.target if fitted else UNFITTED_TARGET,
        int(record.horizon) if fitted else UNFITTED_HORIZON,
        float(record.smooth_halflife),
        "",
    )
    rules = getattr(record, "trade_rules", None)
    if rules and not _standard_book(rules):
        # The same scores traded by other rules are another idea: another try.
        key = fingerprint_with_rules(key, rules)
    return key


def _standard_book(rules: Any) -> bool:
    """Whether ``rules`` are a session's standard book written out: no rules of its own."""
    try:
        full = check_rules(rules)
    except (ValueError, TypeError):
        return False
    return full in (LONG_ONLY_STANDARD, LONG_SHORT_PLAIN)


def run_code(config: AgentConfig, run_id: str) -> str | None:
    """The code of a run as it was executed, or None when it was not kept."""
    try:
        text = (config.runs_dir / run_id / "strategy.py").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return None
    return text[:MAX_CODE_CHARS]


def describe_dataset(session: Session) -> dict[str, Any]:
    """What a later reader needs to know about the data a session ran on.

    Recorded when a session starts, and again by the library when it files a
    workspace. Nothing here says anything about how prices moved.
    """
    prices = session.prices()
    dates = prices.index.get_level_values("date")
    return {
        "tag": session.data_tag(),
        "universe": session.config.universe,
        # Buy-only or long-short: what the scores were turned into.
        "book": session.config.book,
        "demo": bool(session.backend.synthetic),
        "splits": session.splits.describe(),
        # The dev periods the data was long enough for, as (first day, last day).
        "dev_periods": [[period.start, period.end] for period in session.dev_periods()],
        "tickers": int(prices.index.get_level_values("ticker").nunique()),
        "first": dates.min().date().isoformat(),
        "last": dates.max().date().isoformat(),
        # One sentence on how the tradable list is made; empty for a fixed list.
        "list": str(session.backend.changing_list or ""),
        # Whether strategies could read the company financials, the company events.
        **{key: bool(getattr(session.config, key)) for key in COLUMN_GROUPS},
        "source": str(session.backend.name),
    }


# What the library keeps of that. Not the source: it is a path on someone's disk.
_DATASET_FIELDS = (
    "tag",
    "universe",
    "book",
    "demo",
    "splits",
    "dev_periods",
    "tickers",
    "first",
    "last",
    "list",
    *COLUMN_GROUPS,
)


def finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _datasets(
    runs: dict[str, RunRecord],
    starts: dict[str, dict[str, Any]],
    session: Session | None,
) -> dict[str, dict[str, Any]]:
    """Describe each dataset the workspace's runs were made on, by data tag.

    Best source first: the session that is filing (it has the data in hand),
    then what a session recorded about its data when it started. Logs written
    before sessions recorded that say only which universe they ranked; for
    those the period boundaries are taken to be ``SPLITS_BEFORE_PERIODS``,
    the ones in force until sessions began to record theirs. A run whose
    session recorded nothing cannot be placed and is left out.
    """
    found: dict[str, dict[str, Any]] = {}
    described = [start.get("dataset") for start in starts.values()]
    if session is not None:
        described.insert(0, describe_dataset(session))
    for recorded in described:
        if not isinstance(recorded, dict) or not recorded.get("tag"):
            continue
        tag = str(recorded["tag"])
        if tag not in found and recorded.get("universe") in UNIVERSE_CHOICES:
            kept = {name: recorded.get(name) for name in _DATASET_FIELDS}
            found[tag] = {**kept, "tag": tag, "demo": bool(recorded.get("demo")), "exact": True}
    for record in runs.values():
        if not record.data_tag or record.data_tag in found:
            continue
        data = (starts.get(record.session) or {}).get("data")
        if isinstance(data, dict) and data.get("universe") in UNIVERSE_CHOICES:
            found[record.data_tag] = {
                "tag": record.data_tag,
                "universe": data["universe"],
                "demo": bool(data.get("demo")),
                "splits": SPLITS_BEFORE_PERIODS,
                "exact": False,
            }
    # A rough size for datasets nobody described: rows per day of the fits.
    for tag, dataset in found.items():
        if dataset.get("tickers"):
            continue
        sizes = []
        for record in runs.values():
            rows, days = record.train.get("n_train_rows"), record.train.get("n_train_days")
            if record.data_tag == tag and finite(rows) and finite(days):
                sizes.append(float(rows) / float(days))
        if sizes:
            dataset["about_per_day"] = round(sorted(sizes)[len(sizes) // 2])
    return found


def _dev_test(config: AgentConfig, record: RunRecord, baseline: RunRecord | None) -> dict | None:
    """Paired test of a run against its baseline on dev, from the returns the referee saved."""
    if baseline is None or record.baseline or not record.valid:
        return None
    try:
        # The test only needs to know where the workspace keeps its files.
        test = lead_test(SimpleNamespace(config=config), record, baseline, "dev")  # type: ignore[arg-type]
    except Exception:
        return None
    if not test:
        return None
    kept = {name: finite(test.get(name)) for name in ("lead", "se", "tstat")}
    return kept if kept["tstat"] is not None else None


def _dev_result(metrics: dict[str, Any]) -> dict[str, Any] | None:
    """What is kept of a dev result: the named fields, and the named fields of each period."""
    kept = {name: metrics[name] for name in DEV_FIELDS if name in metrics}
    listed = metrics.get("periods")
    if isinstance(listed, list):
        kept["periods"] = [
            {name: period[name] for name in PERIOD_FIELDS if name in period}
            for period in listed[:MAX_PERIODS]
            if isinstance(period, dict)
        ]
    return kept or None


def _blend_status(record: RunRecord) -> dict[str, bool] | None:
    info = record.blend
    if info is None:
        return None
    return {"confirmed": info.get("confirmed") is True, "fell_back": bool(info.get("fell_back"))}


def _run_entry(
    config: AgentConfig, record: RunRecord, baseline: RunRecord | None
) -> dict[str, Any]:
    """One run as the library keeps it. Dev only: see the top of this file."""
    code = run_code(config, record.run_id)
    metrics = record.metrics or {}
    error = None
    if record.status == "failed" and record.error:
        error = (record.error.strip().splitlines() or [""])[0][:MAX_ERROR_CHARS]
    return {
        "run_id": record.run_id,
        "session": record.session,
        "ts": record.ts,
        "status": record.status,
        "baseline": bool(record.baseline),
        "data_tag": record.data_tag,
        "strategy_file": record.strategy_file,
        "model": record.model,
        "params": record.params,
        "target": record.target,
        "horizon": record.horizon,
        "smooth_halflife": record.smooth_halflife,
        # Trade rules of its own, and the run whose scores it trades, if any.
        "trade_rules": record.trade_rules,
        "based_on": record.based_on,
        "hypothesis": record.hypothesis,
        "features": [str(name) for name in (record.train.get("features") or [])[:MAX_FEATURES]],
        "train_ic": finite(record.train.get("train_ic")),
        "error": error,
        "dev": _dev_result(metrics),
        "dev_test": _dev_test(config, record, baseline),
        # For a blend: how its checks on the last dev period came out. Dev only.
        "blend": _blend_status(record),
        "code": code,
        # Without the code a run cannot be recognised elsewhere: it counts as itself.
        # That holds for a blend too, which has none and names its members by
        # run ids that mean something in its own workspace only.
        "idea": idea_key(record, code) if code is not None else None,
    }


def build_snapshot(config: AgentConfig, session: Session | None = None) -> dict[str, Any] | None:
    """Everything the library keeps of one workspace, or None for an empty one.

    Read from the research log and the run folders. ``session``, when the
    workspace is being filed by a session of its own, supplies the exact
    description of the data it is working on.
    """
    log = ResearchLog(config.log_path)
    events = log.events()
    ident = workspace_id(events)
    if ident is None:
        return None
    runs = log.runs()
    starts = {
        str(e.get("session")): e
        for e in events
        if e["kind"] == "session" and e.get("event") == "start"
    }
    datasets = _datasets(runs, starts, session)

    entries, unplaced = [], 0
    looks: Counter[str] = Counter()
    for record in runs.values():
        if record.data_tag not in datasets:
            unplaced += 1
            continue
        baseline = latest_baseline(on_data(runs, record.data_tag))
        entries.append(_run_entry(config, record, baseline))
        if record.validated and not record.baseline:
            looks[record.data_tag] += 1  # a count, never a result

    tag_of_run = {record.run_id: record.data_tag for record in runs.values()}
    tag_of_session: dict[str, str] = {}
    for record in runs.values():
        tag_of_session.setdefault(record.session, record.data_tag)
    for key, start in starts.items():
        recorded = start.get("dataset")
        if isinstance(recorded, dict) and recorded.get("tag"):
            tag_of_session[key] = str(recorded["tag"])
    if session is not None:
        tag_of_session[session.session_id] = session.data_tag()

    notes = []
    for event in events:
        if event["kind"] != "note":
            continue
        run_id = str(event["run_id"]) if event.get("run_id") else None
        tag = tag_of_run.get(run_id or "") or tag_of_session.get(str(event.get("session")))
        if tag not in datasets:
            continue
        notes.append(
            {
                "ts": str(event.get("ts", "")),
                "session": str(event.get("session", "")),
                "run_id": run_id,
                "verdict": event.get("verdict"),
                "text": str(event.get("text", ""))[:MAX_NOTE_CHARS],
                "data_tag": tag,
            }
        )

    return {
        "schema": SCHEMA,
        "id": ident,
        "label": config.workdir.name,
        "path": str(config.workdir),
        "filed": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "datasets": datasets,
        "runs": entries,
        "notes": notes,
        "validation_looks": dict(looks),
        # Variants the ablation report scored on dev, per dataset: a count, never a result.
        "ablation_tries": {
            tag: count for tag, count in ablation_tries(events).items() if tag in datasets
        },
        "unplaced": unplaced,
    }


# --- the folder ------------------------------------------------------------------
class Library:
    """A folder with one file per workspace that has been filed."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.unreadable: list[str] = []

    @property
    def folder(self) -> Path:
        return self.path / "workspaces"

    def read(self) -> list[dict[str, Any]]:
        """Every workspace on file, oldest filing first. Files it cannot use are skipped."""
        self.unreadable = []
        found = []
        if not self.folder.is_dir():
            return found
        for path in sorted(self.folder.glob("*.json")):
            try:
                snapshot = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.unreadable.append(path.name)
                continue
            if (
                not isinstance(snapshot, dict)
                or snapshot.get("schema") != SCHEMA
                or not isinstance(snapshot.get("runs"), list)
                or not isinstance(snapshot.get("datasets"), dict)
                or not snapshot.get("id")
            ):
                self.unreadable.append(path.name)
                continue
            found.append(snapshot)
        return sorted(found, key=lambda s: (str(s.get("filed", "")), str(s["id"])))

    def write(self, snapshot: dict[str, Any]) -> Path:
        """File a workspace, in place of what was held of it before."""
        self.folder.mkdir(parents=True, exist_ok=True)
        ignore = self.path / ".gitignore"
        if not ignore.exists():
            # Generated code and results: kept out of git, like a workspace.
            ignore.write_text("*\n", encoding="utf-8")
        target = self.folder / f"{snapshot['id']}.json"
        try:
            before = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            before = {}
        # What a person said about a dataset stays when the workspace is filed again.
        told = before.get("datasets") if isinstance(before, dict) else None
        for tag, dataset in snapshot["datasets"].items():
            said = (told or {}).get(tag) if isinstance(told, dict) else None
            if isinstance(said, dict) and said.get("note") and not dataset.get("note"):
                dataset["note"] = said["note"]
        scratch = target.with_suffix(".tmp")
        scratch.write_text(json.dumps(snapshot, indent=1, default=str), encoding="utf-8")
        os.replace(scratch, target)  # all of it or none of it
        return target

    def remove(self, name: str) -> list[str]:
        """Take out the workspaces called ``name``, a folder name or an id. Returns their labels."""
        gone = []
        for snapshot in self.read():
            if name in (snapshot["id"], snapshot.get("label")):
                (self.folder / f"{snapshot['id']}.json").unlink(missing_ok=True)
                gone.append(str(snapshot.get("label") or snapshot["id"]))
        return gone


def file_workspace(
    config: AgentConfig, session: Session | None = None, note: str | None = None
) -> dict[str, Any] | None:
    """File a workspace in the library of ``config``. Returns what was filed, or None.

    ``note`` is a person's description of the data, for datasets nobody
    described when they were used. The workspace itself is only read.
    """
    snapshot = build_snapshot(config, session)
    if snapshot is None:
        return None
    if note:
        for dataset in snapshot["datasets"].values():
            if not dataset.get("exact"):
                dataset["note"] = note.strip()[:300]
    Library(config.memory_dir).write(snapshot)
    return snapshot


# --- what bears on one session ----------------------------------------------------
@dataclass
class Past:
    """One run of earlier research."""

    label: str  # the workspace it was made in, as shown
    workspace: str  # that workspace's id
    run: dict[str, Any]
    dataset: dict[str, Any]
    same_data: bool  # made on the very data of the session that is asking
    own: bool  # made in the asking workspace (on other data)
    # Scored with one fit on one dev window, before dev was walked through in
    # periods (see ``how_scored``): a try that counts, with a number that
    # cannot be set against a result of today's.
    earlier_way: bool = False
    # Traded as the other kind of book than the asking session's (buy-only
    # against long-short). A try that counts; its Sharpe ratio is on another
    # scale, because a buy-only book carries the market's own rise.
    other_book: bool = False

    @property
    def run_id(self) -> str:
        return str(self.run.get("run_id"))

    @property
    def baseline(self) -> bool:
        return bool(self.run.get("baseline"))

    def metric(self, name: str) -> float | None:
        dev = self.run.get("dev")
        if not isinstance(dev, dict) or dev.get("valid") is False:
            return None
        return finite(dev.get(name))

    @property
    def idea(self) -> str:
        return str(self.run.get("idea") or f"{self.workspace}:{self.run_id}")


@dataclass
class Memory:
    """What the library holds of earlier research that bears on one session.

    That is every run on file that ranked the same kind of asset, on real or
    on simulated prices as the session does, with the same period boundaries,
    other than the session's own workspace's runs on its current data (those
    are in its research log).
    """

    metric: str
    past: list[Past] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    # (workspace label, made on this session's data, configurations scored on validation)
    looks: list[tuple[str, bool, int]] = field(default_factory=list)
    # (workspace label, variants the ablation report scored on dev there)
    ablations: list[tuple[str, int]] = field(default_factory=list)
    withheld: int = 0  # runs on file that do not bear on this session
    _ideas: dict[str, str | None] = field(default_factory=dict, repr=False)

    def scored(self) -> list[Past]:
        """Earlier configurations with a valid dev result, baselines aside."""
        return [p for p in self.past if not p.baseline and p.metric(self.metric) is not None]

    def scored_the_earlier_way(self) -> list[Past]:
        """Those of ``scored`` that were made with one fit on one dev window."""
        return [p for p in self.scored() if p.earlier_way]

    def own_run_ids(self) -> set[str]:
        return {p.run_id for p in self.past if p.own}

    def baseline_of(self, past: Past) -> Past | None:
        """The baseline a run was compared with: the latest in its workspace on its data."""
        found = None
        for other in self.past:
            if (
                other.baseline
                and other.workspace == past.workspace
                and other.run.get("data_tag") == past.run.get("data_tag")
                and other.metric(self.metric) is not None
            ):
                found = other
        return found

    def verdicts(self) -> dict[tuple[str, str], str]:
        """What the researcher concluded about a run's hypothesis, where it said."""
        found = {}
        for note in self.notes:
            if note.get("run_id") and note.get("verdict"):
                found[(str(note["workspace"]), str(note["run_id"]))] = str(note["verdict"])
        return found


def _labels(snapshots: list[dict[str, Any]]) -> dict[str, str]:
    """How each workspace is shown: its folder name, told apart when two share one."""
    names = Counter(str(s.get("label") or s["id"]) for s in snapshots)
    return {
        str(s["id"]): (
            str(s.get("label") or s["id"])
            if names[str(s.get("label") or s["id"])] == 1
            else f"{s.get('label')} ({str(s['id'])[:4]})"
        )
        for s in snapshots
    }


def _all_datasets(snapshots: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each dataset by tag, with the best description any workspace has of it."""
    found: dict[str, dict[str, Any]] = {}
    for snapshot in snapshots:
        for tag, dataset in snapshot["datasets"].items():
            if not isinstance(dataset, dict):
                continue
            known = found.get(tag)
            if known is None or (dataset.get("exact") and not known.get("exact")):
                merged = dict(dataset)
                if known and known.get("note") and not merged.get("note"):
                    merged["note"] = known["note"]
                found[tag] = merged
            elif dataset.get("note") and not known.get("note"):
                known["note"] = dataset["note"]
    return found


def read_memory(session: Session) -> Memory:
    """Read the library and keep what bears on ``session``."""
    cfg = session.config
    own = workspace_id(session.log.events())
    tag = session.data_tag()
    splits = session.splits
    snapshots = Library(cfg.memory_dir).read()
    labels = _labels(snapshots)
    datasets = _all_datasets(snapshots)
    memory = Memory(metric=cfg.rank_by)
    now = describe_dataset(session)

    def these_prices(data_tag: Any, dataset: dict[str, Any]) -> bool:
        """Made on the prices this session has: the same tag, or the same prices before the
        boundaries changed."""
        if data_tag == tag:
            return True
        earlier_way = how_scored(dataset.get("splits"), splits) == EARLIER_WAY
        return earlier_way and same_prices(dataset, now)

    def same_exam(data_tag: Any, dataset: dict[str, Any]) -> bool:
        """Whether a validation score there was a look at this session's validation.

        The same tag, or the same prices as far as their description tells
        (see ``same_prices``). The tag also covers the book and the cost
        rule, and a look at validation with another book or other costs is
        still a look at the same years of the same stocks.
        """
        return data_tag == tag or same_prices(dataset, now)

    def bears(data_tag: Any) -> dict[str, Any] | None:
        dataset = datasets.get(str(data_tag))
        if (
            dataset is None
            or dataset.get("universe") != cfg.universe
            or bool(dataset.get("demo")) != bool(session.backend.synthetic)
            or how_scored(dataset.get("splits"), splits) is None
        ):
            return None
        return dataset

    for snapshot in snapshots:
        ident, label = str(snapshot["id"]), labels[str(snapshot["id"])]
        mine = ident == own
        memory.withheld += int(snapshot.get("unplaced") or 0)
        for run in snapshot["runs"]:
            if not isinstance(run, dict):
                continue
            dataset = bears(run.get("data_tag"))
            if dataset is None:
                memory.withheld += 1
                continue
            same = run.get("data_tag") == tag
            if mine and same:
                continue  # in this workspace's own log, and counted there
            earlier_way = how_scored(dataset.get("splits"), splits) == EARLIER_WAY
            on_these = these_prices(run.get("data_tag"), dataset)
            other_book = book_of_dataset(dataset) != cfg.book
            memory.past.append(
                Past(label, ident, run, dataset, on_these, mine, earlier_way, other_book)
            )
        for note in snapshot.get("notes") or []:
            if not isinstance(note, dict) or bears(note.get("data_tag")) is None:
                continue
            if mine and note.get("data_tag") == tag:
                continue
            memory.notes.append({**note, "workspace": ident, "label": label})
        for data_tag, count in (snapshot.get("validation_looks") or {}).items():
            same = data_tag == tag
            dataset = bears(data_tag)
            if dataset is None or (mine and same) or not finite(count):
                continue
            memory.looks.append((label, same_exam(data_tag, dataset), int(count)))
        for data_tag, count in (snapshot.get("ablation_tries") or {}).items():
            # This workspace's own, on its current data, are in its own log.
            if bears(data_tag) is None or (mine and data_tag == tag) or not finite(count):
                continue
            memory.ablations.append((label, int(count)))
    memory.past.sort(key=lambda p: (str(p.run.get("ts", "")), p.label, p.run_id))
    memory.notes.sort(key=lambda n: str(n.get("ts", "")))
    return memory


def attach(session: Session) -> Memory:
    """File this workspace as it stands, then read what the library holds for the session.

    Filing first means the workspace's own runs on earlier data are on record
    before they are counted. A workspace with an empty log has nothing to file.
    """
    file_workspace(session.config, session)
    session.memory = read_memory(session)
    return session.memory


# --- how long the search has been --------------------------------------------------
@dataclass
class EarlierSearch:
    """The tries on dev over these years, in this workspace and before it."""

    here: int  # configurations scored on dev on this data in this workspace
    earlier: int  # other configurations scored on dev in earlier research
    # How many of ``earlier`` were only ever scored the earlier way: one fit,
    # one dev window (see ``how_scored``). They are in the count all the same.
    earlier_way: int
    # Runs here that are a configuration on file again, whether on purpose or
    # by coincidence. Each is one idea and is counted once, with the runs here.
    repeated: list[str]
    # Runs here that the harness repeated from an earlier workspace (--rerun):
    # they were chosen there, with that workspace's results in view.
    reruns: list[str]
    shown: bool  # whether a researcher in this workspace was shown the earlier research
    allowance: float | None  # Sharpe the best of all of them gets from luck alone
    # Variants the ablation report scored on dev (agent/ablation.py): this
    # workspace's on this data, and those of earlier research. They are not
    # among ``here`` and ``earlier``: none of them could be picked. They are
    # tries when the inputs of a search were chosen from such a report.
    ablation_here: int = 0
    ablation_earlier: int = 0
    # ``allowance`` with those counted in as well.
    allowance_with_ablation: float | None = None

    @property
    def total(self) -> int:
        return self.here + self.earlier

    @property
    def ablation(self) -> int:
        return self.ablation_here + self.ablation_earlier

    @property
    def builds_on_it(self) -> bool:
        """Whether results here were chosen with the earlier ones in view."""
        return self.shown or bool(self.reruns)


def was_shown(session: Session) -> bool:
    """Whether a researcher working on this data in this workspace was shown the library.

    True for a session started with ``--recall``, and for every later command
    in the same workspace: the runs in its log were made with the earlier
    research in view, whatever the command at hand was started with.
    """
    if session.config.recall:
        return True
    tag = session.data_tag()
    return any(
        event["kind"] == "session"
        and event.get("event") == "start"
        and event.get("recall") is True
        and (event.get("dataset") or {}).get("tag") == tag
        for event in session.log.events()
    )


def _current_ideas(session: Session, runs: list[RunRecord]) -> dict[str, str | None]:
    memory: Memory = session.memory
    for record in runs:
        if record.run_id not in memory._ideas:
            code = run_code(session.config, record.run_id)
            memory._ideas[record.run_id] = idea_key(record, code) if code is not None else None
    return {record.run_id: memory._ideas[record.run_id] for record in runs}


def earlier_search(session: Session, n_days: int | None = None) -> EarlierSearch | None:
    """Count the tries on dev, here and in earlier research. None without a library.

    A configuration that was tried before and is tried again here (a rerun,
    a researcher that was shown the library and took an idea up again, or one
    that arrived at the same code and settings by itself) is one idea, and is
    counted once, with this workspace's runs.
    """
    memory: Memory | None = session.memory
    if memory is None:
        return None
    runs = on_data(session.log.runs(), session.data_tag())
    here = [r for r in ranked(runs, session.config.rank_by) if not r.baseline]
    ideas = _current_ideas(session, here)
    before = {p.idea for p in memory.scored()}
    mine = {idea for idea in ideas.values() if idea}
    if n_days is None:
        days = [r.metric("n_days") for r in here] + [p.metric("n_days") for p in memory.scored()]
        n_days = int(max((d for d in days if d), default=0))
    earlier = len(before - mine)
    as_now = {p.idea for p in memory.scored() if not p.earlier_way}
    rerun = reruns_by_run(session.log)
    lead_error = typical_lead_error(session, here, latest_baseline(runs))
    ablation_here = ablation_here_count(session)
    ablation_earlier = sum(count for _, count in memory.ablations)
    return EarlierSearch(
        here=len(here),
        earlier=earlier,
        earlier_way=len(before - mine - as_now),
        repeated=[r.run_id for r in here if ideas[r.run_id] in before],
        reruns=[r.run_id for r in here if r.run_id in rerun],
        shown=was_shown(session),
        # In a buy-only session the error of a lead over the market, as
        # everywhere else that figure is given (see agent/paired.py).
        allowance=luck_allowance(len(here) + earlier, n_days, lead_error),
        ablation_here=ablation_here,
        ablation_earlier=ablation_earlier,
        allowance_with_ablation=luck_allowance(
            len(here) + earlier + ablation_here + ablation_earlier, n_days, lead_error
        ),
    )


def ablation_here_count(session: Session) -> int:
    """Variants the ablation report scored on dev in this workspace, on this session's data."""
    return ablation_tries(session.log.events()).get(session.data_tag(), 0)


# --- showing it ----------------------------------------------------------------------
def fmt(value: float | None, digits: int = 3, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def flat(text: Any, limit: int) -> str:
    flat = " ".join(str(text or "").split()).replace("|", "/")
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def book_of_dataset(dataset: dict[str, Any]) -> str:
    """The book of the sessions that ran on a dataset. One filed before a session had a
    book was long-short."""
    return "long_only" if dataset.get("book") == "long_only" else "long_short"


def book_words(book: str) -> str:
    return "buy-only book" if book == "long_only" else "long-short book"


def dataset_line(dataset: dict[str, Any]) -> str:
    """One line on a dataset, from whatever is known of it."""
    kind = "simulated demo prices, " if dataset.get("demo") else ""
    parts = [f"{kind}{dataset.get('universe', 'unknown universe')}"]
    parts.append(book_words(book_of_dataset(dataset)))
    if dataset.get("list"):
        parts.append(str(dataset["list"]).rstrip("."))
    elif dataset.get("tickers"):
        parts.append(f"a fixed list of {dataset['tickers']} tickers")
    elif dataset.get("about_per_day"):
        parts.append(f"about {dataset['about_per_day']} tickers a day")
    if dataset.get("first") and dataset.get("last"):
        parts.append(f"prices from {dataset['first']}")
    parts += [f"with {spec.label}" for key, spec in SPECS.items() if dataset.get(key)]
    if dataset.get("note"):
        parts.append(str(dataset["note"]).rstrip("."))
    if not dataset.get("exact") and not dataset.get("note"):
        parts.append("not described when it was used")
    if earlier_way_note(dataset):
        parts.append(earlier_way_note(dataset))
    return "; ".join(parts)


def settings_line(run: dict[str, Any]) -> str:
    text = str(run.get("model", ""))
    if run.get("model") == BLEND_MODEL:
        # A blend has no label of its own; its members are runs of the same workspace.
        text += f" of {run.get('strategy_file')}"
        status = run.get("blend") or {}
        if status.get("fell_back"):
            text += " (replaced by the plain mean of its pool)"
        if status and not status.get("confirmed"):
            text += " (not confirmed against its best member)"
    elif run.get("model") != "signal":
        text += f", {run.get('target')}, horizon {run.get('horizon')}"
    if finite(run.get("smooth_halflife")):
        text += f", smooth {float(run['smooth_halflife']):g}"
    # Before the parameters and in few words: the lists this line goes into
    # cut it short, and the rules are what tells such a run from the run
    # whose scores it trades.
    text += rules_note(run.get("trade_rules"), run.get("based_on"))
    if run.get("params"):
        text += f", {flat(json.dumps(run['params'], sort_keys=True, default=str), 120)}"
    return text


def sources(memory: Memory) -> str:
    """ "real1: 13 on other data; sharadar1: 1 on this data": where the earlier runs are."""
    counts: Counter[tuple[str, bool]] = Counter((p.label, p.same_data) for p in memory.scored())
    return "; ".join(
        f"{label}: {count} on {'this' if same else 'other'} data"
        for (label, same), count in counts.items()
    )


def render_library(snapshots: list[dict[str, Any]], metric: str = "sharpe") -> str:
    """Everything on file, for a person: ``python -m agent.library show``."""
    if not snapshots:
        return "The library is empty."
    labels, datasets = _labels(snapshots), _all_datasets(snapshots)
    lines = []
    for snapshot in snapshots:
        ident = str(snapshot["id"])
        lines += [f"{labels[ident]}  ({snapshot.get('path')}; filed {snapshot.get('filed')})"]
        by_tag: dict[str, list[dict[str, Any]]] = {}
        for run in snapshot["runs"]:
            by_tag.setdefault(str(run.get("data_tag")), []).append(run)
        for tag, runs in by_tag.items():
            dataset = datasets.get(tag, {})
            group = [Past(labels[ident], ident, run, dataset, False, False) for run in runs]
            tries = [p for p in group if not p.baseline and p.metric(metric) is not None]
            tries.sort(key=lambda p: p.metric(metric), reverse=True)
            base = next((p for p in reversed(group) if p.baseline and p.metric(metric)), None)
            looks = int((snapshot.get("validation_looks") or {}).get(tag) or 0)
            lines += [
                f"  data {tag}: {dataset_line(dataset)}",
                f"    periods: {dataset.get('splits')}",
                f"    {len(tries)} configuration(s) scored on dev, "
                f"{sum(1 for p in group if p.run.get('status') == 'failed')} failed or rejected, "
                f"{looks} scored on validation; baseline dev {metric} "
                f"{fmt(base.metric(metric)) if base else 'n/a'}",
            ]
            for past in tries:
                test = finite((past.run.get("dev_test") or {}).get("tstat"))
                lines.append(
                    f"    {past.run_id:>5}  dev {metric} {fmt(past.metric(metric)):>7}  "
                    f"t {fmt(test, 2):>5}  {flat(settings_line(past.run), 60)}  "
                    f"{flat(past.run.get('hypothesis'), 90)}"
                )
        if snapshot.get("unplaced"):
            lines.append(
                f"  {snapshot['unplaced']} run(s) could not be placed: their sessions did not "
                "record which data they used"
            )
        lines.append("")
    lines.append(
        "Dev results only. The library never holds a validation result; those are in each "
        "workspace's report.md."
    )
    return "\n".join(lines)


# --- command line -----------------------------------------------------------------------
def _say(text: str) -> None:
    """Print, also on a console that cannot show every character a researcher wrote."""
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "ascii"
        print(text.encode(encoding, errors="replace").decode(encoding))


def _memory_dir(asked: Path | None, settings: Path | None) -> Path:
    """The library to use: the one named, else the settings file's, else the default."""
    if asked is not None:
        return asked
    file = find_settings(settings)
    found = load_settings(file).get("memory_dir") if file else None
    # Read from the module when called, not bound when it was imported.
    return Path(found) if found else config_module.DEFAULT_MEMORY_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent.library",
        description="The record of all research, shared by every workspace. Sessions file "
        "themselves; this command adds workspaces made before the library existed, shows what "
        "is on file, and takes a workspace out.",
    )
    parser.add_argument(
        "--memory-dir",
        type=Path,
        help=f"The library's folder (default: dir under [memory] in the settings file, else "
        f"{DEFAULT_MEMORY_DIR}).",
    )
    parser.add_argument("--settings", type=Path, help="Settings file to take the folder from.")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="File one or more existing workspaces.")
    add.add_argument("workdirs", nargs="+", type=Path, metavar="WORKDIR")
    add.add_argument(
        "--note",
        help="A few words on the data these workspaces used, for workspaces made before "
        'sessions recorded that (for example "40 of today\'s large US stocks").',
    )
    commands.add_parser("show", help="List what is on file. Dev results only.")
    remove = commands.add_parser("remove", help="Take a workspace out of the library.")
    remove.add_argument("name", help="Its folder name, or its id as `show` prints it.")
    args = parser.parse_args(argv)
    # A console that cannot show a character (a Windows code page, when the
    # output is piped or written to a file) must print "?" and carry on.
    from data.edgar import plain_output

    plain_output()

    try:
        memory_dir = _memory_dir(args.memory_dir, args.settings)
        library = Library(memory_dir.resolve())
        if args.command == "add":
            for workdir in args.workdirs:
                config = AgentConfig(goal="(library)", workdir=workdir, memory_dir=memory_dir)
                if not config.log_path.is_file():
                    raise LibraryError(
                        f"{config.workdir} is not a workspace with a research log "
                        f"(no {config.log_path.name} in {config.state_dir})"
                    )
                snapshot = file_workspace(config, note=args.note)
                if snapshot is None:
                    print(f"{config.workdir}: the research log is empty, nothing to file")
                    continue
                scored = sum(
                    1
                    for run in snapshot["runs"]
                    if not run.get("baseline") and (run.get("dev") or {}).get("sharpe") is not None
                )
                left = snapshot["unplaced"]
                print(
                    f"{config.workdir}: filed {len(snapshot['runs'])} run(s), {scored} of them "
                    "scored on dev"
                    + (
                        f"; {left} run(s) left out, their sessions did not record their data"
                        if left
                        else ""
                    )
                )
            print(f"library: {library.path}")
        elif args.command == "show":
            _say(render_library(library.read()))
            for name in library.unreadable:
                print(f"(could not read {library.folder / name})")
        else:
            gone = library.remove(args.name)
            if not gone:
                raise LibraryError(
                    f"the library at {library.path} holds no workspace {args.name!r}"
                )
            print(
                f"removed from the library: {', '.join(gone)}. The workspace itself is untouched."
            )
    except (LibraryError, SettingsError, BackendError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

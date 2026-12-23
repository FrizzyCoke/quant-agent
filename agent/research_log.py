"""The research log: an append-only record of what was tried and how it did.

The harness writes every training run and every evaluation here itself, so
the numbers in the final report never pass through the LLM. The LLM adds
free-text notes through a tool. The file survives across sessions, which is
how a new session knows what earlier ones already tried.

A run can carry two results from the referee: one on dev, which the LLM sees
and steers by, and, if it made the shortlist, one on validation, which only
the human's report shows. A shortlisted run can also carry the auditor's
review, which only the human's report shows as well.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import BLEND_MODEL


def fingerprint(
    source: str,
    model: str,
    params: dict[str, Any],
    target: str,
    horizon: int,
    smooth_halflife: float,
    data_tag: str = "",
) -> str:
    """Identity of a configuration on a given dataset, used to spot exact repeats."""
    payload = json.dumps(
        {
            "data": data_tag,
            "source": source,
            "model": model,
            "params": params,
            "target": target,
            "horizon": horizon,
            "smooth_halflife": smooth_halflife,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# Kind of the log event that records one variant scored by the ablation report
# (``agent/ablation.py``): a run trained again with one group of inputs
# scrambled. It is not a run: it has no run id, no result in the log, and
# nothing that reads runs sees it. It is on record only to be counted.
ABLATION_EVENT = "ablation"


def ablation_key(event: dict[str, Any]) -> tuple[str, str, str, str] | None:
    """What tells one ablated variant from another, or None for any other event.

    The data it was made on, the configuration it was made from, the inputs
    that were scrambled and the random draw.
    """
    if event.get("kind") != ABLATION_EVENT or not event.get("data_tag"):
        return None
    return (
        str(event["data_tag"]),
        str(event.get("fingerprint") or event.get("run_id")),
        str(event.get("part")),
        str(event.get("draw")),
    )


def ablation_tries(events: list[dict[str, Any]]) -> dict[str, int]:
    """How many ablated variants were scored on dev, by the tag of the data they were made on.

    A variant that was recorded twice counts once (see ``ablation_key``).
    """
    seen = {key for key in map(ablation_key, events) if key is not None}
    counts: dict[str, int] = {}
    for tag, _, _, _ in seen:
        counts[tag] = counts.get(tag, 0) + 1
    return counts


# What is kept of an "audit" event on the run it is about.
AUDIT_FIELDS = ("status", "model", "checks", "summary", "error", "cost_usd", "tries", "ts")


@dataclass
class RunRecord:
    run_id: str
    status: str  # "trained" or "failed"
    session: str = ""
    ts: str = ""
    strategy_file: str = ""
    fingerprint: str = ""
    data_tag: str = ""
    model: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    target: str = ""
    horizon: int = 0
    smooth_halflife: float = 0.0
    hypothesis: str = ""
    baseline: bool = False
    error: str | None = None
    train: dict[str, Any] = field(default_factory=dict)
    # The referee's result on dev: what the researcher sees and ranks by.
    metrics: dict[str, Any] | None = None
    # The referee's result on validation. Only shortlisted runs have one, the
    # harness records it when a session ends, and the researcher never sees it.
    validation: dict[str, Any] | None = None
    # The auditor's review (see agent/auditor.py). It is written after the
    # run was scored on validation, so the researcher never sees it either.
    audit: dict[str, Any] | None = None
    # Trade rules of its own (see referee/portfolio.py), every key filled in.
    # None: the run is scored with the standard book of its session.
    trade_rules: dict[str, Any] | None = None
    # For a run made by the trade_rules tool: the run whose stored scores it
    # uses. Its own scores are a copy of that run's; only the rules differ.
    based_on: str | None = None
    # For a run with trade rules of its own: the fingerprint of the
    # configuration that made its scores, rules apart.
    scores_fingerprint: str | None = None

    @property
    def blend(self) -> dict[str, Any] | None:
        """What the harness recorded about a blend when it made it; None for any other run.

        A blend is several trained runs combined into one (``agent/blend.py``).
        """
        if self.model != BLEND_MODEL:
            return None
        info = self.train.get("blend")
        return info if isinstance(info, dict) else {}

    @property
    def audited(self) -> bool:
        """Reviewed by the auditor, with a verdict recorded."""
        return self.audit is not None and self.audit.get("status") == "done"

    @property
    def evaluated(self) -> bool:
        """Scored on dev."""
        return self.metrics is not None

    @property
    def valid(self) -> bool:
        """False when the referee flagged the dev result (for example suspected look-ahead)."""
        return self.evaluated and self.metrics.get("valid") is not False

    @property
    def validated(self) -> bool:
        """Scored on validation."""
        return self.validation is not None

    @property
    def validation_valid(self) -> bool:
        return self.validated and self.validation.get("valid") is not False

    def metric(self, name: str, split: str = "dev") -> float | None:
        metrics = self.metrics if split == "dev" else self.validation
        if not metrics:
            return None
        value = metrics.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if math.isfinite(value) else None


class ResearchLog:
    def __init__(self, path: Path, session: str = "") -> None:
        self.path = Path(path)
        self.session = session
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, kind: str, **fields: Any) -> dict[str, Any]:
        event = {
            "kind": kind,
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "session": self.session,
            **fields,
        }
        line = json.dumps(event, default=str)
        with self.path.open("a", encoding="utf-8") as handle:
            if self._ends_mid_line():
                handle.write("\n")  # a crash left a half-written line; start a fresh one
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return event

    def _ends_mid_line(self) -> bool:
        try:
            with self.path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    return False
                handle.seek(-1, os.SEEK_END)
                return handle.read(1) != b"\n"
        except OSError:
            return False

    def events(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a half-written line from a crash; skip it
                if isinstance(event, dict) and "kind" in event:
                    out.append(event)
        return out

    def runs(self) -> dict[str, RunRecord]:
        """Fold the event stream into one record per run, in order of creation."""
        records: dict[str, RunRecord] = {}
        known = set(RunRecord.__dataclass_fields__)
        for event in self.events():
            if event["kind"] == "run" and event.get("run_id"):
                data = {k: v for k, v in event.items() if k in known}
                records[event["run_id"]] = RunRecord(**data)
            elif event["kind"] == "eval" and event.get("run_id") in records:
                metrics = event.get("metrics")
                if not isinstance(metrics, dict):
                    continue
                # Logs written before the dev period existed have no split
                # field; everything they scored was validation.
                if event.get("split", "validation") == "dev":
                    records[event["run_id"]].metrics = metrics
                else:
                    records[event["run_id"]].validation = metrics
            elif event["kind"] == "audit" and event.get("run_id") in records:
                record = records[event["run_id"]]
                # A later attempt that failed does not wipe out a finished review.
                if event.get("status") == "done" or not record.audited:
                    record.audit = {k: event.get(k) for k in AUDIT_FIELDS}
        return records

    def notes(self) -> list[dict[str, Any]]:
        return [e for e in self.events() if e["kind"] == "note"]

    def blocked(self) -> list[dict[str, Any]]:
        return [e for e in self.events() if e["kind"] == "blocked"]

    def next_run_id(self) -> str:
        numbers = [
            int(run_id[1:])
            for run_id in self.runs()
            if run_id.startswith("r") and run_id[1:].isdigit()
        ]
        return f"r{max(numbers, default=0) + 1:03d}"

    def find_fingerprint(self, value: str) -> RunRecord | None:
        """The most recent successfully trained run with this exact configuration."""
        match = None
        for record in self.runs().values():
            if record.fingerprint == value and record.status == "trained":
                match = record
        return match


def on_data(runs: dict[str, RunRecord], data_tag: str | None) -> dict[str, RunRecord]:
    """Only the runs made on this dataset. Results on other data are not comparable."""
    if data_tag is None:
        return dict(runs)
    return {run_id: r for run_id, r in runs.items() if r.data_tag == data_tag}


def ranked(runs: dict[str, RunRecord], metric: str) -> list[RunRecord]:
    """Runs with a valid dev result, best on dev first. Runs without the metric are left out."""
    scored = [r for r in runs.values() if r.valid and r.metric(metric) is not None]
    return sorted(scored, key=lambda r: r.metric(metric), reverse=True)


def latest_baseline(runs: dict[str, RunRecord]) -> RunRecord | None:
    """The most recent baseline run with a valid dev result."""
    return next((r for r in reversed(list(runs.values())) if r.baseline and r.valid), None)


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _by_period(record: RunRecord, metric: str) -> str:
    """ ", by period 0.41 / 0.10 / -0.22": a run's dev result in each period, oldest first."""
    listed = (record.metrics or {}).get("periods")
    if not record.valid or not isinstance(listed, list) or len(listed) < 2:
        return ""
    values = [part.get(metric) if isinstance(part, dict) else None for part in listed]
    return f", {metric} by period " + " / ".join(_fmt(value, 2) for value in values)


def own_rules_note(record: RunRecord) -> str:
    """ ", trade rules: hold 0.1, keep 0.4, rank (scores of r003)" for a run with its own."""
    return rules_note(record.trade_rules, record.based_on)


def rules_note(rules: Any, based_on: Any = None) -> str:
    """The same from the rules themselves, for a run that is on file as plain values."""
    if not isinstance(rules, dict):
        return ""

    def number(key: str) -> str:
        value = rules.get(key)
        plain = isinstance(value, (int, float)) and not isinstance(value, bool)
        return f"{value:g}" if plain else str(value)

    # A log can come from another version of the code: nothing here may fail on it.
    bits = [f"hold {number('hold')}", f"keep {number('keep')}", str(rules.get("weighting"))]
    if rules.get("risk") not in (None, "none"):
        bits.append(str(rules["risk"]))
    if rules.get("max_weight") is not None:
        bits.append(f"max_weight {number('max_weight')}")
    if rules.get("rebalance_every") not in (None, 1):
        bits.append(f"every {number('rebalance_every')} days")
    if rules.get("band"):
        bits.append(f"band {number('band')}")
    origin = f" (scores of {based_on})" if based_on else ""
    return f", trade rules: {', '.join(bits)}{origin}"


def _train_ic(record: RunRecord) -> str:
    return f", train_ic {_fmt(record.train.get('train_ic'), 4)}"


def _what(record: RunRecord) -> str:
    """What a run is, in a few words: its model and file, or a blend's members and outcome."""
    info = record.blend
    if info is None:
        return (
            f"{record.model} on {record.strategy_file} "
            f"(target {record.target}, horizon {record.horizon}, "
            f"smooth {record.smooth_halflife:g})"
        )
    settings = {k: v for k, v in record.params.items() if k != "members"}
    notes = []
    if info.get("fell_back"):
        notes.append("replaced by the plain mean of its pool")
    notes.append(
        "confirmed against its best member"
        if info.get("confirmed")
        else "NOT confirmed against its best member, so not for the shortlist"
    )
    return (
        f"blend of {record.strategy_file} ({json.dumps(settings, sort_keys=True)}, "
        f"smooth {record.smooth_halflife:g}; {'; '.join(notes)})"
    )


def summarize(log: ResearchLog, metric: str, limit: int = 30, data_tag: str | None = None) -> str:
    """Compact text view of the log for the LLM. Dev results only.

    Never validation results, and never the auditor's reviews, which were
    written with the validation results in view.
    """
    all_runs = log.runs()
    runs = on_data(all_runs, data_tag)
    notes = log.notes()
    if not runs and not notes:
        return "The research log is empty. Nothing has been tried yet."
    lines = [f"Runs so far: {len(runs)}. Ranked by dev {metric}, best first:"]
    if len(all_runs) > len(runs):
        lines.insert(
            0,
            f"({len(all_runs) - len(runs)} older runs used a different dataset and are "
            "not comparable; they are left out.)",
        )
    order = ranked(runs, metric)
    for record in order[:limit]:
        tag = " [baseline]" if record.baseline else ""
        lines.append(
            f"- {record.run_id}{tag}: {_what(record)} "
            f"sharpe {_fmt(record.metric('sharpe'))}, ic {_fmt(record.metric('ic'), 4)}, "
            f"cagr {_fmt(record.metric('cagr'))}, maxdd {_fmt(record.metric('max_drawdown'))}, "
            f"turnover {_fmt(record.metric('turnover'), 1)}"
            + ("" if record.blend is not None else _train_ic(record))
            + own_rules_note(record)
            + _by_period(record, metric)
            + (f" | {record.hypothesis[:120]}" if record.hypothesis else "")
        )
    if len(order) > limit:
        lines.append(f"(and {len(order) - limit} lower-ranked runs)")

    ranked_ids = {r.run_id for r in order}
    flagged = [r for r in runs.values() if r.evaluated and not r.valid]
    if flagged:
        lines.append("Flagged invalid by the referee (not ranked):")
        for record in flagged[-10:]:
            flags = (record.metrics or {}).get("flags") or []
            lines.append(f"- {record.run_id}: {record.strategy_file} flags={flags}")
    unranked = [r for r in runs.values() if r.valid and r.run_id not in ranked_ids]
    if unranked:
        lines.append(
            f"Evaluated, but the referee returned no usable {metric} (not ranked): "
            + ", ".join(r.run_id for r in unranked[-15:])
        )
    pending = [r for r in runs.values() if r.status == "trained" and not r.evaluated]
    if pending:
        lines.append("Trained but not evaluated: " + ", ".join(r.run_id for r in pending[-15:]))
    failed = [r for r in runs.values() if r.status == "failed"]
    if failed:
        lines.append(f"Failed runs ({len(failed)}), most recent last:")
        for record in failed[-8:]:
            reason = (record.error or "").strip().splitlines()[0][:160] if record.error else ""
            lines.append(f"- {record.run_id}: {record.model} on {record.strategy_file}: {reason}")

    if notes:
        lines.append(f"Notes ({len(notes)}), most recent last:")
        for note in notes[-12:]:
            ref = f" [{note['run_id']}]" if note.get("run_id") else ""
            if note.get("verdict"):
                ref += f" hypothesis {note['verdict']}"
            lines.append(f"- {note['ts'][:16]}{ref}: {str(note.get('text', ''))[:400]}")
    return "\n".join(lines)

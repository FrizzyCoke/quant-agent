"""Train one earlier configuration again, unchanged, on the data now in the cache.

    python -m agent.run --rerun runs/real1 r014 --workdir runs/sharadar1

A result found on one dataset is a claim about that dataset. When the data
changes (a larger stock list, one without survivorship bias), the honest
question is whether the same configuration still beats the baseline there.
So this takes the strategy file exactly as it was run and the settings
exactly as they were logged, trains the baseline and that one configuration
on the current data, and scores both on dev and on validation. No model
writes or changes anything, and nothing is tuned.

How it differs from a research session:

* The configuration is scored on validation whatever it does on dev. A
  session shortlists only what beats the baseline on dev, because it chooses
  among many tries. Here there is one try, fixed in advance, and "it no
  longer beats the baseline on dev" is an answer too.
* It is one look at validation on the new data, and it counts as one: run
  again, the same rerun is recognised and nothing is scored twice.

The source workspace is only read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .book import MOMENTUM_LABEL, book_of_baseline, fingerprint_with_rules
from .config import AgentConfig
from .interfaces import BackendError
from .research_log import ResearchLog, RunRecord, fingerprint, latest_baseline, on_data
from .session import Session
from .training import (
    UNFITTED_HORIZON,
    UNFITTED_TARGET,
    RequestError,
    TrainOutcome,
    TrainRequest,
    evaluate_run,
    train,
    validate_run,
)

# Kind of the log event that ties a run of this workspace to the run it repeats.
RERUN_EVENT = "rerun"
# What is kept of the earlier results, for the comparison in the report.
KEPT_METRICS = ("sharpe", "ic", "cagr", "max_drawdown", "turnover", "n_days", "valid")
SNAPSHOT = "strategy.py"  # the code of a run, as kept in its run directory


class RerunError(ValueError):
    """The earlier run cannot be found or cannot be repeated. Nothing was run."""


@dataclass
class Source:
    """An earlier run: where it is, what was logged, and the code that was run."""

    workdir: Path
    record: RunRecord
    code: str
    baseline: RunRecord | None  # the baseline it was compared with there
    # False when the stored code could not be matched with the log's
    # fingerprint, which a log from an earlier version of the code can cause.
    matches_log: bool


def _fingerprints(record: RunRecord, code: str) -> set[str]:
    """What the log's fingerprint would be if ``code`` is the code that was run.

    The signal model's fingerprint leaves out target and horizon; logs written
    before that was so include them. Both are accepted.
    """
    labels = [(record.target, record.horizon)]
    if record.model == "signal":
        labels.append((UNFITTED_TARGET, UNFITTED_HORIZON))
    found = {
        fingerprint(
            code,
            record.model,
            record.params,
            target,
            horizon,
            float(record.smooth_halflife),
            record.data_tag,
        )
        for target, horizon in labels
    }
    if record.trade_rules:
        # A run with trade rules of its own is identified by its scores and the rules.
        found |= {fingerprint_with_rules(mark, record.trade_rules) for mark in found}
    return found


def read_source(workdir: Path, run_id: str) -> Source:
    """Find ``run_id`` in the workspace at ``workdir``, with the code it ran."""
    there = AgentConfig(goal="(rerun source)", workdir=workdir)
    if not there.log_path.is_file():
        raise RerunError(
            f"{there.workdir} is not a workspace with a research log (no {there.log_path.name} "
            f"in {there.state_dir}). Give the --workdir of the session that made the run."
        )
    runs = ResearchLog(there.log_path).runs()
    record = runs.get(run_id)
    if record is None:
        known = [r.run_id for r in runs.values() if r.status == "trained" and not r.baseline]
        raise RerunError(
            f"{there.workdir} has no run {run_id!r}. Its trained runs: "
            f"{', '.join(known[-15:]) or 'none'}"
        )
    if record.baseline:
        kind = "market" if book_of_baseline(record) == "long_only" else MOMENTUM_LABEL
        raise RerunError(
            f"{run_id} is the {kind} baseline, which is trained on the new data anyway"
        )
    if record.status != "trained":
        raise RerunError(f"{run_id} failed in training there, so there is nothing to repeat")
    if record.blend is not None:
        raise RerunError(
            f"{run_id} is a blend of other runs ({record.strategy_file}) and has no code of "
            "its own to repeat. Rerun the members it was made of; a blend of them is made in "
            "a research session, with the blend tool"
        )

    snapshot = there.runs_dir / run_id / SNAPSHOT
    in_sandbox = there.sandbox_dir / record.strategy_file
    if snapshot.is_file():
        code = snapshot.read_text(encoding="utf-8", errors="replace")
        matches = record.fingerprint in _fingerprints(record, code)
    elif record.strategy_file and in_sandbox.is_file():
        # The researcher may have edited this file after the run. It is used
        # only when it is provably the code that was run.
        code = in_sandbox.read_text(encoding="utf-8", errors="replace")
        matches = record.fingerprint in _fingerprints(record, code)
        if not matches:
            raise RerunError(
                f"the code of {run_id} was not kept ({snapshot} is missing), and "
                f"{record.strategy_file} in the sandbox has been changed since the run"
            )
    else:
        raise RerunError(f"the code of {run_id} was not kept: {snapshot} is missing")
    baseline = latest_baseline(on_data(runs, record.data_tag))
    return Source(there.workdir, record, code, baseline, matches)


def strategy_name(source: Source) -> str:
    """Where the code goes in the new sandbox: a name that says what it repeats."""
    stem = Path(source.record.strategy_file or SNAPSHOT).stem
    return f"strategies/rerun_{source.record.run_id}_{stem}.py"


def train_again(session: Session, source: Source) -> TrainOutcome:
    """Train the earlier configuration on this session's data, with nothing changed."""
    record = source.record
    relative = strategy_name(source)
    target = session.config.sandbox_dir / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source.code, encoding="utf-8")
    request = TrainRequest(
        strategy_file=relative,
        model=record.model,
        params=dict(record.params),
        target=record.target,
        horizon=int(record.horizon),
        smooth_halflife=float(record.smooth_halflife),
        hypothesis=(
            f"Rerun of {record.run_id} from {source.workdir}, unchanged. {record.hypothesis}"
        ).strip(),
        # Its own trade rules, if it had any. Without, it is scored with the
        # standard book of this session, which the command sets to the book
        # of the workspace the run comes from.
        trade_rules=dict(record.trade_rules) if record.trade_rules else None,
    )
    return train(session, request, source=source.code)


def _kept(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    return None if metrics is None else {k: metrics.get(k) for k in KEPT_METRICS}


def score(session: Session, source: Source, run_id: str, baseline: RunRecord | None) -> dict:
    """Score the rerun and the baseline on dev and validation, and record the pair.

    Returns the errors by run id. A run that already has a result is not
    scored again.
    """
    errors: dict[str, str] = {}
    evaluate_run(session, run_id)
    if session.config.shortlist > 0:
        wanted = ([baseline.run_id] if baseline is not None and baseline.valid else []) + [run_id]
        for each in wanted:
            try:
                validate_run(session, each)
            except (RequestError, BackendError, ValueError, OSError) as exc:
                errors[each] = f"{type(exc).__name__}: {exc}"
    already = any(event.get("run_id") == run_id for event in rerun_events(session.log))
    if not already:
        there = source.record
        session.log.append(
            RERUN_EVENT,
            run_id=run_id,
            baseline=baseline.run_id if baseline is not None else None,
            source_workdir=str(source.workdir),
            source_run=there.run_id,
            source_data_tag=there.data_tag,
            source_matches_log=source.matches_log,
            source_dev=_kept(there.metrics),
            source_validation=_kept(there.validation),
            source_baseline_dev=_kept(source.baseline.metrics) if source.baseline else None,
            source_baseline_validation=(
                _kept(source.baseline.validation) if source.baseline else None
            ),
        )
    return errors


def rerun_events(log: ResearchLog) -> list[dict[str, Any]]:
    return [event for event in log.events() if event["kind"] == RERUN_EVENT]


def reruns_by_run(log: ResearchLog) -> dict[str, dict[str, Any]]:
    """The rerun event of each run of this workspace that repeats an earlier one."""
    return {str(event.get("run_id")): event for event in rerun_events(log)}

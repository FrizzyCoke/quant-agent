"""The only place validation is scored: a shortlist, once, when a session ends.

While it works, the researcher sees dev results and nothing else. A score it
can see is a score it can fit, and twenty looks at the same four years are
enough to make noise look like a finding. So validation is kept out of the
loop. When the session is over the harness takes the few configurations that
did best on dev, scores each of them on validation once, and writes the
results into the report for the human. The researcher never reads them, in
this session or a later one.

The validation scores of each configuration were already made during its
training run (the model fitted before each validation period, on everything
before it), so nothing is trained here.
"""

from __future__ import annotations

from typing import Any

from .blend import confirmed
from .interfaces import BackendError
from .research_log import RunRecord, latest_baseline, on_data, ranked
from .runner import VALIDATION_PREDICTIONS
from .session import Session
from .training import RequestError, prediction_similarity, validate_run

# Two runs whose dev scores rank the tickers this alike are one bet. Only the
# better of them takes a place on the shortlist.
SAME_BET = 0.95


def contenders(session: Session) -> tuple[list[RunRecord], str | None]:
    """Runs that may take a place, best on dev first, or the reason there are none."""
    cfg = session.config
    runs = on_data(session.log.runs(), session.data_tag())
    order = [r for r in ranked(runs, cfg.rank_by) if not r.baseline]
    if not order:
        return [], "no configuration has a valid dev result"
    # A blend that was not ahead of its best member on the last dev period
    # takes no place (see agent/blend.py). The member can stand for itself.
    order = [r for r in order if confirmed(r)]
    if not order:
        return (
            [],
            "the only configurations with a valid dev result are blends that were not confirmed",
        )
    if not cfg.baseline:
        return order, None
    baseline = latest_baseline(runs)
    bar = baseline.metric(cfg.rank_by) if baseline is not None else None
    if bar is None:
        # Without the bar there is nothing to beat, and a look at validation
        # should not go to a run that has not earned it.
        return [], "the baseline has no valid dev result, so there is nothing to compare with"
    ahead = [r for r in order if r.metric(cfg.rank_by) > bar]
    if not ahead:
        return [], "no configuration beat the baseline on dev"
    return ahead, None


def pick_shortlist(session: Session) -> list[RunRecord]:
    """The best distinct configurations on dev, best first. Never the baseline.

    A configuration has to beat the baseline on dev to get a place: one that
    could not do that is not worth a look at validation. (With ``--no-baseline``
    there is no bar and the best on dev are taken.) All sessions on this
    dataset count, so a later session that finds nothing better adds no look.
    """
    cfg = session.config
    qualified, _ = contenders(session)
    picked: list[RunRecord] = []
    for record in qualified:
        if len(picked) >= cfg.shortlist:
            break
        if not (cfg.runs_dir / record.run_id / VALIDATION_PREDICTIONS).is_file():
            continue  # its fit for validation failed; the report says so
        alike = (prediction_similarity(session, record.run_id, p.run_id) for p in picked)
        if any(value is not None and value > SAME_BET for value in alike):
            continue
        picked.append(record)
    return picked


def score_shortlist(session: Session) -> dict[str, Any]:
    """Score the shortlist and the baseline on validation. Returns what was done.

    Runs that already have a validation result are not scored again.
    """
    runs = on_data(session.log.runs(), session.data_tag())
    shortlist = pick_shortlist(session)
    reason = None
    if not shortlist:
        _, reason = contenders(session)
        reason = reason or "no configuration that beat the baseline has validation scores stored"
    # The baseline is scored only as the reference for a shortlist.
    baseline = latest_baseline(runs) if shortlist else None
    wanted = [r.run_id for r in ([baseline] if baseline else []) + shortlist]

    newly_scored: list[str] = []
    errors: dict[str, str] = {}
    for run_id in wanted:
        try:
            _, cached = validate_run(session, run_id)
        except (RequestError, BackendError, ValueError, OSError) as exc:
            errors[run_id] = f"{type(exc).__name__}: {exc}"
            continue
        if not cached:
            newly_scored.append(run_id)

    outcome = {
        "shortlist": [r.run_id for r in shortlist],
        "baseline": baseline.run_id if baseline else None,
        "newly_scored": newly_scored,
        "errors": errors,
        "reason": reason,
    }
    if wanted:
        session.log.append("shortlist", metric=session.config.rank_by, **outcome)
    return outcome

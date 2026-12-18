"""The final report: a ranked markdown table of every configuration tried.

Built from the research log, which the harness writes. The LLM's own notes
appear in their own section and are labelled as such.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .research_log import RunRecord, on_data, ranked
from .session import Session


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _cell(text: Any, limit: int = 140) -> str:
    """Make free text safe inside a markdown table cell."""
    flat = " ".join(str(text or "").split()).replace("|", "\\|")
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _params(record: RunRecord) -> str:
    used = record.train.get("params_used") or record.params
    bits = [f"{k}={v}" for k, v in sorted(used.items())]
    if record.smooth_halflife:
        bits.append(f"smooth_halflife={record.smooth_halflife:g}")
    return ", ".join(bits) or "defaults"


def build_report(session: Session, outcome: dict[str, Any] | None = None) -> str:
    cfg, splits, budget = session.config, session.splits, session.budget
    outcome = outcome or {}
    all_runs = session.log.runs()
    try:
        data_tag: str | None = session.data_tag()
    except Exception:
        data_tag = None
    runs = on_data(all_runs, data_tag)
    metric = cfg.rank_by
    order = ranked(runs, metric)
    baseline = next((r for r in reversed(list(runs.values())) if r.baseline and r.valid), None)
    base_value = baseline.metric(metric) if baseline else None

    lines: list[str] = ["# Research report", ""]
    if session.backend.synthetic:
        lines += [
            "> **Demo run on synthetic prices.** These numbers say nothing about real markets.",
            "",
        ]
    lines += [
        f"- Goal: {cfg.goal}",
        f"- Written: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Data: {session.backend.name}",
        f"- Splits: {splits.describe()}",
        f"- Model: {cfg.model}",
        f"- Training runs this session: {budget.runs_used} of {cfg.max_runs}",
    ]
    if budget.reported_usd is not None:
        lines.append(
            f"- Spend this session: ${budget.reported_usd:.4f} of ${cfg.budget_usd:.2f} "
            f"(as reported by Claude Code; our own estimate was ${budget.estimated_usd:.4f})"
        )
    else:
        lines.append(
            f"- Spend this session: about ${budget.estimated_usd:.4f} of ${cfg.budget_usd:.2f} "
            "(estimated from token usage)"
        )
    if outcome.get("stop_reason"):
        lines.append(f"- Session ended: {outcome['stop_reason']}")
    lines.append("")

    lines += [f"## Ranked configurations (validation, by {metric})", ""]
    if not order:
        lines += ["No configuration has been evaluated yet.", ""]
    else:
        lines += [
            f"| Rank | Run | Strategy | Model | Sharpe | IC | CAGR | Max DD | Turnover | "
            f"vs baseline ({metric}) | In-sample IC | Hypothesis |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for position, record in enumerate(order, 1):
            value = record.metric(metric)
            if record.baseline:
                versus = "baseline"
            elif base_value is None or value is None:
                versus = "n/a"
            else:
                versus = f"{value - base_value:+.3f}"
            lines.append(
                f"| {position} | {record.run_id} | {_cell(record.strategy_file, 60)} | "
                f"{record.model} | {_num(record.metric('sharpe'))} | "
                f"{_num(record.metric('ic'), 4)} | {_pct(record.metric('cagr'))} | "
                f"{_pct(record.metric('max_drawdown'))} | {_num(record.metric('turnover'), 1)} | "
                f"{versus} | {_num(record.train.get('train_ic'), 4)} | {_cell(record.hypothesis)} |"
            )
        lines.append("")
        best = order[0]
        if baseline is not None and best.run_id != baseline.run_id and base_value is not None:
            lines.append(
                f"Best: **{best.run_id}** with {metric} {_num(best.metric(metric))}, against "
                f"{_num(base_value)} for the 12-1 momentum baseline ({baseline.run_id})."
            )
        elif baseline is not None and best.run_id == baseline.run_id:
            lines.append("Nothing tried so far beats the 12-1 momentum baseline.")
        lines.append("")

    scored = len(order)
    lines += [
        "## How much to trust this",
        "",
        f"- {scored} configuration(s) were scored on the same validation data. The best of "
        "several tries is biased upwards, and the more that were tried, the larger the bias. "
        "Treat the top row as a candidate, not a result.",
        "- The test period has not been touched. It is the only clean check left, so use it "
        "once, on one chosen configuration.",
        "- Sharpe, CAGR, drawdown and turnover are after the referee's trading costs. "
        "In-sample IC is measured on the training window against the run's own label horizon "
        "and is shown only to spot overfitting.",
        "",
    ]

    flagged = [r for r in runs.values() if r.evaluated and not r.valid]
    if flagged:
        lines += ["## Flagged invalid by the referee (not ranked)", ""]
        for record in flagged:
            flags = (record.metrics or {}).get("flags") or []
            lines.append(
                f"- {record.run_id} ({_cell(record.strategy_file, 60)}): {_cell(flags, 300)}"
            )
        lines.append("")

    ranked_ids = {r.run_id for r in order}
    unranked = [r for r in runs.values() if r.valid and r.run_id not in ranked_ids]
    if unranked:
        lines += [
            f"## Evaluated, but with no usable {metric} (not ranked)",
            "",
            ", ".join(r.run_id for r in unranked) + ". See the run details below.",
            "",
        ]

    failed = [r for r in runs.values() if r.status == "failed"]
    if failed:
        lines += ["## Failed or rejected runs", ""]
        for record in failed:
            reason = (record.error or "").strip().splitlines()[0] if record.error else "unknown"
            lines.append(
                f"- {record.run_id} ({record.model} on {_cell(record.strategy_file, 60)}): "
                f"{_cell(reason, 300)}"
            )
        lines.append("")

    pending = [r for r in runs.values() if r.status == "trained" and not r.evaluated]
    if pending:
        lines += [
            "## Trained but never evaluated",
            "",
            ", ".join(r.run_id for r in pending),
            "",
        ]

    blocked = [e for e in session.log.blocked() if e.get("session") == session.session_id]
    lines += ["## Guard events this session", ""]
    if blocked:
        lines.append(f"The guard refused {len(blocked)} tool call(s):")
        lines.append("")
        for event in blocked[:30]:
            lines.append(f"- `{_cell(event.get('tool'), 60)}`: {_cell(event.get('reason'), 240)}")
        if len(blocked) > 30:
            lines.append(f"- (and {len(blocked) - 30} more in the log)")
    else:
        lines.append("The guard refused no tool calls.")
    lines.append("")

    notes = session.log.notes()
    if notes:
        lines += [
            "## Researcher's notes",
            "",
            "Written by the LLM. They are its reasoning, not verified results.",
            "",
        ]
        for note in notes[-40:]:
            ref = ""
            if note.get("run_id"):
                verdict = f", hypothesis {note['verdict']}" if note.get("verdict") else ""
                ref = f" ({note['run_id']}{verdict})"
            lines.append(f"- {str(note.get('ts', ''))[:16]}{ref}: {_cell(note.get('text'), 1200)}")
        lines.append("")

    if outcome.get("final_text"):
        lines += ["## Researcher's closing summary", "", str(outcome["final_text"]).strip(), ""]

    if runs:
        lines += ["## Run details", ""]
        for record in runs.values():
            status = "evaluated" if record.evaluated else record.status
            features = record.train.get("features") or []
            lines += [
                f"### {record.run_id}{' (baseline)' if record.baseline else ''}",
                "",
                f"- Status: {status}",
                f"- Strategy: `{record.strategy_file}`, code as run in "
                f"`state/runs/{record.run_id}/strategy.py`",
                f"- Model: {record.model} ({_cell(_params(record), 300)})",
                f"- Label: {record.target}, {record.horizon}-day horizon",
            ]
            if features:
                lines.append(f"- Features ({len(features)}): {_cell(', '.join(features), 400)}")
            if record.hypothesis:
                lines.append(f"- Hypothesis: {_cell(record.hypothesis, 600)}")
            if record.metrics:
                shown = {
                    k: v
                    for k, v in record.metrics.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                lines.append(
                    "- Validation: "
                    + ", ".join(f"{k} {_num(float(v), 4)}" for k, v in sorted(shown.items()))
                )
            lines.append("")

    other = len(all_runs) - len(runs)
    if other:
        lines += [
            f"_{other} run(s) in the log used a different dataset and are left out of this "
            "report because their results are not comparable._",
            "",
        ]
    return "\n".join(lines)


def write_report(session: Session, outcome: dict[str, Any] | None = None) -> str:
    text = build_report(session, outcome)
    path = session.config.report_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text

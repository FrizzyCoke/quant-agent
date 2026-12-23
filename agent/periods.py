"""A result period by period: does it hold throughout, or does one stretch carry it?

Dev and validation are walked through in periods, with the model fitted again
before each (``referee/splits.py``). The referee reports the result of the
whole window and of every period in it, cut out of the one backtest. This
module reads those breakdowns off the log and sets a run's next to the
baseline's.

Two plain figures come out of it:

* in how many periods the run was ahead of the baseline, and
* what is left of the result without its best period.

Neither is a test. A period is two or three years, and a Sharpe ratio measured
on two years has a standard error of about 0.7, so a run with a real edge
loses a period to the baseline now and then, and one without wins some. They
are there to show at a glance the case a single number hides: a result that
is one good stretch and nothing else.

Nothing here scores anything. The second figure is worked out from the daily
returns the referee saved (``agent.paired``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from referee.engine import performance

from .paired import stored_returns
from .research_log import RunRecord
from .session import Session

# What ``without_best`` is measured in, whatever a session ranks by: it is
# made from daily returns.
RETURNS_METRIC = "sharpe"


@dataclass(frozen=True)
class PeriodRow:
    """One period of a run's result, next to the baseline's result on the same days."""

    start: str
    end: str
    n_days: int
    value: float | None  # the run, on the metric asked for
    base: float | None  # the baseline; None when there is none or it has no such period
    values: dict[str, Any]  # everything the referee reported for the period

    @property
    def lead(self) -> float | None:
        if self.value is None or self.base is None:
            return None
        return self.value - self.base


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def breakdown(record: RunRecord | None, split: str = "dev") -> list[dict[str, Any]]:
    """The periods of a run's result on ``split``, as the referee reported them.

    Empty for a result that has none: one that was flagged, or one scored
    before results were broken down.
    """
    if record is None:
        return []
    metrics = record.metrics if split == "dev" else record.validation
    valid = record.valid if split == "dev" else record.validation_valid
    listed = (metrics or {}).get("periods")
    if not valid or not isinstance(listed, list):
        return []
    return [p for p in listed if isinstance(p, dict) and p.get("start") and p.get("end")]


def rows(
    record: RunRecord, baseline: RunRecord | None, metric: str, split: str = "dev"
) -> list[PeriodRow]:
    """A run's periods on ``split``, each with the baseline's value for the same period."""
    theirs = {p["start"]: p for p in breakdown(baseline, split)}
    out = []
    for period in breakdown(record, split):
        other = theirs.get(period["start"])
        same_days = other is not None and other.get("end") == period["end"]
        out.append(
            PeriodRow(
                start=str(period["start"]),
                end=str(period["end"]),
                n_days=int(_number(period.get("n_days")) or 0),
                value=_number(period.get(metric)),
                base=_number(other.get(metric)) if same_days else None,
                values=period,
            )
        )
    return out


def ahead(period_rows: list[PeriodRow]) -> tuple[int, int] | None:
    """(periods in which the run was ahead of the baseline, periods compared), or None."""
    leads = [row.lead for row in period_rows if row.lead is not None]
    if not leads:
        return None
    return sum(1 for lead in leads if lead > 0), len(leads)


@dataclass(frozen=True)
class WithoutBest:
    """A result with its best period taken out."""

    start: str  # the period left out
    end: str
    sharpe: float  # the run's Sharpe ratio on the other periods together
    base: float | None  # the baseline's on the same days


def _sharpe(returns: pd.Series) -> float | None:
    if len(returns) < 2:
        return None
    return _number(performance(returns)["sharpe"])


def without_best(
    session: Session, record: RunRecord, baseline: RunRecord | None, split: str = "dev"
) -> WithoutBest | None:
    """The Sharpe ratio of a run on all periods but its best one.

    "Best" is the period with the largest Sharpe lead over the baseline, or
    with the largest Sharpe when there is no baseline to compare with. None
    when the result has fewer than two periods, or when the daily returns of
    the run (or of the baseline) are not stored.
    """
    if record.baseline:
        return None
    period_rows = rows(record, baseline, RETURNS_METRIC, split)
    if len(period_rows) < 2:
        return None
    returns = stored_returns(session, record, split)
    if returns is None:
        return None
    benchmark = stored_returns(session, baseline, split) if baseline is not None else None
    if baseline is not None and benchmark is None:
        return None

    def strength(row: PeriodRow) -> float:
        value = row.lead if benchmark is not None else row.value
        return -math.inf if value is None else value

    best = max(period_rows, key=strength)
    if strength(best) == -math.inf:
        return None

    def rest(series: pd.Series) -> pd.Series:
        inside = (series.index >= pd.Timestamp(best.start)) & (
            series.index <= pd.Timestamp(best.end)
        )
        return series[~inside]

    sharpe = _sharpe(rest(returns))
    if sharpe is None:
        return None
    base = _sharpe(rest(benchmark)) if benchmark is not None else None
    return WithoutBest(best.start, best.end, sharpe, base)


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def ahead_text(record: RunRecord, baseline: RunRecord | None, metric: str, split: str) -> str:
    """ "3 of 4", or "n/a" when there is nothing to compare."""
    if record.baseline:
        return "baseline"
    found = ahead(rows(record, baseline, metric, split))
    return "n/a" if found is None else f"{found[0]} of {found[1]}"


def without_best_text(
    session: Session, record: RunRecord, baseline: RunRecord | None, split: str
) -> str | None:
    """One sentence on what is left of a result without its best period, or None."""
    found = without_best(session, record, baseline, split)
    if found is None:
        return None
    text = (
        f"Without its best period ({found.start} to {found.end}) the other periods together "
        f"give a Sharpe of {found.sharpe:.2f}"
    )
    if found.base is not None:
        text += f", against {found.base:.2f} for the baseline on the same days"
    return text + "."


def summary_lines(
    session: Session, record: RunRecord, baseline: RunRecord | None, metric: str, split: str = "dev"
) -> list[str]:
    """The breakdown of one result as text: a line per period, then the two figures.

    Empty when the result has a single period, since there is nothing to
    break down.
    """
    period_rows = rows(record, baseline, metric, split)
    if len(period_rows) < 2:
        return []
    lines = [f"Period by period ({metric}, with the model fitted again before each period):"]
    for row in period_rows:
        versus = "" if row.base is None else f" (baseline {_fmt(row.base)})"
        extra = []
        if metric != "ic":
            extra.append(f"ic {_fmt(_number(row.values.get('ic')), 4)}")
        extra.append(f"turnover {_fmt(_number(row.values.get('turnover')), 1)}x")
        lines.append(f"- {row.start} to {row.end}: {_fmt(row.value)}{versus}, {', '.join(extra)}")
    found = ahead(period_rows)
    if found is not None and not record.baseline:
        lines.append(f"Ahead of the baseline in {found[0]} of {found[1]} periods.")
    rest = without_best_text(session, record, baseline, split)
    if rest:
        lines.append(rest)
    return lines

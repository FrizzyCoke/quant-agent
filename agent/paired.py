"""Paired tests against the baseline, from the daily returns the referee saved.

"Run r007 has a Sharpe of 0.9 and the baseline 0.5" does not say whether r007
is better or was lucky. That takes the two strategies' daily returns, compared
day by day (``referee.significance``). So whenever the harness has the referee
score a run, it also has it save the run's daily returns, one file per run and
split in ``state/returns/``. This module reads them back and runs the tests.

Nothing here scores anything: no call to the referee's ``evaluate``, no
prices, no new look at any split. The numbers are worked out again from the
saved files each time they are needed, so the files are the only record.

The files hold outcomes, the validation ones included, so they live in the
harness's state folder: the researcher's file tools cannot reach it, strategy
code may not read it, and no strategy process can write there (which it can in
its own run directory).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from referee.engine import performance
from referee.evaluate import read_daily_returns
from referee.significance import best_lead_test, lead_needed, sharpe_lead_test

from .book import is_long_only
from .config import AgentConfig
from .research_log import RunRecord
from .session import Session

# The returns after costs are the ones compared: they are what Sharpe is made of.
RETURNS_COLUMN = "net"
# A saved file belongs to a logged result when its Sharpe ratio is the logged one.
_SAME_SHARPE = 1e-6


def returns_path(config: AgentConfig, run_id: str, split: str) -> Path:
    """Where the daily returns of ``run_id`` on ``split`` are kept."""
    return config.returns_dir / f"{run_id}_{split}.parquet"


def fresh_returns_path(config: AgentConfig, run_id: str, split: str) -> Path:
    """The same path, with whatever an earlier, unfinished scoring left there removed."""
    path = returns_path(config, run_id, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    return path


@lru_cache(maxsize=512)
def _read(path: str, stamp: tuple[int, int]) -> pd.Series:
    """One file's returns after costs. ``stamp`` makes a rewritten file a new entry."""
    return read_daily_returns(path)[RETURNS_COLUMN]


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        status = path.stat()
    except OSError:
        return None
    return status.st_mtime_ns, status.st_size


def _result_is_valid(record: RunRecord, split: str) -> bool:
    return record.valid if split == "dev" else record.validation_valid


def stored_returns(session: Session, record: RunRecord, split: str) -> pd.Series | None:
    """Daily returns after costs behind a run's logged result, or None.

    None when the result is missing or flagged, when no file was saved (runs
    scored before the files existed have none), or when the file does not
    reproduce the logged Sharpe ratio and so belongs to some other scoring.
    """
    logged = record.metric("sharpe", split)
    if logged is None or not _result_is_valid(record, split):
        return None
    path = returns_path(session.config, record.run_id, split)
    stamp = _stamp(path)
    if stamp is None:
        return None
    try:
        returns = _read(str(path), stamp)
    except (OSError, ValueError, KeyError):
        return None
    if returns.empty or not abs(performance(returns)["sharpe"] - logged) <= _SAME_SHARPE:
        return None
    return returns


def lead_test(
    session: Session, record: RunRecord, baseline: RunRecord | None, split: str = "dev"
) -> dict[str, Any] | None:
    """Paired test of a run's Sharpe lead over the baseline on ``split``.

    The result of ``referee.significance.sharpe_lead_test``, or None when the
    test cannot be made (see ``stored_returns``; also when the two do not
    cover the same days). With ``baseline=None``, for a workspace that has no
    baseline at all, the run's Sharpe ratio is tested against zero instead.
    """
    if record.baseline:
        return None
    returns = stored_returns(session, record, split)
    if returns is None:
        return None
    benchmark = None
    if baseline is not None:
        benchmark = stored_returns(session, baseline, split)
        if benchmark is None:
            return None
    try:
        return sharpe_lead_test(returns, benchmark)
    except ValueError:
        return None


@lru_cache(maxsize=64)
def _best(
    candidates: tuple[tuple[str, str, tuple[int, int]], ...], benchmark: tuple[str, tuple[int, int]]
) -> dict[str, Any] | None:
    returns = {run_id: _read(path, stamp) for run_id, path, stamp in candidates}
    try:
        return best_lead_test(returns, _read(*benchmark))
    except ValueError:
        return None


def best_of(
    session: Session, records: list[RunRecord], baseline: RunRecord | None, split: str = "dev"
) -> dict[str, Any] | None:
    """Test the best lead over the baseline among ``records``, allowing for the choosing.

    The result of ``referee.significance.best_lead_test`` over the runs given
    (the baseline among them is ignored), or None when there is no baseline or
    when any of them lacks stored returns: leaving tries out would make the
    search look smaller than it was.
    """
    if baseline is None:
        return None
    benchmark = stored_returns(session, baseline, split)
    if benchmark is None:
        return None
    candidates = []
    for record in records:
        if record.baseline:
            continue
        if stored_returns(session, record, split) is None:
            return None
        path = returns_path(session.config, record.run_id, split)
        candidates.append((record.run_id, str(path), _stamp(path)))
    if not candidates or any(stamp is None for _, _, stamp in candidates):
        return None
    base_path = returns_path(session.config, baseline.run_id, split)
    found = _best(tuple(candidates), (str(base_path), _stamp(base_path)))
    return dict(found) if found is not None else None


def typical_lead_error(
    session: Session, records: list[RunRecord], baseline: RunRecord | None, split: str = "dev"
) -> float | None:
    """The standard error of a Sharpe lead over the baseline that is typical of a search.

    For a buy-only session only, else None. Buy-only books all carry the
    market, so their Sharpe ratios differ from the market's, and from each
    other's, by far less than those of unrelated strategies do: the error of
    a lead is a fraction of the error of a Sharpe ratio on its own, and how
    large a fraction depends on how far the books stray from the market. It
    is measured by the paired test of each run against the baseline, and the
    middle one of the runs given stands for the search, so that every place
    that says how much luck lifts the best of N tries says the same.

    None also when no run has a paired test: the callers then fall back on
    the error of a Sharpe ratio from the day count, which is too large for
    buy-only books and so errs on the side of doubt.
    """
    if not is_long_only(session.config.book) or baseline is None:
        return None
    errors = []
    for record in records:
        test = lead_test(session, record, baseline, split)
        if test is not None and isinstance(test.get("se"), (int, float)) and test["se"] > 0:
            errors.append(float(test["se"]))
    if not errors:
        return None
    errors.sort()
    middle = len(errors) // 2
    return errors[middle] if len(errors) % 2 else (errors[middle - 1] + errors[middle]) / 2


def tries_tested(best: dict[str, Any]) -> str:
    """ "4 tries", and how many more were left out for being the baseline itself."""
    text = f"{best['n_candidates']} tries"
    if best["skipped"]:
        text += f" ({len(best['skipped'])} more returned exactly what the baseline did)"
    return text


__all__ = [
    "best_of",
    "fresh_returns_path",
    "lead_needed",
    "lead_test",
    "returns_path",
    "stored_returns",
    "tries_tested",
    "typical_lead_error",
]

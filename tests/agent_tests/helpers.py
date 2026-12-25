"""Helpers shared by the agent tests. Everything runs on simulated demo prices."""

from __future__ import annotations

from pathlib import Path

from agent.config import AgentConfig
from agent.session import Session

# A small slice of the demo panel keeps subprocess training runs quick.
TICKERS = [f"S{i:02d}" for i in range(12)]

MOMENTUM = """
import pandas as pd

def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    mom = (close.shift(21) / close.shift(252) - 1).rename("mom")
    rev = (-close.pct_change(5)).rename("rev")
    return pd.concat([mom, rev], axis=1)
"""

# Momentum over several lookbacks. On the demo prices the long ones beat the
# 12-1 baseline on dev and the three-month one loses to it, which the
# shortlist tests rely on.
LOOKBACKS = """
import pandas as pd

def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    windows = {"m3": (5, 63), "m9": (10, 189), "m12": (21, 252), "m18": (21, 378), "m24": (21, 504)}
    return pd.DataFrame(
        {name: close.shift(skip) / close.shift(look) - 1 for name, (skip, look) in windows.items()}
    )
"""


def make_config(tmp_path: Path, **overrides) -> AgentConfig:
    values = dict(
        goal="beat 12-1 momentum after costs",
        workdir=tmp_path / "ws",
        memory_dir=tmp_path / "library",
        demo=True,
        tickers=TICKERS,
        start="2015-01-01",
        # The tests written before a session had a book are about the
        # long-short one. Buy-only sessions have tests of their own.
        book="long_short",
        max_runs=5,
        budget_usd=1.0,
        quiet=True,
        train_timeout_s=120,
        # The auditor is a second LLM session. Tests that want it switch it on
        # and stand in for the session.
        audit=False,
    )
    values.update(overrides)
    return AgentConfig(**values)


def write_strategy(session: Session, name: str, source: str) -> str:
    relative = f"strategies/{name}"
    path = session.config.sandbox_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return relative


# Log entries written by hand, for tests of ranking, the shortlist and the report.
DEV_DAYS, VALIDATION_DAYS = 750, 1000


def add_run(
    log,
    run_id,
    sharpe=None,
    *,
    validation=None,
    status="trained",
    data_tag="d1",
    valid=True,
    refit_error=None,
    model="ridge",
    params=None,
    train=None,
    **extra,
):
    """Log a run, its dev result (``sharpe``) and, if given, its validation result."""
    log.append(
        "run",
        run_id=run_id,
        status=status,
        strategy_file=f"strategies/{run_id}.py",
        fingerprint=run_id,
        data_tag=data_tag,
        model=model,
        params={"alpha": 1.0} if params is None else params,
        target="xs_demean",
        horizon=21,
        smooth_halflife=0.0,
        hypothesis=f"idea | {run_id}",
        baseline=extra.pop("baseline", False),
        error=extra.pop("error", None),
        train={
            "train_ic": 0.03,
            "features": ["a", "b"],
            **({"validation_fit": {"ok": False, "error": refit_error}} if refit_error else {}),
            **(train or {}),
        },
    )
    if sharpe is not None:
        log.append(
            "eval",
            run_id=run_id,
            split="dev",
            metrics={
                "sharpe": sharpe,
                "ic": 0.01,
                "cagr": 0.02,
                "max_drawdown": -0.1,
                "turnover": 12.0,
                "n_days": DEV_DAYS,
                "valid": valid,
                "flags": [] if valid else ["suspected look-ahead"],
                **extra,
            },
        )
    if validation is not None:
        log.append(
            "eval",
            run_id=run_id,
            split="validation",
            metrics={
                "sharpe": validation,
                "ic": 0.02,
                "cagr": 0.03,
                "max_drawdown": -0.2,
                "turnover": 11.0,
                "n_days": VALIDATION_DAYS,
                "valid": True,
                "flags": [],
            },
        )


def check(result="ok", why="looked, found nothing"):
    return {"result": result, "why": why}


def verdict(leakage="ok", snooping="ok", bugs="ok", summary="Nothing found."):
    """What an auditor submits, with one word per check."""
    return {
        "leakage": check(leakage, f"leakage is {leakage}"),
        "snooping": check(snooping, f"snooping is {snooping}"),
        "bugs": check(bugs, f"bugs is {bugs}"),
        "summary": summary,
    }


def add_audit(log, run_id, *, status="done", error=None, tries=None, **words):
    """Log the auditor's review of a run, as agent.auditor writes it."""
    submitted = verdict(**words)
    done = status == "done"
    log.append(
        "audit",
        run_id=run_id,
        status=status,
        model="claude-opus-5-5",
        checks={name: submitted[name] for name in ("leakage", "snooping", "bugs")}
        if done
        else None,
        summary=submitted["summary"] if done else None,
        error=error,
        cost_usd=0.01,
        tries=tries,
    )

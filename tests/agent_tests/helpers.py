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


def make_config(tmp_path: Path, **overrides) -> AgentConfig:
    values = dict(
        goal="beat 12-1 momentum on validation",
        workdir=tmp_path / "ws",
        demo=True,
        tickers=TICKERS,
        start="2015-01-01",
        max_runs=5,
        budget_usd=1.0,
        quiet=True,
        train_timeout_s=120,
    )
    values.update(overrides)
    return AgentConfig(**values)


def write_strategy(session: Session, name: str, source: str) -> str:
    relative = f"strategies/{name}"
    path = session.config.sandbox_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return relative

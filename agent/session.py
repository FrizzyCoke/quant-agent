"""State shared by the tools, the hooks and the driver during one session."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .budget import BudgetTracker
from .config import AgentConfig, Splits
from .interfaces import Backend, load_backend
from .research_log import ResearchLog


@dataclass
class Session:
    config: AgentConfig
    backend: Backend
    log: ResearchLog
    budget: BudgetTracker
    session_id: str
    stop_nudges: int = 0
    _prices: pd.DataFrame | None = field(default=None, repr=False)
    _data_tag: str | None = field(default=None, repr=False)

    @classmethod
    def create(cls, config: AgentConfig, backend: Backend | None = None) -> Session:
        config.ensure_dirs()
        if backend is None:
            demo_cache = config.state_dir / "demo_cache" if config.demo else None
            backend = load_backend(demo_cache)
        session_id = uuid.uuid4().hex[:8]
        return cls(
            config=config,
            backend=backend,
            log=ResearchLog(config.log_path, session=session_id),
            budget=BudgetTracker(config.max_runs, config.budget_usd),
            session_id=session_id,
        )

    @property
    def splits(self) -> Splits:
        return self.backend.splits

    def prices(self) -> pd.DataFrame:
        """The pre-test price panel for this session, loaded once."""
        if self._prices is None:
            self._prices = self.backend.load_prices(
                tickers=self.config.tickers, start=self.config.start
            )
            if self._prices.empty:
                raise RuntimeError("the data layer returned no prices")
        return self._prices

    def data_tag(self) -> str:
        """Short identity of the dataset, so results on different data never mix."""
        if self._data_tag is None:
            prices = self.prices()
            dates = prices.index.get_level_values("date")
            parts = [
                self.backend.name,
                self.splits.describe(),
                str(len(prices)),
                str(prices.index.get_level_values("ticker").nunique()),
                str(dates.min().date()),
                str(dates.max().date()),
                ",".join(sorted(prices.columns.astype(str))),
            ]
            self._data_tag = hashlib.sha256("|".join(parts).encode()).hexdigest()[:10]
        return self._data_tag

    def prices_file(self) -> Path:
        """Write the panel where strategy subprocesses read it. Refreshed per session."""
        path = self.config.prices_path
        marker = path.with_suffix(".session")
        if not path.exists() or not marker.exists() or marker.read_text() != self.session_id:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.prices().to_parquet(path)
            marker.write_text(self.session_id)
        return path

    def protected_dirs(self) -> list[Path]:
        """Places a strategy subprocess must not read."""
        return [
            *self.backend.protected_dirs,
            *self.config.protected_dirs,
            self.config.state_dir,
        ]

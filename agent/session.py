"""State shared by the tools, the hooks and the driver during one session."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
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
    # What the library holds of earlier research that bears on this session
    # (an ``agent.library.Memory``), once ``agent.library.attach`` has read it.
    memory: Any = None
    # Why the library could not be read, when it could not. The session then
    # runs without it, and the report says its counts cover this workspace only.
    memory_error: str | None = None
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
        """The pre-test price panel for this session, loaded once.

        It holds one universe, stocks or ETFs (``config.universe``), so every
        ranking made from it is among assets of one kind. With
        ``config.fundamentals`` it also has the company financials as further
        columns, each row holding what was known on its day.
        """
        if self._prices is None:
            self._prices = self.backend.load_prices(
                tickers=self.config.tickers,
                start=self.config.start,
                universe=self.config.universe,
                fundamentals=self.config.fundamentals,
            )
            if self._prices.empty:
                raise RuntimeError("the data layer returned no prices")
        return self._prices

    def data_tag(self) -> str:
        """Short identity of the dataset, so results on different data never mix.

        It covers the prices themselves, not only their shape. A new download
        rescales adjusted prices whenever a dividend has been paid since the
        last one, without changing a single date or row count, and a run
        trained on the old prices must not be handed back, or ranked, as if it
        had been made on the new ones.
        """
        if self._data_tag is None:
            prices = self.prices()
            columns = sorted(prices.columns, key=str)
            digest = hashlib.sha256()
            header = [
                self.backend.name,
                self.splits.describe(),
                self.config.universe,
                *map(str, columns),
            ]
            digest.update("|".join(header).encode())
            dates = pd.DatetimeIndex(prices.index.get_level_values("date")).as_unit("ns")
            digest.update(dates.asi8.tobytes())
            digest.update("|".join(prices.index.get_level_values("ticker").astype(str)).encode())
            for column in columns:
                values = prices[column].to_numpy(dtype="float64", na_value=np.nan)
                digest.update(np.ascontiguousarray(values).tobytes())
            self._data_tag = digest.hexdigest()[:10]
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
            self.config.memory_dir,
        ]

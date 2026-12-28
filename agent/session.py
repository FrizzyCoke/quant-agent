"""State shared by the tools, the hooks and the driver during one session."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .book import is_long_only, standard_rules
from .budget import BudgetTracker
from .config import MIN_FIT_DAYS, AgentConfig, Period, Splits
from .interfaces import Backend, BackendError, ColumnGroup, load_backend
from .research_log import ResearchLog


def _listed_folders(path: Path) -> list[Path]:
    """The folders named in ``path``, one to a line. None when there is no such file."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return [Path(line) for line in lines if line.strip()]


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
    _dev_periods: tuple[Period, ...] | None = field(default=None, repr=False)
    # The session that loaded the panel, when it was taken over from an earlier
    # round (see ``successor``): its copy on disk is still the right one.
    _prices_id: str | None = field(default=None, repr=False)

    def rules_for(self, trade_rules: dict[str, Any] | None) -> dict[str, Any] | None:
        """The trade rules a run is scored with: its own, or this session's standard book.

        None is the referee's own long-short book. Every scoring of this
        session passes what this returns to the backend, which has no book of
        its own (two sessions with different books can share one).
        """
        return dict(trade_rules) if trade_rules else standard_rules(self.config.book)

    @classmethod
    def create(cls, config: AgentConfig, backend: Backend | None = None) -> Session:
        if is_long_only(config.book) and not config.baseline:
            # Everything a buy-only run is told and judged by (its lead, beta
            # and alpha, the paired test, the bar for the shortlist) is
            # measured against the market. Checked here and not in the
            # config, whose book a command may still take from a workspace.
            raise ValueError(
                "a buy-only session is read against the market, which is its baseline, so it "
                "cannot go without one: leave out --no-baseline (the market needs no "
                "training), or use --book long_short"
            )
        if is_long_only(config.book) and config.rank_by == "ic":
            # The IC measures how well a ranking orders every stock. A buy-only
            # book holds the top of it and is judged against the market, whose
            # equal scores have no IC at all: ranked by IC, nothing could be
            # compared with the baseline, and other trade rules for the same
            # scores would all tie.
            raise ValueError(
                "a buy-only session cannot be ranked by ic: the market it is measured against "
                "gives every stock the same score and has no IC, and the IC of a run does not "
                "change with how its scores are traded. Rank by sharpe (the default) or cagr, "
                "or use --book long_short"
            )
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

    def successor(self, config: AgentConfig | None = None) -> Session:
        """A new session on the same data, for the next round of a search that keeps going.

        It has an id, a budget and a log view of its own, as every researcher
        session does, and shares what was read once: the backend, the price
        panel with its tag and periods, and the library. ``config`` may carry
        other limits for the round; it must select the same data.
        """
        config = config or self.config
        session_id = uuid.uuid4().hex[:8]
        return Session(
            config=config,
            backend=self.backend,
            log=ResearchLog(config.log_path, session=session_id),
            budget=BudgetTracker(config.max_runs, config.budget_usd),
            session_id=session_id,
            memory=self.memory,
            memory_error=self.memory_error,
            _prices=self._prices,
            _data_tag=self._data_tag,
            _dev_periods=self._dev_periods,
            _prices_id=self._prices_id or self.session_id,
        )

    @property
    def splits(self) -> Splits:
        return self.backend.splits

    def prices(self) -> pd.DataFrame:
        """The pre-test price panel for this session, loaded once.

        It holds one universe, stocks or ETFs (``config.universe``), so every
        ranking made from it is among assets of one kind. With
        ``config.fundamentals``, ``config.events`` or ``config.announcements``
        it also has the company financials, the company events or the
        announcement scores as further columns, each row holding what was
        known on its day.
        """
        if self._prices is None:
            self._prices = self.backend.load_prices(
                tickers=self.config.tickers,
                start=self.config.start,
                universe=self.config.universe,
                groups=self.config.column_groups(),
            )
            if self._prices.empty:
                raise RuntimeError("the data layer returned no prices")
        return self._prices

    def column_groups(self) -> list[ColumnGroup]:
        """The groups of columns this session's panel has besides the prices.

        Each with the columns the panel really holds: a group may describe
        more columns than a cache was built with.
        """
        groups = self.backend.active_groups(self.config.column_groups())
        if not groups:
            return groups
        held = set(map(str, self.prices().columns))
        return [
            replace(
                group,
                columns={name: text for name, text in group.columns.items() if name in held},
            )
            for group in groups
        ]

    def dev_periods(self) -> tuple[Period, ...]:
        """The dev periods this session's prices are long enough for, in order.

        The model of a period is fitted on the prices from the start of train
        up to a purge gap before the period. A period is used when the panel
        holds at least ``MIN_FIT_DAYS`` trading days of that window, and
        every later period then is too, because the windows grow. Prices that
        begin late (``--start``, or a cache with a short history) lose the
        first periods, and dev begins with the first one that is left. Which
        periods are used depends on the dates in the panel only, never on a
        strategy, so every run of a session is scored on the same days.
        """
        if self._dev_periods is None:
            days = self.prices().index.get_level_values("date").unique()
            first = pd.Timestamp(self.splits.train_start)
            usable = tuple(
                period
                for period in self.splits.dev_periods
                if int(((days >= first) & (days <= pd.Timestamp(period.fit_end))).sum())
                >= MIN_FIT_DAYS
            )
            if not usable:
                last = self.splits.dev_periods[-1]
                raise BackendError(
                    f"the prices begin too late: fewer than {MIN_FIT_DAYS} trading days lie "
                    f"between {self.splits.train_start} and {last.fit_end}, the window the "
                    "model of the last dev period is fitted on. Use an earlier --start."
                )
            self._dev_periods = usable
        return self._dev_periods

    def fit_start(self) -> str:
        """The first day any model of this session is fitted on.

        The start of train, or the first day of the prices when they begin later.
        """
        first = self.prices().index.get_level_values("date").min().date().isoformat()
        return max(self.splits.train_start, first)

    def dev_start(self) -> str:
        """The first day of dev for this session: the start of its first usable period."""
        return self.dev_periods()[0].start

    def validation_periods(self) -> tuple[Period, ...]:
        """The validation periods. All of them, always: validation is scored whole."""
        return self.splits.validation_periods

    def periods_note(self) -> str:
        """One sentence on dev periods left out for want of history, or ""."""
        skipped = len(self.splits.dev_periods) - len(self.dev_periods())
        if not skipped:
            return ""
        return (
            f"The prices begin too late to fit a model for the first {skipped} dev period(s), "
            f"so dev begins on {self.dev_start()} here"
        )

    def data_tag(self) -> str:
        """Short identity of the dataset, so results on different data never mix.

        It covers the prices themselves, not only their shape. A new download
        rescales adjusted prices whenever a dividend has been paid since the
        last one, without changing a single date or row count, and a run
        trained on the old prices must not be handed back, or ranked, as if it
        had been made on the new ones.

        It also covers the book of the session (``config.book``).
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
            if is_long_only(self.config.book):
                # Another book is another exam: a buy-only result is never
                # ranked with a long-short one. (The long-short tag is left
                # as it was before a session had a book.)
                header.append(f"book={self.config.book}")
            if self.backend.cost_note:
                # Results scored under another cost rule are not comparable.
                header.append(self.backend.cost_note)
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
        owner = self._prices_id or self.session_id
        if not path.exists() or not marker.exists() or marker.read_text() != owner:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.prices().to_parquet(path)
            marker.write_text(owner)
        return path

    def prompt_file(self, name: str, text: str) -> dict[str, str]:
        """Instructions for a model, as the file Claude Code reads them from.

        Given as text they would be an argument of the command that starts
        Claude Code. Windows allows 32,767 characters for a whole command,
        and the researcher's instructions are longer than that once it has
        financials and events. The file lies in the state folder, out of
        reach of the researcher and of strategy code.
        """
        folder = self.config.state_dir.resolve() / "prompts"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.session_id}-{name}.md"
        path.write_text(text, encoding="utf-8", newline="\n")
        return {"type": "file", "path": str(path)}

    def protected_dirs(self) -> list[Path]:
        """Places a strategy subprocess must not read."""
        return [
            *self.backend.protected_dirs,
            *self.config.protected_dirs,
            self.config.state_dir,
            self.config.memory_dir,
            # The daily predictions, with real ticker names and today's dates,
            # and the folders their prices are kept in (written down by
            # agent/predict.py), which hold the sealed period.
            self.config.predictions_dir,
            *_listed_folders(self.config.predictions_dir / "price_folders.txt"),
        ]

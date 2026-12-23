"""Configuration for one research session."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

DEFAULT_MODEL = "claude-haiku-5-5"

# Labels may look at most this many trading days ahead. The referee leaves a
# gap of at least 21 trading days between segments, so a 21-day label that
# starts inside one window never reaches into the next.
MAX_HORIZON = 21

# A dev period is used only if the prices hold at least this many trading
# days, about a year, of the window its model is fitted on. With less, the
# period is left out and dev begins with the next one.
MIN_FIT_DAYS = 252

# How many configurations, the best on dev, the harness scores on validation
# when a session ends. Validation is looked at this rarely on purpose.
DEFAULT_SHORTLIST = 3

RANK_METRICS = ("sharpe", "ic", "cagr")

# What a session ranks: individual stocks, or the ETFs. Never both in one
# cross-section (see data/universe.py for why). A session has one universe,
# and runs on different universes are never compared.
UNIVERSE_CHOICES = ("stocks", "etfs")
DEFAULT_UNIVERSE = "stocks"
UNIVERSE_NOTES = {
    "stocks": (
        "individual stocks only. ETFs (index, sector, bond and gold funds) are left out, so "
        "every ranking is of stocks against stocks"
    ),
    "etfs": (
        "ETFs only (index, sector, bond and gold funds). Individual stocks are left out, so "
        "every ranking is of funds against funds"
    ),
}

# What kind of book a session builds from its scores (see referee/portfolio.py
# and agent/book.py). "long_only" buys the best of the ranking and never sells
# short; the bar it has to beat is holding every stock on the list. "long_short"
# is the referee's dollar-neutral book, measured against 12-1 momentum. A
# session has one book, and runs of different books are never compared.
BOOK_CHOICES = ("long_only", "long_short")
DEFAULT_BOOK = "long_only"

# Groups of columns a session can add to the price panel, each behind a switch
# of its name in AgentConfig (see agent/column_groups.py for what they are).
COLUMN_GROUPS = ("fundamentals", "events", "announcements")

# The auditor reviews the shortlist after the researcher has stopped. It reads
# a few short case files, so a stronger model than the researcher's costs
# little here, and a different model is less likely to share its blind spots.
DEFAULT_AUDIT_MODEL = "claude-opus-5-5"
DEFAULT_AUDIT_BUDGET_USD = 1.0

# The library: one record of all research, shared by every workspace started
# from the same folder (see agent/library.py). Every session is filed there.
DEFAULT_MEMORY_DIR = Path("research_memory")
# Folders the harness writes in the sandbox when the researcher is shown the
# library or the reading list. They are rewritten for every session.
RECALL_FOLDER = "memory"
REFERENCES_FOLDER = "references"
# Example strategy files the harness puts in every sandbox (agent/examples/).
EXAMPLES_FOLDER = "examples"

# Tools the LLM can call. Anything else is refused by the guard hook.
MCP_SERVER = "quant"
RESEARCH_TOOLS = (
    "load_data",
    "train_model",
    "evaluate",
    "blend",
    "trade_rules",
    "read_research_log",
    "write_research_log",
)
FILE_TOOLS = ("Read", "Write", "Edit", "Glob", "Grep")


def mcp_tool_name(tool: str) -> str:
    """The name Claude Code gives an in-process MCP tool."""
    return f"mcp__{MCP_SERVER}__{tool}"


ALLOWED_TOOLS = FILE_TOOLS + tuple(mcp_tool_name(t) for t in RESEARCH_TOOLS)

# Built-in tools that must never be available to any agent here, even if a
# default changes.
NEVER_TOOLS = (
    "Bash",
    "BashOutput",
    "KillShell",
    "WebFetch",
    "WebSearch",
    "Task",
    "Agent",
    "NotebookEdit",
    "Skill",
)

# The auditor has a server of its own with a single tool: the one that
# records its verdict. It gets no file tools and none of the research tools.
AUDIT_SERVER = "audit"
AUDIT_TOOL = f"mcp__{AUDIT_SERVER}__submit_verdict"

MODEL_CHOICES = ("signal", "linear", "ridge", "lasso", "elasticnet", "lightgbm", "mlp", "custom")
TARGET_CHOICES = ("xs_demean", "xs_rank", "raw")
# What a blend is logged as where other runs have their model. Not one of
# MODEL_CHOICES: train_model cannot make one, only the blend tool (agent/blend.py).
BLEND_MODEL = "blend"


class Period(NamedTuple):
    """One walk-forward period, as ISO dates. Both ends are inclusive.

    The model that makes the scores of ``start`` to ``end`` is fitted on
    everything from the start of train up to ``fit_end``, which lies a purge
    gap before ``start``.
    """

    fit_end: str
    start: str
    end: str


@dataclass(frozen=True)
class Splits:
    """Date boundaries, as ISO strings. Both ends of a window are inclusive.

    Dev and validation are each walked through in periods (see
    ``referee/splits.py``). At the start of a period the model is fitted
    again on everything before it, and that model makes the scores of that
    period only. The researcher iterates on dev, all periods together; a
    configuration that makes the shortlist is scored on validation the same
    way.

    ``fit_end`` is the end of the first fit window and ``dev_start`` the
    start of the first dev period. Whether a session can use the first dev
    periods depends on how far back its prices go: see
    ``Session.dev_periods``.
    """

    train_start: str
    fit_end: str
    dev_start: str
    train_end: str  # also the end of dev
    validation_start: str
    validation_end: str
    test_start: str
    # Left empty, each is one period: the whole of dev fitted on fit, and the
    # whole of validation fitted on all of train.
    dev_periods: tuple[Period, ...] = ()
    validation_periods: tuple[Period, ...] = ()

    def __post_init__(self) -> None:
        dev = tuple(Period(*p) for p in self.dev_periods) or (
            Period(self.fit_end, self.dev_start, self.train_end),
        )
        validation = tuple(Period(*p) for p in self.validation_periods) or (
            Period(self.train_end, self.validation_start, self.validation_end),
        )
        for name, periods, start, end in (
            ("dev", dev, self.dev_start, self.train_end),
            ("validation", validation, self.validation_start, self.validation_end),
        ):
            starts = [p.start for p in periods]
            ordered = starts == sorted(set(starts)) and all(
                p.fit_end < p.start <= p.end for p in periods
            )
            if not ordered or periods[0].start != start or periods[-1].end != end:
                raise ValueError(f"the {name} periods do not make up {name}: {periods}")
        object.__setattr__(self, "dev_periods", dev)
        object.__setattr__(self, "validation_periods", validation)

    @property
    def dev_end(self) -> str:
        return self.train_end

    @property
    def walk_forward(self) -> bool:
        """Whether a model is fitted more than once on the way through dev or validation."""
        return len(self.dev_periods) > 1 or len(self.validation_periods) > 1

    def describe(self) -> str:
        if not self.walk_forward:
            return (
                f"fit {self.train_start} to {self.fit_end}, "
                f"dev {self.dev_start} to {self.dev_end}, "
                f"validation {self.validation_start} to {self.validation_end}, "
                f"test from {self.test_start} (sealed)"
            )
        return (
            f"fit from {self.train_start}; "
            f"dev {self.dev_start} to {self.dev_end}, "
            f"model fitted again on {', '.join(p.start for p in self.dev_periods)}; "
            f"validation {self.validation_start} to {self.validation_end}, "
            f"model fitted again on {', '.join(p.start for p in self.validation_periods)}; "
            f"test from {self.test_start} (sealed)"
        )


@dataclass
class AgentConfig:
    goal: str
    workdir: Path = Path("agent_workspace")
    model: str = DEFAULT_MODEL
    budget_usd: float = 2.0
    max_runs: int = 20
    max_turns: int = 200
    horizon: int = MAX_HORIZON
    rank_by: str = "sharpe"
    shortlist: int = DEFAULT_SHORTLIST
    train_timeout_s: int = 1800
    universe: str = DEFAULT_UNIVERSE
    # Buy-only, or long and short (see BOOK_CHOICES).
    book: str = DEFAULT_BOOK
    tickers: list[str] | None = None
    start: str | None = None
    # Give strategy code the company financials next to the prices (see
    # data/fundamentals.py). Off: the panel holds prices and volume only, and
    # is the same panel as before the financials existed.
    fundamentals: bool = False
    # The same for company events, insider trades and industries (see
    # data/events.py). The two combine.
    events: bool = False
    # The same for the scores a language model gave the companies' press
    # releases (see data/announcements.py). Read the warning there before
    # trusting a result that rests on them.
    announcements: bool = False
    baseline: bool = True
    demo: bool = False
    quiet: bool = False
    # The independent audit of the shortlist (see agent/auditor.py).
    audit: bool = True
    audit_model: str = DEFAULT_AUDIT_MODEL
    audit_budget_usd: float = DEFAULT_AUDIT_BUDGET_USD
    # The library (see agent/library.py). Every session is filed there, so the
    # count of tries carries over from one workspace and dataset to the next.
    memory_dir: Path = DEFAULT_MEMORY_DIR
    # Show the researcher what earlier research tried. Off: it starts from
    # scratch and sees only this workspace's own log.
    recall: bool = False
    # Give the researcher the reading list of published ideas (agent/references/).
    references: bool = False
    # Extra directories the strategy subprocess must never read.
    protected_dirs: list[Path] = field(default_factory=list)
    # Keep researching until stopped (see agent/keepgoing.py): one researcher
    # session after another, each with the limits above and a fresh context,
    # and validation scored once, when the search ends.
    keep_going: bool = False
    # Caps on the whole search, over every round and every restart in this
    # workspace: dollars of model spend and training runs. 0: no cap.
    total_budget_usd: float = 0.0
    total_runs: int = 0
    # End the search this many hours after the command was started. 0: no limit.
    max_hours: float = 0.0
    # Pause the search when the disk of the workspace has less than this many
    # gigabytes free: every run keeps its scores. 0: never check.
    min_free_gb: float = 5.0

    def __post_init__(self) -> None:
        self.workdir = Path(self.workdir).resolve()
        self.memory_dir = Path(self.memory_dir).resolve()
        # "not 0 < x < inf" also turns away nan, which every comparison lets through.
        if not 0 < self.budget_usd < math.inf:
            raise ValueError("budget_usd must be positive and finite: it is the hard cap on spend")
        if self.max_runs < 1:
            raise ValueError("max_runs must be at least 1")
        if not 1 <= self.horizon <= MAX_HORIZON:
            raise ValueError(f"horizon must be between 1 and {MAX_HORIZON}")
        if self.rank_by not in RANK_METRICS:
            raise ValueError(f"rank_by must be one of {RANK_METRICS}")
        if self.shortlist < 0:
            raise ValueError("shortlist must be 0 or more")
        if self.universe not in UNIVERSE_CHOICES:
            raise ValueError(f"universe must be one of {UNIVERSE_CHOICES}")
        if self.book not in BOOK_CHOICES:
            raise ValueError(f"book must be one of {BOOK_CHOICES}")
        if not 0 < self.audit_budget_usd < math.inf:
            raise ValueError("audit_budget_usd must be positive and finite")
        for name in ("total_budget_usd", "max_hours", "min_free_gb"):
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be 0 (no limit) or a positive, finite number")
        if self.total_runs < 0:
            raise ValueError("total_runs must be 0 (no limit) or more")

    def column_groups(self) -> tuple[str, ...]:
        """The groups of columns this session adds to the prices, in a fixed order."""
        return tuple(key for key in COLUMN_GROUPS if getattr(self, key))

    # The agent may read and write here, and nowhere else.
    @property
    def sandbox_dir(self) -> Path:
        return self.workdir / "sandbox"

    # Harness-owned. The agent has no file access here; it reaches the log
    # only through the log tools.
    @property
    def state_dir(self) -> Path:
        return self.workdir / "state"

    @property
    def runs_dir(self) -> Path:
        return self.state_dir / "runs"

    # Daily returns of each scored run, saved by the referee, for the paired
    # test against the baseline. Not in the run directories: strategy code can
    # write there, and these files must be the referee's alone.
    @property
    def returns_dir(self) -> Path:
        return self.state_dir / "returns"

    # What the auditor was shown for each run it reviewed, kept for the human.
    @property
    def audits_dir(self) -> Path:
        return self.state_dir / "audits"

    @property
    def log_path(self) -> Path:
        return self.state_dir / "research_log.jsonl"

    # Secret that decides how tickers are relabelled for strategy code.
    @property
    def ticker_salt_path(self) -> Path:
        return self.state_dir / "ticker_salt"

    @property
    def prices_path(self) -> Path:
        return self.state_dir / "data" / "prices.parquet"

    @property
    def report_path(self) -> Path:
        return self.workdir / "report.md"

    # The record of daily predictions of the model that is followed here, for
    # the human (see agent/predict.py). The agent has no file access here,
    # and strategy code may not read it.
    @property
    def predictions_dir(self) -> Path:
        return self.workdir / "predictions"

    def ensure_dirs(self) -> None:
        for path in (self.sandbox_dir / "strategies", self.runs_dir, self.prices_path.parent):
            path.mkdir(parents=True, exist_ok=True)
        # The workspace holds generated code, logs and a copy of the prices:
        # keep it out of git without touching the repository's .gitignore.
        ignore = self.workdir / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n", encoding="utf-8")

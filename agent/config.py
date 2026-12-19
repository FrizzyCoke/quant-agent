"""Configuration for one research session."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL = "claude-haiku-5-5"

# Labels may look at most this many trading days ahead. The referee leaves a
# gap of at least 21 trading days between segments, so a 21-day label that
# starts inside one window never reaches into the next.
MAX_HORIZON = 21

# How many configurations, the best on dev, the harness scores on validation
# when a session ends. Validation is looked at this rarely on purpose.
DEFAULT_SHORTLIST = 3

RANK_METRICS = ("sharpe", "ic", "cagr")

# Tools the LLM can call. Anything else is refused by the guard hook.
MCP_SERVER = "quant"
RESEARCH_TOOLS = ("load_data", "train_model", "evaluate", "read_research_log", "write_research_log")
FILE_TOOLS = ("Read", "Write", "Edit", "Glob", "Grep")


def mcp_tool_name(tool: str) -> str:
    """The name Claude Code gives an in-process MCP tool."""
    return f"mcp__{MCP_SERVER}__{tool}"


ALLOWED_TOOLS = FILE_TOOLS + tuple(mcp_tool_name(t) for t in RESEARCH_TOOLS)

MODEL_CHOICES = ("signal", "linear", "ridge", "lasso", "elasticnet", "lightgbm", "mlp", "custom")
TARGET_CHOICES = ("xs_demean", "xs_rank", "raw")


@dataclass(frozen=True)
class Splits:
    """Date boundaries, as ISO strings. Both ends of a window are inclusive.

    The referee's train split is used in two parts. While the agent iterates,
    models are fitted on ``fit`` (train_start to fit_end) and scored on ``dev``
    (dev_start to train_end). A configuration that makes the shortlist is
    refitted on all of train and scored on validation.
    """

    train_start: str
    fit_end: str
    dev_start: str
    train_end: str  # also the end of dev
    validation_start: str
    validation_end: str
    test_start: str

    @property
    def dev_end(self) -> str:
        return self.train_end

    def describe(self) -> str:
        return (
            f"fit {self.train_start} to {self.fit_end}, "
            f"dev {self.dev_start} to {self.dev_end}, "
            f"validation {self.validation_start} to {self.validation_end}, "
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
    train_timeout_s: int = 300
    tickers: list[str] | None = None
    start: str | None = None
    baseline: bool = True
    demo: bool = False
    quiet: bool = False
    # Extra directories the strategy subprocess must never read.
    protected_dirs: list[Path] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.workdir = Path(self.workdir).resolve()
        if self.budget_usd <= 0:
            raise ValueError("budget_usd must be positive")
        if self.max_runs < 1:
            raise ValueError("max_runs must be at least 1")
        if not 1 <= self.horizon <= MAX_HORIZON:
            raise ValueError(f"horizon must be between 1 and {MAX_HORIZON}")
        if self.rank_by not in RANK_METRICS:
            raise ValueError(f"rank_by must be one of {RANK_METRICS}")
        if self.shortlist < 0:
            raise ValueError("shortlist must be 0 or more")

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

    def ensure_dirs(self) -> None:
        for path in (self.sandbox_dir / "strategies", self.runs_dir, self.prices_path.parent):
            path.mkdir(parents=True, exist_ok=True)
        # The workspace holds generated code, logs and a copy of the prices:
        # keep it out of git without touching the repository's .gitignore.
        ignore = self.workdir / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n", encoding="utf-8")

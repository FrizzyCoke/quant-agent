"""Hard limits for a session: a number of training runs and a number of dollars.

Dollars are tracked two ways. While the agent works, cost is estimated from
the token usage on each assistant message, so the limit can be enforced
between tool calls. When the session ends, Claude Code reports its own total,
and that figure replaces the estimate. The same dollar cap is also passed to
Claude Code as ``max_budget_usd``, so there are two independent stops.
"""

from __future__ import annotations

from typing import Any

# USD per million tokens: (input, output, cache read). Cache writes are billed
# at 1.25x input. Input and output prices are Anthropic's list prices as of
# 2026-11-03. Cache-read prices for Haiku 5.5, Sonnet 5, Opus 5 and Haiku 4.5
# are assumed to be 0.1x input. Long prompts on some models cost more per
# token, which this ignores. It is an estimate: edit here if prices change.
# Unknown models get no estimate and rely on the cap enforced by Claude Code.
PRICES_PER_MTOK: dict[str, tuple[float, float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
    "claude-haiku-4-5": (1.00, 5.00, 0.10),
}
CACHE_WRITE_MULTIPLIER = 1.25
USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)

# Stop starting new training runs once this share of the dollars is spent, so
# there is something left for the agent to write its conclusions.
RESERVE_FRACTION = 0.05


def price_for(model: str | None) -> tuple[float, float, float] | None:
    if not model:
        return None
    # Longest prefix first, so "claude-sonnet-5-5" is not priced as "claude-sonnet-5".
    for name in sorted(PRICES_PER_MTOK, key=len, reverse=True):
        if model.startswith(name):
            return PRICES_PER_MTOK[name]
    return None


def estimate_cost(model: str | None, usage: dict[str, Any] | None) -> float | None:
    """Dollar cost of one API response, or None if the model's price is unknown."""
    price = price_for(model)
    if price is None or not usage:
        return None
    per_in, per_out, per_cache_read = price

    def tokens(key: str) -> float:
        value = usage.get(key)
        return (
            float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0
        )

    return (
        tokens("input_tokens") * per_in
        + tokens("output_tokens") * per_out
        + tokens("cache_read_input_tokens") * per_cache_read
        + tokens("cache_creation_input_tokens") * per_in * CACHE_WRITE_MULTIPLIER
    ) / 1_000_000


class BudgetTracker:
    def __init__(self, max_runs: int, max_usd: float) -> None:
        self.max_runs = max_runs
        self.max_usd = max_usd
        self.runs_used = 0
        self.reported_usd: float | None = None  # from Claude Code, at the end
        # message id -> (model, usage). Usage fields only ever grow.
        self._messages: dict[str, tuple[str | None, dict[str, float]]] = {}
        self._stream_message_id: str | None = None

    # --- runs ---------------------------------------------------------
    @property
    def runs_left(self) -> int:
        return max(0, self.max_runs - self.runs_used)

    def use_run(self) -> None:
        self.runs_used += 1

    # --- dollars ------------------------------------------------------
    def record_usage(
        self, message_id: str | None, model: str | None, usage: dict[str, Any] | None
    ) -> None:
        """Count the usage of one API response.

        The same response is reported several times: Claude Code emits one
        assistant message per content block, all sharing an id, and the output
        token count is only final in the last streaming event. So usage is
        merged per id, keeping the largest value seen for each field.
        """
        if not usage or not message_id:
            return
        known_model, merged = self._messages.get(message_id, (None, {}))
        for key in USAGE_KEYS:
            value = usage.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                merged[key] = max(float(value), merged.get(key, 0.0))
        self._messages[message_id] = (model or known_model, merged)

    def record_stream_event(self, event: dict[str, Any] | None) -> None:
        """Count usage from a raw API streaming event (the accurate source)."""
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind == "message_start":
            message = event.get("message") or {}
            self._stream_message_id = message.get("id")
            self.record_usage(self._stream_message_id, message.get("model"), message.get("usage"))
        elif kind == "message_delta":
            self.record_usage(self._stream_message_id, None, event.get("usage"))

    def record_reported_cost(self, total_cost_usd: float | None) -> None:
        if isinstance(total_cost_usd, (int, float)) and total_cost_usd >= 0:
            self.reported_usd = float(total_cost_usd)

    @property
    def estimated_usd(self) -> float:
        costs = (estimate_cost(model, usage) for model, usage in self._messages.values())
        return sum(cost for cost in costs if cost is not None)

    @property
    def unpriced_messages(self) -> int:
        """Responses from a model with no known price; they are not in the estimate."""
        return sum(1 for model, _ in self._messages.values() if price_for(model) is None)

    @property
    def spent_usd(self) -> float:
        """Best current figure: the larger of our estimate and Claude Code's total."""
        return max(self.estimated_usd, self.reported_usd or 0.0)

    @property
    def usd_left(self) -> float:
        return max(0.0, self.max_usd - self.spent_usd)

    @property
    def tokens(self) -> tuple[int, int]:
        """(input including cache, output) tokens seen so far."""
        usages = [usage for _, usage in self._messages.values()]
        input_keys = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        return (
            int(sum(usage.get(key, 0.0) for usage in usages for key in input_keys)),
            int(sum(usage.get("output_tokens", 0.0) for usage in usages)),
        )

    # --- decisions ----------------------------------------------------
    @property
    def dollars_exhausted(self) -> bool:
        return self.spent_usd >= self.max_usd

    def training_blocked_reason(self) -> str | None:
        """Why a new training run may not start, or None if it may."""
        if self.runs_left <= 0:
            return (
                f"Run budget exhausted ({self.runs_used}/{self.max_runs} training runs used). "
                "No more training is possible. Evaluate anything still unevaluated, "
                "write a closing note to the research log, and finish."
            )
        if self.spent_usd >= self.max_usd * (1 - RESERVE_FRACTION):
            return (
                f"Dollar budget nearly exhausted (about ${self.spent_usd:.2f} of "
                f"${self.max_usd:.2f}). No more training is possible. "
                "Write a closing note to the research log and finish."
            )
        return None

    def status_line(self) -> str:
        return (
            f"Budget: {self.runs_used}/{self.max_runs} training runs used, "
            f"about ${self.spent_usd:.3f} of ${self.max_usd:.2f} spent."
        )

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
# at 1.25x input. Anthropic's list prices as of 2026-12-22, from
# https://platform.claude.com/docs/en/about-claude/pricing. It is an estimate:
# edit here if prices change. Unknown models get no estimate and rely on the
# cap enforced by Claude Code.
PRICES_PER_MTOK: dict[str, tuple[float, float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-opus-5-6": (4.00, 20.00, 0.20),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
    "claude-haiku-4-5": (1.00, 5.00, 0.10),
}
# Models with a second, higher rate card for long prompts: (prompt tokens up
# to which the prices above apply, the prices beyond). Each request is priced
# on its own. Its prompt length counts every input token, cache reads and
# cache writes included, and a request over the line pays the higher prices
# for all of its tokens, output too. A research session resends its whole
# conversation with every call, so once it has grown past the line it stays
# there, and Haiku 5.5 costs five times as much per token from then on.
LONG_PROMPT_PRICES: dict[str, tuple[int, tuple[float, float, float]]] = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50, 0.05)),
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


PROMPT_KEYS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def _known_model(model: str | None) -> str | None:
    """The entry of the price table that ``model`` falls under, or None."""
    if not model:
        return None
    # Longest prefix first, so "claude-sonnet-5-5" is not priced as "claude-sonnet-5".
    for name in sorted(PRICES_PER_MTOK, key=len, reverse=True):
        if model.startswith(name):
            return name
    return None


def price_for(model: str | None, prompt_tokens: float = 0) -> tuple[float, float, float] | None:
    """(input, output, cache read) prices for one response to a prompt of this length."""
    name = _known_model(model)
    if name is None:
        return None
    if name in LONG_PROMPT_PRICES:
        limit, long_prices = LONG_PROMPT_PRICES[name]
        if prompt_tokens > limit:
            return long_prices
    return PRICES_PER_MTOK[name]


def estimate_cost(model: str | None, usage: dict[str, Any] | None) -> float | None:
    """Dollar cost of one API response, or None if the model's price is unknown."""
    if not usage:
        return None

    def tokens(key: str) -> float:
        value = usage.get(key)
        return (
            float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0
        )

    price = price_for(model, sum(tokens(key) for key in PROMPT_KEYS))
    if price is None:
        return None
    per_in, per_out, per_cache_read = price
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
        # Set when the person asks the search to stop (see agent/keepgoing.py).
        # From then on nothing new is trained, whatever tool asks.
        self.stop_requested = False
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
        return (
            int(sum(usage.get(key, 0.0) for usage in usages for key in PROMPT_KEYS)),
            int(sum(usage.get("output_tokens", 0.0) for usage in usages)),
        )

    # --- decisions ----------------------------------------------------
    @property
    def dollars_exhausted(self) -> bool:
        return self.spent_usd >= self.max_usd

    def training_blocked_reason(self) -> str | None:
        """Why a new training run may not start, or None if it may."""
        if self.stop_requested:
            return (
                "The search is being stopped by the person running it. No more training is "
                "possible. Do not start anything new: reply with one line and finish."
            )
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

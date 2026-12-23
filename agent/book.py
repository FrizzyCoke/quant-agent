"""The book of a session: what its scores are turned into, and what that has to beat.

A session builds one kind of book (``AgentConfig.book``):

* ``long_only``: buy the best of the ranking, never sell short. Every run is
  scored with the standard rules below unless it has trade rules of its own.
  The bar is **the market**: every stock on the list held in equal amounts.
  It is a run like any other (the session's baseline), scored by the same
  referee with the same costs, so the paired test and everything else that
  compares a run with the baseline work unchanged.
* ``long_short``: the referee's own book (every scored ticker, weighted by
  rank, long the upper half and short the lower, rebuilt every day), with
  12-1 momentum as the baseline.

Why equal amounts of everything, and not an index fund: a run picks among the
stocks on the list and, by default, holds its picks in equal amounts. The
book with no skill that it must be told apart from is the same thing without
the picking. An index weighted by company size would mix in a second
difference (large against small companies) that has nothing to do with the
scores. The price to know about: this bar is not the S&P 500, and in years
when the largest companies lead, it trails that index.

The trade rules themselves, and their arithmetic, are in
``referee/portfolio.py``. This module has no rule of its own, only the
choices a session makes among them.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from referee.portfolio import check_rules, describe_rules

from .config import BOOK_CHOICES

# A buy-only run that names no rules of its own: the best fifth of the
# ranking in equal amounts. A name that is held stays until it has left the
# best two fifths, because a ranking made of noisy scores reshuffles its edge
# every day, and selling a stock for slipping from place 99 to place 101 of
# 500 costs money and says nothing.
LONG_ONLY_STANDARD = check_rules(
    {"side": "long_only", "hold": 0.2, "keep": 0.4, "weighting": "equal"}
)
# The referee's own book, written out as rules: what the trade_rules tool
# starts from in a long-short session.
LONG_SHORT_PLAIN = check_rules({"side": "long_short"})
# The market: everything, in equal amounts, put back to equal once a month.
MARKET_RULES = check_rules(
    {"side": "long_only", "hold": 1.0, "weighting": "equal", "rebalance_every": 21}
)

MARKET_FILE = "strategies/baseline_market.py"
MARKET_SOURCE = '''"""The market: every stock gets the same score, so none is ranked above another.

This file is the harness's baseline in a buy-only session. Scored with rules
that hold every stock on the list in equal amounts, it is what the money
would have made with no picking at all: the bar every strategy has to beat.
"""
import pandas as pd


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"everything": 1.0}, index=prices.index)
'''
# The signal model averages the features as they are: the constant stays a constant.
MARKET_PARAMS = {"zscore": False}

MARKET_LABEL = "the market: every stock on the list held in equal amounts"
MOMENTUM_LABEL = "12-1 momentum"


def is_long_only(book: str) -> bool:
    if book not in BOOK_CHOICES:
        raise ValueError(f"book must be one of {BOOK_CHOICES}, got {book!r}")
    return book == "long_only"


def standard_rules(book: str) -> dict[str, Any] | None:
    """The rules a run of this book is scored with when it has none of its own.

    None for the long-short book: the referee's own, bit for bit as before
    trade rules existed.
    """
    return dict(LONG_ONLY_STANDARD) if is_long_only(book) else None


def starting_rules(book: str) -> dict[str, Any]:
    """The standard book written out in full: what a change of rules starts from."""
    return dict(LONG_ONLY_STANDARD if is_long_only(book) else LONG_SHORT_PLAIN)


def rules_of(book: str, trade_rules: dict[str, Any] | None) -> dict[str, Any]:
    """The rules a run is scored with, in full: its own, or the standard book's."""
    return check_rules(trade_rules) if trade_rules else starting_rules(book)


def rules_text(book: str, trade_rules: dict[str, Any] | None) -> str:
    """A run's trade rules in a sentence, saying when they are simply the standard ones."""
    text = describe_rules(rules_of(book, trade_rules))
    return text if trade_rules else f"{text} (the standard book)"


def is_market(record: Any) -> bool:
    """Whether a run is the market baseline of a buy-only session.

    Told by its file and by its being a baseline: a researcher's own file of
    that name is a strategy like any other. Takes a run record, or a run as
    the library keeps it (a dict).
    """
    if record is None:
        return False
    get = record.get if isinstance(record, dict) else lambda key: getattr(record, key, None)
    return bool(get("baseline")) and get("strategy_file") == MARKET_FILE


def bar(record: Any, metric: str, split: str = "dev") -> float | None:
    """The figure a run has to beat on ``metric``: the baseline's own.

    The market gives every stock the same score, so it has no information
    coefficient. Ranked by IC, the bar in a buy-only session is 0: a ranking
    that says nothing.
    """
    if record is None:
        return None
    value = record.metric(metric, split)
    if value is None and metric == "ic" and is_market(record):
        scored = record.valid if split == "dev" else record.validation_valid
        return 0.0 if scored else None
    return value


def baseline_label(record: Any = None, book: str | None = None) -> str:
    """What the baseline is, in a few words: the market, or 12-1 momentum.

    Told from the run when there is one (a workspace can hold baselines of
    both kinds, from sessions with different books), else from the book.
    """
    if record is not None:
        return MARKET_LABEL if is_market(record) else MOMENTUM_LABEL
    return MARKET_LABEL if book is not None and is_long_only(book) else MOMENTUM_LABEL


def book_of_baseline(record: Any) -> str:
    """The book of the session that trained this baseline run."""
    return "long_only" if baseline_label(record) == MARKET_LABEL else "long_short"


def run_fingerprint(book: str, scores_fingerprint: str, trade_rules: dict[str, Any] | None) -> str:
    """Identity of a run: of its scores, and of its trade rules where they are its own.

    Rules that are the standard book's, written out, are no rules of its own:
    the run is the same configuration as one that names none, and has the
    same fingerprint.
    """
    if not trade_rules or check_rules(trade_rules) == starting_rules(book):
        return scores_fingerprint
    return fingerprint_with_rules(scores_fingerprint, trade_rules)


def fingerprint_with_rules(scores_fingerprint: str, trade_rules: dict[str, Any]) -> str:
    """Identity of a set of scores traded by given rules.

    ``scores_fingerprint`` is the fingerprint of the configuration that made
    the scores. The same scores under other rules are another configuration:
    another look at dev, and another try.
    """
    payload = json.dumps(
        {"scores": scores_fingerprint, "trade_rules": check_rules(trade_rules)}, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

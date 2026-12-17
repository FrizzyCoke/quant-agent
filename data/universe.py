"""The fixed universe: 40 large US stocks and 10 liquid ETFs.

Every ticker has traded since before 2010, so the panel has no late starters.

Caveat: this list was picked with hindsight (these are companies that are
large *today*), so it has survivorship bias. Long-only results on it look
better than they would have in real time. Compare strategies against the
baselines on the same universe instead of reading absolute returns.
"""

from __future__ import annotations

DATA_START = "2010-01-01"

BENCHMARK = "SPY"

STOCKS = [
    # Technology
    "AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "INTC", "CSCO", "ORCL", "IBM", "QCOM", "TXN",
    # Financials
    "JPM", "BAC", "WFC", "GS", "C",
    # Energy
    "XOM", "CVX", "COP",
    # Health care
    "JNJ", "PFE", "MRK", "UNH", "ABT",
    # Consumer
    "PG", "KO", "PEP", "WMT", "COST", "HD", "MCD", "NKE",
    # Media and telecom
    "DIS", "CMCSA", "VZ", "T",
    # Industrials
    "BA", "CAT", "GE", "HON",
]  # fmt: skip

ETFS = [
    "SPY", "QQQ", "IWM",  # US equity indices
    "EFA", "EEM",  # international equity
    "TLT", "IEF",  # US Treasuries
    "GLD",  # gold
    "XLF", "XLE",  # sectors
]  # fmt: skip

UNIVERSE = sorted(STOCKS + ETFS)

assert len(UNIVERSE) == len(set(UNIVERSE)) == 50

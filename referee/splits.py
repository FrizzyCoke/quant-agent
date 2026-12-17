"""The locked time splits.

    train        2010-01-01 .. 2019-11-26
      (purge gap, 35 calendar days)
    validation   2020-01-01 .. 2023-11-26
      (purge gap, 35 calendar days)
    test         2024-01-01 .. latest        sealed, see data/seal.py

Why a purge gap: a model trained on "the return over the next N days" has
labels that look N days ahead. Without a gap, labels from the last days of one
segment are computed from prices inside the next one, which leaks. Each segment
therefore ends ``PURGE_DAYS`` calendar days before the next begins. 35 calendar
days always contain at least 21 trading days, so labels that look up to 21
trading days (one month) ahead are safe. If you use a longer horizon, drop more
days from the end of your training window yourself.
"""

from __future__ import annotations

import pandas as pd

from data.seal import TEST_START

TRAIN_START = pd.Timestamp("2010-01-01")
VALIDATION_START = pd.Timestamp("2020-01-01")
PURGE_DAYS = 35

SPLITS = ("train", "validation", "test")

_STARTS = {"train": TRAIN_START, "validation": VALIDATION_START, "test": TEST_START}
_NEXT_START = {"train": VALIDATION_START, "validation": TEST_START, "test": None}


def split_bounds(split: str) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """Inclusive (start, end) of a split. The test split has no end (None)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    next_start = _NEXT_START[split]
    end = None if next_start is None else next_start - pd.Timedelta(days=PURGE_DAYS + 1)
    return _STARTS[split], end


def get_split_dates() -> dict[str, tuple[str, str]]:
    """Inclusive date ranges of the splits open for research, as ISO strings.

    >>> get_split_dates()
    {'train': ('2010-01-01', '2019-11-26'), 'validation': ('2020-01-01', '2023-11-26')}
    """
    out = {}
    for split in ("train", "validation"):
        start, end = split_bounds(split)
        out[split] = (start.date().isoformat(), end.date().isoformat())
    return out

"""The locked time splits.

    train        2010-01-01 .. 2019-11-26
      fit          2010-01-01 .. 2016-11-26     fit models here while iterating
        (purge gap, 35 calendar days)
      dev          2017-01-01 .. 2019-11-26     score here as often as you like
      (purge gap, 35 calendar days)
    validation   2020-01-01 .. 2023-11-26     score here rarely, on a shortlist
      (purge gap, 35 calendar days)
    test         2024-01-01 .. latest        sealed, see data/seal.py

Why a purge gap: a model trained on "the return over the next N days" has
labels that look N days ahead. Without a gap, labels from the last days of one
segment are computed from prices inside the next one, which leaks. Each segment
therefore ends ``PURGE_DAYS`` calendar days before the next begins. 35 calendar
days always contain at least 21 trading days, so labels that look up to 21
trading days (one month) ahead are safe. If you use a longer horizon, drop more
days from the end of your training window yourself.

Why ``fit`` and ``dev``: every score you look at leaks a little of that period
into your choices, and a research loop looks at many. ``dev`` is the period to
spend that way. It is the last part of ``train``, so once a configuration is
chosen there, it can be refitted on all of ``train`` and scored on
``validation``, which then has been looked at only a few times.
"""

from __future__ import annotations

import pandas as pd

from data.seal import TEST_START

TRAIN_START = pd.Timestamp("2010-01-01")
DEV_START = pd.Timestamp("2017-01-01")
VALIDATION_START = pd.Timestamp("2020-01-01")
PURGE_DAYS = 35

# The three chronological splits, and the two parts ``train`` is divided into.
SPLITS = ("train", "validation", "test")
TRAIN_PARTS = ("fit", "dev")
WINDOWS = ("train", "fit", "dev", "validation", "test")  # everything evaluate() can score

_STARTS = {
    "train": TRAIN_START,
    "fit": TRAIN_START,
    "dev": DEV_START,
    "validation": VALIDATION_START,
    "test": TEST_START,
}
_NEXT_START = {
    "train": VALIDATION_START,
    "fit": DEV_START,
    "dev": VALIDATION_START,
    "validation": TEST_START,
    "test": None,
}


def split_bounds(split: str) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """Inclusive (start, end) of a split or train part. The test split has no end (None)."""
    if split not in WINDOWS:
        raise ValueError(f"split must be one of {WINDOWS}, got {split!r}")
    next_start = _NEXT_START[split]
    end = None if next_start is None else next_start - pd.Timedelta(days=PURGE_DAYS + 1)
    return _STARTS[split], end


def get_split_dates() -> dict[str, tuple[str, str]]:
    """Inclusive date ranges of everything open for research, as ISO strings.

    ``fit`` and ``dev`` are the two parts of ``train``.

    >>> get_split_dates()["train"], get_split_dates()["validation"]
    (('2010-01-01', '2019-11-26'), ('2020-01-01', '2023-11-26'))
    >>> get_split_dates()["fit"], get_split_dates()["dev"]
    (('2010-01-01', '2016-11-26'), ('2017-01-01', '2019-11-26'))
    """
    out = {}
    for split in ("train", "fit", "dev", "validation"):
        start, end = split_bounds(split)
        out[split] = (start.date().isoformat(), end.date().isoformat())
    return out

"""The locked time splits.

    train        2008-01-01 .. 2019-11-26
      fit          2008-01-01 .. 2010-11-26     the first window a model is fitted on
        (purge gap, 35 calendar days)
      dev          2011-01-01 .. 2019-11-26     score here as often as you like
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
chosen there, it can be scored on ``validation``, which then has been looked
at only a few times.

Walk-forward periods
--------------------
A model fitted once and then used for years is not how a strategy would be
run, and one stretch of years is a narrow exam: an idea can suit 2017 to 2019
and nothing else. So ``dev`` and ``validation`` are each cut into periods
(``walk_forward``). At the start of every period the model is fitted again,
on everything from the start of ``train`` up to ``PURGE_DAYS`` before the
period begins, and that model makes the scores of that period only:

    dev          2011-2012   fitted on 2008-01-01 .. 2010-11-26
                 2013-2014   fitted on 2008-01-01 .. 2012-11-26
                 2015-2016   fitted on 2008-01-01 .. 2014-11-26
                 2017-2019   fitted on 2008-01-01 .. 2016-11-26
    validation   2020-2021   fitted on 2008-01-01 .. 2019-11-26
                 2022-2023   fitted on 2008-01-01 .. 2021-11-26

The periods of a split follow each other without a gap in the scores: the
purge gap is between the end of a fit window and the period that model
scores, not between two scored periods. The scores of a split are one
backtest, and ``evaluate`` reports the result of the whole and of each period.
Refitting inside validation uses validation-period prices to fit the model of
its second period. That is not a leak: every score still comes from a model
that saw only earlier days, which is all the split ever promised.

After validation
----------------
A strategy that is followed day by day (``agent/predict.py``) is fitted by the
same rule, carried on past the start of test: again on 1 January of every
second year, on everything up to ``PURGE_DAYS`` before that day
(``live_period``). That is a rule for fitting, not a window for scoring:
``test`` is still one sealed period, and nothing here scores it.
"""

from __future__ import annotations

import pandas as pd

from data.seal import TEST_START

TRAIN_START = pd.Timestamp("2008-01-01")
DEV_START = pd.Timestamp("2011-01-01")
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

# The days on which a model is fitted again, per split that is walked through.
# The first of each is the start of the split.
REFIT_DATES = {
    "dev": tuple(
        pd.Timestamp(day) for day in ("2011-01-01", "2013-01-01", "2015-01-01", "2017-01-01")
    ),
    "validation": tuple(pd.Timestamp(day) for day in ("2020-01-01", "2022-01-01")),
}
WALKED = tuple(REFIT_DATES)

assert all(REFIT_DATES[name][0] == _STARTS[name] for name in WALKED)
assert all(list(days) == sorted(set(days)) for days in REFIT_DATES.values())

# From the start of test on, a model that is in use is fitted again every this
# many years, as it was through dev and validation (see ``live_period``).
LIVE_REFIT_YEARS = 2


def split_bounds(split: str) -> tuple[pd.Timestamp, pd.Timestamp | None]:
    """Inclusive (start, end) of a split or train part. The test split has no end (None)."""
    if split not in WINDOWS:
        raise ValueError(f"split must be one of {WINDOWS}, got {split!r}")
    next_start = _NEXT_START[split]
    end = None if next_start is None else next_start - pd.Timedelta(days=PURGE_DAYS + 1)
    return _STARTS[split], end


def fit_end_before(start: pd.Timestamp) -> pd.Timestamp:
    """The last day a model may be fitted on when its scores begin on ``start``."""
    return pd.Timestamp(start) - pd.Timedelta(days=PURGE_DAYS + 1)


def walk_forward(split: str) -> list[dict[str, pd.Timestamp]]:
    """The periods of ``dev`` or ``validation``, in order.

    Each is a dict with ``start`` and ``end`` (inclusive), the days the period
    scores, and ``fit_end``, the last day its model may be fitted on. The fit
    window always begins at the start of ``train``.

    >>> [p["start"].year for p in walk_forward("dev")]
    [2011, 2013, 2015, 2017]
    >>> walk_forward("validation")[1]["fit_end"].date().isoformat()
    '2021-11-26'
    """
    if split not in WALKED:
        raise ValueError(f"only {WALKED} are walked through in periods, got {split!r}")
    starts = REFIT_DATES[split]
    _, last = split_bounds(split)
    ends = [later - pd.Timedelta(days=1) for later in starts[1:]] + [last]
    return [
        {"fit_end": fit_end_before(start), "start": start, "end": end}
        for start, end in zip(starts, ends, strict=True)
    ]


def live_period(day) -> dict[str, pd.Timestamp]:
    """The walk-forward period that ``day`` falls in, for a day from ``TEST_START`` on.

    The rule of dev and validation, carried on: a model is fitted again every
    ``LIVE_REFIT_YEARS`` years, counted from ``TEST_START``, on everything
    from the start of train up to ``PURGE_DAYS`` before that day, and makes
    the scores until the next such day. Returns ``fit_end``, ``start`` and
    ``end`` (inclusive) like ``walk_forward``.

    This says which model makes the scores of a day when a strategy is
    followed in real time (``agent/predict.py``). It is not a window that is
    scored: nothing in the referee scores days after validation while the
    test period is sealed.

    >>> {k: v.date().isoformat() for k, v in live_period("2026-12-23").items()}
    {'fit_end': '2025-11-26', 'start': '2026-01-01', 'end': '2027-12-31'}
    """
    day = pd.Timestamp(day).normalize()
    if pd.isna(day) or day < TEST_START:
        raise ValueError(
            f"only days from {TEST_START.date()} on have a live period; earlier days belong "
            "to train and validation"
        )
    steps = 0
    while TEST_START + pd.DateOffset(years=LIVE_REFIT_YEARS * (steps + 1)) <= day:
        steps += 1
    start = TEST_START + pd.DateOffset(years=LIVE_REFIT_YEARS * steps)
    later = TEST_START + pd.DateOffset(years=LIVE_REFIT_YEARS * (steps + 1))
    return {"fit_end": fit_end_before(start), "start": start, "end": later - pd.Timedelta(days=1)}


def periods(split: str) -> list[tuple[pd.Timestamp, pd.Timestamp | None]]:
    """Inclusive (start, end) of each period ``evaluate`` reports for ``split``.

    The walk-forward periods for ``dev`` and ``validation``; any other split
    is one period.
    """
    if split in WALKED:
        return [(p["start"], p["end"]) for p in walk_forward(split)]
    return [split_bounds(split)]


def get_split_dates() -> dict[str, tuple[str, str]]:
    """Inclusive date ranges of everything open for research, as ISO strings.

    ``fit`` and ``dev`` are the two parts of ``train``: ``fit`` is the window
    the model of the first dev period is fitted on.

    >>> get_split_dates()["train"], get_split_dates()["validation"]
    (('2008-01-01', '2019-11-26'), ('2020-01-01', '2023-11-26'))
    >>> get_split_dates()["fit"], get_split_dates()["dev"]
    (('2008-01-01', '2010-11-26'), ('2011-01-01', '2019-11-26'))
    """
    out = {}
    for split in ("train", "fit", "dev", "validation"):
        start, end = split_bounds(split)
        out[split] = (start.date().isoformat(), end.date().isoformat())
    return out


def get_walk_forward() -> dict[str, list[dict[str, str]]]:
    """``walk_forward`` for both splits, as ISO strings.

    >>> get_walk_forward()["validation"][0]
    {'fit_end': '2019-11-26', 'start': '2020-01-01', 'end': '2021-12-31'}
    """
    return {
        split: [
            {key: value.date().isoformat() for key, value in period.items()}
            for period in walk_forward(split)
        ]
        for split in WALKED
    }

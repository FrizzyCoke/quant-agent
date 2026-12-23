"""The referee's public entry point.

    from referee.evaluate import evaluate, get_split_dates

    result = evaluate(predictions)                  # validation split
    result = evaluate(predictions, split="dev")     # the part of train kept for iterating
    test = compare(predictions, benchmark)          # is the lead over a benchmark real?

``evaluate(predictions, split="test")`` scores the sealed test period and
refuses to run unless the human owner has unsealed it (see data/seal.py).
Every call is appended to an evaluation log next to the price cache, so the
number of looks at each split is on record.

A Sharpe ratio alone cannot say whether one strategy is ahead of another by
more than luck. That takes the two series of daily returns, compared day by
day (see referee/significance.py). ``evaluate(..., returns_path=...)`` saves
the daily returns of a result, and ``compare`` scores two sets of predictions
and runs the test in one go.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import pandas as pd

from data import store
from data.loader import load_prices, tradable
from data.seal import SealedTestError, require_unsealed
from data.universe import is_etf
from referee.costs import cost_table
from referee.engine import (
    DAILY_COLUMNS,
    DEFAULT_COST_BPS,
    MODES,
    score_with_daily_returns,
    to_wide,
)
from referee.significance import sharpe_lead_test
from referee.splits import REFIT_DATES, WINDOWS, get_split_dates, periods, split_bounds

__all__ = [
    "SealedTestError",
    "compare",
    "evaluate",
    "evaluate_with_returns",
    "get_split_dates",
    "read_daily_returns",
]

LOG_FILE = store.EVALUATION_LOG
_LOGGED_KEYS = ["split", "mode", "cost_bps", "cost_model", "start", "end", "n_days", "valid",
                "ic", "sharpe", "cagr", "max_drawdown", "turnover"]  # fmt: skip


def evaluate(
    predictions: pd.DataFrame,
    split: str = "validation",
    *,
    mode: str = "long_short",
    cost_bps: float | None = None,
    returns_path: str | os.PathLike | None = None,
    start=None,
    rules: dict | None = None,
) -> dict:
    """Score predictions on one of the locked splits and return a dict of metrics.

    Parameters
    ----------
    predictions : Series or DataFrame
        One value per ticker per day, indexed by (date, ticker). A value dated
        ``t`` may use information up to and including the close of ``t``. NaN
        means no opinion. Dates outside the split are ignored, so it is fine to
        pass predictions for the whole history. If the price cache has a stock
        list that changes over time (an ``in_universe`` column), a prediction
        for a ticker that is not on the list on its date is ignored too.
    split : "validation" (default), "train", "fit", "dev" or "test"
        "fit" and "dev" are the two parts of "train" (see referee/splits.py):
        iterate on "dev" and keep "validation" for a shortlist.
        "test" is sealed and raises ``SealedTestError`` unless unsealed.
        "dev" and "validation" are walked through in periods, with the model
        fitted again at the start of each; the result has a breakdown.
    mode : "long_short" (default) or "weights"
        "long_short": values are scores, higher = more attractive; the referee
        builds a dollar-neutral rank-weighted portfolio from them.
        "weights": values are portfolio weights, used as given.
    cost_bps : float, optional
        Transaction cost per dollar traded, in basis points. Default: a cost
        for each stock and day when the price cache says how much each stock
        is traded (a ``dollar_volume`` column; the rule is in
        referee/costs.py), else 10 for every trade. A number given here is
        charged on every trade.
    returns_path : path, optional
        Where to save the daily returns behind the metrics (a parquet file,
        read back with ``read_daily_returns``). They are what a paired test
        against another strategy needs. If the file cannot be written the
        result is still returned, with a warning in it.
    start : date-like, optional
        For "dev" only: score from this day on, leaving out the first periods
        of dev. It must be the first day of one of the periods (see
        ``referee.splits.walk_forward``). This is for data that begins too
        late to fit a model for the first periods; without it those days
        would count as days in cash. Validation and test are always scored
        whole: choosing which part of them to score would be a way of
        choosing the result.
    rules : dict, optional
        Trade rules for mode "long_short": which part of the ranking is held,
        how the money is spread, how often it is traded, and whether the book
        only buys or also sells short (see ``referee/portfolio.py``). Without
        them the book is the referee's own: every scored ticker, weighted by
        rank, long the upper half and short the lower, rebuilt every day.

    Returns
    -------
    dict with these keys (returns are after costs unless the key says gross):

    - ``valid`` (bool), ``flags`` (list of str): ``valid`` is False when a
      look-ahead tripwire fired; ``flags`` says why. Do not trust or report
      the numbers of an invalid result.
    - ``warnings`` (list of str): things worth knowing that do not invalidate.
    - ``ic``, ``ic_tstat``: mean daily rank IC and its t-statistic.
    - ``sharpe``, ``cagr``, ``max_drawdown`` (negative), ``annual_vol``.
    - ``turnover``: dollars traded per year per dollar of capital.
    - ``sharpe_gross``, ``cagr_gross``: before costs.
    - ``coverage``: share of trading days in the window that had predictions.
    - ``split``, ``mode``, ``start``, ``end``, ``n_days``.
    - ``cost_bps``, ``cost_model``: the rate charged per dollar traded, and
      whether it was one rate (``"flat"``) or a rate per stock
      (``"per_stock"``, where ``cost_bps`` is the average rate paid).
    - With ``rules`` only: ``rules`` (the rules in full, every key filled in)
      and ``book`` (average ``long_names`` and ``short_names`` held, average
      invested share ``gross``, average tilt ``net``, ``largest_position``).
    - ``periods`` (list of dict): the same backtest period by period, each
      with ``start``, ``end``, ``n_days``, ``sharpe``, ``sharpe_gross``,
      ``ic``, ``cagr``, ``max_drawdown`` and ``turnover``. A result that holds
      in one period only shows here. One entry for a split that is not
      walked through in periods.

    Metrics that cannot be computed are NaN.
    """
    result, daily = evaluate_with_returns(
        predictions, split, mode=mode, cost_bps=cost_bps, start=start, rules=rules
    )
    if returns_path is not None:
        try:
            _write_daily_returns(daily, Path(returns_path))
        except OSError as error:
            # The look at the split has happened and is on record. Losing the
            # result as well would only invite a second look.
            result["warnings"].append(f"the daily returns could not be saved: {error}")
    return result


def evaluate_with_returns(
    predictions: pd.DataFrame,
    split: str = "validation",
    *,
    mode: str = "long_short",
    cost_bps: float | None = None,
    start=None,
    rules: dict | None = None,
) -> tuple[dict, pd.DataFrame]:
    """``evaluate``, and the daily returns the metrics were computed from.

    The second value has one row per scored trading day, indexed by the date
    of the prediction, with the columns ``gross`` (return before costs),
    ``net`` (after costs; this is what Sharpe and CAGR are made of) and
    ``traded`` (dollars traded per dollar of capital). The return in a row is
    earned two trading days after its date, see referee/engine.py.

    One call is one look at the split, logged like any other.
    """
    result, daily, wide = _score(predictions, split, mode, cost_bps, start, rules)
    _log(result, wide)
    return result, daily


def _window(split: str, start) -> tuple[pd.Timestamp, pd.Timestamp | None, list]:
    """The days to score on ``split`` and its periods: (start, end, periods).

    ``start`` may move the beginning of dev to one of its later periods, and
    nothing else (see ``evaluate``).
    """
    first, end = split_bounds(split)
    parts = periods(split)
    if start is None or pd.Timestamp(start) == first:
        return first, end, parts
    if split != "dev":
        raise ValueError(
            f"only dev may be scored from a later start; {split} is always scored whole"
        )
    start = pd.Timestamp(start)
    if start not in REFIT_DATES["dev"]:
        allowed = ", ".join(day.date().isoformat() for day in REFIT_DATES["dev"])
        raise ValueError(
            f"start must be the first day of a dev period ({allowed}), got {start.date()}"
        )
    return start, end, [part for part in parts if part[0] >= start]


def _score(
    predictions: pd.DataFrame,
    split: str,
    mode: str,
    cost_bps: float | None,
    start=None,
    rules: dict | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Score predictions on a split without logging: (result, daily returns, wide predictions).

    Whoever calls this hands numbers of the split to the caller and has to
    ``_log`` the look.
    """
    if split not in WINDOWS:
        raise ValueError(f"split must be one of {WINDOWS}, got {split!r}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    if split == "test":
        require_unsealed("evaluate on the test period")  # refuse before doing anything else
        prices = load_prices(include_test=True)
    else:
        # Reads only the pre-test file, so train and validation scores cannot
        # depend on test-period prices.
        prices = load_prices()
    close = prices["close"].unstack("ticker")
    if cost_bps is None:
        # A cost per stock where the cache can tell the stocks apart.
        per_stock = cost_table(prices)
        cost_bps = DEFAULT_COST_BPS if per_stock is None else per_stock

    wide = to_wide(predictions)
    start, end, parts = _window(split, start)
    result = {"split": split}
    # With a stock list that changes over time, only the tickers on the list
    # on a prediction's date count. The rule is applied here, so it holds for
    # whoever calls the referee.
    scored, daily = score_with_daily_returns(
        wide,
        close,
        start,
        end,
        mode=mode,
        cost_bps=cost_bps,
        tradable=tradable(prices),
        periods=parts,
        rules=rules,
    )
    result.update(scored)
    if mode == "long_short":
        note = _mixed_ranking_warning(wide.loc[result["start"] : result["end"]])
        if note:
            result["warnings"].append(note)
    return result, daily, wide


def _mixed_ranking_warning(window: pd.DataFrame) -> str | None:
    """A warning when one ranking holds both stocks and ETFs, else None.

    The referee ranks whatever it is given. A bond or gold fund ranked among
    stocks turns the long-short book into a bet between asset classes, which
    is rarely what a stock-selection score is meant to be, so say so.
    """
    scored = [str(ticker) for ticker in window.columns[window.notna().any(axis=0)]]
    etfs = sorted(ticker for ticker in scored if is_etf(ticker))
    if not etfs or len(etfs) == len(scored):
        return None
    shown = ", ".join(etfs[:5]) + (", ..." if len(etfs) > 5 else "")
    n_stocks = len(scored) - len(etfs)
    return (
        f"the scores rank {len(etfs)} ETF{'s' if len(etfs) > 1 else ''} ({shown}) in one "
        f"cross-section with {n_stocks} stock{'s' if n_stocks > 1 else ''}; a long-short book "
        "across the two is a bet between asset classes, so score stocks and ETFs separately"
    )


def compare(
    predictions: pd.DataFrame,
    benchmark: pd.DataFrame,
    split: str = "validation",
    *,
    mode: str = "long_short",
    benchmark_mode: str | None = None,
    cost_bps: float | None = None,
    rules: dict | None = None,
    benchmark_rules: dict | None = None,
) -> dict:
    """Score two sets of predictions on a split and test the first one's lead.

    Answers "is this really better than that, or is the lead luck?" with the
    paired test of ``referee.significance.sharpe_lead_test`` on the two series
    of daily returns after costs.

    ``benchmark`` is scored with ``benchmark_mode`` (default: the same
    ``mode``). Both are scored by the rules of ``evaluate``, so a call is two
    looks at the split and is logged as two. ``rules`` and
    ``benchmark_rules`` are the trade rules of each side, as in ``evaluate``;
    the benchmark does not take over the first one's.

    Returns the dict of ``sharpe_lead_test`` (``lead``, ``se``, ``tstat``,
    ``p_value``, ``ci_low``, ``ci_high``, ``sharpe``, ``benchmark_sharpe``,
    ``correlation``, ``n_days``, ``lags``) with three more keys: ``split``,
    and ``valid`` and ``flags`` as in ``evaluate``, covering both sides. Do
    not use the numbers when ``valid`` is False.

    Raises ValueError when either side cannot be scored or the two cannot be
    compared, for example when one of them is in cash throughout or both are
    the same strategy. Nothing about the split is returned in that case, so
    nothing is logged either: a call that fails has not used up a look.
    """
    ours, our_daily, our_wide = _score(predictions, split, mode, cost_bps, rules=rules)
    theirs, their_daily, their_wide = _score(
        benchmark, split, benchmark_mode or mode, cost_bps, rules=benchmark_rules
    )
    test = sharpe_lead_test(our_daily["net"], their_daily["net"])
    # Only now do numbers leave this function, so only now are the looks counted.
    _log(ours, our_wide)
    _log(theirs, their_wide)
    out = {"split": split}
    out.update(test)
    out["valid"] = ours["valid"] and theirs["valid"]
    out["flags"] = ours["flags"] + [f"benchmark: {flag}" for flag in theirs["flags"]]
    return out


def _write_daily_returns(daily: pd.DataFrame, path: Path) -> None:
    """Write daily returns as a flat parquet table, replacing the file in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    daily.reset_index().to_parquet(tmp, index=False)
    os.replace(tmp, path)


def read_daily_returns(path: str | os.PathLike) -> pd.DataFrame:
    """Daily returns saved by ``evaluate(..., returns_path=...)``, indexed by date."""
    frame = pd.read_parquet(path)
    if list(frame.columns) != ["date", *DAILY_COLUMNS]:
        raise ValueError(f"unexpected columns in {path}: {list(frame.columns)}")
    frame["date"] = pd.to_datetime(frame["date"])
    if frame["date"].duplicated().any():
        raise ValueError(f"duplicate dates in {path}")
    return frame.set_index("date").sort_index().astype("float64")


def _log(result: dict, wide: pd.DataFrame) -> None:
    """Append one line describing this evaluation to the log."""
    window = wide.loc[result["start"] : result["end"]]
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(window, index=True).to_numpy().tobytes())
    digest.update("|".join(map(str, window.columns)).encode())

    entry = {"time_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    for key in _LOGGED_KEYS:
        value = result[key]
        # NaN is not valid JSON; store undefined metrics as null.
        entry[key] = None if isinstance(value, float) and math.isnan(value) else value
    entry["predictions_sha256"] = digest.hexdigest()[:16]
    if result.get("rules") is not None:
        # The same scores under other trade rules are another look at the split.
        entry["rules"] = result["rules"]
    path = store.data_dir() / LOG_FILE
    with path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def read_log() -> pd.DataFrame:
    """The evaluation log as a DataFrame (empty if nothing has been evaluated)."""
    path = store.data_dir() / LOG_FILE
    if not path.exists():
        return pd.DataFrame(columns=["time_utc", *_LOGGED_KEYS, "predictions_sha256"])
    return pd.read_json(path, lines=True)

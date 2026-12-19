"""The referee's public entry point.

    from referee.evaluate import evaluate, get_split_dates

    result = evaluate(predictions)                  # validation split
    result = evaluate(predictions, split="dev")     # the part of train kept for iterating

``evaluate(predictions, split="test")`` scores the sealed test period and
refuses to run unless the human owner has unsealed it (see data/seal.py).
Every call is appended to an evaluation log next to the price cache, so the
number of looks at each split is on record.
"""

from __future__ import annotations

import hashlib
import json
import math

import pandas as pd

from data import store
from data.loader import load_prices
from data.seal import SealedTestError, require_unsealed
from referee.engine import DEFAULT_COST_BPS, MODES, score_predictions, to_wide
from referee.splits import WINDOWS, get_split_dates, split_bounds

__all__ = ["SealedTestError", "evaluate", "get_split_dates"]

LOG_FILE = "evaluation_log.jsonl"
_LOGGED_KEYS = ["split", "mode", "cost_bps", "start", "end", "n_days", "valid",
                "ic", "sharpe", "cagr", "max_drawdown", "turnover"]  # fmt: skip


def evaluate(
    predictions: pd.DataFrame,
    split: str = "validation",
    *,
    mode: str = "long_short",
    cost_bps: float | None = None,
) -> dict:
    """Score predictions on one of the locked splits and return a dict of metrics.

    Parameters
    ----------
    predictions : Series or DataFrame
        One value per ticker per day, indexed by (date, ticker). A value dated
        ``t`` may use information up to and including the close of ``t``. NaN
        means no opinion. Dates outside the split are ignored, so it is fine to
        pass predictions for the whole history.
    split : "validation" (default), "train", "fit", "dev" or "test"
        "fit" and "dev" are the two parts of "train" (see referee/splits.py):
        iterate on "dev" and keep "validation" for a shortlist.
        "test" is sealed and raises ``SealedTestError`` unless unsealed.
    mode : "long_short" (default) or "weights"
        "long_short": values are scores, higher = more attractive; the referee
        builds a dollar-neutral rank-weighted portfolio from them.
        "weights": values are portfolio weights, used as given.
    cost_bps : float, optional
        Transaction cost per dollar traded, in basis points. Default 10.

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
    - ``split``, ``mode``, ``cost_bps``, ``start``, ``end``, ``n_days``.

    Metrics that cannot be computed are NaN.
    """
    if split not in WINDOWS:
        raise ValueError(f"split must be one of {WINDOWS}, got {split!r}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    cost_bps = DEFAULT_COST_BPS if cost_bps is None else cost_bps

    if split == "test":
        require_unsealed("evaluate on the test period")  # refuse before doing anything else
        prices = load_prices(include_test=True)
    else:
        # Reads only the pre-test file, so train and validation scores cannot
        # depend on test-period prices.
        prices = load_prices()
    close = prices["close"].unstack("ticker")

    wide = to_wide(predictions)
    start, end = split_bounds(split)
    result = {"split": split}
    result.update(score_predictions(wide, close, start, end, mode=mode, cost_bps=cost_bps))
    _log(result, wide)
    return result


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
    path = store.data_dir() / LOG_FILE
    with path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def read_log() -> pd.DataFrame:
    """The evaluation log as a DataFrame (empty if nothing has been evaluated)."""
    path = store.data_dir() / LOG_FILE
    if not path.exists():
        return pd.DataFrame(columns=["time_utc", *_LOGGED_KEYS, "predictions_sha256"])
    return pd.read_json(path, lines=True)

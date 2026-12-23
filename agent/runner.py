"""Runs one strategy in its own process: ``python -m agent.runner job.json``.

The parent (``agent.training``) writes a job file and a snapshot of the
strategy code, starts this module, and reads back ``result.json`` and a file
of scores. Nothing the strategy code returns is unpickled by the parent.

One training run is two of these processes, on the same code and settings:

* phase ``dev``: scored on dev. This is what the researcher iterates on, and
  its result and errors are shown to it.
* phase ``validation``: scored on validation. The scores are kept by the
  harness and only looked at if the run makes the shortlist. Nothing from
  this process is shown to the researcher, because strategy code holds
  validation-period prices in it and could put what it sees there into an
  error message.

Either window is walked through in periods (``referee/splits.py``). At the
start of each period the model is fitted again, on everything from the start
of train up to a purge gap before the period, and that model makes the scores
of that period only. The features are built once; only the fitting is
repeated.

There is a third kind of job, ``live``, which is no part of a training run:
it makes the scores of the latest days for a run that is followed day by day
(``agent/predict.py``). It is the same code with one period, and it is the
only job whose prices reach into the test period. It checks no outcome and
reports no figure of how the fit did: only the scores, and how many rows
they were fitted on.

What this process enforces:

* In a training run it is handed prices that stop at the end of validation,
  and in the dev phase drops everything after dev before any strategy code
  runs. Test-period data is never in its memory. (Only a ``live`` job, which
  no research session can start, is handed later prices.)
* Strategy code never sees a real ticker. Tickers are relabelled with opaque
  ids before ``build_features`` runs and put back when the scores are stored,
  so code cannot favour names its author remembers doing well.
* Labels are built here, from the prices of the window being fitted only, so
  the LLM cannot define a leaky label.
* When the stock list changes over time (the panel has an ``in_universe``
  column), the list is applied here and not left to the strategy: a model is
  fitted on, and makes scores for, only the days a ticker is on the list.
  Strategy code still sees the other rows, which it needs for a stock's
  earlier history.
* Features are re-computed on truncated history and compared. A feature whose
  past values change when the future is removed is rejected as look-ahead.
  Each re-computation executes the strategy file afresh, so nothing cached in
  the first pass can be handed back.
* The finished scores go through the referee's own replay check
  (``referee.lookahead``) as well, which covers the model and the smoothing.
* Features are also re-computed on prices restated as if every ticker had
  split its shares later on, and compared (``check_price_level``). The prices
  are adjusted backwards, so how high a close stands is information from the
  future that cutting the history short cannot show up.
* Strategy code runs with restricted builtins, a limited import list, and an
  audit hook that blocks network, process creation, writes outside the run
  directory, and reads of the price cache, the repository and the home folder.
"""

from __future__ import annotations

import builtins
import hashlib
import inspect
import itertools
import json
import os
import random
import site
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .modelspec import validate_params, with_defaults
from .strategy_check import (
    ALLOWED_IMPORTS,
    BANNED_MODULE_PARTS,
    BANNED_NAMES,
    OPTIONAL_IMPORTS,
    StrategyError,
    check_source,
    imported_packages,
)

MAX_FEATURES = 100
MIN_TRAIN_ROWS = 200
# A training run has two phases, each in a process of its own.
#
# "dev": scored on dev, period by period, each period by a model fitted on
# what came before it. The process is given no price from after dev. Its
# result, errors included, goes back to the LLM.
#
# "validation": the same on validation. Strategy code handles
# validation-period prices here, so nothing this process says is ever passed
# on to the LLM: its scores are kept for the shortlist, and its errors go to
# the human's report only.
PHASES = ("dev", "validation")
DEV_PREDICTIONS = "dev_predictions.parquet"
VALIDATION_PREDICTIONS = "validation_predictions.parquet"
# A third kind of job, which is no part of a training run and of no research
# session: "live" makes the scores of the latest days of a price panel, for a
# configuration that is followed day by day (agent/predict.py). The same
# features, labels, fit and smoothing as the two phases above, one period,
# no outcome anywhere: there is nothing after the last day to check a score
# against, so the replay checks, which the code passed when it was trained,
# are not repeated, and no figure of how the fit did is worked out.
LIVE_PHASE = "live"
LIVE_PREDICTIONS = "live_predictions.parquet"
PREDICTION_FILES = {
    "dev": DEV_PREDICTIONS,
    "validation": VALIDATION_PREDICTIONS,
    LIVE_PHASE: LIVE_PREDICTIONS,
}
# Early stopping of the built-in neural net (see ``HoldoutMLP``): the share of
# the days, the last ones, that are held out to watch; how many epochs without
# improvement end the training; the improvement that counts, in R squared; and
# the fewest days the net must be left with to train on.
EARLY_STOP_HOLDOUT = 0.1
EARLY_STOP_PATIENCE = 10
EARLY_STOP_TOL = 1e-4
EARLY_STOP_MIN_FIT_DAYS = 20
# Early cut points catch leaks that only touch the start of the history, such
# as back-filling a warm-up period.
LOOKAHEAD_EARLY_CUTS = (40, 150)
# A period needs this many days to fit its model on, and this many to score.
MIN_FIT_WINDOW_DAYS = 60
MIN_SCORED_DAYS = 20
# Smoothed scores are an average over a ticker's earlier scores. When a new
# model takes over at the start of a period it scores this many half-lives of
# the days before the period too, so that the average is already running on
# the period's first day, as it would be for a strategy that is in use. Those
# earlier scores are not stored. After six half-lives what is left out weighs
# under 2%.
SMOOTH_WARMUP_HALFLIVES = 6
# The price-level check: columns that a later split rescales, and the powers
# of two each ticker's prices are multiplied by (a power of two changes no
# digit of a floating-point number, so honest features come out the same to
# the last bit and no tolerance has to be argued over).
# Columns that label a company's line of business with a code, when the panel
# has the company events (``data.events.GROUP_COLUMNS``). Which code stands
# for which sector is hidden from strategy code the way tickers are.
LABEL_COLUMNS = ("sector", "industry")
PRICE_COLUMNS = ("open", "high", "low", "close")
VOLUME_COLUMN = "volume"
LEVEL_FACTOR_POWERS = (-3, -2, -1, 1, 2, 3)

_BLOCKED_EVENTS = frozenset(
    {
        "subprocess.Popen",
        "os.system",
        "os.exec",
        "os.posix_spawn",
        "os.spawn",
        "os.fork",
        "os.forkpty",
        "os.startfile",
        "pty.spawn",
        "_winapi.CreateProcess",
    }
)


def _no_new_process(*_args: Any, **_kwargs: Any) -> None:
    raise PermissionError("sandbox: starting a process is blocked in strategy runs")


_ALLOWED_SOCKET_EVENTS = frozenset({"socket.__new__", "socket.gethostname"})
# Events whose path arguments must stay inside the writable directories.
_PATH_WRITE_EVENTS = frozenset(
    {
        "os.remove",
        "os.rename",
        "os.rmdir",
        "os.mkdir",
        "os.chmod",
        "os.chown",
        "os.truncate",
        "os.link",
        "os.symlink",
        "os.utime",
        "shutil.rmtree",
        "shutil.move",
        "shutil.copyfile",
        "shutil.copytree",
        "shutil.make_archive",
        "shutil.unpack_archive",
    }
)
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC


def _as_path(value: Any) -> Path | None:
    if isinstance(value, bytes):
        try:
            value = value.decode()
        except UnicodeDecodeError:
            return None
    if isinstance(value, (str, os.PathLike)):
        try:
            return Path(os.path.realpath(value))
        except (OSError, ValueError):
            return None
    return None  # file descriptors and anything else


def _inside(path: Path, roots: list[Path]) -> bool:
    return any(path == root or root in path.parents for root in roots)


class SandboxGuard:
    """Audit hook that limits what the strategy process can touch.

    * Network and process creation: blocked.
    * Writes: only inside ``writable`` (the run directory).
    * Reads: ``protected`` locations (the price cache, the harness state, the
      referee) are always refused. ``private`` locations (the repository and
      the home folder) are refused except for Python's own install folders,
      which libraries need for lazy imports. Other processes' entries under
      /proc are refused. Everything else, such as system files, is readable.

    Audit hooks cannot be removed once installed, so the guard stays on until
    the process exits.
    """

    def __init__(
        self, writable: list[Path], protected: list[Path], private: list[Path] | None = None
    ) -> None:
        self.writable = [_real(p) for p in writable]
        self.protected = [_real(p) for p in protected]
        self.private = [_real(p) for p in private or []]
        self.python_dirs = python_install_dirs()
        self.active = False

    def install(self) -> None:
        sys.addaudithook(self._hook)
        # multiprocessing's "spawn" and "forkserver" start their children
        # through this function, which raises no audit event. Nothing in a
        # training run needs a second process, and one started this way would
        # run without the guard.
        try:
            import _posixsubprocess

            _posixsubprocess.fork_exec = _no_new_process
        except ImportError:
            pass  # Windows: process creation there raises _winapi.CreateProcess
        self.active = True

    def _hook(self, event: str, args: tuple[Any, ...]) -> None:
        if not self.active:
            return
        if event in _BLOCKED_EVENTS:
            raise PermissionError(f"sandbox: {event} is blocked in strategy runs")
        if event.startswith("socket.") and event not in _ALLOWED_SOCKET_EVENTS:
            raise PermissionError("sandbox: network access is blocked in strategy runs")
        if event == "open":
            self._check_open(args)
        elif event in _PATH_WRITE_EVENTS:
            for arg in args[:2]:
                path = _as_path(arg)
                if path is not None and not _inside(path, self.writable):
                    raise PermissionError(f"sandbox: {event} outside the run directory is blocked")

    def _check_open(self, args: tuple[Any, ...]) -> None:
        path = _as_path(args[0]) if args else None
        if path is None:
            return
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and bool(flags & _WRITE_FLAGS)
        )
        if _inside(path, self.writable):
            return
        if writing:
            if str(path) != os.path.realpath(os.devnull):
                raise PermissionError("sandbox: writing outside the run directory is blocked")
            return
        if (
            _inside(path, self.protected)
            or (_inside(path, self.private) and not _inside(path, self.python_dirs))
            or _other_process_info(path)
        ):
            raise PermissionError("sandbox: reading that location is blocked in strategy runs")


def _other_process_info(path: Path) -> bool:
    """True for /proc/<pid>/... of another process.

    The parent's environment, readable there, holds the API key.
    """
    parts = path.parts
    return (
        len(parts) > 2
        and parts[1] == "proc"
        and parts[2].isdigit()
        and parts[2] != str(os.getpid())
    )


def _real(path: Any) -> Path:
    return Path(os.path.realpath(path))


def python_install_dirs() -> list[Path]:
    """Folders holding the interpreter and installed packages."""
    found = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}
    try:
        found.update(site.getsitepackages())
        found.add(site.getusersitepackages())
    except (AttributeError, OSError):
        pass
    return [_real(p) for p in found if p]


def _guarded_import(
    name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0
) -> Any:
    parts = name.split(".")
    if (
        level != 0
        or parts[0] not in ALLOWED_IMPORTS
        or any(part in BANNED_MODULE_PARTS for part in parts[1:])
    ):
        raise ImportError(f"import of '{name}' is not allowed in strategy code")
    for item in fromlist or ():
        if item in BANNED_MODULE_PARTS:
            raise ImportError(f"import of '{name}.{item}' is not allowed in strategy code")
    return builtins.__import__(name, globals, locals, fromlist, level)


def compile_strategy(source: str, filename: str = "strategy.py") -> Any:
    """Check strategy source and compile it."""
    check_source(source)
    return compile(source, filename, "exec")


def exec_strategy(code: Any) -> dict[str, Any]:
    """Execute compiled strategy code in a fresh namespace and return it."""
    safe_builtins = {k: v for k, v in vars(builtins).items() if k not in BANNED_NAMES}
    safe_builtins["__import__"] = _guarded_import
    namespace: dict[str, Any] = {"__builtins__": safe_builtins, "__name__": "strategy"}
    exec(code, namespace)
    if not callable(namespace.get("build_features")):
        raise StrategyError("the file must define a function build_features(prices)")
    return namespace


def load_strategy(source: str, filename: str = "strategy.py") -> dict[str, Any]:
    """Check and execute strategy source, returning its namespace."""
    return exec_strategy(compile_strategy(source, filename))


def to_feature_frame(raw: Any, index: pd.MultiIndex) -> pd.DataFrame:
    """Validate what build_features returned and align it to the price index."""
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(str(raw.name) if raw.name is not None else "feature")
    if not isinstance(raw, pd.DataFrame):
        raise StrategyError(f"build_features must return a DataFrame, got {type(raw).__name__}")
    if not isinstance(raw.index, pd.MultiIndex) or raw.index.nlevels != 2:
        raise StrategyError("build_features must return a frame indexed by (date, ticker)")
    names = list(raw.index.names)
    if names == ["ticker", "date"]:
        raw = raw.swaplevel()
    elif names != ["date", "ticker"]:
        raise StrategyError(
            f"feature index levels must be named (date, ticker), got {tuple(names)}"
        )
    if raw.index.has_duplicates:
        raise StrategyError("the feature index has duplicate (date, ticker) rows")
    raw = raw.copy()
    raw.columns = [str(c) for c in raw.columns]
    if raw.columns.has_duplicates:
        raise StrategyError("feature names must be unique")
    if not 1 <= raw.shape[1] <= MAX_FEATURES:
        raise StrategyError(f"build_features must return between 1 and {MAX_FEATURES} features")
    try:
        raw = raw.astype("float64")
    except (TypeError, ValueError) as exc:
        raise StrategyError(f"every feature must be numeric: {exc}") from exc
    return raw.replace([np.inf, -np.inf], np.nan).reindex(index)


def lookahead_cut_dates(days: pd.Index, fit_days: pd.Index, scored_days: pd.Index) -> list[Any]:
    """Dates at which history is cut for the look-ahead check.

    Two early ones, then the end of the window the model is fitted on (so
    nothing from the window it is scored on reaches the fit) and the middle
    of the window that is scored.
    """
    cuts = [days[i] for i in LOOKAHEAD_EARLY_CUTS if i < len(days) - 1]
    cuts += [fit_days[-1], scored_days[len(scored_days) // 2]]
    return sorted(set(cuts))


def check_no_lookahead(
    build: Any, prices: pd.DataFrame, features: pd.DataFrame, cut_dates: list[Any]
) -> int:
    """Re-build features on history cut at each date and compare the overlap.

    If a feature only uses data up to each date, removing later dates cannot
    change any earlier value. Returns the number of cuts checked. This catches
    the common mistakes; it is a test at a handful of dates, not a proof.
    """
    dates = prices.index.get_level_values("date")
    checked = 0
    for cut in cut_dates:
        truncated = prices[dates <= cut]
        if truncated.empty or len(truncated) == len(prices):
            continue
        again = to_feature_frame(build(truncated.copy()), truncated.index)
        if list(again.columns) != list(features.columns):
            raise StrategyError(
                "build_features returned different columns when given a shorter history; "
                "the set of features must not depend on the data"
            )
        full = features.reindex(again.index)
        leaking = [
            col
            for col in again.columns
            if not np.allclose(
                again[col].to_numpy(), full[col].to_numpy(), rtol=1e-6, atol=1e-10, equal_nan=True
            )
        ]
        if leaking:
            raise StrategyError(
                "Look-ahead detected: these features change for dates up to "
                f"{pd.Timestamp(cut).date()} when later data is removed: {leaking[:10]}. "
                "A feature dated t may only use data up to and including t. Common causes: "
                "shift with a negative number, statistics over the whole history "
                "(use rolling or expanding windows), or back-filling. "
                "Randomness in build_features also triggers this."
            )
        checked += 1
    return checked


def restated_for_splits(prices: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The panel as it would read had every ticker split its shares at some later date.

    A split after the last day of the panel multiplies every earlier price of
    the ticker by one constant and divides its volume by the same constant;
    that is what "adjusted for splits" means. Each ticker gets a factor of its
    own, drawn from ``LEVEL_FACTOR_POWERS`` by ``seed``. Returns, ratios of a
    ticker's own prices and the dollars traded (close x volume) are the same
    in both panels. Every other column is left as it is.
    """
    tickers = prices.index.get_level_values("ticker")
    codes, names = pd.factorize(tickers, sort=True)
    powers = np.random.default_rng(seed).choice(LEVEL_FACTOR_POWERS, size=len(names))
    factor = np.exp2(powers.astype("float64"))[codes]
    restated = prices.copy()
    for column in PRICE_COLUMNS:
        if column in restated.columns:
            restated[column] = restated[column].to_numpy(dtype="float64") * factor
    if VOLUME_COLUMN in restated.columns:
        restated[VOLUME_COLUMN] = restated[VOLUME_COLUMN].to_numpy(dtype="float64") / factor
    return restated


def check_price_level(build: Any, prices: pd.DataFrame, features: pd.DataFrame, seed: int) -> None:
    """Reject features that depend on how high a price stands or how many shares trade.

    The prices are adjusted backwards: when a stock splits, or pays a
    dividend, all of its earlier prices are scaled down so that the series
    has no jump. The level of an adjusted close on day t therefore depends on
    the splits and dividends that came after t, and so says how the stock
    went on to do. (A stock that later split seven for one shows early prices
    a seventh of what it traded at.) Volume carries later splits the same
    way. Hiding the future does not show this up, because the price file was
    adjusted before the harness ever saw it: the look-ahead check passes.

    So the features are built again on ``restated_for_splits(prices)`` and
    must come out the same. What passes: anything made of a ticker's returns
    or of ratios of its own prices or volumes, and close x volume, the
    dollars traded, which a split leaves alone. What fails: a close or a
    volume used as a level, on its own or ranked across tickers.

    What it does not catch: a dividend scales earlier prices and leaves
    volume alone, so close x volume of adjusted prices still understates the
    dollars traded a little for stocks that paid dividends later. That is
    small next to the spread of trading volume across stocks, and allowing
    it keeps a measure of liquidity available.
    """
    again = to_feature_frame(build(restated_for_splits(prices, seed)), prices.index)
    if list(again.columns) != list(features.columns):
        raise StrategyError(
            "build_features returned different columns when the price level of the tickers "
            "was changed; the set of features must not depend on the data"
        )
    moved = [
        col
        for col in features.columns
        if not np.allclose(
            again[col].to_numpy(), features[col].to_numpy(), rtol=1e-6, atol=1e-10, equal_nan=True
        )
    ]
    if moved:
        raise StrategyError(
            "Price level used: these features change when a ticker's whole price history is "
            "restated as if its shares had been split at a later date (every price multiplied "
            f"by a constant, volume divided by the same constant): {moved[:10]}. The prices "
            "here are adjusted backwards for every later split and dividend, so how high a "
            "close stands, or how many shares trade, says what happened to the stock "
            "afterwards. Using it is look-ahead. Build features from changes instead: returns "
            "and ratios of a ticker's own prices or volumes (close / close.shift(n), "
            "high / low, volume / its rolling mean). close * volume, the dollars traded, does "
            "not depend on splits and may be used as a level. Randomness in build_features "
            "also triggers this."
        )


def wide_to_long(wide: pd.DataFrame, index: pd.MultiIndex, name: str) -> pd.Series:
    """Turn a dates x tickers frame into a Series on the (date, ticker) index."""
    full = pd.MultiIndex.from_product([wide.index, wide.columns], names=["date", "ticker"])
    return pd.Series(wide.to_numpy().ravel(), index=full, name=name).reindex(index)


UNIVERSE_COLUMN = "in_universe"  # as in data/store.py


def on_the_list(prices: pd.DataFrame) -> np.ndarray | None:
    """Per row of the panel, whether the ticker is in the tradable universe that day.

    None when the panel has no ``in_universe`` column: the stock list is
    fixed and every row counts.
    """
    if UNIVERSE_COLUMN not in prices.columns:
        return None
    return prices[UNIVERSE_COLUMN].to_numpy(dtype=bool)


def only_on_the_list(features: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Blank out the feature rows of days on which a ticker is not tradable.

    A row with no features is one the model is not fitted on and makes no
    score for, and same-day medians and z-scores leave it out. ``features``
    must be on the index of ``prices``.
    """
    listed = on_the_list(prices)
    if listed is None:
        return features
    return features.where(np.broadcast_to(listed[:, None], features.shape))


def forward_returns(prices: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return from the close of t+1 to the close of t+1+horizon, dates x tickers.

    The one-day skip matches the referee, where a score dated t trades at the
    close of t+1. So does the handling of a stock that stops trading inside
    the horizon: it is marked at its last price from then on, so the label is
    the return up to its last bar. Leaving such rows without a label would
    train the model only on the stocks that survived the month.
    """
    marks = prices["close"].unstack("ticker").ffill()
    return marks.shift(-(horizon + 1)) / marks.shift(-1) - 1


def _wide_flags(prices: pd.DataFrame) -> pd.DataFrame:
    """The ``in_universe`` column as a dates x tickers table; a missing row is False."""
    return prices[UNIVERSE_COLUMN].astype(bool).unstack("ticker", fill_value=False)


def transform_target(fwd: pd.DataFrame, target: str) -> pd.DataFrame:
    if target == "raw":
        return fwd
    if target == "xs_demean":
        return fwd.sub(fwd.mean(axis=1), axis=0)
    if target == "xs_rank":
        return fwd.rank(axis=1, pct=True) - 0.5
    raise ValueError(f"unknown target {target!r}")


def xs_impute(features: pd.DataFrame) -> pd.DataFrame:
    """Fill gaps with the same-day cross-sectional median, then zero."""
    medians = features.groupby(level="date").transform("median")
    return features.fillna(medians).fillna(0.0)


def signal_scores(features: pd.DataFrame, params: dict[str, Any]) -> pd.Series:
    """Weighted average of (optionally z-scored) features. No fitting."""
    weights = params.get("weights") or {col: 1.0 for col in features.columns}
    missing = sorted(set(weights) - set(features.columns))
    if missing:
        raise StrategyError(f"weights name features that do not exist: {missing}")
    cols = [c for c, w in weights.items() if w != 0]
    values = features[cols]
    if params.get("zscore", True):
        grouped = values.groupby(level="date")
        std = grouped.transform("std").replace(0.0, np.nan)
        values = (values - grouped.transform("mean")) / std
    w = pd.Series({c: float(weights[c]) for c in cols})
    total = (values * w).sum(axis=1, min_count=1)
    weight_present = (values.notna() * w.abs()).sum(axis=1)
    return (total / weight_present.where(weight_present > 0)).rename("score")


def daily_rank_ic(scores: pd.Series, outcome: pd.Series) -> tuple[float | None, int]:
    """Mean of the daily cross-sectional rank correlation, and the day count."""
    frame = pd.concat({"p": scores, "y": outcome}, axis=1).dropna()
    if frame.empty:
        return None, 0
    ranks = frame.groupby(level="date").rank()
    centred = ranks - ranks.groupby(level="date").transform("mean")
    by_date = (
        pd.DataFrame(
            {
                "cov": centred["p"] * centred["y"],
                "var_p": centred["p"] ** 2,
                "var_y": centred["y"] ** 2,
            }
        )
        .groupby(level="date")
        .sum()
    )
    scale = np.sqrt(by_date["var_p"] * by_date["var_y"])
    daily = (by_date["cov"] / scale.where(scale > 0)).dropna()
    if daily.empty:
        return None, 0
    return float(daily.mean()), len(daily)


class HoldoutMLP:
    """The built-in neural net, with early stopping that watches the last days of its window.

    scikit-learn's own early stopping sets aside a random tenth of the rows.
    Here a row is one ticker on one day, and its label is a return over the
    next ``horizon`` days. A row drawn at random has neighbours left in the
    training set that tell the net its answer: the other tickers of the same
    day, which share that day's market move, and the same ticker a day
    earlier or later, whose label covers nearly the same days. The held-out
    score then keeps improving while the net memorises, and the stop comes
    late or not at all.

    So the days are split in time instead. The net is trained on the early
    days and watched on the last ``EARLY_STOP_HOLDOUT`` of them, with
    ``horizon`` days dropped in between so that no training label reaches
    into the days it is watched on. It stops when the held-out error has not
    improved for ``EARLY_STOP_PATIENCE`` epochs, and keeps the weights of the
    best epoch. Like scikit-learn's, it does not train on what it held out.

    With too few days to split, it trains without early stopping and says so
    in ``summary``.
    """

    def __init__(self, params: dict[str, Any], seed: int, horizon: int) -> None:
        self.params = dict(params)
        self.seed = seed
        self.horizon = int(horizon)
        self.scaler: Any = None
        self.net: Any = None
        self.summary: dict[str, Any] = {}

    def fit(self, X: pd.DataFrame, y: Any) -> HoldoutMLP:
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler

        if not isinstance(X, pd.DataFrame) or "date" not in X.index.names:
            raise TypeError("HoldoutMLP needs rows indexed by date to split them in time")
        y = np.asarray(y, dtype=float).ravel()
        values = X.to_numpy(dtype=float)
        row_days = X.index.get_level_values("date")
        days = row_days.unique().sort_values()
        n_hold = max(1, round(len(days) * EARLY_STOP_HOLDOUT))
        n_fit = len(days) - n_hold - self.horizon
        self.scaler = StandardScaler()
        self.net = MLPRegressor(**self.params, random_state=self.seed)

        late = np.asarray(row_days >= days[-n_hold])
        if n_fit < EARLY_STOP_MIN_FIT_DAYS or late.sum() < 2:
            self.net.fit(self.scaler.fit_transform(values), y)
            self.summary = {"used": False, "why": "too few days to hold some out"}
            return self

        early = np.asarray(row_days <= days[n_fit - 1])
        x_fit, y_fit = self.scaler.fit_transform(values[early]), y[early]
        x_hold, y_hold = self.scaler.transform(values[late]), y[late]
        # The tolerance is in units of R squared, as scikit-learn's is.
        tolerance = EARLY_STOP_TOL * float(np.var(y_hold))
        best_error, best_epoch, best_weights, stale, epoch = np.inf, 0, None, 0, 0
        for epoch in range(1, int(self.params.get("max_iter", 200)) + 1):
            self.net.partial_fit(x_fit, y_fit)  # one pass over the early days
            error = float(np.mean((self.net.predict(x_hold) - y_hold) ** 2))
            if not np.isfinite(error):
                error = np.inf
            stale = 0 if error < best_error - tolerance else stale + 1
            if best_weights is None or error < best_error:
                best_error, best_epoch = error, epoch
                best_weights = (
                    [c.copy() for c in self.net.coefs_],
                    [i.copy() for i in self.net.intercepts_],
                )
            if stale > EARLY_STOP_PATIENCE:
                break
        self.net.coefs_, self.net.intercepts_ = best_weights
        self.summary = {
            "used": True,
            "fit_days": int(n_fit),
            "gap_days": self.horizon,
            "holdout_days": int(n_hold),
            "epochs": epoch,
            "best_epoch": best_epoch,
        }
        return self

    def predict(self, X: Any) -> np.ndarray:
        values = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X)
        return self.net.predict(self.scaler.transform(values))


def make_estimator(
    model: str, params: dict[str, Any], n_jobs: int, seed: int, horizon: int = 0
) -> Any:
    """A built-in model, unfitted. ``horizon`` is the label horizon in trading days."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if model == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(**params, n_jobs=n_jobs, random_state=seed, verbose=-1)
    if model == "mlp":
        from sklearn.neural_network import MLPRegressor

        params = dict(params)
        params["hidden_layer_sizes"] = tuple(params.get("hidden_layer_sizes", (32, 16)))
        # Never scikit-learn's own early stopping: its random holdout leaks here.
        if params.pop("early_stopping", False):
            return HoldoutMLP(params, seed, horizon)
        return make_pipeline(StandardScaler(), MLPRegressor(**params, random_state=seed))
    from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

    if model == "linear":
        return make_pipeline(StandardScaler(), LinearRegression(**params))
    if model == "ridge":
        return make_pipeline(StandardScaler(), Ridge(**params, random_state=seed))
    if model == "lasso":
        return make_pipeline(StandardScaler(), Lasso(**params, random_state=seed))
    if model == "elasticnet":
        return make_pipeline(StandardScaler(), ElasticNet(**params, random_state=seed))
    raise ValueError(f"unknown model {model!r}")


def feature_importance(estimator: Any, names: list[str]) -> dict[str, float]:
    """Best-effort importances: tree gain shares or standardised coefficients."""
    inner = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    values = None
    if hasattr(inner, "feature_importances_"):
        values = np.asarray(inner.feature_importances_, dtype=float)
        total = values.sum()
        values = values / total if total > 0 else values
    elif hasattr(inner, "coef_"):
        values = np.asarray(inner.coef_, dtype=float).ravel()
    if values is None or len(values) != len(names):
        return {}
    order = np.argsort(-np.abs(values))[:15]
    return {names[i]: round(float(values[i]), 6) for i in order}


def smooth_scores(scores: pd.Series, halflife: float) -> pd.Series:
    """Exponential average of each ticker's scores over time. Gaps stay gaps."""
    if halflife <= 0:
        return scores
    smoothed = scores.groupby(level="ticker", group_keys=False).apply(
        lambda s: s.ewm(halflife=halflife, ignore_na=True).mean()
    )
    # ewm carries the last average into missing days; "no opinion" must stay missing.
    return smoothed.reindex(scores.index).where(scores.notna())


# How the hidden ids are dealt out. "keyed": by a keyed hash of each name, so
# that the order of two names does not depend on the others. "whole_list": one
# shuffle of the whole list, which is how runs were made before the daily
# predictions needed the other; kept so that such a run can be fitted again
# exactly as it was.
ID_ORDER = "keyed"
ID_ORDERS = (ID_ORDER, "whole_list")


def shuffled_places(names: list[Any], seed: int, kind: str = "ticker") -> np.ndarray:
    """A place for each name, 0 to n-1, in an order decided by ``seed``.

    The order is that of a keyed hash of each name on its own. Unlike a
    permutation drawn for the whole list, it does not change for the names
    that are there when another is added or one is taken away: they keep
    their order, and only their place numbers move up or down to make room.
    """
    keys = [hashlib.sha256(f"{seed}\n{kind}\n{name}".encode()).digest() for name in names]
    by_key = sorted(range(len(names)), key=lambda i: (keys[i], str(names[i])))
    places = np.empty(len(names), dtype="int64")
    places[by_key] = np.arange(len(names))
    return places


def hide_tickers(
    prices: pd.DataFrame, seed: int, id_order: str = ID_ORDER
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Relabel tickers with opaque ids. Returns the panel and the way back.

    Which ticker gets which id is a shuffle decided by ``seed``, which the
    parent derives from a secret and the strategy source. The same file always
    sees the same labels (so a run can be repeated), an edited file sees new
    ones, and no file can know them in advance. The codes of the sector and
    industry columns, when there are any, are reshuffled the same way
    (``hide_labels``).

    The rows of the panel are sorted by these ids, and a model that is fitted
    row by row (trees, a neural net) depends on that order. So the shuffle is
    one in which the order of two tickers does not depend on which other
    tickers the panel holds (``shuffled_places``): a stock that is added to
    the data later slots in between the others without moving them, and a
    model fitted again on the same rows comes out the same. ``id_order``
    ``"whole_list"`` is the shuffle runs were made with before that
    (``ID_ORDERS``), for fitting such a run again as it was.
    """
    if id_order not in ID_ORDERS:
        raise ValueError(f"id_order must be one of {ID_ORDERS}, got {id_order!r}")
    tickers = sorted(prices.index.get_level_values("ticker").unique())
    if id_order == ID_ORDER:
        order = shuffled_places(tickers, seed)
    else:
        order = np.random.default_rng(seed).permutation(len(tickers))
    width = max(3, len(str(len(tickers))))
    alias = {
        ticker: f"id{position:0{width}d}" for ticker, position in zip(tickers, order, strict=True)
    }
    hidden = prices.rename(index=alias, level="ticker").sort_index()
    way_back = {hidden_id: ticker for ticker, hidden_id in alias.items()}
    return hide_labels(hidden, seed, id_order), way_back


def hide_labels(prices: pd.DataFrame, seed: int, id_order: str = ID_ORDER) -> pd.DataFrame:
    """Reshuffle the codes of the sector and industry columns, when the panel has them.

    A sector's code would otherwise be the same in every file, and a
    researcher who knows which sectors did well could pick them out by
    number. After the shuffle the number itself says nothing: the same rows
    share a code as before, which code it is depends on ``seed`` like the
    ticker ids do (and, like them, the order of two codes does not depend on
    which other codes the panel holds), and a missing label stays missing. What the shuffle
    cannot hide is what a group looks like (how many companies it has, how
    they move), so code can still tell groups apart by their data; that is
    left to the researcher's rules and the auditor, as with the ticker ids.
    """
    present = [name for name in LABEL_COLUMNS if name in prices.columns]
    if not present:
        return prices
    prices = prices.copy()
    for position, name in enumerate(present):
        values = prices[name].to_numpy(dtype="float64")
        known = ~np.isnan(values)
        codes = np.unique(values[known])
        if id_order == ID_ORDER:
            shuffled = shuffled_places([repr(float(code)) for code in codes], seed, name)
        else:
            shuffled = np.random.default_rng([seed, position + 1]).permutation(len(codes))
        values[known] = shuffled[np.searchsorted(codes, values[known])]
        prices[name] = values.astype(prices[name].dtype)
    return prices


def day_numbers(index: pd.MultiIndex) -> np.ndarray:
    """For each row, the number of its day among the days of the block it is in.

    0 for the rows of the earliest day, 1 for the next day that has rows, and
    so on. This is what a custom model's ``fit`` is told about time: which
    rows belong to the same day, and which days come later. It needs the first
    for a loss or a layer that works across the stocks of one day, and the
    second to hold out the last days of its window instead of random rows.
    The numbers count from the start of the fit window, so the largest one is
    the length of that window in days, which the number of rows gave away
    already. They say nothing else about where in history the window lies.
    """
    codes, _ = pd.factorize(index.get_level_values("date"), sort=True)
    return codes.astype("int64")


def wants_days(method: Any) -> bool:
    """Whether a custom model's ``fit`` or ``predict`` has a parameter named ``days``."""
    try:
        return "days" in inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False


def seed_everything(seed: int) -> None:
    """Seed the random generators a custom model may draw from, so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)


def warm_up_torch(n_threads: int) -> None:
    """Import PyTorch and let it finish starting up, before the sandbox goes on.

    PyTorch loads parts of itself the first time they are used, and the first
    optimizer makes a cache folder on the way. Done here, that is the
    library's own start-up and not the strategy's file access.
    """
    try:
        import torch
    except ImportError as exc:
        raise StrategyError(
            "this strategy imports torch, and PyTorch is not installed here "
            f"({OPTIONAL_IMPORTS['torch']})"
        ) from exc
    torch.set_num_threads(max(1, n_threads))
    layer = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    layer(torch.zeros(1, 2)).sum().backward()
    optimizer.step()


@dataclass
class Fitted:
    """A model fitted on one window, with what is needed to describe the fit."""

    estimator: Any  # None for the signal model, which is not fitted
    x_all: pd.DataFrame  # every feature row of the window
    listed: Any  # per row of x_all, whether it is a tradable day; None if all are
    x_used: pd.DataFrame  # the rows that had a label and at least one feature
    outcome: pd.Series  # raw forward returns over the window


@dataclass(frozen=True)
class Stretch:
    """One walk-forward period: the days it scores and the end of its fit window."""

    fit_end: pd.Timestamp
    start: pd.Timestamp
    end: pd.Timestamp


def read_periods(job: dict[str, Any], phase: str) -> list[Stretch]:
    """The periods of ``phase``, in order, from the job file.

    A job that lists none is one period: dev fitted on fit, or validation
    fitted on all of train.
    """
    splits = job["splits"]
    listed = (job.get("periods") or {}).get(phase)
    if phase == LIVE_PHASE and (not listed or len(listed) != 1):
        raise ValueError("a live job names its one period: the days to score and the fit's end")
    if not listed:
        if phase == "dev":
            listed = [
                {
                    "fit_end": splits["fit_end"],
                    "start": splits["dev_start"],
                    "end": splits["train_end"],
                }
            ]
        else:
            listed = [
                {
                    "fit_end": splits["train_end"],
                    "start": splits["validation_start"],
                    "end": splits["validation_end"],
                }
            ]
    periods = [
        Stretch(pd.Timestamp(p["fit_end"]), pd.Timestamp(p["start"]), pd.Timestamp(p["end"]))
        for p in listed
    ]
    for earlier, later in itertools.pairwise(periods):
        if not earlier.end < later.start:
            raise ValueError("the periods of a phase must follow each other")
    if any(not p.fit_end < p.start <= p.end for p in periods):
        raise ValueError("a period's fit window must end before the period begins")
    return periods


def run_job(job: dict[str, Any], ticker_seed: int = 0) -> dict[str, Any]:
    """Fit one configuration and store its scores for one window.

    A training run is two of these, in two processes (see ``PHASES``). The
    first is all the researcher ever hears about.
    """
    out_dir = Path(job["out_dir"])
    splits = job["splits"]
    phase = job.get("phase", "dev")
    if phase not in (*PHASES, LIVE_PHASE):
        raise ValueError(f"phase must be one of {(*PHASES, LIVE_PHASE)}, got {phase!r}")
    live = phase == LIVE_PHASE
    model = job["model"]
    horizon = int(job["horizon"])
    target = job["target"]
    seed = int(job.get("seed", 0))
    n_jobs = int(job.get("n_jobs", 1))
    halflife = float(job.get("smooth_halflife") or 0)
    params = with_defaults(model, validate_params(model, job.get("params")))

    train_start, train_end = pd.Timestamp(splits["train_start"]), pd.Timestamp(splits["train_end"])
    periods = read_periods(job, phase)
    score_start, score_end = periods[0].start, periods[-1].end

    # From here on every ticker is an opaque id; the real names come back
    # only when the scores are written, after the strategy code has finished.
    prices, real_ticker = hide_tickers(
        pd.read_parquet(job["prices_path"]), ticker_seed, str(job.get("id_order") or ID_ORDER)
    )
    if phase == "dev":
        # Everything after dev is dropped before any strategy code runs:
        # whatever this process reports, an error message included, cannot
        # carry anything from the validation period.
        if score_end > train_end:
            raise ValueError("a dev period ends after the end of train")
        prices = prices[prices.index.get_level_values("date") <= train_end]
    if live:
        # The scores are for the last days of the panel. Anything after them
        # could only be a mistake of the caller's, and is not looked at.
        prices = prices[prices.index.get_level_values("date") <= score_end]
    source = Path(job["strategy_path"]).read_text(encoding="utf-8")

    # Import everything heavy before the guard goes on, so the libraries' own
    # start-up file access is not mistaken for the strategy's.
    import sklearn.linear_model
    import sklearn.neural_network
    import sklearn.pipeline
    import sklearn.preprocessing  # noqa: F401

    from referee.lookahead import check_no_lookahead as referee_replay_check

    if model == "lightgbm":
        import lightgbm  # noqa: F401
    if "torch" in imported_packages(source):
        warm_up_torch(n_jobs)

    guard = SandboxGuard(
        writable=[out_dir],
        protected=[Path(p) for p in job.get("protected_dirs", [])],
        private=[Path(p) for p in job.get("private_dirs", [])],
    )
    guard.install()

    code = compile_strategy(source)

    def build(frame: pd.DataFrame) -> Any:
        # A fresh namespace every time: nothing computed on the full history
        # can be cached and handed back when history is cut for the checks.
        return exec_strategy(code)["build_features"](frame)

    started = time.monotonic()
    features = to_feature_frame(build(prices.copy()), prices.index)
    names = list(features.columns)

    dates = prices.index.get_level_values("date")
    days = dates.unique().sort_values()
    for period in periods:
        n_fit = int(((days >= train_start) & (days <= period.fit_end)).sum())
        n_scored = int(((days >= period.start) & (days <= period.end)).sum())
        if n_fit < MIN_FIT_WINDOW_DAYS or n_scored < (1 if live else MIN_SCORED_DAYS):
            raise RuntimeError(
                f"not enough data for the period from {period.start.date()}: {n_fit} days to "
                f"fit on, {n_scored} {phase} days"
            )
    first_fit_days = days[(days >= train_start) & (days <= periods[0].fit_end)]
    scored_days = days[(days >= score_start) & (days <= score_end)]

    n_cuts = 0
    if not live:
        cuts = lookahead_cut_dates(days, first_fit_days, scored_days)
        n_cuts = check_no_lookahead(build, prices, features, cuts)
    if phase == "dev":
        # A property of the code, not of the dates it is run on, so it is
        # tested once, where the researcher can be told. The validation phase
        # runs the same code.
        check_price_level(build, prices, features, ticker_seed + 1)
    # The checks compare everything the strategy computed. From here on only
    # the rows of tradable days are used.
    listed = on_the_list(prices)
    features = only_on_the_list(features, prices)

    tree = model == "lightgbm"
    custom = model == "custom"

    def new_estimator() -> Any:
        if not custom:
            return make_estimator(model, params, n_jobs, seed, horizon)
        # Built from its own fresh namespace: it has never seen the prices.
        builder = exec_strategy(code).get("build_model")
        if not callable(builder):
            raise StrategyError(
                "model 'custom' needs a function build_model(params) in the strategy file"
            )
        # The same seed before every fit: fitting the same model on the same
        # window twice gives the same scores.
        seed_everything(seed)
        estimator = builder(dict(params))
        if not (hasattr(estimator, "fit") and hasattr(estimator, "predict")):
            raise StrategyError("build_model must return an object with fit and predict")
        return estimator

    def model_input(rows: pd.DataFrame) -> Any:
        x = rows if tree else xs_impute(rows)
        # Custom models get plain arrays: no dates or tickers to look things up by.
        return x.to_numpy() if custom else x

    def about_days(method: Any, rows: pd.DataFrame) -> dict[str, Any]:
        """The ``days`` argument for a custom model's method that asks for one."""
        if custom and wants_days(method):
            return {"days": day_numbers(rows.index)}
        return {}

    def predicted(estimator: Any, rows: pd.DataFrame) -> np.ndarray:
        """What ``estimator`` predicts for a block of rows, one value per row.

        A built-in model scores a row from that row. A custom model is the
        researcher's code and could do anything with the block it is handed,
        so it is never handed a block: it is asked for one day at a time, in
        date order, with the rows of that day only. Whatever it computes
        across the rows it sees is then across the stocks of one day, and
        what it remembers from call to call is the past. The scores of a day
        cannot depend on a later day, whatever the model does.
        """
        inputs = model_input(rows)
        if not custom:
            values = np.asarray(estimator.predict(inputs), dtype=float).ravel()
            if values.shape[0] != len(rows):
                raise StrategyError("predict must return one value per row")
            return values
        numbers = day_numbers(rows.index)
        order = np.argsort(numbers, kind="stable")
        edges = np.flatnonzero(np.diff(numbers[order], prepend=-1))
        wants = wants_days(estimator.predict)
        values = np.full(len(rows), np.nan)
        for first, last in zip(edges, [*edges[1:], len(order)], strict=True):
            at = order[first:last]
            # A model that asks for days here is told the truth: one day, numbered 0.
            extra = {"days": np.zeros(len(at), dtype="int64")} if wants else {}
            day_values = np.asarray(estimator.predict(inputs[at], **extra), dtype=float).ravel()
            if day_values.shape[0] != len(at):
                raise StrategyError(
                    "predict must return one value per row (it is called once per day, with "
                    "the rows of that day)"
                )
            values[at] = day_values
        return values

    def fit_model(fit_until: pd.Timestamp) -> Fitted:
        """Fit on train_start..fit_until, with labels from that window only.

        The last days of the window have no label (their forward return would
        need later prices), so nothing from the period that is scored next
        leaks into the fit.
        """
        mask = (dates >= train_start) & (dates <= fit_until)
        window_prices = prices[mask]
        fwd = forward_returns(window_prices, horizon)
        # Demeaning and ranking are across the tickers that are tradable that day.
        label_base = fwd if listed is None else fwd.where(_wide_flags(window_prices))
        label = wide_to_long(transform_target(label_base, target), window_prices.index, "label")
        outcome = wide_to_long(fwd, window_prices.index, "fwd")
        x_all = features[mask]
        usable = label.notna() & x_all.notna().any(axis=1)
        x_used, y = x_all[usable], label[usable]
        estimator = None
        if model != "signal":
            if len(x_used) < MIN_TRAIN_ROWS:
                raise StrategyError(
                    f"only {len(x_used)} usable training rows up to {fit_until.date()} (need "
                    f"{MIN_TRAIN_ROWS}); the features are mostly missing in that window"
                )
            estimator = new_estimator()
            estimator.fit(model_input(x_used), y.to_numpy(), **about_days(estimator.fit, x_used))
        return Fitted(estimator, x_all, None if listed is None else listed[mask], x_used, outcome)

    def scores_from(estimator: Any, feature_rows: pd.DataFrame) -> pd.Series:
        """Scores for a block of feature rows, exactly as they will be stored."""
        if estimator is None:
            scores = signal_scores(feature_rows, params)
        else:
            values = predicted(estimator, feature_rows)
            # No features that day for that ticker means no opinion, not a guess.
            scores = pd.Series(values, index=feature_rows.index, name="score").where(
                feature_rows.notna().any(axis=1)
            )
        scores = scores.replace([np.inf, -np.inf], np.nan)
        return smooth_scores(scores, halflife).rename("score")

    # Where each period's model starts scoring, so that the smoothing is
    # already running on the period's first day. Fixed here, from the full
    # calendar, so that a replay on shortened history uses the same days.
    warmup_days = int(np.ceil(SMOOTH_WARMUP_HALFLIVES * halflife)) if halflife > 0 else 0
    warm_from = [days[max(0, int(days.searchsorted(p.start)) - warmup_days)] for p in periods]

    def period_scores(
        estimator: Any, period: Stretch, warm: pd.Timestamp, frame: pd.DataFrame
    ) -> pd.Series:
        """The scores of one period from its model. ``frame`` holds feature rows."""
        frame_dates = frame.index.get_level_values("date")
        if not ((frame_dates >= period.start) & (frame_dates <= period.end)).any():
            return pd.Series(dtype="float64", name="score", index=frame.index[:0])
        rows = frame[(frame_dates >= min(warm, period.start)) & (frame_dates <= period.end)]
        scores = scores_from(estimator, rows)
        return scores[scores.index.get_level_values("date") >= period.start]

    # One model per period, each fitted only on what came before its period.
    estimators: list[Any] = []
    fits: list[dict[str, Any]] = []
    fitted: Fitted | None = None
    for period in periods:
        fit_started = time.monotonic()
        fitted = fit_model(period.fit_end)
        estimators.append(fitted.estimator)
        fits.append(
            {
                "start": period.start.date().isoformat(),
                "end": period.end.date().isoformat(),
                "fit_end": period.fit_end.date().isoformat(),
                "n_train_rows": len(fitted.x_used),
                "n_train_days": int(fitted.x_used.index.get_level_values("date").nunique()),
                "fit_seconds": round(time.monotonic() - fit_started, 2),
            }
        )
    assert fitted is not None  # the fit of the last period, described below

    def all_scores(frame: pd.DataFrame) -> pd.Series:
        parts = [
            period_scores(estimator, period, warm, frame)
            for estimator, period, warm in zip(estimators, periods, warm_from, strict=True)
        ]
        return pd.concat(parts).rename("score")

    scores = all_scores(features)
    if scores.notna().sum() == 0:
        raise StrategyError(f"the strategy produced no predictions in the {phase} window")
    scored_dates = scores.index.get_level_values("date")
    for period, summary in zip(periods, fits, strict=True):
        inside = (scored_dates >= period.start) & (scored_dates <= period.end)
        summary["pred_days"] = int(scored_dates[inside & scores.notna().to_numpy()].nunique())

    if live:
        # Nothing here is compared with what happened next, and nothing is
        # said about how the fit did: only what was made, and from what.
        on_list = scores.notna().to_numpy()
        if listed is not None:
            on_list = on_list[listed[(dates >= score_start) & (dates <= score_end)]]
        result = {
            "phase": phase,
            "features": names,
            "n_features": len(names),
            "n_train_rows": len(fitted.x_used),
            "n_train_days": int(fitted.x_used.index.get_level_values("date").nunique()),
            "n_pred_rows": int(scores.notna().sum()),
            "pred_days": int(scores.dropna().index.get_level_values("date").nunique()),
            f"{phase}_days": len(scored_days),
            "pred_coverage": round(float(on_list.mean()), 4) if on_list.size else 0.0,
            "fit_seconds": round(time.monotonic() - started, 2),
            "params_used": params,
            "periods": fits,
        }
        stored = scores.rename("score").reset_index()
        stored["ticker"] = stored["ticker"].map(real_ticker)
        stored = stored.sort_values(["date", "ticker"], ignore_index=True)
        stored.to_parquet(out_dir / PREDICTION_FILES[phase], index=False)
        result["ok"] = True
        return result

    def make_predictions(history: pd.DataFrame) -> pd.Series:
        """Features and scores from a price history: the unit the referee replays."""
        rebuilt = to_feature_frame(build(history.copy()), history.index)
        return all_scores(only_on_the_list(rebuilt, history))

    # Second, independent check, on the finished predictions: the referee
    # replays the whole pipeline on prices cut inside the scored window.
    try:
        replay = referee_replay_check(
            make_predictions, prices, start=score_start, end=score_end, n_cuts=2
        )
    except ValueError as exc:
        raise StrategyError(
            f"The predictions could not be replayed for the look-ahead check: {exc}"
        ) from exc
    if not replay["ok"]:
        raise StrategyError(
            "Look-ahead detected in the finished predictions: scores for past days change "
            f"when later prices are hidden. {replay['violations'][:2]}. The features passed "
            "their own check, so the cause is in the model or in how scores are produced: "
            "a predict method must score each day using only that day's rows."
        )

    # In-sample figures describe the last fit, which has the longest window.
    if model == "signal":
        fit_scores = signal_scores(fitted.x_all, params)
        importance = {k: float(v) for k, v in (params.get("weights") or {}).items()}
    else:
        fitted_values = predicted(fitted.estimator, fitted.x_used)
        fit_scores = pd.Series(fitted_values, index=fitted.x_used.index, name="score")
        importance = feature_importance(fitted.estimator, names)
    train_ic, ic_days = daily_rank_ic(fit_scores, fitted.outcome)
    # Share of the scored window's rows that got a score, and of missing values
    # in the fit window. Both are taken among the rows of tradable days.
    scored = scores.notna().to_numpy()
    if listed is not None:
        scored = scored[listed[(dates >= score_start) & (dates <= score_end)]]
    fit_rows = fitted.x_all if listed is None else fitted.x_all[fitted.listed]
    missing_share = fit_rows.isna().mean()

    result: dict[str, Any] = {
        "phase": phase,
        "features": names,
        "n_features": len(names),
        "feature_nan_frac_train": {name: round(float(missing_share[name]), 4) for name in names},
        "n_train_rows": len(fitted.x_used),
        "n_train_days": int(fitted.x_used.index.get_level_values("date").nunique()),
        "lookahead_check": (
            f"passed (features at {n_cuts} cut dates, finished scores at {len(replay['cuts'])})"
        ),
        "train_ic": None if train_ic is None else round(train_ic, 5),
        "train_ic_days": ic_days,
        "importance": importance,
        "n_pred_rows": int(scores.notna().sum()),
        "pred_days": int(scores.dropna().index.get_level_values("date").nunique()),
        f"{phase}_days": len(scored_days),
        "pred_coverage": round(float(scored.mean()), 4),
        "fit_seconds": round(time.monotonic() - started, 2),
        "params_used": params,
        # One entry per period: the window its model was fitted on.
        "periods": fits,
    }
    if phase == "dev":
        result["level_check"] = "passed"
    if isinstance(fitted.estimator, HoldoutMLP):
        result["early_stopping"] = fitted.estimator.summary
    stored = scores.rename("score").reset_index()
    stored["ticker"] = stored["ticker"].map(real_ticker)
    stored = stored.sort_values(["date", "ticker"], ignore_index=True)
    stored.to_parquet(out_dir / PREDICTION_FILES[phase], index=False)
    result["ok"] = True
    return result


def read_ticker_seed() -> int:
    """The relabelling seed, sent by the parent on standard input.

    It does not travel in the job file, because that file sits in the run
    directory, which strategy code can reach.
    """
    if sys.stdin is None or sys.stdin.isatty():
        return 0
    try:
        value = json.loads(sys.stdin.read() or "{}").get("ticker_seed", 0)
    except (json.JSONDecodeError, AttributeError, OSError):
        return 0
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m agent.runner job.json", file=sys.stderr)
        return 2
    job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    out_dir = Path(job["out_dir"])
    ticker_seed = read_ticker_seed()
    try:
        result = run_job(job, ticker_seed)
    except StrategyError as exc:
        result = {"ok": False, "error_type": "rejected", "error": str(exc)}
    except Exception as exc:
        tail = traceback.format_exc().strip().splitlines()[-12:]
        result = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": "\n".join(tail),
        }
    (out_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

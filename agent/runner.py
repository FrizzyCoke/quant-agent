"""Runs one strategy in its own process: ``python -m agent.runner job.json``.

The parent (``agent.training``) writes a job file and a snapshot of the
strategy code, starts this module, and reads back ``result.json`` and
``predictions.parquet``. Nothing the strategy code returns is unpickled by
the parent.

What this process enforces:

* It is handed prices that stop at the end of validation. Test-period data is
  never in its memory.
* Labels are built here, from training-window prices only, so the LLM cannot
  define a leaky label.
* Features are re-computed on truncated history and compared. A feature whose
  past values change when the future is removed is rejected as look-ahead.
  Each re-computation executes the strategy file afresh, so nothing cached in
  the first pass can be handed back.
* The finished predictions go through the referee's own replay check
  (``referee.lookahead``) as well, which covers the model and the smoothing.
* Strategy code runs with restricted builtins, a limited import list, and an
  audit hook that blocks network, process creation, writes outside the run
  directory, and reads of the price cache, the repository and the home folder.
"""

from __future__ import annotations

import builtins
import json
import os
import site
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .modelspec import validate_params, with_defaults
from .strategy_check import (
    ALLOWED_IMPORTS,
    BANNED_MODULE_PARTS,
    BANNED_NAMES,
    StrategyError,
    check_source,
)

MAX_FEATURES = 100
MIN_TRAIN_ROWS = 200
# Early cut points catch leaks that only touch the start of the history, such
# as back-filling a warm-up period.
LOOKAHEAD_EARLY_CUTS = (40, 150)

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
    }
)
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


def lookahead_cut_dates(days: pd.Index, train_days: pd.Index, val_days: pd.Index) -> list[Any]:
    """Dates at which history is cut for the look-ahead check."""
    cuts = [days[i] for i in LOOKAHEAD_EARLY_CUTS if i < len(days) - 1]
    cuts += [train_days[len(train_days) // 2], train_days[-1], val_days[len(val_days) // 2]]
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


def wide_to_long(wide: pd.DataFrame, index: pd.MultiIndex, name: str) -> pd.Series:
    """Turn a dates x tickers frame into a Series on the (date, ticker) index."""
    full = pd.MultiIndex.from_product([wide.index, wide.columns], names=["date", "ticker"])
    return pd.Series(wide.to_numpy().ravel(), index=full, name=name).reindex(index)


def forward_returns(prices: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return from the close of t+1 to the close of t+1+horizon, dates x tickers.

    The one-day skip matches the referee, where a score dated t trades at the
    close of t+1.
    """
    close = prices["close"].unstack("ticker")
    return close.shift(-(horizon + 1)) / close.shift(-1) - 1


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


def make_estimator(model: str, params: dict[str, Any], n_jobs: int, seed: int) -> Any:
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if model == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(**params, n_jobs=n_jobs, random_state=seed, verbose=-1)
    if model == "mlp":
        from sklearn.neural_network import MLPRegressor

        params = dict(params)
        params["hidden_layer_sizes"] = tuple(params.get("hidden_layer_sizes", (32, 16)))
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


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    out_dir = Path(job["out_dir"])
    splits = job["splits"]
    model = job["model"]
    horizon = int(job["horizon"])
    target = job["target"]
    seed = int(job.get("seed", 0))
    n_jobs = int(job.get("n_jobs", 1))
    halflife = float(job.get("smooth_halflife") or 0)
    params = with_defaults(model, validate_params(model, job.get("params")))

    prices = pd.read_parquet(job["prices_path"])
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
    train_start, train_end = pd.Timestamp(splits["train_start"]), pd.Timestamp(splits["train_end"])
    val_start, val_end = (
        pd.Timestamp(splits["validation_start"]),
        pd.Timestamp(splits["validation_end"]),
    )
    train_days = days[(days >= train_start) & (days <= train_end)]
    val_days = days[(days >= val_start) & (days <= val_end)]
    if len(train_days) < 60 or len(val_days) < 20:
        raise RuntimeError(
            f"not enough data: {len(train_days)} training days, {len(val_days)} validation days"
        )

    cuts = lookahead_cut_dates(days, train_days, val_days)
    n_cuts = check_no_lookahead(build, prices, features, cuts)

    train_mask = (dates >= train_start) & (dates <= train_end)

    # Labels come from training-window prices only, so the last days of the
    # window have no label and nothing from validation leaks into the fit.
    train_prices = prices[train_mask]
    fwd = forward_returns(train_prices, horizon)
    label = wide_to_long(transform_target(fwd, target), train_prices.index, "label")
    raw_outcome = wide_to_long(fwd, train_prices.index, "fwd")

    x_train_all = features[train_mask]
    usable = label.notna() & x_train_all.notna().any(axis=1)
    x_train, y_train = x_train_all[usable], label[usable]

    nan_frac = {name: round(float(x_train_all[name].isna().mean()), 4) for name in names}
    result: dict[str, Any] = {
        "features": names,
        "n_features": len(names),
        "feature_nan_frac_train": nan_frac,
        "n_train_rows": len(x_train),
        "n_train_days": int(x_train.index.get_level_values("date").nunique()),
    }

    tree = model == "lightgbm"
    custom = model == "custom"
    estimator = None
    importance: dict[str, float] = {}
    if model == "signal":
        if params.get("weights"):
            importance = {k: float(v) for k, v in params["weights"].items()}
    else:
        if len(x_train) < MIN_TRAIN_ROWS:
            raise StrategyError(
                f"only {len(x_train)} usable training rows (need {MIN_TRAIN_ROWS}); "
                "the features are mostly missing in the training window"
            )
        if custom:
            # Built from its own fresh namespace: it has never seen the prices.
            builder = exec_strategy(code).get("build_model")
            if not callable(builder):
                raise StrategyError(
                    "model 'custom' needs a function build_model(params) in the strategy file"
                )
            estimator = builder(dict(params))
            if not (hasattr(estimator, "fit") and hasattr(estimator, "predict")):
                raise StrategyError("build_model must return an object with fit and predict")
        else:
            estimator = make_estimator(model, params, n_jobs, seed)
        fit_x = x_train if tree else xs_impute(x_train)
        # Custom models get plain arrays: no dates or tickers to look things up by.
        estimator.fit(fit_x.to_numpy() if custom else fit_x, y_train.to_numpy())
        importance = feature_importance(estimator, names)

    def scores_from(feature_rows: pd.DataFrame) -> pd.Series:
        """Scores for a block of feature rows, exactly as they will be stored."""
        if estimator is None:
            scores = signal_scores(feature_rows, params)
        else:
            x = feature_rows if tree else xs_impute(feature_rows)
            predicted = np.asarray(estimator.predict(x.to_numpy() if custom else x), dtype=float)
            if predicted.ravel().shape[0] != len(x):
                raise StrategyError("predict must return one value per row")
            # No features that day for that ticker means no opinion, not a guess.
            scores = pd.Series(predicted.ravel(), index=x.index, name="score").where(
                feature_rows.notna().any(axis=1)
            )
        scores = scores.replace([np.inf, -np.inf], np.nan)
        return smooth_scores(scores, halflife).rename("score")

    def in_validation(frame: pd.DataFrame) -> pd.DataFrame:
        frame_dates = frame.index.get_level_values("date")
        return frame[(frame_dates >= val_start) & (frame_dates <= val_end)]

    def make_predictions(history: pd.DataFrame) -> pd.Series:
        """Features and scores from a price history: the unit the referee replays."""
        rebuilt = to_feature_frame(build(history.copy()), history.index)
        return scores_from(in_validation(rebuilt))

    val_scores = scores_from(in_validation(features))
    if val_scores.notna().sum() == 0:
        raise StrategyError("the strategy produced no predictions in the validation window")

    # Second, independent check, on the finished predictions: the referee
    # replays the whole pipeline on prices cut inside the validation window.
    try:
        replay = referee_replay_check(
            make_predictions, prices, start=val_start, end=val_end, n_cuts=2
        )
    except ValueError as exc:
        raise StrategyError(
            f"The predictions could not be replayed for the look-ahead check: {exc}"
        ) from exc
    if not replay["ok"]:
        raise StrategyError(
            "Look-ahead detected in the predictions: scores for past days change when later "
            f"prices are hidden. {replay['violations'][:2]}. The features passed their own "
            "check, so the cause is in the model or in how scores are produced: a predict "
            "method must score each day using only that day's rows."
        )
    result["lookahead_check"] = (
        f"passed (features at {n_cuts} cut dates, predictions at {len(replay['cuts'])})"
    )

    if model == "signal":
        train_scores = signal_scores(x_train_all, params)
    else:
        fit_x = x_train if tree else xs_impute(x_train)
        train_pred = np.asarray(
            estimator.predict(fit_x.to_numpy() if custom else fit_x), dtype=float
        ).ravel()
        train_scores = pd.Series(train_pred, index=fit_x.index, name="score")

    train_ic, ic_days = daily_rank_ic(train_scores, raw_outcome)
    result.update(
        {
            "train_ic": None if train_ic is None else round(train_ic, 5),
            "train_ic_days": ic_days,
            "importance": importance,
            "n_pred_rows": int(val_scores.notna().sum()),
            "pred_days": int(val_scores.dropna().index.get_level_values("date").nunique()),
            "validation_days": len(val_days),
            "pred_coverage": round(float(val_scores.notna().mean()), 4),
            "fit_seconds": round(time.monotonic() - started, 2),
            "params_used": params,
        }
    )

    frame = val_scores.rename("score").reset_index()
    frame.to_parquet(out_dir / "predictions.parquet", index=False)
    result["ok"] = True
    return result


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m agent.runner job.json", file=sys.stderr)
        return 2
    job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    out_dir = Path(job["out_dir"])
    try:
        result = run_job(job)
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

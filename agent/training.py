"""Parent side of a training run: validate, snapshot, launch the runner, record."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .config import MAX_HORIZON, TARGET_CHOICES
from .modelspec import validate_params
from .research_log import RunRecord, fingerprint
from .session import Session
from .strategy_check import StrategyError, check_source

MAX_SMOOTH_HALFLIFE = 63.0
PACKAGE_PARENT = Path(__file__).resolve().parent.parent

# The strategy subprocess gets a minimal environment: no API keys.
_ENV_ALLOWLIST = (
    "PATH",
    "SYSTEMROOT",
    "LANG",
    "LC_ALL",
    "HOME",
    "USERPROFILE",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
)

BASELINE_FILE = "strategies/baseline_momentum_12_1.py"
BASELINE_SOURCE = '''"""12-1 momentum: the past year's return, skipping the most recent month.

This file is the harness's baseline and a template for your own strategies.
"""
import pandas as pd


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    # prices is indexed by (date, ticker). Work per ticker so nothing leaks
    # across stocks, and only look backwards (positive shifts).
    close = prices["close"].groupby(level="ticker")
    momentum = close.shift(21) / close.shift(252) - 1
    return momentum.rename("mom_12_1").to_frame()
'''


class RequestError(ValueError):
    """The request was malformed. Nothing ran and no budget was used."""


@dataclass
class TrainRequest:
    strategy_file: str
    model: str
    params: dict[str, Any] = field(default_factory=dict)
    target: str = "xs_demean"
    horizon: int = MAX_HORIZON
    smooth_halflife: float = 0.0
    hypothesis: str = ""
    baseline: bool = False


@dataclass
class TrainOutcome:
    ok: bool
    message: str
    record: RunRecord | None = None
    reused: bool = False


def resolve_in_sandbox(sandbox: Path, relative: str) -> Path:
    """Resolve a path the LLM gave and insist it stays inside the sandbox."""
    if not isinstance(relative, str) or not relative.strip():
        raise RequestError("strategy_file must be a path inside the sandbox")
    root = sandbox.resolve()
    candidate = Path(relative)
    resolved = (candidate if candidate.is_absolute() else root / candidate).resolve()
    if resolved != root and root not in resolved.parents:
        raise RequestError(f"{relative!r} is outside the sandbox")
    return resolved


def _validate(request: TrainRequest) -> dict[str, Any]:
    try:
        params = validate_params(request.model, request.params)
    except ValueError as exc:
        raise RequestError(str(exc)) from exc
    if request.target not in TARGET_CHOICES:
        raise RequestError(f"target must be one of {', '.join(TARGET_CHOICES)}")
    if isinstance(request.horizon, bool) or not isinstance(request.horizon, int):
        raise RequestError("horizon must be an integer number of trading days")
    if not 1 <= request.horizon <= MAX_HORIZON:
        raise RequestError(f"horizon must be between 1 and {MAX_HORIZON} trading days")
    smooth = request.smooth_halflife
    if isinstance(smooth, bool) or not isinstance(smooth, (int, float)):
        raise RequestError("smooth_halflife must be a number of days")
    if not 0 <= smooth <= MAX_SMOOTH_HALFLIFE:
        raise RequestError(f"smooth_halflife must be between 0 and {MAX_SMOOTH_HALFLIFE:g}")
    return params


def _runner_env(n_jobs: int, tmp_dir: Path) -> dict[str, str]:
    env = {key: os.environ[key] for key in _ENV_ALLOWLIST if key in os.environ}
    env["OMP_NUM_THREADS"] = str(n_jobs)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # A private temp folder inside the run directory. The shared system temp
    # folder is not writable for strategy code.
    for name in ("TMPDIR", "TEMP", "TMP"):
        env[name] = str(tmp_dir)
    return env


def _private_dirs() -> list[Path]:
    """Places strategy code has no business reading: the repository and the home folder."""
    found = [PACKAGE_PARENT]
    try:
        found.append(Path.home())
    except RuntimeError:
        pass
    return found


def _claim_run_dir(session: Session) -> tuple[str, Path]:
    """Pick the next run id and create its directory.

    The log decides the next number, but a run that was interrupted before it
    was logged leaves its directory behind; those numbers are skipped.
    """
    number = int(session.log.next_run_id()[1:])
    while True:
        run_id = f"r{number:03d}"
        out_dir = session.config.runs_dir / run_id
        try:
            out_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            number += 1
            continue
        return run_id, out_dir


def _launch(job_path: Path, timeout_s: int, n_jobs: int, tmp_dir: Path) -> tuple[int | None, str]:
    """Run the runner. Returns (exit code or None on timeout, tail of stderr)."""
    try:
        done = subprocess.run(
            [sys.executable, "-m", "agent.runner", str(job_path)],
            cwd=PACKAGE_PARENT,
            env=_runner_env(n_jobs, tmp_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return None, ""
    return done.returncode, (done.stderr or "")[-2000:]


def train(session: Session, request: TrainRequest, source: str | None = None) -> TrainOutcome:
    """Train one configuration and record it. Blocking; call from a worker thread.

    Raises RequestError for malformed requests and StrategyError for rejected
    code; in both cases nothing ran and no budget was used.
    """
    cfg = session.config
    params = _validate(request)

    if source is None:
        path = resolve_in_sandbox(cfg.sandbox_dir, request.strategy_file)
        if path.suffix != ".py" or not path.is_file():
            raise RequestError(
                f"strategy file {request.strategy_file!r} not found in the sandbox "
                "(write it first; it must end in .py)"
            )
        source = path.read_text(encoding="utf-8", errors="replace")
        strategy_file = path.relative_to(cfg.sandbox_dir.resolve()).as_posix()
    else:
        strategy_file = request.strategy_file
    check_source(source)

    smooth = float(request.smooth_halflife)
    data_tag = session.data_tag()
    mark = fingerprint(
        source, request.model, params, request.target, request.horizon, smooth, data_tag
    )
    previous = session.log.find_fingerprint(mark)
    if previous is not None:
        return TrainOutcome(
            ok=True,
            reused=True,
            record=previous,
            message=(
                f"This exact configuration was already trained as {previous.run_id}; "
                "no budget used. Change the code or the settings to run something new."
            ),
        )

    if not request.baseline:
        blocked = session.budget.training_blocked_reason()
        if blocked:
            return TrainOutcome(ok=False, message=blocked)

    prices_path = session.prices_file()
    run_id, out_dir = _claim_run_dir(session)
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir()
    snapshot = out_dir / "strategy.py"
    snapshot.write_text(source, encoding="utf-8")
    n_jobs = max(1, min(4, os.cpu_count() or 1))
    job = {
        "prices_path": str(prices_path),
        "strategy_path": str(snapshot),
        "out_dir": str(out_dir),
        "model": request.model,
        "params": params,
        "target": request.target,
        "horizon": request.horizon,
        "smooth_halflife": smooth,
        "seed": 0,
        "n_jobs": n_jobs,
        "splits": {
            "train_start": session.splits.train_start,
            "train_end": session.splits.train_end,
            "validation_start": session.splits.validation_start,
            "validation_end": session.splits.validation_end,
        },
        "protected_dirs": [str(p) for p in session.protected_dirs()],
        "private_dirs": [str(p) for p in _private_dirs()],
    }
    job_path = out_dir / "job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    if not request.baseline:
        session.budget.use_run()
    started = time.monotonic()
    try:
        code, stderr_tail = _launch(job_path, cfg.train_timeout_s, n_jobs, tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    duration = round(time.monotonic() - started, 1)

    result: dict[str, Any] = {}
    result_path = out_dir / "result.json"
    if code is None:
        result = {"ok": False, "error": f"training timed out after {cfg.train_timeout_s}s"}
    elif result_path.is_file():
        try:
            loaded = json.loads(result_path.read_text(encoding="utf-8"))
            result = loaded if isinstance(loaded, dict) else {}
        except json.JSONDecodeError:
            result = {}
    if not result:
        message = f"the training process exited with code {code} and no result. {stderr_tail}"
        result = {"ok": False, "error": message.strip()}
    ok = bool(result.get("ok")) and (out_dir / "predictions.parquet").is_file()
    error = None
    if not ok:
        error = str(result.get("error") or "training failed without an error message")
        if result.get("traceback"):
            error += "\n" + str(result["traceback"])
        error = error[:3000]

    train_info = {
        k: v for k, v in result.items() if k not in ("ok", "error", "traceback", "error_type")
    }
    train_info["duration_s"] = duration
    session.log.append(
        "run",
        run_id=run_id,
        status="trained" if ok else "failed",
        strategy_file=strategy_file,
        fingerprint=mark,
        data_tag=data_tag,
        model=request.model,
        params=params,
        target=request.target,
        horizon=request.horizon,
        smooth_halflife=smooth,
        hypothesis=request.hypothesis[:1000],
        baseline=request.baseline,
        error=error,
        train=train_info,
    )
    record = session.log.runs()[run_id]
    if ok:
        return TrainOutcome(ok=True, record=record, message=f"Trained {run_id} in {duration}s.")
    return TrainOutcome(ok=False, record=record, message=f"Run {run_id} failed: {error}")


def load_predictions(session: Session, run_id: str) -> pd.Series:
    """Read a run's validation scores, checking the file is what we expect."""
    path = session.config.runs_dir / run_id / "predictions.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"no predictions stored for {run_id}")
    frame = pd.read_parquet(path)
    if list(frame.columns) != ["date", "ticker", "score"]:
        raise ValueError(f"unexpected prediction columns for {run_id}: {list(frame.columns)}")
    frame["date"] = pd.to_datetime(frame["date"])
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce").astype("float64")
    return frame.set_index(["date", "ticker"])["score"].sort_index()


def evaluate_run(session: Session, run_id: str) -> tuple[RunRecord, bool]:
    """Score a trained run on validation and record it. Returns (record, was_cached).

    Raises RequestError if the run cannot be evaluated.
    """
    runs = session.log.runs()
    record = runs.get(run_id)
    if record is None:
        known = ", ".join(list(runs)[-10:]) or "none yet"
        raise RequestError(f"unknown run_id {run_id!r}. Recent runs: {known}")
    if record.status != "trained":
        raise RequestError(f"{run_id} failed in training, so there is nothing to evaluate")
    if record.evaluated:
        return record, True
    predictions = load_predictions(session, run_id)
    metrics = session.backend.evaluate_validation(predictions)
    session.log.append("eval", run_id=run_id, metrics=metrics)
    return session.log.runs()[run_id], False


def prediction_similarity(session: Session, run_a: str, run_b: str) -> float | None:
    """Mean daily rank correlation between two runs' validation scores.

    Close to 1 means the two are the same bet under different names.
    """
    from .runner import daily_rank_ic

    try:
        value, _ = daily_rank_ic(load_predictions(session, run_a), load_predictions(session, run_b))
    except (OSError, ValueError, KeyError):
        return None
    return value


def ensure_baseline(session: Session) -> RunRecord | None:
    """Train and score 12-1 momentum once, outside the run budget."""
    target = session.config.sandbox_dir / BASELINE_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(BASELINE_SOURCE, encoding="utf-8")
    request = TrainRequest(
        strategy_file=BASELINE_FILE,
        model="signal",
        target="xs_demean",
        horizon=session.config.horizon,
        hypothesis="Baseline: 12-1 momentum, the benchmark to beat.",
        baseline=True,
    )
    outcome = train(session, request, source=BASELINE_SOURCE)
    if not outcome.ok or outcome.record is None:
        return outcome.record
    record, _ = evaluate_run(session, outcome.record.run_id)
    return record


__all__ = [
    "BASELINE_FILE",
    "RequestError",
    "StrategyError",
    "TrainOutcome",
    "TrainRequest",
    "ensure_baseline",
    "evaluate_run",
    "load_predictions",
    "prediction_similarity",
    "resolve_in_sandbox",
    "train",
]

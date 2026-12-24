"""Parent side of a training run: validate, snapshot, launch the runner, record."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from referee.portfolio import check_rules

from .book import (
    MARKET_FILE,
    MARKET_LABEL,
    MARKET_PARAMS,
    MARKET_RULES,
    MARKET_SOURCE,
    is_long_only,
    run_fingerprint,
)
from .config import MAX_HORIZON, TARGET_CHOICES
from .interfaces import BackendError
from .isolated import MODES as ISOLATION_MODES
from .isolated import is_off
from .modelspec import missing_packages, validate_params
from .paired import fresh_returns_path, stored_returns
from .research_log import RunRecord, fingerprint
from .runner import DEV_PREDICTIONS, ID_ORDER, VALIDATION_PREDICTIONS
from .session import Session
from .strategy_check import StrategyError, check_source

# Folder inside a run directory where the validation phase works.
VALIDATION_WORK_DIR = "validation_fit"

MAX_SMOOTH_HALFLIFE = 63.0
# What stands in for target and horizon in the fingerprint of a run that fits
# nothing (the signal model), where neither can change the scores.
UNFITTED_TARGET = "(not fitted)"
UNFITTED_HORIZON = 0
PACKAGE_PARENT = Path(__file__).resolve().parent.parent
# How the training process starts the processes that compute the features
# (``agent/isolated.py``): "fork", "spawn" or "off". Not set, the system
# decides, which is what a run should use. The setting is for finding out
# whether those processes are behind a problem, and "off" gives up a guard.
ISOLATION_ENV_VAR = "QUANT_AGENT_ISOLATION"

# The strategy subprocess gets a minimal environment: no API keys. Every name
# here holds a folder, a search path or a setting of the machine, never a
# secret.
_ENV_ALLOWLIST = (
    "PATH",
    "LANG",
    "LC_ALL",
    "HOME",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    # Where packages installed for one user live (`pip install --user`, and
    # pip's "Defaulting to user installation"). Python works the folder out
    # from PYTHONUSERBASE when it is set, on Windows otherwise from APPDATA,
    # and the Python of the Microsoft Store keeps its packages under
    # LOCALAPPDATA. Without them the child looks in the wrong place and
    # `python -m agent.runner` ends with ModuleNotFoundError for numpy.
    "PYTHONUSERBASE",
    "APPDATA",
    "LOCALAPPDATA",
    # Windows. SYSTEMROOT and WINDIR: without them the system's own libraries
    # are not found (sockets, random numbers, and the DLLs numpy, lightgbm
    # and torch load). USERPROFILE, or HOMEDRIVE with HOMEPATH, is the home
    # folder. COMSPEC and PATHEXT are what Python needs to start a system
    # command, which a library may do while it is imported.
    "SYSTEMROOT",
    "WINDIR",
    "SYSTEMDRIVE",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "COMSPEC",
    "PATHEXT",
    # What the machine is, where a library reads it from the environment:
    # `platform.machine()` on Windows, and numexpr (which pandas uses when it
    # is installed) counts the processors from it and takes one if it is gone.
    "PROCESSOR_ARCHITECTURE",
    "PROCESSOR_ARCHITEW6432",
    "NUMBER_OF_PROCESSORS",
    # Where torch on Windows looks for NVIDIA's libraries next to its own.
    "PROGRAMFILES",
    # A conda Python on Windows finds the DLLs of its packages through PATH
    # only when this says so.
    "CONDA_DLL_SEARCH_MODIFICATION_ENABLE",
    # Set by people whose conda environment has two copies of Intel's OpenMP
    # library (numpy's and torch's, typically): without it the process that
    # loads both stops with "OMP: Error #15". The child loads what the
    # parent loads, so it needs the same permission.
    "KMP_DUPLICATE_LIB_OK",
    # Which graphics cards PyTorch may use, for a custom model that asks for one.
    "CUDA_VISIBLE_DEVICES",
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
    # Trade rules of its own for this run (referee/portfolio.py). None: the
    # session's standard book. The researcher's train_model never sets this;
    # the baseline and a rerun of a run that had rules do.
    trade_rules: dict[str, Any] | None = None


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
    if request.trade_rules is not None:
        try:
            request.trade_rules = check_rules(request.trade_rules)
        except ValueError as exc:
            raise RequestError(str(exc)) from exc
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


def ticker_seed(session: Session, source: str) -> int:
    """Seed for relabelling tickers before strategy code sees them.

    It mixes a secret kept in the harness's state folder with the strategy
    source: the same file always gets the same labels, an edited file gets
    new ones, and the LLM cannot work them out beforehand.
    """
    path = session.config.ticker_salt_path
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(16), encoding="utf-8")
    salt = path.read_text(encoding="utf-8").strip()
    digest = hashlib.sha256(f"{salt}\n{source}".encode()).hexdigest()
    return int(digest[:15], 16)


def isolation_setting() -> str | None:
    """What ``QUANT_AGENT_ISOLATION`` asks for, or None when it is not set.

    Read before a run is counted, so that a misspelt value costs nothing.
    """
    value = os.environ.get(ISOLATION_ENV_VAR, "").strip().lower()
    if not value:
        return None
    if value not in ISOLATION_MODES:
        raise RequestError(
            f"the environment variable {ISOLATION_ENV_VAR} is {value!r}; it must be one of "
            f"{', '.join(ISOLATION_MODES)}, or not set"
        )
    return value


# How long to wait for the pipes of a training process that was killed.
KILLED_WAIT_S = 10.0
_WARNED_NOT_ISOLATED = False


def _warn_if_not_isolated(note: Any) -> None:
    """Tell the person, once, that a guard is not in force on this machine."""
    global _WARNED_NOT_ISOLATED
    if _WARNED_NOT_ISOLATED or not is_off(note):
        return
    _WARNED_NOT_ISOLATED = True
    print(
        "WARNING: the features of a strategy are being computed in one process instead of a "
        f"process of its own for every computation ({note}). The look-ahead checks still run, "
        "but code that keeps a result from one call to the next can get past them. Runs "
        "trained this way are marked in the report and for the auditor. See 'A process for "
        "every computation' in agent/README.md.",
        file=sys.stderr,
        flush=True,
    )


# Training processes in flight, and which of them a stop has ended. A stop
# comes from another thread than the one waiting for the process.
_RUNNING: dict[int, subprocess.Popen] = {}
_CUT_SHORT: set[int] = set()
_RUNNING_LOCK = threading.Lock()
# Set by a stop, so that a run caught between its two phases does not start
# the second one. Cleared when training is wanted again.
_HALTED = threading.Event()

CUT_SHORT = (
    "cut short: the search was stopped while this run was training. Nothing is known to be "
    "wrong with the configuration; train it again to get its result"
)
# How a phase ended, as this side saw it: the keys of a phase's result that
# say a stop ended its process, or that it ran out of time. Only
# ``_run_phase`` sets them. Everything else in a result was written by a
# process that ran strategy code, and an error text there is that code's own
# words (it can raise an error of any name with any message, the text of
# ``CUT_SHORT`` included). So whoever needs to know how a phase ended asks
# ``was_cut_short`` or ``ran_out_of_time``, and never reads it from a text.
CUT_SHORT_KEY = "cut_short"
TIMED_OUT_KEY = "timed_out"
_PARENT_KEYS = (CUT_SHORT_KEY, TIMED_OUT_KEY)
# A result file larger than this was not written by the runner.
MAX_RESULT_BYTES = 20_000_000


def was_cut_short(result: dict[str, Any]) -> bool:
    """Whether a stop ended the process of this phase (``_run_phase`` said so)."""
    return result.get(CUT_SHORT_KEY) is True


def ran_out_of_time(result: dict[str, Any]) -> bool:
    """Whether the process of this phase was ended for taking too long."""
    return result.get(TIMED_OUT_KEY) is True


# Whether training processes are started out of reach of Ctrl+C. Off, a
# training process is in the terminal's group like any other child and dies
# with the harness when the human presses the key, as it always did. A search
# that keeps going switches it on (``shield_from_console``): there Ctrl+C is
# a request, and the harness decides what becomes of the run in progress.
_SHIELDED = False


def shield_from_console(on: bool) -> None:
    """Start training processes where Ctrl+C in the terminal does not reach them, or stop to."""
    global _SHIELDED
    _SHIELDED = bool(on)


def _apart_from_the_console() -> dict[str, Any]:
    """How to start a training process so that Ctrl+C in the terminal does not reach it.

    Ctrl+C goes to every process of the terminal at once, not only to the
    harness. A training process that took it would die half way and leave a
    failed run behind whenever the human pressed the key, also when all they
    asked for was a stop after the run in progress. So the process is put in
    a group of its own, and it is the harness that ends it, when it has to
    (``stop_training``).
    """
    if not _SHIELDED:
        return {}
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _end(process: subprocess.Popen) -> None:
    """Kill a training process, and on POSIX whatever it started."""
    try:
        if os.name == "nt" or os.getpgid(process.pid) != process.pid:
            process.kill()  # it shares the harness's group: only the process itself
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except OSError:
        try:
            process.kill()
        except OSError:
            pass  # already gone


def training_in_flight() -> bool:
    """Whether a training process is running right now."""
    with _RUNNING_LOCK:
        return bool(_RUNNING)


def stop_training() -> int:
    """End the training processes in flight. Returns how many there were.

    Their runs are recorded as failed, with ``CUT_SHORT`` as the reason, by
    the thread that was waiting for them. No training process starts after
    this until ``allow_training`` is called.
    """
    _HALTED.set()
    with _RUNNING_LOCK:
        processes = list(_RUNNING.values())
        _CUT_SHORT.update(process.pid for process in processes)
    for process in processes:
        _end(process)
    return len(processes)


def allow_training() -> None:
    """Let training processes start again after a ``stop_training``."""
    _HALTED.clear()


def _launch(
    job_path: Path, timeout_s: int, n_jobs: int, tmp_dir: Path, seed: int = 0
) -> tuple[int | None, str, bool]:
    """Run the runner. Returns (exit code or None on timeout, tail of stderr, cut short)."""
    if _HALTED.is_set():
        return None, "", True
    process = subprocess.Popen(
        [sys.executable, "-m", "agent.runner", str(job_path)],
        cwd=PACKAGE_PARENT,
        env=_runner_env(n_jobs, tmp_dir),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        **_apart_from_the_console(),
    )
    with _RUNNING_LOCK:
        _RUNNING[process.pid] = process
        halted = _HALTED.is_set()  # a stop that came while the process was starting
        if halted:
            _CUT_SHORT.add(process.pid)
    if halted:
        _end(process)
    try:
        try:
            # The relabelling seed goes in on standard input, not in the job
            # file, which strategy code could reach in its run directory.
            _, stderr = process.communicate(json.dumps({"ticker_seed": seed}), timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _end(process)
            try:
                # Not for ever: whatever the process started may hold its
                # pipes open for a while after it is gone.
                process.communicate(timeout=KILLED_WAIT_S)
            except subprocess.TimeoutExpired:
                pass
            return None, "", False
        except BaseException:
            _end(process)
            process.wait()
            raise
    finally:
        with _RUNNING_LOCK:
            _RUNNING.pop(process.pid, None)
            cut_short = process.pid in _CUT_SHORT
            _CUT_SHORT.discard(process.pid)
    return process.returncode, (stderr or "")[-2000:], cut_short


def _run_phase(job: dict[str, Any], timeout_s: int, seed: int) -> tuple[dict[str, Any], float]:
    """Run one phase of a training run in its own process. Returns (result, seconds).

    The result always has ``ok``; when that is False it has ``error`` too. It
    always has ``CUT_SHORT_KEY`` and ``TIMED_OUT_KEY``, set here from what
    this side saw happen to the process, whatever the result file said.
    """
    out_dir = Path(job["out_dir"])
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir()
    job_path = out_dir / "job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    started = time.monotonic()
    try:
        code, stderr_tail, cut_short = _launch(
            job_path, timeout_s, int(job["n_jobs"]), tmp_dir, seed
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    duration = round(time.monotonic() - started, 1)

    timed_out = code is None and not cut_short
    result: dict[str, Any] = {}
    if cut_short:
        # Whatever it had written is not a result: it was ended from outside.
        result = {"ok": False, "error": CUT_SHORT}
    elif timed_out:
        result = {"ok": False, "error": f"training timed out after {timeout_s}s"}
    else:
        result = _read_result(out_dir / "result.json")
    if not result:
        message = f"the training process exited with code {code} and no result. {stderr_tail}"
        result = {"ok": False, "error": message.strip()}
    # Last, so that nothing the file held under these names survives.
    result[CUT_SHORT_KEY] = cut_short
    result[TIMED_OUT_KEY] = timed_out
    return result, duration


def _read_result(path: Path) -> dict[str, Any]:
    """What the runner wrote as its result, or nothing when that cannot be read. Never raises.

    The folder was writable for strategy code. Should the runner die before
    it writes its result, whatever that code left under the name is what is
    found here: a link, a file too large to hold, bytes that are not text, or
    brackets nested too deep to parse. None of it may stop the caller with an
    error, which after the validation phase would be a message from that
    phase to the researcher.
    """
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_RESULT_BYTES:
            return {}
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError, MemoryError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    for key in _PARENT_KEYS:
        loaded.pop(key, None)
    return loaded


# What is kept, for the human, from the phase that scores validation.
_VALIDATION_FIT_KEYS = (
    "n_train_rows",
    "n_train_days",
    "lookahead_check",
    "isolation",
    "n_pred_rows",
    "pred_days",
    "validation_days",
    "pred_coverage",
    "periods",
)


def _validation_phase(
    dev_job: dict[str, Any], source: str, timeout_s: int, seed: int
) -> dict[str, Any]:
    """Fit again for each validation period and store the scores. Never raises.

    Runs in a folder of its own inside the run directory, which is the only
    place its strategy code may write: the dev scores and the dev result next
    door are out of its reach. It gets a fresh copy of the strategy source,
    and anything the dev phase left where the validation scores go is removed
    first, since the dev phase's strategy code could write in the run
    directory. On success the scores are moved up beside the dev scores. On
    failure there are none, the run cannot be shortlisted, and the report
    says why. The return value is for the log and the report; the researcher
    is never shown it. ``CUT_SHORT_KEY`` is in it, and true, only when this
    side saw a stop end the phase: ``train`` goes by that key alone.
    """
    run_dir = Path(dev_job["out_dir"])
    work = run_dir / VALIDATION_WORK_DIR
    final = run_dir / VALIDATION_PREDICTIONS
    result: dict[str, Any] = {}
    try:
        shutil.rmtree(work, ignore_errors=True)
        final.unlink(missing_ok=True)
        work.mkdir()
        snapshot = work / "strategy.py"
        snapshot.write_text(source, encoding="utf-8")
        job = {
            **dev_job,
            "phase": "validation",
            "out_dir": str(work),
            "strategy_path": str(snapshot),
        }
        result, duration = _run_phase(job, timeout_s, seed)
        (run_dir / "validation_result.json").write_text(json.dumps(result), encoding="utf-8")
        scores = work / VALIDATION_PREDICTIONS
        if result.get("ok") and scores.is_file() and not scores.is_symlink():
            scores.replace(final)
            summary: dict[str, Any] = {"ok": True}
            summary.update({k: result[k] for k in _VALIDATION_FIT_KEYS if k in result})
        else:
            error = str(result.get("error") or "no validation scores were produced")
            summary = {"ok": False, "error": error[:1000]}
        summary["duration_s"] = duration
        # What goes into the log has to be writable there. If it is not, the
        # log would refuse the whole run after its dev phase was done.
        json.dumps({"run": {"train": {"validation_fit": summary}}}, default=str)
    except Exception as exc:
        # Not only a failed file operation: anything that went wrong here
        # went wrong after strategy code had seen validation prices, and an
        # error that left this function would be shown to the researcher in
        # place of "Trained".
        summary = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:1000]}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    # Set from what ``_run_phase`` saw happen to the process. No other key of
    # the summary can have these names: the ones copied above are a fixed list.
    for key in _PARENT_KEYS:
        if result.get(key) is True:
            summary[key] = True
    return summary


def dev_job(
    session: Session,
    *,
    prices_path: Path,
    strategy_path: Path,
    out_dir: Path,
    model: str,
    params: dict[str, Any],
    target: str,
    horizon: int,
    smooth_halflife: float,
    isolation: str | None = None,
    id_order: str | None = None,
) -> dict[str, Any]:
    """The job file of the dev phase of a training run: what the runner is told.

    One place says what a training process gets, so that whatever trains a
    configuration again (the ablation report, ``agent/ablation.py``) trains
    it the way ``train`` did: the same periods, the same seed, the same places
    out of reach. ``isolation`` is what ``isolation_setting()`` returned, read
    by the caller before anything is counted.
    ``id_order`` is how the hidden ticker ids are dealt out: a run trained
    before ids were keyed is fitted again with the order it had
    (``train["id_order"]`` of its record), or its rows would be in another
    order and a model that depends on row order would not come out the same.
    """
    job: dict[str, Any] = {
        "phase": "dev",
        "prices_path": str(prices_path),
        "strategy_path": str(strategy_path),
        "out_dir": str(out_dir),
        "model": model,
        "params": params,
        "target": target,
        "horizon": horizon,
        "smooth_halflife": smooth_halflife,
        "seed": 0,
        "id_order": id_order or ID_ORDER,
        "n_jobs": max(1, min(4, os.cpu_count() or 1)),
        "splits": {
            "train_start": session.splits.train_start,
            "fit_end": session.splits.fit_end,
            "dev_start": session.splits.dev_start,
            "train_end": session.splits.train_end,
            "validation_start": session.splits.validation_start,
            "validation_end": session.splits.validation_end,
        },
        # The periods each phase walks through. A model is fitted for every
        # one of them, on what came before it.
        "periods": {
            "dev": [period._asdict() for period in session.dev_periods()],
            "validation": [period._asdict() for period in session.validation_periods()],
        },
        "protected_dirs": [str(p) for p in session.protected_dirs()],
        "private_dirs": [str(p) for p in _private_dirs()],
    }
    if isolation:
        job["isolation"] = isolation
    return job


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
    isolation = isolation_setting()
    for package, how in missing_packages(source).items():
        raise RequestError(
            f"this strategy imports {package}, which is not installed on this machine "
            f"({how}). Nobody can install it while you work, so write the model with numpy, "
            "scipy, sklearn or lightgbm instead."
        )

    smooth = float(request.smooth_halflife)
    data_tag = session.data_tag()
    # The signal model is not fitted, so the label settings cannot change its
    # scores. They are left out of its identity: asking for the same signal
    # with another target or horizon is a repeat, not a new configuration.
    # Counted as new, it would cost a run and add a copy to the dev ranking.
    fitted = request.model != "signal"
    mark = fingerprint(
        source,
        request.model,
        params,
        request.target if fitted else UNFITTED_TARGET,
        request.horizon if fitted else UNFITTED_HORIZON,
        smooth,
        data_tag,
    )
    scores_mark = mark
    mark = run_fingerprint(cfg.book, scores_mark, request.trade_rules)
    previous = session.log.find_fingerprint(mark)
    if previous is not None:
        same_labels = (previous.target, previous.horizon) == (request.target, request.horizon)
        why = (
            ""
            if same_labels
            else " The signal model is not fitted, so target and horizon do not change its scores."
        )
        return TrainOutcome(
            ok=True,
            reused=True,
            record=previous,
            message=(
                f"This exact configuration was already trained as {previous.run_id}; "
                f"no budget used.{why} Change the code or the settings to run something new."
            ),
        )

    if not request.baseline:
        blocked = session.budget.training_blocked_reason()
        if blocked:
            return TrainOutcome(ok=False, message=blocked)

    prices_path = session.prices_file()
    run_id, out_dir = _claim_run_dir(session)
    snapshot = out_dir / "strategy.py"
    snapshot.write_text(source, encoding="utf-8")
    job = dev_job(
        session,
        prices_path=prices_path,
        strategy_path=snapshot,
        out_dir=out_dir,
        model=request.model,
        params=params,
        target=request.target,
        horizon=request.horizon,
        smooth_halflife=smooth,
        isolation=isolation,
    )
    seed = ticker_seed(session, source)

    if not request.baseline:
        session.budget.use_run()
    # Phase one: scored on dev, period by period. This is the run as far as
    # the researcher is concerned.
    result, duration = _run_phase(job, cfg.train_timeout_s, seed)
    ok = bool(result.get("ok")) and (out_dir / DEV_PREDICTIONS).is_file()
    # The run directory was writable for the strategy code. Put the snapshot
    # back, so that what is kept there is the code that was run.
    snapshot.write_text(source, encoding="utf-8")
    error = None
    if not ok:
        error = str(result.get("error") or "training failed without an error message")
        if result.get("traceback"):
            error += "\n" + str(result["traceback"])
        error = error[:3000]

    left_out = ("ok", "error", "traceback", "error_type", *_PARENT_KEYS)
    train_info = {k: v for k, v in result.items() if k not in left_out}
    train_info["duration_s"] = duration
    _warn_if_not_isolated(train_info.get("isolation"))
    # How the hidden ids were dealt out, for whoever fits this run again.
    train_info["id_order"] = ID_ORDER
    if ok:
        # Phase two: the same on validation, period by period, in a process
        # and a folder of its own. Whatever happens there is kept for
        # the shortlist and the human's report. It is not part of the outcome
        # returned below, which the researcher reads.
        train_info["validation_fit"] = _validation_phase(job, source, cfg.train_timeout_s, seed)
        if was_cut_short(train_info["validation_fit"]):
            # A stop ended the second phase. Kept as trained, the run could
            # never be shortlisted (it has no validation scores) and never be
            # trained again (it would be answered from the log as a repeat).
            # So the whole run counts as cut short. This is decided by what
            # the harness did, never by the phase's error text: that text is
            # the strategy code's, and a run that failed or passed according
            # to it would tell the researcher something about validation.
            ok, error = False, CUT_SHORT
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
        trade_rules=request.trade_rules,
        scores_fingerprint=scores_mark if request.trade_rules is not None else None,
    )
    record = session.log.runs()[run_id]
    if ok:
        return TrainOutcome(ok=True, record=record, message=f"Trained {run_id} in {duration}s.")
    return TrainOutcome(ok=False, record=record, message=f"Run {run_id} failed: {error}")


_PREDICTION_FILES = {"dev": DEV_PREDICTIONS, "validation": VALIDATION_PREDICTIONS}


def load_predictions(session: Session, run_id: str, split: str = "dev") -> pd.Series:
    """Read a run's scores for dev or validation, checking the file is what we expect."""
    path = session.config.runs_dir / run_id / _PREDICTION_FILES[split]
    if not path.is_file():
        raise FileNotFoundError(f"no {split} predictions stored for {run_id}")
    frame = pd.read_parquet(path)
    if list(frame.columns) != ["date", "ticker", "score"]:
        raise ValueError(f"unexpected prediction columns for {run_id}: {list(frame.columns)}")
    frame["date"] = pd.to_datetime(frame["date"])
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce").astype("float64")
    return frame.set_index(["date", "ticker"])["score"].sort_index()


def _trained_run(session: Session, run_id: str) -> RunRecord:
    runs = session.log.runs()
    record = runs.get(run_id)
    if record is None:
        known = ", ".join(list(runs)[-10:]) or "none yet"
        raise RequestError(f"unknown run_id {run_id!r}. Recent runs: {known}")
    if record.status != "trained":
        raise RequestError(f"{run_id} failed in training, so there is nothing to evaluate")
    return record


def evaluate_run(session: Session, run_id: str) -> tuple[RunRecord, bool]:
    """Score a trained run on dev and record it. Returns (record, was_cached).

    This is all the researcher's evaluate tool can reach.
    Raises RequestError if the run cannot be evaluated.
    """
    record = _trained_run(session, run_id)
    if record.data_tag != session.data_tag():
        # A workspace can hold runs of other prices, other columns or the other
        # kind of book. Scored or shown here, such a run would stand next to
        # this session's baseline and be described by this session's rules.
        raise RequestError(
            f"{run_id} was made on other data than this session's, or as the other kind of "
            "book, so it cannot be scored or compared here. Train it again in this session."
        )
    if record.evaluated:
        _restore_dev_returns(session, record)
        return record, True
    # The referee also saves the daily returns, for the paired test against
    # the baseline (see agent/paired.py).
    metrics = session.backend.evaluate(
        load_predictions(session, run_id, "dev"),
        "dev",
        returns_path=fresh_returns_path(session.config, run_id, "dev"),
        start=session.dev_start(),
        rules=session.rules_for(record.trade_rules),
    )
    session.log.append("eval", run_id=run_id, split="dev", metrics=metrics)
    return session.log.runs()[run_id], False


def _restore_dev_returns(session: Session, record: RunRecord) -> None:
    """Save the daily dev returns of a run that was scored before they were kept.

    Without the baseline's, no run in the workspace could be tested against
    it. Scoring the same stored scores on dev again tells nobody anything
    new, and nothing is logged; a file that does not reproduce the logged
    result is ignored by ``stored_returns`` anyway. Dev only: validation is
    never scored twice, so its returns cannot be brought back this way.
    """
    if not record.valid or stored_returns(session, record, "dev") is not None:
        return
    try:
        session.backend.evaluate(
            load_predictions(session, record.run_id, "dev"),
            "dev",
            returns_path=fresh_returns_path(session.config, record.run_id, "dev"),
            start=session.dev_start(),
            rules=session.rules_for(record.trade_rules),
        )
    except (BackendError, ValueError, KeyError, OSError, RuntimeError):
        pass  # the result on record stands; only the paired test goes without


def validate_run(session: Session, run_id: str) -> tuple[RunRecord, bool]:
    """Score a trained run on validation and record it. Returns (record, was_cached).

    Only the harness calls this, for the shortlist, when a session ends (see
    ``agent.shortlist``). Every call is a look at validation, so a run is
    never scored there twice.
    """
    record = _trained_run(session, run_id)
    if record.validated:
        return record, True
    predictions = load_predictions(session, run_id, "validation")
    metrics = session.backend.evaluate(
        predictions,
        "validation",
        returns_path=fresh_returns_path(session.config, run_id, "validation"),
        rules=session.rules_for(record.trade_rules),
    )
    session.log.append("eval", run_id=run_id, split="validation", metrics=metrics)
    return session.log.runs()[run_id], False


def prediction_similarity(session: Session, run_a: str, run_b: str) -> float | None:
    """Mean daily rank correlation between two runs' dev scores.

    Close to 1 means the two are the same bet under different names.
    """
    from . import similarity

    runs_dir = session.config.runs_dir
    try:
        value, _ = similarity.between_files(
            runs_dir / run_a / _PREDICTION_FILES["dev"], runs_dir / run_b / _PREDICTION_FILES["dev"]
        )
    except (OSError, ValueError, KeyError):
        return None
    return value


def ensure_baseline(session: Session) -> RunRecord | None:
    """Train the session's baseline once, outside the run budget, and score it on dev.

    In a buy-only session the baseline is the market: every stock on the list
    held in equal amounts (see agent/book.py). In a long-short session it is
    12-1 momentum. The momentum file is written to the sandbox either way: it
    is the example the researcher starts from.
    """
    target = session.config.sandbox_dir / BASELINE_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(BASELINE_SOURCE, encoding="utf-8")
    if is_long_only(session.config.book):
        (session.config.sandbox_dir / MARKET_FILE).write_text(MARKET_SOURCE, encoding="utf-8")
        source = MARKET_SOURCE
        request = TrainRequest(
            strategy_file=MARKET_FILE,
            model="signal",
            params=dict(MARKET_PARAMS),
            target="xs_demean",
            horizon=session.config.horizon,
            hypothesis=f"Baseline: {MARKET_LABEL}. The benchmark to beat.",
            baseline=True,
            trade_rules=dict(MARKET_RULES),
        )
    else:
        source = BASELINE_SOURCE
        request = TrainRequest(
            strategy_file=BASELINE_FILE,
            model="signal",
            target="xs_demean",
            horizon=session.config.horizon,
            hypothesis="Baseline: 12-1 momentum, the benchmark to beat.",
            baseline=True,
        )
    outcome = train(session, request, source=source)
    if not outcome.ok or outcome.record is None:
        return outcome.record
    record, _ = evaluate_run(session, outcome.record.run_id)
    return record


__all__ = [
    "BASELINE_FILE",
    "CUT_SHORT",
    "CUT_SHORT_KEY",
    "TIMED_OUT_KEY",
    "RequestError",
    "StrategyError",
    "TrainOutcome",
    "TrainRequest",
    "allow_training",
    "dev_job",
    "ensure_baseline",
    "evaluate_run",
    "load_predictions",
    "prediction_similarity",
    "ran_out_of_time",
    "resolve_in_sandbox",
    "shield_from_console",
    "stop_training",
    "train",
    "training_in_flight",
    "validate_run",
    "was_cut_short",
]

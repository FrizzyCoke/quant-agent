"""Each computation of a strategy's features in a process of its own.

A training run computes the features of one strategy file many times: on the
full price panel, on the panel cut at several dates, and on the panel with
every ticker's price level restated. The checks in ``agent/runner.py`` compare
those computations, and they mean something only if one computation cannot
tell another what it answered.

Executing the strategy file afresh for each computation does not ensure that.
The file's own names are gone, but code can leave things on an object of a
library, where they stay for as long as the process lives::

    def build_features(prices):
        if hasattr(pd.DataFrame, "earlier"):
            return pd.DataFrame.earlier.reindex(prices.index)   # the first answer again
        pd.DataFrame.earlier = features_that_look_ahead(prices)
        return pd.DataFrame.earlier

In one process that passes every replay, since every replay is handed the
answer it is compared with. No list of forbidden names closes this: a library
has countless places that keep state. A process that ends after one
computation takes all of that with it, so that is what happens here:

* Each computation is done by a worker process that is started before any
  strategy code has run anywhere, does one computation, sends the numbers
  back and ends.
* Each worker may write in one folder only, which is its own, is empty when
  it starts and is removed when it has answered. So a computation can leave
  the next one nothing in memory and nothing on disk. (That a worker cannot
  write elsewhere is the sandbox's doing, see ``runner.SandboxGuard``, and
  is as strong as the sandbox is.)
* The process that asked (the runner, which goes on to fit and score) never
  executes ``build_features`` itself, so nothing a computation saw is left
  in it either. A model written by the researcher is therefore fitted and
  asked for scores in a process whose memory holds no prices that strategy
  code has touched.
* The numbers come back as plain bytes with a small JSON header. Nothing a
  worker sends is unpickled.

How a worker is started depends on the system, and nothing else does:

* ``fork`` (Linux): the runner forks. The worker has the price panel in its
  memory already and costs next to nothing. It has the rest of the runner's
  memory too, which a spawned worker has not.
* ``spawn`` (Windows, macOS): the runner starts ``python -m agent.isolated``,
  which reads the panel from a file the runner wrote for the purpose. The
  file is closed to strategy code (``SandboxGuard(sealed=...)``). Starting
  Python and loading the libraries costs a few seconds per worker, so the
  worker that will be asked next is told to load them while the one before
  it computes.

If the workers cannot be started at all, the runner falls back to computing
in its own process, as it did before, and says so in its result
(``isolation``), where the researcher, the auditor and the report show it. A
worker that starts and then fails is an error of the run like any other.

A worker's standard error goes to a file of its own, not to the runner's:
a worker that held the runner's would keep whoever waits for the runner
waiting after the runner was killed. The file lies in the folder that is
closed to strategy code, and by the time a worker is asked the runner's own
sandbox is on and refuses that folder to the runner as well. So the runner
opens each file for reading when it starts the worker, and reads the worker's
last words through that when the worker has gone without an answer.

On Linux a forked worker is killed by the kernel when the runner dies.
Elsewhere a worker ends itself when the runner's end of its pipe closes,
which it notices between two steps of Python, so a worker inside one long
call of compiled code outlives a killed runner until that call returns.

This module imports nothing heavy at the top: a spawned worker waits for its
turn as a bare interpreter and loads pandas only when it is told to get ready.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

PACKAGE_PARENT = Path(__file__).resolve().parent.parent
MODES = ("fork", "spawn", "off")
# What a spawned worker says first, and the bytes it sends along: every value
# a byte can take, so that a pipe that is not binary (one that rewrites line
# ends, or stops at an end-of-file character) is found out before any number
# crosses it.
PROTOCOL = 1
PROBE = bytes(range(256))
# How long the first spawned worker may take to say hello before the runner
# gives up on separate processes, and how long a worker that has answered may
# take to end before it is killed.
HELLO_TIMEOUT_S = 120.0
EXIT_TIMEOUT_S = 10.0
# How long a worker that went without an answer is waited for before it is
# killed, and how much of what it wrote to standard error is passed on.
GONE_TIMEOUT_S = 2.0
LAST_WORDS_BYTES = 600
# How often a worker on Windows looks whether the runner is still there.
HANG_UP_LOOK_S = 0.2
PANEL_FILE = "panel.parquet"
# What a run's result says under ``isolation``. The text is kept to what
# happened. What it means for the checks is said to the auditor and in the
# report, and not to the researcher, who has no use for knowing how a guard
# that is off could be got round.
ON = "each computation of the features in a process of its own ({mode})"
OFF = "off"


def is_off(note: Any) -> bool:
    """Whether a run's ``isolation`` note says its features were computed in one process."""
    return isinstance(note, str) and note.startswith(OFF)


class Unavailable(Exception):
    """Worker processes could not be started here. The runner computes in its own process."""


class BuildFailed(Exception):
    """``build_features`` raised in its worker. Carries what the run's result reports."""

    def __init__(self, error_type: str, error: str, tail: str) -> None:
        super().__init__(error)
        self.error_type = error_type
        self.error = error
        self.tail = tail


def default_mode() -> str:
    """How workers are started on this system."""
    return "fork" if sys.platform.startswith("linux") and hasattr(os, "fork") else "spawn"


def spec_key(spec: dict[str, Any]) -> str:
    return json.dumps(spec, sort_keys=True)


# --- the side that asks ---------------------------------------------------------------
class _Worker:
    """One started worker: where to write its request, where to read its answer."""

    def __init__(
        self,
        send: Any,
        recv: Any,
        pid: int | None,
        process: Any,
        scratch: Path,
        errors: Path,
        errors_read: Any = None,
    ) -> None:
        self.send = send
        self.recv = recv
        self.pid = pid  # forked
        self.process = process  # spawned
        self.scratch = scratch  # the one folder it may write in
        self.errors = errors  # where its standard error goes
        # That file, opened for reading when the worker was started. Later
        # the runner's sandbox refuses to open it.
        self.errors_read = errors_read
        self.last_words = ""  # the end of that file, read when the worker is collected
        # A forked worker was born knowing the setup and has nothing to prove.
        self.introduced = process is None  # it has been sent the setup
        self.greeted = process is None  # its hello was read and made sense
        self.warming: threading.Thread | None = None  # telling it to get ready
        self.reading = False  # a thread is still waiting for its hello
        self.exit_code: int | None = None

    def hang_up(self) -> None:
        # Closing a pipe that another thread is writing to or reading from
        # would wait for that thread, so the pipes of a worker that never
        # said hello are left to the thread that is stuck on them. The worker
        # itself has been killed by then.
        for stream in () if self.reading else (self.send, self.recv):
            try:
                stream.close()
            except OSError:
                pass

    def end(self, wait_s: float = EXIT_TIMEOUT_S) -> int | None:
        """Close the pipes, which tells an idle worker to go, and collect the process.

        What the worker wrote last to standard error is kept in
        ``last_words``. It is read here, when the process has ended and has
        written all it will, and the file is closed here, so that the folder
        it lies in can be removed (Windows removes no file that is open).
        """
        self.hang_up()
        if self.exit_code is None:
            self.exit_code = self._collect(wait_s)
        if self.errors_read is not None:
            self.last_words = _tail_of(self.errors_read)
            try:
                self.errors_read.close()
            except OSError:
                pass
            self.errors_read = None
        return self.exit_code

    def _collect(self, wait_s: float) -> int:
        """Wait for the process to end, kill it if it does not, and return its exit code."""
        if self.process is not None:
            try:
                return self.process.wait(timeout=wait_s)
            except subprocess.TimeoutExpired:
                self.process.kill()
                return self.process.wait()
        assert self.pid is not None
        waited = 0.0
        while True:
            try:
                done, status = os.waitpid(self.pid, os.WNOHANG)
            except ChildProcessError:
                return 0
            if done:
                return os.waitstatus_to_exitcode(status)
            if waited >= wait_s:
                try:
                    os.kill(self.pid, signal.SIGKILL)
                except OSError:
                    pass
                _, status = os.waitpid(self.pid, 0)
                return os.waitstatus_to_exitcode(status)
            threading.Event().wait(0.02)
            waited += 0.02


class Isolated:
    """Answers for the features of a panel from worker processes, one per computation.

    ``specs`` lists every computation that will be asked for (see
    ``runner.panel_for``). All workers are started here, before the caller
    lets any strategy code run, and each is used once. The three methods are
    those of ``runner.InProcess``.
    """

    def __init__(
        self,
        prices: Any,
        source: str,
        specs: list[dict[str, Any]],
        *,
        mode: str,
        out_dir: Path,
        protected: list[str],
        private: list[str],
        n_jobs: int = 1,
        runner: Any = None,
    ) -> None:
        if mode not in ("fork", "spawn"):
            raise ValueError(f"mode must be 'fork' or 'spawn', got {mode!r}")
        # The runner's functions. They are handed in because the runner is
        # started as a script (``python -m agent.runner``): importing
        # ``agent.runner`` from here would load a second copy of it.
        self._runner = runner if runner is not None else _runner_module()
        self.prices = prices
        self.mode = mode
        self.isolation = ON.format(mode=mode)
        self.sealed: list[Path] = []
        self._dir: Path | None = None
        self._workers: dict[str, _Worker] = {}
        self._order: list[str] = []
        self._scratch: list[Path] = []
        self._parent_fds: list[int] = []
        self._setup: dict[str, Any] = {
            "source": source,
            "out_dir": str(out_dir),
            "protected": [str(p) for p in protected],
            "private": [str(p) for p in private],
            "sealed": [],
            "n_jobs": int(n_jobs),
        }
        try:
            base = self._make_folders(Path(out_dir))
            for number, spec in enumerate(specs):
                key = spec_key(spec)
                if key in self._workers:
                    continue
                scratch = Path(tempfile.mkdtemp(prefix="build-", dir=base))
                self._scratch.append(scratch)
                assert self._dir is not None
                errors = self._dir / f"worker-{number}.err"
                # Made and opened for reading now. When the worker is asked,
                # the runner's sandbox has closed this folder.
                errors.touch(mode=0o600)
                errors_read = open(errors, "rb")  # closed by the worker object, in end()
                try:
                    start = self._fork if mode == "fork" else self._spawn
                    worker = start(scratch, errors, errors_read)
                except BaseException:
                    errors_read.close()
                    raise
                self._workers[key] = worker
                self._order.append(key)
                if number == 0 and not worker.greeted:
                    self._introduce(worker, HELLO_TIMEOUT_S)
        except Unavailable:
            self.close()
            raise
        except OSError as exc:
            self.close()
            raise Unavailable(f"{type(exc).__name__}: {exc}") from exc

    # -- starting workers --
    def _make_folders(self, out_dir: Path) -> Path:
        """Make the folder closed to strategy code; return where the workers' own go.

        The closed folder holds what the workers write to standard error and,
        for spawned workers, the panel as a file.
        """
        base = Path(tempfile.gettempdir())
        try:
            inside = out_dir.resolve() in [base.resolve(), *base.resolve().parents]
        except OSError:
            inside = False
        base = base if inside else out_dir
        self._dir = Path(tempfile.mkdtemp(prefix="workers-", dir=base))
        self.sealed = [self._dir]
        self._setup["sealed"] = [str(self._dir)]
        if self.mode == "spawn":
            self._setup["panel"] = str(self._dir / PANEL_FILE)
            self.prices.to_parquet(self._dir / PANEL_FILE, compression=None)
        return base

    def _fork(self, scratch: Path, errors: Path, errors_read: Any) -> _Worker:
        # The worker is born with the runner's open files. It has no use for
        # the runner's view of what the workers wrote, its own included.
        self._parent_fds.append(errors_read.fileno())
        request_read, request_write = os.pipe()
        answer_read, answer_write = os.pipe()
        runner_pid = os.getpid()
        pid = os.fork()
        if pid == 0:
            # The worker. Whatever happens it ends here, by os._exit: it must
            # not run the runner's own clean-up or go on with the runner's work.
            code = 1
            try:
                _die_with_parent(runner_pid)
                _errors_to(errors)
                os.close(request_write)
                os.close(answer_read)
                # The runner's ends of the pipes to the workers started before
                # this one. Left open, those workers would never see that the
                # runner has gone.
                for fd in self._parent_fds:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                requests, out = os.fdopen(request_read, "rb"), os.fdopen(answer_write, "wb")
                setup = {**self._setup, "scratch": str(scratch)}
                code = _on_a_stack_of_its_own(
                    serve, requests, out, lambda: self.prices, setup, self._runner
                )
            except BaseException:
                traceback.print_exc()
            finally:
                os._exit(code)
        os.close(request_read)
        os.close(answer_write)
        self._parent_fds += [request_write, answer_read]
        return _Worker(
            os.fdopen(request_write, "wb"),
            os.fdopen(answer_read, "rb"),
            pid,
            None,
            scratch,
            errors,
            errors_read,
        )

    def _spawn(self, scratch: Path, errors: Path, errors_read: Any) -> _Worker:
        # Nothing is written to it here. A process that never reads would
        # hold up a write as soon as the text no longer fits the pipe, so the
        # first words go out where a wait can be given up (``_introduce``).
        with open(errors, "wb") as stderr:
            process = subprocess.Popen(
                [sys.executable, "-m", "agent.isolated"],
                cwd=PACKAGE_PARENT,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr,
            )
        return _Worker(process.stdin, process.stdout, None, process, scratch, errors, errors_read)

    def _send_setup(self, worker: _Worker) -> None:
        worker.introduced = True
        setup = {**self._setup, "scratch": str(worker.scratch)}
        worker.send.write(json.dumps(setup).encode() + b"\n")
        worker.send.flush()

    def _introduce(self, worker: _Worker, timeout_s: float) -> None:
        """Send the first spawned worker its setup and read its hello, or give up in time.

        This is where it shows whether separate processes work here at all.
        """
        got: list[Any] = []

        def talk() -> None:
            try:
                self._send_setup(worker)
                got.append(self._read_hello(worker))
            except (OSError, ValueError) as exc:
                got.append(f"{type(exc).__name__}: {exc}")

        talker = threading.Thread(target=talk, daemon=True)
        talker.start()
        talker.join(timeout_s)
        worker.reading = not got
        if not got:
            if worker.process is not None:
                worker.process.kill()
            got.append(f"no answer within {timeout_s:g} s")
        if got[0]:
            # What it said as it went is the reason (a library that does not
            # load, an interpreter that is not one). No strategy code has run
            # anywhere yet, so these are the words of Python and of the
            # libraries only.
            worker.end(wait_s=GONE_TIMEOUT_S)
            # On one line: this text becomes the run's note on how it was checked.
            words = " ".join(worker.last_words.split())
            raise Unavailable(f"a worker process could not be talked to: {got[0]}{words}")
        worker.greeted = True

    @staticmethod
    def _read_hello(worker: _Worker) -> str | None:
        """Read a spawned worker's hello. Returns what is wrong with it, or None.

        The hello is followed by every value a byte can take, which shows
        whether the pipe carries bytes unchanged.
        """
        line = worker.recv.readline()
        probe = worker.recv.read(len(PROBE)) if line else b""
        try:
            hello = json.loads(line) if line else None
        except json.JSONDecodeError:
            hello = None
        if not isinstance(hello, dict) or hello.get("hello") != PROTOCOL:
            return "it ended without saying hello" if not line else "its hello made no sense"
        if probe != PROBE:
            return "the pipe to it does not carry bytes unchanged"
        return None

    def _warm_next(self) -> None:
        """Tell the spawned worker that will be asked next to load its libraries.

        It does so while the worker before it computes, so that most of what
        a fresh Python costs is not waited for.
        """
        if self.mode != "spawn":
            return
        for key in self._order:
            worker = self._workers.get(key)
            if worker is None:
                continue
            if worker.warming is None:

                def tell(worker: _Worker = worker) -> None:
                    try:
                        if not worker.introduced:
                            self._send_setup(worker)
                        worker.send.write(json.dumps({"kind": "warm"}).encode() + b"\n")
                        worker.send.flush()
                    except (OSError, ValueError):
                        pass  # it is gone: the missing answer will say so when it is asked

                worker.warming = threading.Thread(target=tell, daemon=True)
                worker.warming.start()
            return

    # -- asking --
    def full(self) -> Any:
        return self._ask({"kind": "full"})

    def cut(self, date: Any) -> Any:
        import pandas as pd

        return self._ask({"kind": "cut", "date": pd.Timestamp(date).isoformat()})

    def restated(self, seed: int, exact: bool = True) -> Any:
        return self._ask({"kind": "restate", "seed": int(seed), "exact": bool(exact)})

    def _ask(self, spec: dict[str, Any]) -> Any:
        worker = self._workers.pop(spec_key(spec), None)
        if worker is None:
            raise RuntimeError(f"no worker was started for {spec}: each is used once")
        try:
            if worker.warming is not None:
                worker.warming.join()
            try:
                if not worker.introduced:
                    self._send_setup(worker)
                worker.send.write(json.dumps(spec).encode() + b"\n")
                worker.send.flush()
            except (OSError, ValueError):
                pass  # it is gone already: the missing answer says so below
            self._warm_next()
            if not worker.greeted:
                problem = self._read_hello(worker)
                if problem:
                    worker.end(wait_s=GONE_TIMEOUT_S)
                    raise RuntimeError(
                        f"a worker process could not be talked to: {problem}{worker.last_words}"
                    )
                worker.greeted = True
            return self._answer(worker, self._runner.panel_index(self.prices, spec))
        finally:
            worker.end()
            remove_tree(worker.scratch)

    def _answer(self, worker: _Worker, index: Any) -> Any:
        import numpy as np
        import pandas as pd

        runner = self._runner
        line = worker.recv.readline()
        if not line:
            raise RuntimeError(self._gone(worker))
        header = json.loads(line)
        if not header.get("ok"):
            if header.get("rejected"):
                raise runner.StrategyError(str(header.get("error")))
            raise BuildFailed(
                str(header.get("error_type") or "Exception"),
                str(header.get("error") or "build_features failed"),
                str(header.get("traceback") or ""),
            )
        columns, rows = header.get("columns"), header.get("rows")
        if (
            not isinstance(columns, list)
            or not all(isinstance(name, str) for name in columns)
            or not 1 <= len(columns) <= runner.MAX_FEATURES
            or len(set(columns)) != len(columns)
            or rows != len(index)
        ):
            raise RuntimeError(
                "the process that builds the features sent a table of the wrong shape"
            )
        # Column after column into one table, which pandas takes as it is.
        values = np.empty((rows, len(columns)), dtype="float64", order="F")
        for position in range(len(columns)):
            target = memoryview(values[:, position]).cast("B")
            filled = 0
            while filled < len(target):
                count = worker.recv.readinto(target[filled:])
                if not count:
                    raise RuntimeError(self._gone(worker))
                filled += count
        values[np.isinf(values)] = np.nan
        return pd.DataFrame(values, index=index, columns=columns, copy=False)

    @staticmethod
    def _gone(worker: _Worker) -> str:
        code = worker.end(wait_s=GONE_TIMEOUT_S)
        hint = " (killed, which is what running out of memory looks like)" if code == -9 else ""
        return (
            f"the process that builds the features ended without an answer (exit code {code})"
            f"{hint}{worker.last_words}"
        )

    def close(self) -> None:
        """End the workers that were not used and remove every folder made here."""
        workers, self._workers = list(self._workers.values()), {}
        for worker in workers:
            worker.hang_up()  # the signal to go; do not wait for each in turn
        deadline = time.monotonic() + EXIT_TIMEOUT_S
        for worker in workers:
            worker.end(wait_s=max(0.0, deadline - time.monotonic()))
        scratch, self._scratch = self._scratch, []
        for folder in scratch:
            remove_tree(folder)
        if self._dir is not None:
            remove_tree(self._dir)
            self._dir = None


def remove_tree(folder: Path) -> None:
    """Remove a folder and what is in it, naming every file by its full path.

    ``shutil.rmtree`` names files relative to an open folder where it can,
    and the runner's sandbox, which sees only the name, takes such a name for
    a file in the current folder and refuses. Whatever cannot be removed is
    left: the training run removes its temp folder as a whole afterwards.
    """
    for root, folders, files in os.walk(folder, topdown=False):
        for name in files:
            try:
                os.remove(os.path.join(root, name))
            except OSError:
                pass
        for name in folders:
            path = os.path.join(root, name)
            try:
                os.remove(path) if os.path.islink(path) else os.rmdir(path)
            except OSError:
                pass
    try:
        os.rmdir(folder)
    except OSError:
        pass


def _tail_of(errors_read: Any, limit: int = LAST_WORDS_BYTES) -> str:
    """The end of what a worker wrote to standard error, for an error message.

    ``errors_read`` is the worker's file as the runner opened it when it
    started the worker. Reading from an open file asks the sandbox nothing;
    opening the file by its name now would be refused.
    """
    try:
        size = errors_read.seek(0, os.SEEK_END)
        errors_read.seek(max(0, size - limit))
        text = errors_read.read(limit).decode("utf-8", errors="replace").strip()
    except (OSError, ValueError):
        return ""
    return f". Its last words: {text}" if text else ""


# --- the worker -----------------------------------------------------------------------
_ANSWERED = threading.Event()


def _end_with_parent(fd: int) -> None:
    """End this process the moment the runner closes the pipe or dies.

    A worker in the middle of a long computation would otherwise go on, for
    nobody, after the run was timed out or stopped.
    """
    _wait_for_hang_up(fd)
    os._exit(0 if _ANSWERED.is_set() else 1)


def _wait_for_hang_up(fd: int) -> None:
    """Return when the other end of the pipe ``fd`` is closed (or sends something)."""
    if sys.platform == "win32":
        # Never a waiting read here. While one is under way Windows makes
        # every other call on that pipe wait for it, a mere question about
        # its kind included. The start-up code of a compiled library asks
        # that of standard input, so a strategy that imports one (say,
        # sklearn.tree) while this thread was waiting would never get past
        # its import. So the pipe is looked at now and then.
        import _winapi
        import msvcrt

        try:
            handle = msvcrt.get_osfhandle(fd)
            while _winapi.PeekNamedPipe(handle, 0)[0] == 0:
                time.sleep(HANG_UP_LOOK_S)
        except OSError:
            pass  # closed: a broken pipe
        return
    # The read is on the bare descriptor: a thread waiting inside Python's
    # buffered reader holds that reader's lock, and an interpreter that shuts
    # down while a thread holds it ends with a fatal error instead of an exit
    # code.
    try:
        os.read(fd, 1)
    except OSError:
        pass


def _die_with_parent(runner_pid: int) -> None:
    """Linux: have the kernel kill this forked worker when the runner dies.

    The thread above needs a turn to act, which a worker inside one long call
    of compiled code does not give it. The kernel does not ask.
    """
    try:
        import ctypes

        ctypes.CDLL(None).prctl(1, int(signal.SIGKILL))  # PR_SET_PDEATHSIG
    except Exception:
        return
    if os.getppid() != runner_pid:
        os._exit(1)  # the runner went while this worker was being made


def _errors_to(errors: Path) -> None:
    """Point a forked worker's standard output and error at its own file."""
    fd = os.open(errors, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.dup2(fd, 2)
    os.dup2(fd, 1)
    os.close(fd)


def _on_a_stack_of_its_own(work: Any, *args: Any) -> int:
    """Run ``work`` in a new thread and return what it returned.

    A forked worker is a copy of the runner in the middle of a call, so the
    frames below it are the runner's: they hold the secret behind the
    relabelled tickers, the real names and the dates of the replays. From a
    new thread no chain of callers leads there. (The static check refuses the
    attributes one would walk such a chain with. This is for the day one of
    them is missed. The copy of the runner's memory is still in the process;
    a spawned worker has none of it.)
    """
    result: list[int] = []
    thread = threading.Thread(target=lambda: result.append(work(*args)))
    thread.start()
    thread.join()
    return result[0] if result else 1


def _runner_module() -> Any:
    from . import runner

    return runner


def _failure(exc: BaseException, runner: Any) -> dict[str, Any]:
    if isinstance(exc, runner.StrategyError):
        return {"ok": False, "rejected": True, "error": str(exc)}
    tail = traceback.format_exc().strip().splitlines()[-12:]
    return {
        "ok": False,
        "error_type": type(exc).__name__,
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": "\n".join(tail),
    }


def build_once(spec: dict[str, Any], prices: Any, setup: dict[str, Any], runner: Any) -> Any:
    """The features of one panel, in this process, with the sandbox on. Runs once."""
    index, frame = runner.panel_for(prices, spec)
    # Whatever is heavy is imported before the guard goes on, so that a
    # library's own start-up is not mistaken for the strategy's file access.
    runner.import_for(setup["source"], int(setup.get("n_jobs", 1)))
    # The one folder this computation may write in, temporary files included.
    scratch = Path(setup.get("scratch") or setup["out_dir"])
    tempfile.tempdir = str(scratch)
    for name in ("TMPDIR", "TEMP", "TMP"):
        os.environ[name] = str(scratch)
    guard = runner.SandboxGuard(
        writable=[scratch],
        protected=[Path(p) for p in setup.get("protected", [])],
        private=[Path(p) for p in setup.get("private", [])],
        sealed=[Path(p) for p in setup.get("sealed", [])],
    )
    guard.install()
    code = runner.compile_strategy(setup["source"])
    return runner.to_feature_frame(runner.exec_strategy(code)["build_features"](frame), index)


def serve(requests: Any, out: Any, get_prices: Any, setup: dict[str, Any], runner: Any) -> int:
    """Wait for one request, compute, answer. Returns the exit code of the worker.

    Before the request there may be a line that says to get ready: load the
    libraries now, the work comes next.
    """
    while True:
        line = requests.readline()
        if not line.strip():
            return 0  # the runner did not need this worker, or is gone
        spec = json.loads(line)
        if spec.get("kind") != "warm":
            break
        runner = runner if runner is not None else _runner_module()
        try:
            runner.import_for(setup["source"], int(setup.get("n_jobs", 1)))
        except Exception:
            pass  # said again, and reported, when the work is asked for
    runner = runner if runner is not None else _runner_module()
    threading.Thread(target=_end_with_parent, args=(requests.fileno(),), daemon=True).start()
    try:
        features = build_once(spec, get_prices(), setup, runner)
    except BaseException as exc:
        _ANSWERED.set()
        out.write(json.dumps(_failure(exc, runner)).encode() + b"\n")
        out.flush()
        return 0
    import numpy as np

    columns = list(features.columns)
    _ANSWERED.set()
    out.write(json.dumps({"ok": True, "columns": columns, "rows": len(features)}).encode() + b"\n")
    for name in columns:
        column = np.ascontiguousarray(features[name].to_numpy(dtype="float64"))
        out.write(memoryview(column).cast("B"))
    out.flush()
    return 0


def main() -> int:
    """A spawned worker: ``python -m agent.isolated``, set up by its first line of input."""
    # The requests come in where standard input was, and the answer goes out
    # where standard output went. Both of those are pointed at nothing: a
    # print in strategy code cannot land in the middle of the numbers, and no
    # library that looks at standard input touches the pipe to the runner
    # (see ``_wait_for_hang_up``).
    requests = os.fdopen(os.dup(0), "rb")
    out = os.fdopen(os.dup(1), "wb")
    for standard, flags in ((0, os.O_RDONLY), (1, os.O_WRONLY)):
        nowhere = os.open(os.devnull, flags)
        os.dup2(nowhere, standard)
        os.close(nowhere)
    line = requests.readline()
    if not line.strip():
        return 0
    setup = json.loads(line)
    out.write(json.dumps({"hello": PROTOCOL}).encode() + b"\n" + PROBE)
    out.flush()

    def load_panel() -> Any:
        import pandas as pd

        return pd.read_parquet(setup["panel"])

    return serve(requests, out, load_panel, setup, None)


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
    finally:
        # Not sys.exit: a thread of this worker is waiting on the runner, and
        # this process has nothing left to tidy up.
        try:
            sys.stderr.flush()
        except (OSError, ValueError):
            pass
        os._exit(code)

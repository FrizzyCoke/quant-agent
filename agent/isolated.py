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
computation closes it whatever the code does, so that is what happens here:

* Each computation is done by a worker process that is started before any
  strategy code has run anywhere, does one computation, sends the numbers
  back and ends.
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
  which reads the panel from a file the runner wrote for the purpose. That
  costs a few seconds per computation. The file is closed to strategy code
  (``SandboxGuard(sealed=...)``).

If the workers cannot be started at all, the runner falls back to computing
in its own process, as it did before, and says so in its result
(``isolation``), where the researcher, the auditor and the report show it. A
worker that starts and then fails is an error of the run like any other.

This module imports nothing heavy at the top: a spawned worker waits for its
turn as a bare interpreter and loads pandas only when it is asked to work.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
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

    def __init__(self, send: Any, recv: Any, pid: int | None, process: Any) -> None:
        self.send = send
        self.recv = recv
        self.pid = pid  # forked
        self.process = process  # spawned
        self.greeted = process is None  # a forked worker has nothing to prove
        self.reading = False  # a thread is still waiting for its hello
        self.exit_code: int | None = None

    def hang_up(self) -> None:
        # Closing a pipe that another thread is reading from would wait for
        # that read, so the answer pipe of a worker that never said hello is
        # left to the thread that is stuck on it.
        for stream in (self.send,) if self.reading else (self.send, self.recv):
            try:
                stream.close()
            except OSError:
                pass

    def end(self, wait_s: float = EXIT_TIMEOUT_S) -> int | None:
        """Close the pipes, which tells an idle worker to go, and collect the process."""
        self.hang_up()
        if self.exit_code is not None:
            return self.exit_code
        if self.process is not None:
            try:
                self.exit_code = self.process.wait(timeout=wait_s)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.exit_code = self.process.wait()
            return self.exit_code
        assert self.pid is not None
        waited = 0.0
        while True:
            try:
                done, status = os.waitpid(self.pid, os.WNOHANG)
            except ChildProcessError:
                self.exit_code = 0
                return self.exit_code
            if done:
                self.exit_code = os.waitstatus_to_exitcode(status)
                return self.exit_code
            if waited >= wait_s:
                try:
                    os.kill(self.pid, signal.SIGKILL)
                except OSError:
                    pass
                _, status = os.waitpid(self.pid, 0)
                self.exit_code = os.waitstatus_to_exitcode(status)
                return self.exit_code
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
        self._panel_dir: Path | None = None
        self._workers: dict[str, _Worker] = {}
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
            if mode == "spawn":
                self._write_panel(Path(out_dir))
            for number, spec in enumerate(specs):
                key = spec_key(spec)
                if key in self._workers:
                    continue
                worker = self._fork() if mode == "fork" else self._spawn()
                self._workers[key] = worker
                if number == 0 and not worker.greeted:
                    self._greet(worker, HELLO_TIMEOUT_S)
        except Unavailable:
            self.close()
            raise
        except OSError as exc:
            self.close()
            raise Unavailable(f"{type(exc).__name__}: {exc}") from exc

    # -- starting workers --
    def _write_panel(self, out_dir: Path) -> None:
        """The panel as a file for spawned workers, in a folder closed to strategy code."""
        base = Path(tempfile.gettempdir())
        try:
            inside = out_dir.resolve() in [base.resolve(), *base.resolve().parents]
        except OSError:
            inside = False
        self._panel_dir = Path(tempfile.mkdtemp(prefix="panel-", dir=base if inside else out_dir))
        self.sealed = [self._panel_dir]
        self._setup["sealed"] = [str(self._panel_dir)]
        self._setup["panel"] = str(self._panel_dir / PANEL_FILE)
        self.prices.to_parquet(self._panel_dir / PANEL_FILE, compression=None)

    def _fork(self) -> _Worker:
        request_read, request_write = os.pipe()
        answer_read, answer_write = os.pipe()
        pid = os.fork()
        if pid == 0:
            # The worker. Whatever happens it ends here, by os._exit: it must
            # not run the runner's own clean-up or go on with the runner's work.
            code = 1
            try:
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
                code = _on_a_stack_of_its_own(
                    serve, requests, out, lambda: self.prices, self._setup, self._runner
                )
            except BaseException:
                traceback.print_exc()
            finally:
                os._exit(code)
        os.close(request_read)
        os.close(answer_write)
        self._parent_fds += [request_write, answer_read]
        return _Worker(os.fdopen(request_write, "wb"), os.fdopen(answer_read, "rb"), pid, None)

    def _spawn(self) -> _Worker:
        process = subprocess.Popen(
            [sys.executable, "-m", "agent.isolated"],
            cwd=PACKAGE_PARENT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        worker = _Worker(process.stdin, process.stdout, None, process)
        try:
            worker.send.write(json.dumps(self._setup).encode() + b"\n")
            worker.send.flush()
        except OSError as exc:
            worker.end(wait_s=1.0)
            raise Unavailable(f"a worker process ended as it was started ({exc})") from exc
        return worker

    def _greet(self, worker: _Worker, timeout_s: float | None) -> None:
        """Read a spawned worker's hello and check that the pipe carries bytes unchanged."""
        got: list[Any] = []

        def read() -> None:
            try:
                line = worker.recv.readline()
                probe = worker.recv.read(len(PROBE)) if line else b""
                got.append((line, probe))
            except (OSError, ValueError) as exc:
                got.append(exc)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        reader.join(timeout_s)
        problem = None
        worker.reading = not got
        if not got:
            problem = f"no answer within {timeout_s:g} s"
            if worker.process is not None:
                worker.process.kill()
        elif isinstance(got[0], Exception):
            problem = f"{type(got[0]).__name__}: {got[0]}"
        else:
            line, probe = got[0]
            try:
                hello = json.loads(line) if line else None
            except json.JSONDecodeError:
                hello = None
            if not isinstance(hello, dict) or hello.get("hello") != PROTOCOL:
                problem = "it ended without saying hello" if not line else "its hello made no sense"
            elif probe != PROBE:
                problem = "the pipe to it does not carry bytes unchanged"
        if problem:
            raise Unavailable(f"a worker process could not be talked to: {problem}")
        worker.greeted = True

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
            try:
                worker.send.write(json.dumps(spec).encode() + b"\n")
                worker.send.flush()
            except OSError:
                pass  # it is gone already: the missing answer says so below
            if not worker.greeted:
                try:
                    self._greet(worker, None)
                except Unavailable as exc:
                    raise RuntimeError(str(exc)) from exc
            return self._answer(worker, self._runner.panel_index(self.prices, spec))
        finally:
            worker.end()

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
        code = worker.end(wait_s=2.0)
        hint = " (killed, which is what running out of memory looks like)" if code == -9 else ""
        return (
            f"the process that builds the features ended without an answer (exit code {code}){hint}"
        )

    def close(self) -> None:
        """End the workers that were not used and remove the panel file."""
        workers, self._workers = list(self._workers.values()), {}
        for worker in workers:
            worker.hang_up()  # the signal to go; do not wait for each in turn
        for worker in workers:
            worker.end()
        if self._panel_dir is not None:
            shutil.rmtree(self._panel_dir, ignore_errors=True)
            self._panel_dir = None


# --- the worker -----------------------------------------------------------------------
def _end_with_parent(requests: Any) -> None:
    """End this process the moment the runner closes the pipe or dies.

    A worker in the middle of a long computation would otherwise go on, for
    nobody, after the run was timed out or stopped.
    """
    try:
        requests.read(1)
    except (OSError, ValueError):
        pass
    os._exit(1)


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
    guard = runner.SandboxGuard(
        writable=[Path(setup["out_dir"])],
        protected=[Path(p) for p in setup.get("protected", [])],
        private=[Path(p) for p in setup.get("private", [])],
        sealed=[Path(p) for p in setup.get("sealed", [])],
    )
    guard.install()
    code = runner.compile_strategy(setup["source"])
    return runner.to_feature_frame(runner.exec_strategy(code)["build_features"](frame), index)


def serve(requests: Any, out: Any, get_prices: Any, setup: dict[str, Any], runner: Any) -> int:
    """Wait for one request, compute, answer. Returns the exit code of the worker."""
    line = requests.readline()
    if not line.strip():
        return 0  # the runner did not need this worker, or is gone
    spec = json.loads(line)
    threading.Thread(target=_end_with_parent, args=(requests,), daemon=True).start()
    try:
        features = build_once(spec, get_prices(), setup, runner)
    except BaseException as exc:
        out.write(json.dumps(_failure(exc, runner)).encode() + b"\n")
        out.flush()
        return 0
    import numpy as np

    columns = list(features.columns)
    out.write(json.dumps({"ok": True, "columns": columns, "rows": len(features)}).encode() + b"\n")
    for name in columns:
        column = np.ascontiguousarray(features[name].to_numpy(dtype="float64"))
        out.write(memoryview(column).cast("B"))
    out.flush()
    return 0


def main() -> int:
    """A spawned worker: ``python -m agent.isolated``, set up by its first line of input."""
    requests = sys.stdin.buffer
    # The answer goes out where standard output went. Standard output itself
    # is pointed at nothing, so that a print in strategy code cannot land in
    # the middle of the numbers.
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, sys.stdout.fileno())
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

    return serve(requests, out, load_panel, setup, _runner_module())


if __name__ == "__main__":
    sys.exit(main())

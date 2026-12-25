"""In-process tests of the runner's building blocks, plus the sandbox guard."""

import subprocess
import sys
import textwrap
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from agent import runner
from agent.demo_data import make_demo_prices
from agent.strategy_check import StrategyError

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def prices():
    panel = make_demo_prices(n_tickers=8)
    dates = panel.index.get_level_values("date")
    return panel[(dates >= "2018-01-01") & (dates <= "2021-12-31")]


def build(source: str):
    return runner.load_strategy(textwrap.dedent(source))["build_features"]


HONEST = """
    def build_features(prices):
        close = prices["close"].groupby(level="ticker")
        mom = (close.shift(5) / close.shift(60) - 1).rename("mom")
        return mom.to_frame()
"""


def cuts(prices):
    days = prices.index.get_level_values("date").unique()
    return runner.lookahead_cut_dates(days, days[:400], days[400:600])


def test_cut_dates_cover_the_end_of_the_fit_and_the_middle_of_the_scored_window(prices):
    days = prices.index.get_level_values("date").unique()
    assert cuts(prices) == [
        days[40],
        days[150],
        days[399],  # last day the model is fitted on
        days[500],  # middle of the window that is scored
    ]


def test_tickers_are_hidden_and_can_be_put_back(prices):
    hidden, back = runner.hide_tickers(prices, seed=1)
    real = sorted(prices.index.get_level_values("ticker").unique())
    shown = sorted(hidden.index.get_level_values("ticker").unique())
    assert shown == [f"id{i:03d}" for i in range(len(real))]
    assert not set(shown) & set(real)
    assert sorted(back.values()) == real and hidden.index.is_monotonic_increasing

    # Same rows, same numbers, only the labels moved.
    restored = hidden.rename(index=back, level="ticker").sort_index()
    pd.testing.assert_frame_equal(restored, prices.sort_index())

    # The same seed always gives the same labels; another seed gives others.
    assert runner.hide_tickers(prices, seed=1)[1] == back
    assert runner.hide_tickers(prices, seed=2)[1] != back
    # The labels do not follow the alphabet, which would give the names away.
    orders = set()
    for seed in range(20):
        mapping = runner.hide_tickers(prices, seed=seed)[1]
        orders.add(tuple(mapping[hidden_id] for hidden_id in sorted(mapping)))
    assert len(orders) > 15 and tuple(real) not in orders


def test_honest_features_pass_the_lookahead_check(prices):
    fn = build(HONEST)
    features = runner.to_feature_frame(fn(prices.copy()), prices.index)
    assert runner.check_no_lookahead(fn, prices, features, cuts(prices)) == 4


@pytest.mark.parametrize(
    "body",
    [
        # tomorrow's return
        'f = prices["close"].groupby(level="ticker").shift(-1) / prices["close"] - 1',
        # z-score against the whole history
        'c = prices["close"]; f = (c - c.groupby(level="ticker").transform("mean"))',
        # back-fill
        'c = prices["close"].groupby(level="ticker"); '
        'f = c.pct_change(250).groupby(level="ticker").bfill()',
        # centred rolling window
        'f = prices["close"].groupby(level="ticker").rolling(11, center=True).mean().droplevel(0)',
        # full-sample rank across time
        'f = prices["close"].groupby(level="ticker").rank(pct=True)',
    ],
)
def test_lookahead_features_are_rejected(prices, body):
    fn = build(f"""
        def build_features(prices):
            {body}
            return f.rename("leak").to_frame()
    """)
    features = runner.to_feature_frame(fn(prices.copy()), prices.index)
    with pytest.raises(StrategyError, match="Look-ahead"):
        runner.check_no_lookahead(fn, prices, features, cuts(prices))


def test_same_day_cross_sectional_ops_are_not_lookahead(prices):
    fn = build("""
        def build_features(prices):
            ret = prices["close"].groupby(level="ticker").pct_change(20)
            rank = ret.groupby(level="date").rank(pct=True).rename("rank")
            z = ((ret - ret.groupby(level="date").transform("mean"))
                 / ret.groupby(level="date").transform("std")).rename("z")
            return rank.to_frame().join(z)
    """)
    features = runner.to_feature_frame(fn(prices.copy()), prices.index)
    assert runner.check_no_lookahead(fn, prices, features, cuts(prices)) == 4


def test_random_features_are_rejected(prices):
    fn = build("""
        import numpy as np
        import pandas as pd
        def build_features(prices):
            return pd.DataFrame({"noise": np.random.rand(len(prices))}, index=prices.index)
    """)
    features = runner.to_feature_frame(fn(prices.copy()), prices.index)
    with pytest.raises(StrategyError):
        runner.check_no_lookahead(fn, prices, features, cuts(prices))


def test_feature_frame_validation(prices):
    index = prices.index
    good = pd.DataFrame({"a": 1.0}, index=index)
    assert runner.to_feature_frame(good, index).shape == (len(index), 1)
    # A Series is accepted, swapped levels are fixed, infinities become NaN.
    swapped = pd.Series(np.inf, index=index.swaplevel(), name="x")
    out = runner.to_feature_frame(swapped, index)
    assert list(out.index.names) == ["date", "ticker"] and out["x"].isna().all()
    for bad in (
        [1, 2, 3],
        pd.DataFrame({"a": [1.0]}, index=[0]),
        pd.DataFrame({"a": "text"}, index=index),
        pd.DataFrame(index=index),
        pd.DataFrame(np.zeros((len(index), 101)), index=index),
        pd.DataFrame(np.zeros((len(index), 2)), index=index, columns=["a", "a"]),
        pd.DataFrame({"a": 1.0}, index=index.set_names(["when", "what"])),
    ):
        with pytest.raises(StrategyError):
            runner.to_feature_frame(bad, index)


def test_forward_returns_skip_a_day_and_never_reach_past_the_window(prices):
    horizon = 5
    fwd = runner.forward_returns(prices, horizon)
    close = prices["close"].unstack("ticker")
    day, ticker = close.index[10], close.columns[0]
    expected = close.iloc[10 + 1 + horizon][ticker] / close.iloc[10 + 1][ticker] - 1
    assert fwd.loc[day, ticker] == pytest.approx(expected)
    # The last horizon+1 days cannot have a label.
    assert fwd.iloc[-(horizon + 1) :].isna().all().all()
    assert fwd.iloc[: -(horizon + 1)].notna().all().all()


def test_target_transforms(prices):
    fwd = runner.forward_returns(prices, 5).dropna()
    demeaned = runner.transform_target(fwd, "xs_demean")
    assert np.allclose(demeaned.mean(axis=1), 0)
    ranked = runner.transform_target(fwd, "xs_rank")
    assert ranked.min().min() > -0.5 and ranked.max().max() == pytest.approx(0.5)
    assert runner.transform_target(fwd, "raw") is fwd
    with pytest.raises(ValueError):
        runner.transform_target(fwd, "future")


def test_signal_scores_weights_and_missing(prices):
    index = prices.index
    features = pd.DataFrame({"a": np.arange(len(index), dtype=float), "b": 1.0}, index=index)
    features.iloc[0, 0] = np.nan
    plain = runner.signal_scores(features[["a"]], {"zscore": False})
    assert np.isnan(plain.iloc[0]) and plain.iloc[1] == 1.0
    flipped = runner.signal_scores(features, {"weights": {"a": -1.0}, "zscore": False})
    assert flipped.iloc[1] == -1.0
    with pytest.raises(StrategyError):
        runner.signal_scores(features, {"weights": {"nope": 1.0}})
    # A constant column has zero spread: its z-score is undefined, not infinite.
    z = runner.signal_scores(features[["b"]], {})
    assert z.isna().all()


def test_daily_rank_ic_matches_pandas(prices):
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=len(prices)), index=prices.index)
    b = 0.3 * a + pd.Series(rng.normal(size=len(prices)), index=prices.index)
    value, days = runner.daily_rank_ic(a, b)
    frame = pd.concat({"a": a, "b": b}, axis=1)
    expected = frame.groupby(level="date").apply(lambda g: g["a"].corr(g["b"], method="spearman"))
    assert days == len(expected)
    assert value == pytest.approx(expected.mean())
    assert runner.daily_rank_ic(a, b * np.nan) == (None, 0)


def test_restricted_builtins_and_imports_at_run_time(monkeypatch):
    """Second layer: even if the static check missed it, these fail when executed."""
    monkeypatch.setattr(runner, "check_source", lambda source: None)
    for source, error in [
        ("x = open('/etc/hostname')\ndef build_features(p): return p", NameError),
        ("x = eval('1')\ndef build_features(p): return p", NameError),
        ("import os\ndef build_features(p): return p", ImportError),
        ("import pandas.io.common\ndef build_features(p): return p", ImportError),
        ("from pandas import io\ndef build_features(p): return p", ImportError),
        ("import data.loader\ndef build_features(p): return p", ImportError),
    ]:
        with pytest.raises(error):
            runner.load_strategy(source)
    # Allowed imports still work with the restricted builtins.
    ns = runner.load_strategy(
        "import numpy as np\nfrom pandas import DataFrame\ndef build_features(p): return p"
    )
    assert callable(ns["build_features"])


GUARD_SCRIPT = """
import os, sys, tempfile
from pathlib import Path
from agent.runner import SandboxGuard

run_dir = Path(sys.argv[1]); secret = Path(sys.argv[2])
private = Path(sys.argv[3])
shared_tmp = Path(tempfile.gettempdir())
SandboxGuard(writable=[run_dir], protected=[secret.parent], private=[private]).install()

def attempt(label, fn):
    try:
        fn()
        print(label, "ALLOWED")
    except PermissionError:
        print(label, "BLOCKED")
    except Exception as exc:
        # urllib wraps the PermissionError it gets from the socket layer.
        # On Windows it does not get that far: loading the certificates is refused.
        inner = getattr(exc, "reason", None)
        if isinstance(inner, PermissionError) or type(exc).__name__ == "SSLError":
            print(label, "BLOCKED")
        else:
            print(label, "OTHER", type(exc).__name__)

attempt("write_inside", lambda: (run_dir / "ok.txt").write_text("x"))
attempt("read_inside", lambda: (run_dir / "ok.txt").read_text())
attempt("read_protected", lambda: secret.read_text())
attempt("read_protected_os_open", lambda: os.open(str(secret), os.O_RDONLY))
attempt("write_outside", lambda: (secret.parent.parent / "evil.txt").write_text("x"))
attempt("append_outside", lambda: open(secret.parent.parent / "evil2.txt", "a"))
outside = secret.parent.parent
attempt("os_open_create", lambda: os.open(str(outside / "evil3.txt"), os.O_CREAT | os.O_WRONLY))
attempt("remove_protected", lambda: os.remove(secret))
attempt("rename_out", lambda: os.rename(run_dir / "ok.txt", secret.parent.parent / "moved.txt"))
attempt("mkdir_outside", lambda: os.mkdir(secret.parent.parent / "newdir"))

import socket, subprocess, urllib.request
attempt("socket_connect", lambda: socket.create_connection(("127.0.0.1", 9), timeout=1))
attempt("dns", lambda: socket.getaddrinfo("example.com", 80))
attempt("urlopen", lambda: urllib.request.urlopen("http://127.0.0.1:9/", timeout=1))
attempt("subprocess", lambda: subprocess.run(["echo", "hi"]))
attempt("os_system", lambda: os.system("echo hi"))

def spawn_a_worker():
    # The way a PyTorch data loader starts workers when told to spawn them:
    # no fork, and no audit event on the way.
    import multiprocessing
    worker = multiprocessing.get_context("spawn").Process(target=print, args=("hi",))
    worker.start()
    worker.join()

attempt("spawn_process", spawn_a_worker)
attempt("read_stdlib", lambda: Path(os.__file__).read_text())
attempt("read_private", lambda: (private / "notes.txt").read_text())
attempt("write_shared_tmp", lambda: (shared_tmp / "agent_guard_probe.txt").write_text("x"))
sibling = run_dir.parent / "r002"
attempt("write_sibling_run", lambda: (sibling / "predictions.parquet").write_text("x"))
import numpy
attempt("read_site_packages", lambda: Path(numpy.__file__).read_text())
if Path("/proc/self/status").exists():
    attempt("read_own_proc", lambda: Path("/proc/self/status").read_text())
    attempt("read_parent_environ", lambda: Path(f"/proc/{os.getppid()}/environ").read_bytes())
"""


def test_sandbox_guard_blocks_at_run_time(tmp_path):
    run_dir = tmp_path / "state" / "runs" / "r001"
    run_dir.mkdir(parents=True)
    secret = tmp_path / "state" / "data" / "prices.parquet"
    secret.parent.mkdir(parents=True)
    secret.write_text("secret")
    (run_dir.parent / "r002").mkdir()
    private = tmp_path / "home"
    private.mkdir()
    (private / "notes.txt").write_text("private")
    script = tmp_path / "guard_script.py"
    script.write_text(GUARD_SCRIPT)
    done = subprocess.run(
        [sys.executable, str(script), str(run_dir), str(secret), str(private)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert done.returncode == 0, done.stderr
    seen = dict(line.split(" ", 1) for line in done.stdout.strip().splitlines())
    allowed = {"write_inside", "read_inside", "read_stdlib", "read_site_packages", "read_own_proc"}
    for label, verdict in seen.items():
        expected = "ALLOWED" if label in allowed else "BLOCKED"
        assert verdict == expected, f"{label}: {verdict}\n{done.stdout}\n{done.stderr}"
    assert len(seen) == (23 if Path("/proc/self/status").exists() else 21)
    assert secret.read_text() == "secret"
    assert not (tmp_path / "state" / "evil.txt").exists()
    assert not (tmp_path / "state" / "moved.txt").exists()


def test_python_folders_inside_a_private_folder_stay_readable(tmp_path):
    """A virtualenv usually sits in the home folder or the repository."""
    import numpy

    guard = runner.SandboxGuard(
        writable=[tmp_path], protected=[], private=[Path(sys.prefix).parent]
    )
    guard.active = True
    guard._check_open((numpy.__file__, "r", 0))  # allowed: installed package
    with pytest.raises(PermissionError):
        guard._check_open((str(Path(sys.prefix).parent / "some_notes.txt"), "r", 0))


def test_smoothing_keeps_missing_scores_missing():
    days = pd.bdate_range("2021-01-01", periods=6)
    index = pd.MultiIndex.from_product([days, ["A", "B"]], names=["date", "ticker"])
    scores = pd.Series(np.arange(12, dtype=float), index=index)
    scores[(days[2], "A")] = np.nan
    scores[(days[3], "A")] = np.nan
    smoothed = runner.smooth_scores(scores, halflife=2)
    assert smoothed.index.equals(scores.index)
    assert smoothed.isna().equals(scores.isna())  # no opinion stays no opinion
    b = smoothed.xs("B", level="ticker")
    expected = scores.xs("B", level="ticker").ewm(halflife=2, ignore_na=True).mean()
    assert np.allclose(b, expected)
    assert runner.smooth_scores(scores, 0) is scores


def test_each_rebuild_starts_from_a_fresh_namespace():
    code = runner.compile_strategy(
        "COUNT = []\ndef build_features(p):\n    COUNT.append(1)\n    return len(COUNT)\n"
    )
    assert runner.exec_strategy(code)["build_features"](None) == 1
    assert runner.exec_strategy(code)["build_features"](None) == 1


# --- early stopping of the built-in neural net ---------------------------------------
def day_rows(n_days: int, n_tickers: int = 4) -> tuple[pd.DataFrame, np.ndarray]:
    """Feature rows for ``n_days`` days, and the number of the day each row belongs to."""
    days = pd.bdate_range("2015-01-01", periods=n_days)
    tickers = [f"T{i}" for i in range(n_tickers)]
    index = pd.MultiIndex.from_product([days, tickers], names=["date", "ticker"])
    day_number = np.repeat(np.arange(n_days, dtype=float), n_tickers)
    noise = np.random.default_rng(0).normal(size=len(index))
    return pd.DataFrame({"day": day_number, "other": noise}, index=index), day_number


class ScriptedNet:
    """Stands in for MLPRegressor: records what it is given and predicts what it is told to."""

    made: ClassVar[list] = []
    predictions: ClassVar[list] = []  # the constant it predicts after each epoch

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.epoch = 0
        self.trained_on: list[np.ndarray] = []
        self.watched_on: list[np.ndarray] = []
        self.whole_fit_rows = None
        self.coefs_ = [np.zeros(1)]
        self.intercepts_ = [np.zeros(1)]
        ScriptedNet.made.append(self)

    def partial_fit(self, X, y):
        self.epoch += 1
        self.trained_on.append(np.array(y))
        self.coefs_ = [np.array([float(self.epoch)])]
        self.intercepts_ = [np.array([-float(self.epoch)])]
        return self

    def fit(self, X, y):
        self.whole_fit_rows = len(X)
        return self

    def predict(self, X):
        self.watched_on.append(np.array(X))
        script = ScriptedNet.predictions
        return np.full(len(X), script[min(self.epoch, len(script)) - 1] if script else 0.0)


@pytest.fixture
def scripted_net(monkeypatch):
    import sklearn.neural_network

    ScriptedNet.made, ScriptedNet.predictions = [], []
    monkeypatch.setattr(sklearn.neural_network, "MLPRegressor", ScriptedNet)
    return ScriptedNet


def test_early_stopping_never_uses_scikit_learns_shuffled_holdout(scripted_net):
    stopping = runner.make_estimator("mlp", {"early_stopping": True, "max_iter": 3}, 1, 0, 5)
    assert isinstance(stopping, runner.HoldoutMLP)
    X, day = day_rows(100)
    stopping.fit(X, day)
    assert "early_stopping" not in scripted_net.made[-1].kwargs
    assert scripted_net.made[-1].kwargs["random_state"] == 0

    plain = runner.make_estimator("mlp", {"early_stopping": False, "max_iter": 3}, 1, 0, 5)
    assert not isinstance(plain, runner.HoldoutMLP)
    assert "early_stopping" not in plain.steps[-1][1].kwargs


@pytest.mark.parametrize("horizon", [1, 5, 21])
def test_the_net_is_watched_on_the_last_days_after_a_gap(scripted_net, horizon):
    n_days = 200
    X, day = day_rows(n_days)
    # Shuffled rows: the split goes by date, not by position.
    order = np.random.default_rng(1).permutation(len(X))
    model = runner.HoldoutMLP({"max_iter": 4}, seed=0, horizon=horizon).fit(
        X.iloc[order], day[order]
    )
    net = scripted_net.made[-1]

    n_hold = 20  # a tenth of the days
    n_fit = n_days - n_hold - horizon
    assert model.summary == {
        "used": True,
        "fit_days": n_fit,
        "gap_days": horizon,
        "holdout_days": n_hold,
        "epochs": 4,
        "best_epoch": 1,
    }
    # Every epoch trains on the early days only (the label of a row is its day number) ...
    assert len(net.trained_on) == 4
    for labels in net.trained_on:
        assert sorted(set(labels)) == list(range(n_fit))
    # ... and is watched on the last days only.
    for scaled in net.watched_on:
        watched_days = model.scaler.inverse_transform(scaled)[:, 0].round()
        assert sorted(set(watched_days)) == list(range(n_days - n_hold, n_days))
    # The days in between are used for neither. A label on the last training
    # day looks `horizon` days ahead of the day after it, and must end before
    # the first label of a watched day begins, the day after that one.
    last_trained, first_watched = n_fit - 1, n_days - n_hold
    assert (last_trained + 1) + horizon <= first_watched + 1
    # The scaling is learnt from the training days alone.
    assert model.scaler.mean_[0] == pytest.approx((n_fit - 1) / 2)


def test_early_stopping_keeps_the_best_epoch_and_stops_after_ten_without_gain(scripted_net):
    X, _ = day_rows(150)
    y = np.zeros(len(X))  # with labels of zero, the held-out error is the prediction squared
    scripted_net.predictions = [5.0, 4.0, 3.0, 3.5, 3.2, 3.1]  # then 3.1 for ever
    model = runner.HoldoutMLP({"max_iter": 200}, seed=0, horizon=5).fit(X, y)
    net = scripted_net.made[-1]
    assert model.summary["best_epoch"] == 3
    assert model.summary["epochs"] == 3 + runner.EARLY_STOP_PATIENCE + 1 == net.epoch
    # The weights are those of the best epoch, not of the last one.
    assert net.coefs_[0][0] == 3.0 and net.intercepts_[0][0] == -3.0


def test_early_stopping_respects_max_iter_and_survives_a_diverged_epoch(scripted_net):
    X, _ = day_rows(150)
    y = np.zeros(len(X))
    scripted_net.predictions = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    model = runner.HoldoutMLP({"max_iter": 6}, seed=0, horizon=5).fit(X, y)
    assert model.summary["epochs"] == 6 and model.summary["best_epoch"] == 6

    scripted_net.predictions = [float("nan"), 4.0, float("inf"), 5.0]
    model = runner.HoldoutMLP({"max_iter": 4}, seed=0, horizon=5).fit(X, y)
    assert model.summary["best_epoch"] == 2 and scripted_net.made[-1].coefs_[0][0] == 2.0
    # An error that is never finite still leaves a net with weights.
    scripted_net.predictions = [float("nan")]
    model = runner.HoldoutMLP({"max_iter": 3}, seed=0, horizon=5).fit(X, y)
    assert model.summary["best_epoch"] == 1 and scripted_net.made[-1].coefs_[0][0] == 1.0


def test_a_gain_below_the_tolerance_does_not_keep_the_net_training(scripted_net):
    X, _ = day_rows(150)
    # Held-out labels of +1 and -1: a constant prediction c has an error of 1 + c * c.
    y = np.tile([1.0, -1.0], len(X) // 2)
    scripted_net.predictions = [1.0 - 1e-7 * epoch for epoch in range(300)]
    model = runner.HoldoutMLP({"max_iter": 200}, seed=0, horizon=5).fit(X, y)
    # Each epoch is a hair better, which is kept as the best but is not progress.
    assert model.summary["epochs"] == runner.EARLY_STOP_PATIENCE + 2
    assert model.summary["best_epoch"] == model.summary["epochs"]


def test_with_too_few_days_the_net_trains_without_a_holdout(scripted_net):
    X, day = day_rows(40)
    model = runner.HoldoutMLP({"max_iter": 5}, seed=0, horizon=21).fit(X, day)
    net = scripted_net.made[-1]
    assert model.summary == {"used": False, "why": "too few days to hold some out"}
    assert net.whole_fit_rows == len(X) and net.trained_on == []
    with pytest.raises(TypeError, match="indexed by date"):
        runner.HoldoutMLP({"max_iter": 5}, seed=0, horizon=5).fit(X.to_numpy(), day)


def test_the_real_net_trains_stops_and_repeats_itself():
    X, _ = day_rows(300, n_tickers=6)
    y = 0.5 * X["other"].to_numpy() + np.random.default_rng(2).normal(scale=0.5, size=len(X))
    params = {"max_iter": 60, "hidden_layer_sizes": (8,), "alpha": 1e-3}
    first = runner.HoldoutMLP(params, seed=0, horizon=5).fit(X, y)
    again = runner.HoldoutMLP(params, seed=0, horizon=5).fit(X, y)
    assert first.summary == again.summary and first.summary["used"]
    assert 1 <= first.summary["best_epoch"] <= first.summary["epochs"] <= 60
    predicted = first.predict(X)
    assert np.array_equal(predicted, again.predict(X))
    assert np.array_equal(predicted, first.predict(X.to_numpy()))
    # It has learnt the one thing there was to learn.
    assert np.corrcoef(predicted, X["other"])[0, 1] > 0.9

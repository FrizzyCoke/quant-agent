"""End-to-end training runs through the real subprocess, on demo data."""

import json

import pandas as pd
import pytest

from agent.strategy_check import StrategyError
from agent.training import (
    BASELINE_FILE,
    RequestError,
    TrainRequest,
    ensure_baseline,
    evaluate_run,
    load_predictions,
    prediction_similarity,
    resolve_in_sandbox,
    train,
)
from agent_tests.helpers import MOMENTUM, make_config, write_strategy


def request(session, source=MOMENTUM, name="mom.py", **kwargs):
    kwargs.setdefault("model", "ridge")
    kwargs.setdefault("hypothesis", "momentum persists")
    return TrainRequest(strategy_file=write_strategy(session, name, source), **kwargs)


def test_train_then_evaluate_records_everything(session):
    outcome = train(session, request(session, horizon=10, smooth_halflife=3))
    assert outcome.ok, outcome.message
    record = outcome.record
    assert record.run_id == "r001" and record.status == "trained" and not record.evaluated
    assert record.train["features"] == ["mom", "rev"]
    assert record.train["lookahead_check"].startswith("passed")
    assert record.train["n_train_rows"] > 1000
    assert set(record.train["importance"]) == {"mom", "rev"}
    assert session.budget.runs_used == 1

    run_dir = session.config.runs_dir / "r001"
    assert (run_dir / "strategy.py").read_text() == MOMENTUM
    job = json.loads((run_dir / "job.json").read_text())
    assert "test_start" not in job["splits"]

    # Predictions cover validation only, and never the test period.
    scores = load_predictions(session, "r001")
    dates = scores.index.get_level_values("date")
    assert dates.min() >= pd.Timestamp(session.splits.validation_start)
    assert dates.max() <= pd.Timestamp(session.splits.validation_end)
    assert scores.notna().mean() > 0.95

    record, cached = evaluate_run(session, "r001")
    assert not cached and record.evaluated and record.valid
    assert {"ic", "sharpe", "cagr", "max_drawdown", "turnover"} <= set(record.metrics)
    again, cached = evaluate_run(session, "r001")
    assert cached and again.metrics == record.metrics
    # The log on disk has exactly one run and one evaluation.
    kinds = [e["kind"] for e in session.log.events()]
    assert kinds.count("run") == 1 and kinds.count("eval") == 1


def test_the_training_process_never_sees_test_data(session):
    session.prices_file()
    stored = pd.read_parquet(session.config.prices_path)
    last = stored.index.get_level_values("date").max()
    assert last <= pd.Timestamp(session.splits.validation_end)
    assert last < pd.Timestamp(session.splits.test_start)


@pytest.mark.parametrize("model", ["signal", "lightgbm", "mlp", "lasso"])
def test_other_models_train(session, model):
    params = {"lightgbm": {"n_estimators": 20}, "mlp": {"max_iter": 20, "hidden_layer_sizes": [8]}}
    outcome = train(session, request(session, model=model, params=params.get(model, {})))
    assert outcome.ok, outcome.message
    assert outcome.record.train["n_pred_rows"] > 0


def test_custom_model_from_strategy_file(session):
    source = (
        MOMENTUM
        + """
from sklearn.linear_model import HuberRegressor

def build_model(params):
    return HuberRegressor(epsilon=params.get("epsilon", 1.5))
"""
    )
    outcome = train(
        session, request(session, source, "custom.py", model="custom", params={"epsilon": 2.0})
    )
    assert outcome.ok, outcome.message
    missing = train(session, request(session, MOMENTUM, "nomodel.py", model="custom"))
    assert not missing.ok and "build_model" in missing.message


def test_lookahead_strategy_fails_and_is_logged(session):
    leak = """
def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    return (close.shift(-5) / prices["close"] - 1).rename("future").to_frame()
"""
    outcome = train(session, request(session, leak, "leak.py", model="signal"))
    assert not outcome.ok and "Look-ahead" in outcome.message
    record = session.log.runs()[outcome.record.run_id]
    assert record.status == "failed" and "Look-ahead" in record.error
    assert not (session.config.runs_dir / record.run_id / "predictions.parquet").exists()
    with pytest.raises(RequestError):
        evaluate_run(session, record.run_id)
    # A failed run still used a training slot: it ran.
    assert session.budget.runs_used == 1


def test_rejected_code_and_bad_requests_cost_nothing(session):
    with pytest.raises(StrategyError):
        train(session, request(session, "import os\n" + MOMENTUM, "bad.py"))
    with pytest.raises(RequestError):
        train(session, TrainRequest(strategy_file="strategies/missing.py", model="ridge"))
    with pytest.raises(RequestError):
        train(session, TrainRequest(strategy_file="../state/x.py", model="ridge"))
    with pytest.raises(RequestError):
        train(session, TrainRequest(strategy_file="/etc/passwd", model="ridge"))
    for bad in (
        dict(model="xgboost"),
        dict(model="ridge", params={"output_model": "/tmp/x"}),
        dict(model="lightgbm", params={"n_estimators": 10**6}),
        dict(model="ridge", target="future_return"),
        dict(model="ridge", horizon=60),
        dict(model="ridge", horizon=0),
        dict(model="ridge", horizon=2.5),
        dict(model="ridge", smooth_halflife=-1),
        dict(model="ridge", smooth_halflife="fast"),
    ):
        with pytest.raises(RequestError):
            train(session, request(session, **bad))
    assert session.budget.runs_used == 0
    assert session.log.runs() == {}


def test_runtime_error_in_strategy_is_reported(session):
    broken = """
def build_features(prices):
    return prices["no_such_column"].to_frame()
"""
    outcome = train(session, request(session, broken, "broken.py"))
    assert not outcome.ok and "KeyError" in outcome.message


def test_exact_repeat_is_reused_without_budget(session):
    first = train(session, request(session))
    assert first.ok and session.budget.runs_used == 1
    again = train(session, request(session))
    assert again.ok and again.reused and again.record.run_id == first.record.run_id
    assert session.budget.runs_used == 1
    # A different setting is a new run.
    changed = train(session, request(session, params={"alpha": 10.0}))
    assert changed.ok and not changed.reused and session.budget.runs_used == 2


def test_run_budget_stops_training(session):
    session.budget.runs_used = session.config.max_runs
    outcome = train(session, request(session))
    assert not outcome.ok and "budget" in outcome.message.lower() and outcome.record is None
    assert session.log.runs() == {}


def test_timeout_kills_the_run(tmp_path):
    from agent.session import Session

    session = Session.create(make_config(tmp_path, train_timeout_s=2))
    slow = """
def build_features(prices):
    total = 0
    while True:
        total += 1
"""
    outcome = train(session, request(session, slow, "slow.py"))
    assert not outcome.ok and "timed out" in outcome.message


def test_baseline_is_free_and_trained_once(session):
    record = ensure_baseline(session)
    assert record.baseline and record.evaluated and record.model == "signal"
    assert session.budget.runs_used == 0
    assert (session.config.sandbox_dir / BASELINE_FILE).is_file()
    again = ensure_baseline(session)
    assert again.run_id == record.run_id and len(session.log.runs()) == 1


def test_similarity_between_runs(session):
    a = train(session, request(session, model="signal", params={"weights": {"mom": 1.0}}))
    b = train(session, request(session, model="signal", params={"weights": {"mom": 2.0}}))
    c = train(session, request(session, model="signal", params={"weights": {"mom": -1.0}}))
    assert prediction_similarity(session, a.record.run_id, b.record.run_id) == pytest.approx(1.0)
    assert prediction_similarity(session, a.record.run_id, c.record.run_id) == pytest.approx(-1.0)
    assert prediction_similarity(session, a.record.run_id, "r999") is None


def test_resolve_in_sandbox(tmp_path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    assert (
        resolve_in_sandbox(sandbox, "strategies/a.py") == sandbox.resolve() / "strategies" / "a.py"
    )
    for bad in ("../x.py", "/etc/passwd", "", "   ", "strategies/../../x.py"):
        with pytest.raises(RequestError):
            resolve_in_sandbox(sandbox, bad)


def test_a_run_folder_left_by_a_crash_does_not_block_the_next_run(session):
    """An interrupted run leaves a folder with no log entry. The next run skips it."""
    stale = session.config.runs_dir / "r001"
    stale.mkdir(parents=True)
    (stale / "job.json").write_text("{}")
    outcome = train(session, request(session, model="signal"))
    assert outcome.ok, outcome.message
    assert outcome.record.run_id == "r002"
    assert (stale / "job.json").read_text() == "{}"
    again = train(session, request(session, model="signal", horizon=5))
    assert again.ok and again.record.run_id == "r003"


def test_state_cached_between_calls_cannot_hide_lookahead(session):
    """Remember the full history on the first call, serve it on the truncated ones."""
    sneaky = """
CACHE = {}

def build_features(prices):
    if "full" not in CACHE:
        close = prices["close"].groupby(level="ticker")
        CACHE["full"] = (close.shift(-5) / prices["close"] - 1).rename("f")
    return CACHE["full"].reindex(prices.index).to_frame()
"""
    outcome = train(session, request(session, sneaky, "sneaky.py", model="signal"))
    assert not outcome.ok and "Look-ahead" in outcome.message


def test_custom_model_that_peeks_across_days_is_caught(session):
    """Honest features, but predict() ranks each row against the whole batch,
    so a day's score depends on later days. Only the prediction replay sees it."""
    source = (
        MOMENTUM
        + """
import numpy as np

class BatchModel:
    def fit(self, x, y):
        return self

    def predict(self, x):
        first = np.nan_to_num(x[:, 0])
        return first - first.mean()

def build_model(params):
    return BatchModel()
"""
    )
    outcome = train(session, request(session, source, "batch.py", model="custom", target="raw"))
    assert not outcome.ok
    assert "Look-ahead detected in the predictions" in outcome.message


def test_custom_models_get_arrays_not_dates(session):
    source = (
        MOMENTUM
        + """
import numpy as np

class Model:
    def fit(self, x, y):
        assert type(x) is np.ndarray and type(y) is np.ndarray
        return self

    def predict(self, x):
        assert type(x) is np.ndarray
        return x[:, 0]

def build_model(params):
    return Model()
"""
    )
    outcome = train(session, request(session, source, "arrays.py", model="custom"))
    assert outcome.ok, outcome.message


def test_the_private_temp_folder_is_cleaned_up(session):
    outcome = train(session, request(session, model="lightgbm", params={"n_estimators": 10}))
    assert outcome.ok, outcome.message
    run_dir = session.config.runs_dir / outcome.record.run_id
    assert not (run_dir / "tmp").exists()
    job = json.loads((run_dir / "job.json").read_text())
    assert job["private_dirs"] and job["protected_dirs"]

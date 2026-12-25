"""End-to-end training runs through the real subprocess, on demo data."""

import json
import os
import site
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import agent.training as training
from agent.strategy_check import StrategyError, find_problems
from agent.training import (
    BASELINE_FILE,
    CUT_SHORT,
    RequestError,
    TrainRequest,
    ensure_baseline,
    evaluate_run,
    load_predictions,
    prediction_similarity,
    resolve_in_sandbox,
    ticker_seed,
    train,
    validate_run,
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
    # The model the researcher is shown was fitted on fit alone; the one kept
    # for the shortlist was refitted on fit and dev together.
    refit = record.train["validation_fit"]
    assert refit["ok"] and refit["n_train_rows"] > record.train["n_train_rows"] + 5000
    assert refit["lookahead_check"].startswith("passed") and refit["validation_days"] > 900
    assert set(record.train["importance"]) == {"mom", "rev"}
    assert session.budget.runs_used == 1

    run_dir = session.config.runs_dir / "r001"
    assert (run_dir / "strategy.py").read_text() == MOMENTUM
    job = json.loads((run_dir / "job.json").read_text())
    assert "test_start" not in job["splits"]
    # How tickers were relabelled is not written where strategy code could read it.
    assert "ticker_seed" not in json.dumps(job)

    # One file of scores per window, each inside its window, with the real tickers back.
    splits = session.splits
    real = set(session.prices().index.get_level_values("ticker"))
    for split, start, end in (
        ("dev", splits.dev_start, splits.dev_end),
        ("validation", splits.validation_start, splits.validation_end),
    ):
        scores = load_predictions(session, "r001", split)
        dates = scores.index.get_level_values("date")
        assert dates.min() >= pd.Timestamp(start) and dates.max() <= pd.Timestamp(end)
        assert dates.max() < pd.Timestamp(splits.test_start)
        assert scores.notna().mean() > 0.95
        assert set(scores.index.get_level_values("ticker")) == real

    record, cached = evaluate_run(session, "r001")
    assert not cached and record.evaluated and record.valid
    assert record.metrics["split"] == "dev" and not record.validated
    assert {"ic", "sharpe", "cagr", "max_drawdown", "turnover"} <= set(record.metrics)
    again, cached = evaluate_run(session, "r001")
    assert cached and again.metrics == record.metrics
    # The log on disk has exactly one run and one evaluation, on dev.
    events = session.log.events()
    kinds = [e["kind"] for e in events]
    assert kinds.count("run") == 1 and kinds.count("eval") == 1
    assert [e["split"] for e in events if e["kind"] == "eval"] == ["dev"]

    # Validation is a separate, explicit step, taken once.
    record, cached = validate_run(session, "r001")
    assert not cached and record.validated and record.validation["split"] == "validation"
    assert record.metrics["split"] == "dev"  # the dev result is untouched
    _, cached = validate_run(session, "r001")
    assert cached
    assert [e["split"] for e in session.log.events() if e["kind"] == "eval"] == [
        "dev",
        "validation",
    ]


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
    # Only the neural net stops early, and it says how it split the days.
    assert ("early_stopping" in outcome.record.train) == (model == "mlp")


def test_the_neural_net_stops_early_on_the_last_days_of_its_window(session):
    params = {"max_iter": 30, "hidden_layer_sizes": [8]}
    outcome = train(session, request(session, model="mlp", params=params, horizon=10))
    assert outcome.ok, outcome.message
    info = outcome.record.train
    stopping = info["early_stopping"]
    assert stopping["used"] is True
    # A gap as long as the label horizon lies between the days it trains on
    # and the days it is watched on, and together they are the labelled days.
    assert stopping["gap_days"] == 10
    assert stopping["fit_days"] + 10 + stopping["holdout_days"] == info["n_train_days"]
    assert stopping["holdout_days"] == round(info["n_train_days"] * 0.1)
    assert 1 <= stopping["best_epoch"] <= stopping["epochs"] <= 30

    # Asked not to stop early, it is the plain net and holds nothing out.
    plain = train(
        session,
        request(session, model="mlp", params={**params, "early_stopping": False}, horizon=10),
    )
    assert plain.ok and "early_stopping" not in plain.record.train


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
    assert not list((session.config.runs_dir / record.run_id).glob("*.parquet"))
    with pytest.raises(RequestError):
        evaluate_run(session, record.run_id)
    with pytest.raises(RequestError):
        validate_run(session, record.run_id)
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


def test_a_signal_with_other_label_settings_is_the_same_run(session):
    """Nothing is fitted, so target and horizon cannot change a signal's scores."""
    weights = {"weights": {"mom": 1.0}}
    first = train(session, request(session, model="signal", params=weights))
    assert first.ok and session.budget.runs_used == 1
    for labels in ({"horizon": 5}, {"target": "xs_rank"}, {"target": "raw", "horizon": 1}):
        again = train(session, request(session, model="signal", params=weights, **labels))
        assert again.reused and again.record.run_id == first.record.run_id
        assert "target and horizon do not change its scores" in again.message
    assert session.budget.runs_used == 1 and len(session.log.runs()) == 1
    # An exact repeat needs no explanation, and other settings are still new runs.
    same = train(session, request(session, model="signal", params=weights))
    assert same.reused and "not fitted" not in same.message
    smoothed = train(session, request(session, model="signal", params=weights, smooth_halflife=5))
    assert smoothed.ok and not smoothed.reused and session.budget.runs_used == 2


def test_label_settings_still_make_a_fitted_model_a_new_run(session):
    first = train(session, request(session, horizon=21))
    shorter = train(session, request(session, horizon=5))
    ranked = train(session, request(session, horizon=21, target="xs_rank"))
    assert first.ok and shorter.ok and ranked.ok
    assert not shorter.reused and not ranked.reused and session.budget.runs_used == 3
    ids = {first.record.run_id, shorter.record.run_id, ranked.record.run_id}
    assert len(ids) == 3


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
    again = train(session, request(session, model="signal", smooth_halflife=5))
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


def test_a_custom_model_is_asked_for_one_day_at_a_time(session):
    """predict() centres its scores on everything it is handed. Handed a whole block, a day's
    score would depend on later days. It is handed one day, so this is centring within the day."""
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
    assert outcome.ok, outcome.message
    assert "passed" in outcome.record.train["lookahead_check"]
    scores = load_predictions(session, outcome.record.run_id, "dev")
    assert scores.groupby(level="date").mean().abs().max() < 1e-9
    assert scores.groupby(level="date").std().min() > 0


def test_a_custom_model_cannot_reach_a_later_day_through_the_rows_it_is_handed(session):
    """A model that tries to add the feature values from two days ahead to its scores.

    With a block of several days in hand it would find them two days further
    down. It never has more than a day, so it gets the same scores as the
    honest model next to it.
    """
    body = """
import numpy as np

class Model:
    def __init__(self, peek):
        self.peek = peek

    def fit(self, x, y):
        return self

    def predict(self, x):
        today = np.nan_to_num(x[:, 0])
        score = -today
        if self.peek:
            per_day = 12
            later = np.roll(today, -2 * per_day)
            later[max(0, len(today) - 2 * per_day):] = 0.0
            score = score + 0.25 * later
        return score

def build_model(params):
    return Model(bool(params.get("peek")))
"""
    honest = train(
        session, request(session, MOMENTUM + body, "peek.py", model="custom", params={"peek": 0})
    )
    peeking = train(
        session, request(session, MOMENTUM + body, "peek.py", model="custom", params={"peek": 1})
    )
    assert honest.ok and peeking.ok, honest.message + peeking.message
    assert honest.record.run_id != peeking.record.run_id
    pd.testing.assert_series_equal(
        load_predictions(session, honest.record.run_id, "dev"),
        load_predictions(session, peeking.record.run_id, "dev"),
    )


def test_predict_has_to_answer_for_every_row_of_the_day(session):
    source = (
        MOMENTUM
        + """
import numpy as np

class Model:
    def fit(self, x, y):
        return self

    def predict(self, x):
        return np.zeros(len(x) - 1)

def build_model(params):
    return Model()
"""
    )
    outcome = train(session, request(session, source, "short.py", model="custom"))
    assert not outcome.ok and "one value per row" in outcome.message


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


# --- hindsight guards ---------------------------------------------------------------
SEES_ONLY_IDS = """
import pandas as pd

def build_features(prices):
    names = prices.index.get_level_values("ticker").unique()
    assert len(names) == 12 and all(n.startswith("id") and n[2:].isdigit() for n in names), names
    assert prices.index.is_monotonic_increasing
    close = prices["close"].groupby(level="ticker")
    return (close.shift(21) / close.shift(252) - 1).rename("mom").to_frame()
"""


def test_strategy_code_sees_ids_not_tickers(session):
    outcome = train(session, request(session, SEES_ONLY_IDS, "ids.py", model="signal"))
    assert outcome.ok, outcome.message
    stored = load_predictions(session, outcome.record.run_id)
    assert set(stored.index.get_level_values("ticker")) == {f"S{i:02d}" for i in range(12)}


def test_a_table_of_remembered_winners_cannot_be_used(session):
    """The hindsight strategy from the review: one hard-coded number per ticker."""
    table = {f"S{i:02d}": float(i) for i in range(12)}
    source = f"""
import pandas as pd

KNOWN = {table!r}

def build_features(prices):
    names = prices.index.get_level_values("ticker")
    return pd.Series([KNOWN[n] for n in names], index=prices.index, name="tilt").to_frame()
"""
    outcome = train(session, request(session, source, "winners.py", model="signal"))
    assert not outcome.ok and "KeyError" in outcome.message and "'id0" in outcome.message


@pytest.mark.parametrize(
    "line",
    [
        'crash = dates >= "2020-02-20"',
        "crash = dates >= pd.Timestamp(2020, 2, 20)",
        "crash = dates.year == 2022",
        'crash = prices.loc["2021":].index',
    ],
)
def test_strategies_that_name_a_date_are_rejected_before_they_run(session, line):
    source = f"""
import pandas as pd

def build_features(prices):
    dates = prices.index.get_level_values("date")
    {line}
    close = prices["close"].groupby(level="ticker")
    return (close.shift(21) / close.shift(252) - 1).rename("mom").to_frame()
"""
    with pytest.raises(StrategyError, match="point in history"):
        train(session, request(session, source, "dates.py", model="signal"))
    assert session.budget.runs_used == 0 and session.log.runs() == {}


def test_ticker_labels_depend_on_a_secret_and_on_the_source(session, tmp_path):
    from agent.session import Session

    first = ticker_seed(session, MOMENTUM)
    assert first == ticker_seed(session, MOMENTUM)  # same file, same labels: repeatable
    assert first != ticker_seed(session, MOMENTUM + "# edited\n")
    other = Session.create(make_config(tmp_path / "other"))
    assert first != ticker_seed(other, MOMENTUM)  # another workspace, another secret
    salt = session.config.ticker_salt_path
    assert salt.is_file() and session.config.state_dir in salt.parents  # out of the sandbox


def test_relabelling_does_not_change_the_scores(session, tmp_path):
    """Two workspaces label the tickers differently and must store the same scores."""
    from agent.session import Session

    other = Session.create(make_config(tmp_path / "other"))
    assert ticker_seed(session, MOMENTUM) != ticker_seed(other, MOMENTUM)
    weights = {"weights": {"mom": 1.0, "rev": 0.5}}
    one = train(session, request(session, model="signal", params=weights, smooth_halflife=5))
    two = train(other, request(other, model="signal", params=weights, smooth_halflife=5))
    assert one.ok and two.ok
    for split in ("dev", "validation"):
        pd.testing.assert_series_equal(
            load_predictions(session, one.record.run_id, split),
            load_predictions(other, two.record.run_id, split),
            rtol=1e-9,
        )


def test_the_dev_model_is_fitted_before_dev_starts(session):
    outcome = train(session, request(session, horizon=21))
    assert outcome.ok, outcome.message
    info = outcome.record.train
    days = session.prices().index.get_level_values("date").unique()
    periods = session.dev_periods()
    assert [fit["fit_end"] for fit in info["periods"]] == [p.fit_end for p in periods]
    for fit, period in zip(info["periods"], periods, strict=True):
        fit_days = days[days <= pd.Timestamp(period.fit_end)]
        # Labels come from fit-window prices only, so the last horizon + 1 days
        # of the window cannot be trained on.
        assert 0 < fit["n_train_days"] <= len(fit_days) - 22
        assert fit["pred_days"] == len(
            days[(days >= pd.Timestamp(period.start)) & (days <= pd.Timestamp(period.end))]
        )
    # The figures at the top describe the last fit.
    assert info["n_train_days"] == info["periods"][-1]["n_train_days"]
    assert info["dev_days"] == len(
        days[
            (days >= pd.Timestamp(session.dev_start()))
            & (days <= pd.Timestamp(session.splits.dev_end))
        ]
    )


# --- nothing from the validation period can get back to the researcher ---


def test_the_process_the_researcher_hears_from_has_no_prices_after_dev(session):
    """An error message is a way out for whatever strategy code can see, so the
    process whose errors are shown is not given the validation period at all."""
    source = """
def build_features(prices):
    last = prices.index.get_level_values("date").max()
    raise ValueError("last day seen: " + str(last.date()))
"""
    outcome = train(session, request(session, source, "tell.py"))
    assert not outcome.ok and "last day seen: " in outcome.message
    last_seen = outcome.message.split("last day seen: ")[1][:10]
    assert last_seen <= session.splits.dev_end < session.splits.validation_start
    assert last_seen > session.splits.dev_start


def test_a_failure_in_the_validation_refit_never_reaches_the_researcher(session):
    """Code that misbehaves only once it holds validation-period prices. The
    researcher is told the run trained; the human's report says what happened."""
    import asyncio

    from agent.report import build_report
    from agent.research_log import summarize
    from agent.shortlist import score_shortlist
    from agent.tools import ResearchTools

    days = session.prices().index.get_level_values("date").unique()
    dev_days_and_before = int((days <= pd.Timestamp(session.splits.dev_end)).sum())
    source = MOMENTUM.replace(
        '    close = prices["close"]',
        f"    if prices.index.get_level_values('date').nunique() > {dev_days_and_before}:\n"
        "        raise ValueError('LEAK-OF-WHAT-VALIDATION-LOOKED-LIKE')\n"
        '    close = prices["close"]',
    )
    ensure_baseline(session)
    file = write_strategy(session, "late.py", source)
    tools = ResearchTools(session)
    args = {"strategy_file": file, "model": "signal", "hypothesis": "x", "params": {}}
    reply = asyncio.run(tools.train_model(args))
    shown = reply["content"][0]["text"]
    assert "is_error" not in reply and "Trained r002" in shown
    assert "LEAK" not in shown and "validation_fit" not in shown

    record = session.log.runs()["r002"]
    refit = record.train["validation_fit"]
    assert record.status == "trained" and refit["ok"] is False
    assert "LEAK-OF-WHAT-VALIDATION-LOOKED-LIKE" in refit["error"]
    run_dir = session.config.runs_dir / "r002"
    assert (run_dir / "dev_predictions.parquet").is_file()
    assert not (run_dir / "validation_predictions.parquet").exists()
    assert not (run_dir / "validation_fit").exists()

    # Dev scoring works as for any run, and still says nothing.
    shown = asyncio.run(tools.evaluate({"run_id": "r002"}))["content"][0]["text"]
    assert "r002 on dev" in shown and "LEAK" not in shown
    assert "LEAK" not in summarize(session.log, "sharpe", data_tag=session.data_tag())
    assert "LEAK" not in asyncio.run(tools.read_research_log({}))["content"][0]["text"]

    # It cannot be shortlisted, and the human is told why.
    assert "r002" not in score_shortlist(session)["shortlist"]
    with pytest.raises(FileNotFoundError):
        validate_run(session, "r002")
    report = build_report(session, {"stop_reason": "test"})
    assert "The fit for validation failed" in report
    assert "LEAK-OF-WHAT-VALIDATION-LOOKED-LIKE" in report


def test_the_validation_refit_cannot_be_fed_by_the_dev_phase(session, monkeypatch):
    """Whatever sits where the validation scores go before the refit starts is removed."""
    import agent.training as training_module

    real = training_module._validation_phase

    def planted(dev_job, source, timeout_s, seed):
        run_dir = session.config.runs_dir / "r001"
        (run_dir / "validation_predictions.parquet").write_bytes(b"planted")
        (run_dir / "validation_fit").mkdir()
        (run_dir / "validation_fit" / "strategy.py").write_text("raise SystemExit")
        (run_dir / "strategy.py").write_text("raise SystemExit")  # the dev copy, tampered with
        return real(dev_job, source, timeout_s, seed)

    monkeypatch.setattr(training_module, "_validation_phase", planted)
    outcome = train(session, request(session))
    assert outcome.ok and outcome.record.train["validation_fit"]["ok"]
    scores = load_predictions(session, "r001", "validation")
    assert len(scores) > 1000


def only_with_validation_prices(session, lines):
    """MOMENTUM with ``lines`` run first, but only once the validation period is in the prices."""
    days = session.prices().index.get_level_values("date").unique()
    dev_days_and_before = int((days <= pd.Timestamp(session.splits.dev_end)).sum())
    indented = "".join(f"        {line}\n" for line in lines)
    return MOMENTUM.replace(
        '    close = prices["close"]',
        f"    if prices.index.get_level_values('date').nunique() > {dev_days_and_before}:\n"
        f'{indented}    close = prices["close"]',
    )


def test_validation_code_cannot_pass_for_a_stop_of_the_search(session):
    """A run that a stop ended in its second phase is recorded as failed. If that
    were read from the phase's error text, code that had seen validation prices
    could raise an error with that text when it liked what it saw, and "failed:
    cut short" or "Trained" would be one bit about validation for the researcher."""
    name, message = CUT_SHORT.split(": ", 1)
    source = only_with_validation_prices(
        session, [f"Stop = type({name!r}, (Exception,), {{}})", f"raise Stop({message!r})"]
    )
    assert find_problems(source) == []  # nothing the static check objects to
    outcome = train(session, request(session, source, "forged.py"))
    assert outcome.ok and outcome.message.startswith("Trained r001 in ")
    record = outcome.record
    refit = record.train["validation_fit"]
    # The text is the one a stop leaves, to the letter. It decides nothing.
    assert record.status == "trained" and record.error is None
    assert refit["ok"] is False and refit["error"] == CUT_SHORT
    assert training.CUT_SHORT_KEY not in refit and not training.was_cut_short(refit)


def launch_that(session, monkeypatch, in_validation):
    """Have ``in_validation(job_path)`` stand in for the process of the validation phase."""
    real = training._launch

    def launch(job_path, timeout_s, n_jobs, tmp_dir, seed=0):
        if job_path.parent.name == training.VALIDATION_WORK_DIR:
            return in_validation(job_path)
        return real(job_path, timeout_s, n_jobs, tmp_dir, seed)

    monkeypatch.setattr(training, "_launch", launch)


def test_a_stop_in_the_second_phase_is_known_by_what_the_harness_saw(session, monkeypatch):
    launch_that(session, monkeypatch, lambda job_path: (None, "", True))
    outcome = train(session, request(session))
    assert not outcome.ok and outcome.record.status == "failed"
    assert outcome.record.error == CUT_SHORT
    assert outcome.record.train["validation_fit"][training.CUT_SHORT_KEY] is True
    monkeypatch.undo()
    again = train(session, request(session))
    assert again.ok and not again.reused  # not answered from the log as a repeat


def test_a_result_file_cannot_say_how_its_phase_ended(session, monkeypatch):
    """Whether a stop or the time limit ended a phase is what the parent saw.
    A result file that claims either is not believed."""

    def claims(job_path):
        told = {"ok": False, "error": CUT_SHORT, "cut_short": True, "timed_out": True}
        (job_path.parent / "result.json").write_text(json.dumps(told))
        return 0, "", False

    launch_that(session, monkeypatch, claims)
    outcome = train(session, request(session))
    refit = outcome.record.train["validation_fit"]
    assert outcome.ok and outcome.record.status == "trained"
    assert refit["ok"] is False and "cut_short" not in refit and "timed_out" not in refit

    # And the time limit, which the parent does see, is passed on as such.
    launch_that(session, monkeypatch, lambda job_path: (None, "", False))
    outcome = train(session, request(session, name="again.py", horizon=5))
    refit = outcome.record.train["validation_fit"]
    assert outcome.ok and refit["ok"] is False and refit[training.TIMED_OUT_KEY] is True
    assert training.CUT_SHORT_KEY not in refit


def deep(job_path):
    (job_path.parent / "result.json").write_text("[" * 200_000 + "]" * 200_000)


def not_text(job_path):
    (job_path.parent / "result.json").write_bytes(b"\xff\xfe\x00{")


def a_link(job_path):
    target = job_path.parent / "elsewhere.json"
    target.write_text(json.dumps({"ok": True}))
    (job_path.parent / "result.json").symlink_to(target)


def a_folder(job_path):
    (job_path.parent / "result.json").mkdir()


def too_large(job_path):
    with (job_path.parent / "result.json").open("wb") as handle:
        handle.truncate(training.MAX_RESULT_BYTES + 1)


def odd_values(job_path):
    nested: list = []
    for _ in range(200):
        nested = [nested]
    told = {"ok": True, "periods": nested, "isolation": {"a": nested}, "n_train_rows": "many"}
    (job_path.parent / "result.json").write_text(json.dumps(told))
    scores = pd.DataFrame({"date": ["2020-01-02"], "ticker": ["S00"], "score": [1.0]})
    scores.to_parquet(job_path.parent / "validation_predictions.parquet")


@pytest.mark.parametrize("left", [deep, not_text, a_link, a_folder, too_large, odd_values])
def test_whatever_the_validation_phase_leaves_behind_the_run_is_reported_as_trained(
    session, monkeypatch, left
):
    """The folder of the validation phase is writable for its strategy code. If
    the process dies there, what the code left as its result is what the parent
    finds. An error raised while reading it would reach the researcher in place
    of "Trained", and so would be a message from the validation phase."""

    def died(job_path):
        left(job_path)
        return -9, "", False

    launch_that(session, monkeypatch, died)
    outcome = train(session, request(session))
    assert outcome.ok and outcome.message.startswith("Trained r001 in ")
    assert outcome.record.status == "trained"
    assert training.CUT_SHORT_KEY not in outcome.record.train["validation_fit"]
    # The log took the run, and reads back.
    assert session.log.runs()["r001"].train["validation_fit"] is not None


def test_the_researcher_is_told_the_time_of_the_dev_phase_only(session, monkeypatch):
    def slow(job_path):
        return None, "", False

    durations = iter([1.5, 77.7])
    real = training._run_phase

    def timed(job, timeout_s, seed):
        result, _ = real(job, timeout_s, seed)
        return result, next(durations)

    monkeypatch.setattr(training, "_run_phase", timed)
    launch_that(session, monkeypatch, slow)
    outcome = train(session, request(session))
    assert outcome.message == "Trained r001 in 1.5s."
    assert outcome.record.train["duration_s"] == 1.5
    assert outcome.record.train["validation_fit"]["duration_s"] == 77.7


# --- the environment of the training process ---


def test_the_training_process_gets_no_keys_and_the_folders_python_needs(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-not-for-strategy-code")
    monkeypatch.setenv("SHARADAR_API_KEY", "not-for-strategy-code")
    # What Windows sets, and what a Python there needs to find its packages
    # and the system's libraries.
    windows = {
        "APPDATA": r"C:\Users\me\AppData\Roaming",
        "LOCALAPPDATA": r"C:\Users\me\AppData\Local",
        "PYTHONUSERBASE": r"D:\python-user",
        "SYSTEMROOT": r"C:\Windows",
        "USERPROFILE": r"C:\Users\me",
        "PATHEXT": ".COM;.EXE;.BAT",
        "COMSPEC": r"C:\Windows\system32\cmd.exe",
        "NUMBER_OF_PROCESSORS": "8",
        "PROCESSOR_ARCHITECTURE": "AMD64",
    }
    for name, value in windows.items():
        monkeypatch.setenv(name, value)
    env = training._runner_env(2, tmp_path)
    assert not [name for name in env if "KEY" in name or "TOKEN" in name or "SECRET" in name]
    assert {name: env[name] for name in windows} == windows
    assert "PATH" in env and env["TEMP"] == env["TMP"] == env["TMPDIR"] == str(tmp_path)


def test_the_training_process_finds_packages_installed_for_one_user(monkeypatch, tmp_path):
    """`pip install --user` puts packages in a folder Python finds through the
    environment: PYTHONUSERBASE, and on Windows APPDATA. A training process
    started without them fails on its first import."""
    if not site.ENABLE_USER_SITE:
        pytest.skip("this Python does not look for per-user packages (a virtual environment)")
    monkeypatch.setenv("PYTHONUSERBASE", str(tmp_path / "user base"))

    def child(code, env):
        command = [sys.executable, "-c", code]
        return subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True)

    where = child("import site; print(site.getusersitepackages())", dict(os.environ))
    packages = Path(where.stdout.strip())
    assert tmp_path in packages.parents, where
    packages.mkdir(parents=True)
    (packages / "only_for_this_user.py").write_text("VALUE = 41\n")

    wanted = "import only_for_this_user; print(only_for_this_user.VALUE)"
    assert child(wanted, dict(os.environ)).stdout.strip() == "41"  # the parent's kind of process
    env = training._runner_env(1, tmp_path / "tmp")
    found = child(wanted, env)
    assert found.stdout.strip() == "41", found.stderr
    # Without the name the folder is not looked in: that is what the test is about.
    del env["PYTHONUSERBASE"]
    assert "ModuleNotFoundError" in child(wanted, env).stderr

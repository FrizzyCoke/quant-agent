"""Daily predictions (agent/predict.py), on demo prices.

One workspace is made once: a buy-only session with the market baseline, a
fitted model, two signals, two blends of the signals and a run that trades
the fitted model by other rules. Each test follows one of them on a copy.
The demo prices end in 2025, so "today" is a day given with ``--as-of``.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import referee.evaluate
import referee.splits
from agent import predict, runner
from agent.blend import make_blend
from agent.blendmath import parse_recipe
from agent.config import Period
from agent.interfaces import load_backend
from agent.run import data_settings
from agent.runner import LIVE_PREDICTIONS, VALIDATION_PREDICTIONS
from agent.session import Session
from agent.traderules import apply_rules
from agent.training import (
    CUT_SHORT,
    MAX_SMOOTH_HALFLIFE,
    TrainRequest,
    ensure_baseline,
    evaluate_run,
    load_predictions,
    ticker_seed,
    train,
)
from agent_tests.helpers import LOOKBACKS, MOMENTUM, make_config, write_strategy
from data import store
from data.loader import load_prices
from data.seal import PREDICTION_INPUTS, SealedTestError
from referee.portfolio import build_book

SETTINGS = dict(start="2010-01-01", max_runs=30, book="long_only")
FITTED, SLOW, FAST, BLEND, SMOOTH_BLEND, OTHER_RULES, TREES, LONG_BLEND = (
    "r002",
    "r003",
    "r004",
    "r005",
    "r006",
    "r007",
    "r008",
    "r009",
)
DAY1, DAY2, DAY3, DAY4 = "2025-06-02", "2025-06-03", "2025-06-04", "2025-06-05"


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """The workspace every test starts from a copy of."""
    config = make_config(tmp_path_factory.mktemp("predict"), **SETTINGS)
    session = Session.create(config)
    # What agent.run writes when a session starts: the settings a later
    # command finds the session's data by.
    session.log.append("session", event="start", data=data_settings(config))
    ensure_baseline(session)  # r001, the market
    momentum = write_strategy(session, "mom.py", MOMENTUM)
    lookbacks = write_strategy(session, "look.py", LOOKBACKS)
    requests = [
        TrainRequest(strategy_file=momentum, model="ridge", params={"alpha": 1.0}, hypothesis="h"),
        TrainRequest(
            strategy_file=lookbacks,
            model="signal",
            params={"weights": {"m12": 1.0}},
            hypothesis="h",
            smooth_halflife=5.0,
        ),
        TrainRequest(
            strategy_file=lookbacks, model="signal", params={"weights": {"m3": 1.0}}, hypothesis="h"
        ),
    ]
    for request in requests:
        outcome = train(session, request)
        assert outcome.ok, outcome.message
        evaluate_run(session, outcome.record.run_id)
    for halflife in (0.0, 3.0):
        recipe = parse_recipe(
            {"members": [SLOW, FAST], "smooth_halflife": halflife}, MAX_SMOOTH_HALFLIFE
        )
        outcome = make_blend(session, recipe, "two speeds")
        assert outcome.ok, outcome.message
    outcome = apply_rules(session, FITTED, {"hold": 0.3, "keep": 0.5, "weighting": "rank"}, "h")
    assert outcome.ok, outcome.message
    # Trees, whose fit depends on the order of the rows; and a blend with a
    # fitted member that is smoothed over months, across the days models change.
    outcome = train(
        session,
        TrainRequest(
            strategy_file=momentum,
            model="lightgbm",
            params={"n_estimators": 30, "num_leaves": 7},
            hypothesis="h",
        ),
    )
    assert outcome.ok, outcome.message
    recipe = parse_recipe({"members": [FITTED, SLOW], "smooth_halflife": 20.0}, MAX_SMOOTH_HALFLIFE)
    outcome = make_blend(session, recipe, "slow blend")
    assert outcome.ok, outcome.message
    assert list(session.log.runs()) == [f"r{n:03d}" for n in range(1, 10)]
    return config


@pytest.fixture
def workdir(made, tmp_path):
    shutil.copytree(made.workdir, tmp_path / "ws")
    return tmp_path / "ws"


def run(workdir, *argv, now=None):
    return predict.main(["--workdir", str(workdir), *argv], now=now)


def record_of(workdir):
    return predict.read_record(workdir / "predictions")


def picks_of(workdir, day):
    return predict.read_picks(workdir / "predictions" / "picks" / f"{day}.csv").set_index("ticker")


def open_session(workdir, tmp_path, **overrides):
    """A session on the workspace with the panel predictions are made from, on disk."""
    config = make_config(tmp_path, **{**SETTINGS, **overrides})
    session = Session.create(
        config, load_backend(config.state_dir / "demo_cache", with_recent=True)
    )
    panel = session.backend.load_recent_prices(tickers=config.tickers, start=config.start)
    path = config.state_dir / predict.WORK_DIR / "prices.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(path)
    days = panel.index.get_level_values("date").unique().sort_values()
    return session, path, days


# --- the scores are the tested ones -------------------------------------------------
@pytest.mark.parametrize("run_id", [FITTED, SLOW, BLEND, OTHER_RULES, TREES])
def test_the_live_path_makes_the_scores_the_run_was_tested_with(workdir, tmp_path, run_id):
    """Fed the days of validation, the code that makes tomorrow's scores gives
    back, to the last digit, what the run stored when it was trained."""
    session, prices_path, days = open_session(workdir, tmp_path)
    following, sources = predict.prepare_following(session.config, run_id, 1)
    stored = load_predictions(session, run_id, "validation")
    # In the first period, on the first day of the second, early in it, and on its last day.
    for day in ("2020-06-01", "2022-01-03", "2022-03-15", "2023-11-24"):
        made_scores, _ = predict.make_scores(
            session, following, sources, prices_path, days, pd.Timestamp(day)
        )
        new = predict.scores_on(made_scores, pd.Timestamp(day))
        old = stored.xs(pd.Timestamp(day), level="date").dropna()
        assert len(new) == len(old) == 12
        pd.testing.assert_series_equal(
            new.sort_index(), old.sort_index(), check_names=False, rtol=1e-12, atol=1e-12
        )
        # Nothing after the day asked for was looked at.
        assert made_scores.index.get_level_values("date").max() == pd.Timestamp(day)


def test_the_check_at_the_start_compares_scores_with_scores(workdir, tmp_path):
    session, prices_path, days = open_session(workdir, tmp_path)
    for run_id, exact in ((FITTED, True), (SMOOTH_BLEND, False)):
        following, sources = predict.prepare_following(session.config, run_id, 1)
        check = predict.self_check(session, following, sources, prices_path, days)
        assert check["status"] == "passed" and check["day"] == "2023-11-24"
        assert check["stocks_compared"] == check["stocks_stored"] == check["stocks_made"] == 12
        # A blend's own smoothing starts from six half-lives back here and
        # from the start of validation in the stored scores: all but equal.
        assert check["rank_correlation"] == 1.0 if exact else check["rank_correlation"] > 0.99


def test_a_run_whose_scores_cannot_be_reproduced_is_not_followed(workdir, capsys):
    # The stored scores are turned upside down: what this command makes no
    # longer agrees with what the run is supposed to have been tested with.
    path = workdir / "state" / "runs" / FITTED / VALIDATION_PREDICTIONS
    stored = pd.read_parquet(path)
    stored["score"] = -stored["score"]
    stored.to_parquet(path, index=False)
    assert run(workdir, "--run", FITTED, "--as-of", DAY1) == 2
    assert "the check did not pass" in capsys.readouterr().err
    assert not (workdir / "predictions").exists()
    assert not (workdir / "state" / predict.WORK_DIR).exists()
    # Knowing why, the person can go on.
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check") == 0
    following = predict.read_following(workdir / "predictions")
    assert following["check"] == {"status": "skipped", "why": "--no-check"}


# --- the fit ------------------------------------------------------------------------
def test_the_fit_is_a_live_job_with_the_guards_of_a_training_run(workdir, tmp_path, monkeypatch):
    session, prices_path, days = open_session(workdir, tmp_path)
    following, sources = predict.prepare_following(session.config, FITTED, 1)
    seen = {}
    real = predict._run_phase

    def spy(job, timeout, seed):
        seen.update(job=job, timeout=timeout, seed=seed)
        return real(job, timeout, seed)

    monkeypatch.setattr(predict, "_run_phase", spy)
    period = session.backend.live_period("2025-06-02")
    assert period == Period("2023-11-26", "2024-01-01", "2025-12-31")
    research = tmp_path / "research_cache"
    scores, fits = predict.make_scores(
        session, following, sources, prices_path, days, pd.Timestamp("2025-06-02"), [research]
    )
    job = seen["job"]
    assert job["phase"] == "live" and job["model"] == "ridge" and job["seed"] == 0
    assert job["periods"] == {
        "live": [{"fit_end": "2023-11-26", "start": "2024-01-01", "end": "2025-06-02"}]
    }
    # The tickers are hidden with the labels the run was trained with.
    assert seen["seed"] == ticker_seed(session, sources[FITTED])
    assert seen["timeout"] == session.config.train_timeout_s
    protected = set(job["protected_dirs"])
    for folder in (
        session.config.predictions_dir,
        session.config.state_dir,
        session.config.state_dir / "demo_cache",
        research,
    ):
        assert str(folder) in protected, folder
    # What the process reports: what was made and from how much, and nothing
    # about how well the model fitted or what mattered to it.
    result = json.loads(
        (
            session.config.state_dir / predict.WORK_DIR / f"{FITTED}-2024-01-01" / "result.json"
        ).read_text()
    )
    assert set(result) == {
        "phase",
        "features",
        "n_features",
        "n_train_rows",
        "n_train_days",
        "n_pred_rows",
        "pred_days",
        "live_days",
        "pred_coverage",
        "fit_seconds",
        "params_used",
        "periods",
        "isolation",
        "ok",
    }
    # The features were computed in a process of their own, as in a session.
    assert not result["isolation"].startswith("off"), result["isolation"]
    assert result["ok"] and result["phase"] == "live" and result["pred_coverage"] == 1.0
    assert fits == [
        {
            "run": FITTED,
            "fit_end": "2023-11-26",
            "n_train_rows": result["n_train_rows"],
            "n_features": 2,
        }
    ]
    dates = scores.index.get_level_values("date")
    assert dates.min() == pd.Timestamp("2024-01-01") and dates.max() == pd.Timestamp("2025-06-02")


def test_a_live_job_names_exactly_one_period():
    splits = {"train_start": "2008-01-01", "train_end": "2019-11-26"}
    one = {"fit_end": "2023-11-26", "start": "2024-01-01", "end": "2025-06-02"}
    for listed in ([], [one, {**one, "start": "2024-06-01"}]):
        with pytest.raises(ValueError, match="a live job names its one period"):
            runner.read_periods({"splits": splits, "periods": {"live": listed}}, "live")
    with pytest.raises(ValueError, match="a live job names its one period"):
        runner.read_periods({"splits": splits}, "live")
    (period,) = runner.read_periods({"splits": splits, "periods": {"live": [one]}}, "live")
    assert period.fit_end == pd.Timestamp("2023-11-26") and period.end == pd.Timestamp("2025-06-02")
    # The training phases are as they were.
    assert runner.PHASES == ("dev", "validation")


def test_the_first_day_of_a_period_can_be_predicted(workdir):
    assert run(workdir, "--run", SLOW, "--as-of", "2024-01-01", "--no-check") == 0
    entry = record_of(workdir)[-1]
    assert entry["signal_date"] == "2024-01-01" and entry["fit_end"] == "2023-11-26"
    assert entry["trade_date"] == "2024-01-02"  # New Year's Day itself is no trading day
    assert entry["n_scored"] == 12


def test_the_model_is_fitted_again_when_its_turn_comes(workdir, monkeypatch):
    """With a fit every year instead of every second, the model that scores
    June 2025 has been fitted on prices up to November 2024."""
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check") == 0
    monkeypatch.setattr(referee.splits, "LIVE_REFIT_YEARS", 1)
    assert run(workdir, "--as-of", DAY2) == 0
    first, second = (e for e in record_of(workdir) if e["kind"] == "picks")
    assert first["fit_end"] == "2023-11-26" and second["fit_end"] == "2024-11-26"
    assert second["fits"][0]["n_train_rows"] > first["fits"][0]["n_train_rows"]
    # Another model: the scores of the two days are not from the same fit.
    one, two = picks_of(workdir, DAY1), picks_of(workdir, DAY2)
    assert not np.allclose(one["score"], two["score"].reindex(one.index))


# --- one day ----------------------------------------------------------------------
def test_the_first_run_follows_the_model_and_saves_the_days_picks(workdir, capsys):
    assert run(workdir, "--run", FITTED, "--as-of", DAY1) == 0
    out = capsys.readouterr().out
    folder = workdir / "predictions"
    following = predict.read_following(folder)
    assert following["run"] == FITTED and following["segment"] == 1
    assert following["book"] == "long_only" and following["rules"]["hold"] == 0.2
    assert following["data"] == {
        "universe": "stocks",
        "tickers": made_tickers(),
        "start": "2010-01-01",
        "demo": True,
        "groups": [],
    }
    assert following["check"]["status"] == "passed"
    assert [part["run"] for part in following["recipe"]["components"]] == [FITTED]
    assert (folder / "model" / f"{FITTED}.py").read_text() == MOMENTUM

    follow, entry = record_of(workdir)
    assert follow["kind"] == "follow" and follow["run"] == FITTED and follow["prev"] == ""
    assert entry["kind"] == "picks" and entry["signal_date"] == DAY1
    assert entry["trade_date"] == DAY2 and entry["trade_close_utc"] == "2025-06-03T20:00:00+00:00"
    assert entry["on_time"] and entry["clock"] == "pretended (demo)"
    assert entry["fit_end"] == "2023-11-26" and entry["n_scored"] == 12

    picks = picks_of(workdir, DAY1)
    assert len(picks) == 12 and picks["score"].notna().all()
    assert sorted(picks["rank"]) == list(range(1, 13))
    held = picks[picks["weight"] > 0]
    # The standard buy-only book: the best fifth, in equal amounts, all new today.
    assert list(held["rank"]) == [1, 2] and np.allclose(held["weight"], 0.5)
    assert (held["action"] == "buy").all() and (picks["previous_weight"] == 0).all()
    assert entry["n_held"] == 2

    latest = (folder / "latest.md").read_text()
    assert f"close of {DAY1}" in latest and f"**{DAY2}**" in latest and "in time" in latest
    assert all(name in latest for name in held.index)
    assert f"Saved: {folder / 'picks' / (DAY1 + '.csv')}" in out
    # Windows consoles: nothing that a narrow code page cannot print.
    assert out.isascii() and latest.isascii()
    assert predict.verify_record(folder) == ([], [])


def made_tickers():
    from agent_tests.helpers import TICKERS

    return list(TICKERS)


def test_nothing_is_scored_and_only_the_latest_day_is_kept(workdir, monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise AssertionError("daily predictions must never call the referee")

    monkeypatch.setattr(referee.evaluate, "evaluate", refuse)
    before = {p for p in workdir.rglob("*") if p.is_file()}
    assert run(workdir, "--run", SLOW, "--as-of", DAY1) == 0
    assert run(workdir, "--as-of", DAY2) == 0
    out = capsys.readouterr().out.lower()
    for word in ("sharpe", "return", " ic ", "cagr", "drawdown", "profit", "alpha"):
        assert word not in out, word
    new = {p for p in workdir.rglob("*") if p.is_file()} - before
    folder = workdir / "predictions"
    assert {p.relative_to(workdir).as_posix() for p in new} == {
        "predictions/following.json",
        "predictions/record.jsonl",
        "predictions/latest.md",
        f"predictions/model/{SLOW}.py",
        f"predictions/picks/{DAY1}.csv",
        f"predictions/picks/{DAY2}.csv",
        # Each read of the sealed prices, written down by the data layer.
        f"state/demo_cache/{store.TEST_ACCESS_LOG}",
        # An empty file: one command at a time per workspace.
        f"state/{predict.LOCK_FILE}",
    }
    # The working copy of the prices and the scores of earlier days are gone.
    assert not (workdir / "state" / predict.WORK_DIR).exists()
    assert not list(workdir.rglob(LIVE_PREDICTIONS))
    # No file of the record holds a figure of how anything did.
    for path in new:
        text = path.read_text().lower()
        assert "sharpe" not in text and "train_ic" not in text, path
    assert set(picks_of(workdir, DAY1).columns) == set(predict.PICKS_COLUMNS) - {"ticker"}
    assert folder.joinpath("record.jsonl").read_bytes().count(b"\n") == 3


def test_the_sealed_prices_are_read_as_inputs_and_stay_sealed(workdir, monkeypatch):
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check") == 0
    cache = workdir / "state" / "demo_cache"
    log = [json.loads(line) for line in (cache / store.TEST_ACCESS_LOG).read_text().splitlines()]
    assert log and all(entry["purpose"].startswith(PREDICTION_INPUTS) for entry in log)
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(cache))
    with pytest.raises(SealedTestError):
        load_prices(include_test=True)
    assert load_prices().index.get_level_values("date").max() < pd.Timestamp("2024-01-01")


def test_the_command_refuses_to_run_with_the_test_period_unsealed(workdir, monkeypatch, capsys):
    monkeypatch.setenv("QUANT_UNSEAL_TEST", "1")
    assert run(workdir, "--run", FITTED, "--as-of", DAY1) == 2
    assert "opens the sealed test period" in capsys.readouterr().err
    assert not (workdir / "predictions").exists()


def test_a_day_is_saved_once(workdir, capsys):
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check") == 0
    folder = workdir / "predictions"
    record = (folder / "record.jsonl").read_bytes()
    picks = (folder / "picks" / f"{DAY1}.csv").read_bytes()
    capsys.readouterr()
    assert run(workdir, "--as-of", DAY1) == 0
    assert "already saved" in capsys.readouterr().out
    assert (folder / "record.jsonl").read_bytes() == record
    assert (folder / "picks" / f"{DAY1}.csv").read_bytes() == picks
    # Naming the run again changes nothing either.
    assert run(workdir, "--run", FITTED, "--as-of", DAY1) == 0
    assert (folder / "record.jsonl").read_bytes() == record


def test_the_same_prices_give_the_same_picks(workdir, tmp_path):
    other = tmp_path / "again"
    shutil.copytree(workdir, other)
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check") == 0
    assert run(other, "--run", FITTED, "--as-of", DAY1, "--no-check") == 0
    first = (workdir / "predictions" / "picks" / f"{DAY1}.csv").read_bytes()
    assert first == (other / "predictions" / "picks" / f"{DAY1}.csv").read_bytes()


# --- the days after -----------------------------------------------------------------
def scores_table(*rows):
    names = [f"T{n:02d}" for n in range(10)]
    return [pd.Series(row, index=names, dtype="float64") for row in rows]


def facts_for(days, closes=None):
    days = pd.DatetimeIndex(days)
    return predict.Facts(days[-1], days, [f"T{n:02d}" for n in range(10)], 10, 10, closes)


def test_a_held_stock_is_kept_until_it_leaves_the_keep_zone():
    rules = dict(predict.standard_rules("long_only"))  # top 20%, kept to 40%
    first, second, third = scores_table(
        [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        # T01 slips to fourth place (still in the keep zone), T00 falls to the bottom.
        [0, 6.5, 9, 8, 7, 5, 4, 3, 2, 1],
        [0, 1, 9, 8, 7, 6, 5, 4, 3, 2],
    )
    days = pd.bdate_range("2025-06-02", periods=3)
    one = predict.book_today(rules, {}, first, facts_for(days[:1]))
    assert one.loc[one["weight"] > 0].index.tolist() == ["T00", "T01"]
    assert (one["previous_weight"] == 0).all()

    two = predict.book_today(rules, {days[0]: first}, second, facts_for(days[:2]))
    assert two.loc[two["weight"] > 0].index.tolist() == ["T01", "T02"]  # T01 kept, T00 sold
    assert two.loc[two["previous_weight"] > 0].index.tolist() == ["T00", "T01"]
    table = predict.picks_table(second, two).set_index("ticker")
    assert table.loc["T00", "action"] == "sell" and table.loc["T01", "action"] == "hold"
    assert table.loc["T02", "action"] == "buy" and table.loc["T03", "action"] == ""

    history = {days[0]: first, days[1]: second}
    three = predict.book_today(rules, history, third, facts_for(days))
    assert three.loc[three["weight"] > 0].index.tolist() == ["T02", "T03"]
    assert np.allclose(three.loc[three["weight"] > 0, "weight"], 0.5)


def test_the_book_is_the_referees_for_rules_that_look_every_day():
    """With daily rules the weights do not depend on what the stocks did in
    between, so the book made without prices is the one the referee makes."""
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2025-06-02", periods=15)
    names = [f"T{n:02d}" for n in range(10)]
    table = pd.DataFrame(rng.normal(size=(15, 10)), index=days, columns=names)
    outcome = pd.DataFrame(rng.normal(0, 0.03, size=(15, 10)), index=days, columns=names)
    for rules in (
        dict(predict.standard_rules("long_only")),
        {"side": "long_only", "hold": 0.3, "keep": 0.5, "weighting": "rank"},
        {"side": "long_short", "hold": 0.2, "keep": 0.3, "weighting": "equal"},
    ):
        referee_weights, _ = build_book(table, outcome, rules)
        history = {day: table.loc[day] for day in days[:-1]}
        made_book = predict.book_today(rules, history, table.loc[days[-1]], facts_for(days))
        assert np.allclose(made_book["weight"], referee_weights.iloc[-1], atol=1e-12), rules
        assert np.allclose(made_book["previous_weight"], referee_weights.iloc[-2], atol=1e-12)
    # The referee's own long-short book has no rules and no memory.
    plain = predict.book_today(None, {}, table.loc[days[-1]], facts_for(days[-1:]))
    assert abs(plain["weight"].sum()) < 1e-12 and np.isclose(plain["weight"].abs().sum(), 1.0)


def test_a_day_without_an_entry_keeps_the_book(workdir):
    rules = dict(predict.standard_rules("long_only"))
    first, later = scores_table([9, 8, 7, 6, 5, 4, 3, 2, 1, 0], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
    days = pd.bdate_range("2025-06-02", periods=4)
    # Nothing was saved on the second and third day.
    book = predict.book_today(rules, {days[0]: first}, later, facts_for(days))
    assert book.loc[book["previous_weight"] > 0].index.tolist() == ["T00", "T01"]
    assert book.loc[book["weight"] > 0].index.tolist() == ["T00", "T01"]


def test_the_book_of_a_day_builds_on_the_days_saved_before(workdir):
    assert run(workdir, "--run", SLOW, "--as-of", DAY1, "--no-check") == 0
    assert run(workdir, "--as-of", DAY2) == 0
    assert run(workdir, "--as-of", DAY4) == 0  # DAY3 was missed
    one, two, four = (picks_of(workdir, day) for day in (DAY1, DAY2, DAY4))
    assert (two["previous_weight"] == one["weight"].reindex(two.index).fillna(0)).all()
    assert (four["previous_weight"] == two["weight"].reindex(four.index).fillna(0)).all()
    for picks in (one, two, four):
        assert np.isclose(picks["weight"].sum(), 1.0) and (picks["weight"] >= 0).all()
        changed = picks["weight"] != picks["previous_weight"]
        assert (picks.loc[~changed & (picks["weight"] > 0), "action"] == "hold").all()
    entries = [e for e in record_of(workdir) if e["kind"] == "picks"]
    assert [e["signal_date"] for e in entries] == [DAY1, DAY2, DAY4]
    assert predict.verify_record(workdir / "predictions") == ([], [])


def test_an_entry_saved_after_the_close_is_late_and_later_books_leave_it_out(workdir, capsys):
    in_time = datetime(2025, 6, 3, 15, 0, tzinfo=timezone.utc)  # before the close of DAY2
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check", now=in_time) == 0
    # The scores of DAY2 are for the close of DAY3, 20:00 UTC. One minute after is too late.
    too_late = datetime(2025, 6, 4, 20, 1, tzinfo=timezone.utc)
    capsys.readouterr()
    assert run(workdir, "--as-of", DAY2, now=too_late) == 1
    assert "LATE" in capsys.readouterr().out
    late = record_of(workdir)[-1]
    assert late["signal_date"] == DAY2 and late["on_time"] is False and late["clock"] == "given"
    assert "Saved late" in (workdir / "predictions" / "latest.md").read_text()
    # One second before the close is in time.
    just = datetime(2025, 6, 5, 19, 59, 59, tzinfo=timezone.utc)
    assert run(workdir, "--as-of", DAY3, now=just) == 0
    assert record_of(workdir)[-1]["on_time"] is True
    # The book of DAY3 starts from DAY1's, the last that was saved in time.
    one, two, three = (picks_of(workdir, day) for day in (DAY1, DAY2, DAY3))
    assert (three["previous_weight"] == one["weight"].reindex(three.index).fillna(0)).all()
    assert (two["previous_weight"] == one["weight"].reindex(two.index).fillna(0)).all()
    # A late day is not saved a second time, on time or not.
    assert run(workdir, "--as-of", DAY2, now=in_time) == 2  # the record is already past it


def test_prices_that_end_before_the_record_does_are_refused(workdir, capsys):
    assert run(workdir, "--run", FITTED, "--as-of", DAY2, "--no-check") == 0
    assert run(workdir, "--as-of", DAY1) == 2
    assert "the record already has 2025-06-03" in capsys.readouterr().err
    assert run(workdir, "--as-of", "2023-06-01") == 2
    assert "inside the period research runs on" in capsys.readouterr().err


def test_an_unfinished_last_day_is_not_saved(workdir, monkeypatch, capsys):
    real = predict.facts_of

    def half_a_day(panel, closes_from):
        last = panel.index.get_level_values("date").max()
        rows = panel[panel.index.get_level_values("date") == last]
        return real(panel.drop(rows.index[: len(rows) // 2 + 1]), closes_from)

    monkeypatch.setattr(predict, "facts_of", half_a_day)
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check") == 2
    assert "looks unfinished" in capsys.readouterr().err
    assert not (workdir / "predictions").exists()


# --- the record ---------------------------------------------------------------------
@pytest.fixture
def three_days(workdir):
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check") == 0
    assert run(workdir, "--as-of", DAY2) == 0
    assert run(workdir, "--as-of", DAY3) == 0
    return workdir


def test_verify_passes_a_record_that_was_left_alone(three_days, capsys):
    assert run(three_days, "--verify") == 0
    out = capsys.readouterr().out
    assert "is as it was written" in out
    assert predict.record_head(three_days / "predictions") in out
    assert run(three_days, "--status") == 0
    status = capsys.readouterr().out
    assert f"Following {FITTED}" in status and "Days in the record: 3" in status
    assert "saved in time: 3" in status and DAY3 in status


def lines_of(folder):
    return (folder / "record.jsonl").read_bytes().split(b"\n")[:-1]


def write_lines(folder, lines):
    (folder / "record.jsonl").write_bytes(b"\n".join(lines) + b"\n")


@pytest.mark.parametrize("damage", ["file", "line", "removed", "reordered", "rewritten", "cut"])
def test_verify_finds_what_was_changed(three_days, damage, capsys):
    folder = three_days / "predictions"
    lines = lines_of(folder)
    if damage == "file":
        path = folder / "picks" / f"{DAY2}.csv"
        path.write_bytes(path.read_bytes().replace(b"buy", b"BUY").replace(b"hold", b"buy"))
        expected = "is not the file that was saved on the day"
    elif damage == "line":
        lines[2] = lines[2].replace(b'"on_time":true', b'"on_time":false')
        expected = "does not follow the line before it"
    elif damage == "removed":
        del lines[2]
        expected = "does not follow the line before it"
    elif damage == "reordered":
        lines[1], lines[2] = lines[2], lines[1]
        expected = "does not follow the line before it"
    elif damage == "rewritten":
        # A day's picks replaced by better ones, with the entry's fingerprint
        # of the file brought into line: the next line still gives it away.
        path = folder / "picks" / f"{DAY2}.csv"
        path.write_bytes(path.read_bytes() + b"ZZZ,1.0,1,0.5,0.0,buy\n")
        entry = json.loads(lines[2])
        entry["picks_sha256"] = predict.sha256(path.read_bytes())
        lines[2] = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()
        expected = "line 4 does not follow the line before it"
    else:
        (folder / "record.jsonl").write_bytes(b"\n".join(lines))  # no end of line
        lines = None
        expected = "cut off"
    if lines is not None:
        write_lines(folder, lines)
    assert run(three_days, "--verify") == 1
    out = capsys.readouterr().out
    assert expected in out and "NOT as it was written" in out
    # Nothing is added to a record that is not as it was written.
    before = (folder / "record.jsonl").read_bytes()
    assert run(three_days, "--as-of", DAY4) == 2
    assert "not as it was written" in capsys.readouterr().err
    assert (folder / "record.jsonl").read_bytes() == before
    assert not (folder / "picks" / f"{DAY4}.csv").exists()


def test_a_picks_file_nobody_recorded_is_remarked_on(three_days, capsys):
    stray = three_days / "predictions" / "picks" / "2025-05-30.csv"
    stray.write_text("ticker,score,rank,weight,previous_weight,action\n")
    assert run(three_days, "--verify") == 0
    assert "2025-05-30.csv has no entry in the record" in capsys.readouterr().out


def test_changed_model_code_is_not_run(three_days, capsys):
    path = three_days / "predictions" / "model" / f"{FITTED}.py"
    path.write_text(path.read_text() + "\n# a better idea\n")
    assert run(three_days, "--as-of", DAY4) == 2
    assert "is not the code that was followed" in capsys.readouterr().err


# --- choosing and changing the model -------------------------------------------------
def test_another_run_needs_switch_and_starts_from_an_empty_book(three_days, capsys):
    folder = three_days / "predictions"
    assert run(three_days, "--run", SLOW, "--as-of", DAY4) == 2
    assert "add --switch" in capsys.readouterr().err
    assert predict.read_following(folder)["run"] == FITTED

    # On a day that is already saved, the switch is made and the day stays as it was.
    assert run(three_days, "--run", SLOW, "--switch", "--as-of", DAY3, "--no-check") == 0
    assert "starts with the next day's prices" in capsys.readouterr().out
    following = predict.read_following(folder)
    assert following["run"] == SLOW and following["segment"] == 2
    aside = folder / "earlier" / f"01-{FITTED}"
    assert (aside / "model" / f"{FITTED}.py").is_file()
    assert json.loads((aside / "following.json").read_text())["run"] == FITTED
    assert not (folder / "model" / f"{FITTED}.py").exists()
    assert record_of(three_days)[-1] == {
        **record_of(three_days)[-1],
        "kind": "follow",
        "run": SLOW,
        "segment": 2,
        "replaces": FITTED,
    }

    assert run(three_days, "--as-of", DAY4) == 0
    entry = record_of(three_days)[-1]
    assert entry["run"] == SLOW and entry["segment"] == 2 and entry["signal_date"] == DAY4
    picks = picks_of(three_days, DAY4)
    assert (picks["previous_weight"] == 0).all()  # nothing carried over from the other model
    assert set(picks.loc[picks["weight"] > 0, "action"]) == {"buy"}
    assert predict.verify_record(folder) == ([], [])


def test_a_blend_is_followed_through_its_members(workdir):
    assert run(workdir, "--run", SMOOTH_BLEND, "--as-of", DAY1) == 0
    following = predict.read_following(workdir / "predictions")
    recipe = following["recipe"]
    assert [part["run"] for part in recipe["components"]] == [SLOW, FAST]
    assert recipe["blend"] == {
        "weights": {SLOW: 0.5, FAST: 0.5},
        "normalise": "rank",
        "smooth_halflife": 3.0,
    }
    assert following["check"]["status"] == "passed"
    assert sorted(p.name for p in (workdir / "predictions" / "model").iterdir()) == [
        f"{SLOW}.py",
        f"{FAST}.py",
    ]
    entry = record_of(workdir)[-1]
    assert [fit["run"] for fit in entry["fits"]] == [SLOW, FAST]
    picks = picks_of(workdir, DAY1)
    # Ranks averaged over the members lie between -0.5 and 0.5.
    assert picks["score"].between(-0.5, 0.5).all() and np.isclose(picks["weight"].sum(), 1.0)


def test_a_blend_without_smoothing_is_the_mean_of_its_members_places(workdir, tmp_path):
    for name, run_id in (("blend", BLEND), ("slow", SLOW), ("fast", FAST)):
        shutil.copytree(workdir, tmp_path / name)
        assert run(tmp_path / name, "--run", run_id, "--as-of", DAY1, "--no-check") == 0
    blend, slow, fast = (picks_of(tmp_path / name, DAY1) for name in ("blend", "slow", "fast"))

    def place(picks):
        return (picks["score"].rank() - 0.5) / len(picks) - 0.5

    by_hand = (place(slow) + place(fast).reindex(slow.index)) / 2
    assert np.allclose(blend["score"].reindex(slow.index), by_hand, atol=1e-12)


def test_a_run_with_rules_of_its_own_is_traded_by_them(workdir, tmp_path):
    shutil.copytree(workdir, tmp_path / "plain")
    assert run(tmp_path / "plain", "--run", FITTED, "--as-of", DAY1, "--no-check") == 0
    assert run(workdir, "--run", OTHER_RULES, "--as-of", DAY1) == 0
    following = predict.read_following(workdir / "predictions")
    assert following["based_on"] == FITTED and following["rules"]["weighting"] == "rank"
    assert [part["run"] for part in following["recipe"]["components"]] == [FITTED]
    assert following["check"]["status"] == "passed"
    own, plain = picks_of(workdir, DAY1), picks_of(tmp_path / "plain", DAY1)
    # The same scores, another book: the best three tenths, more in the better ones.
    assert (own["score"] == plain["score"].reindex(own.index)).all()
    held = own[own["weight"] > 0].sort_values("rank")
    assert len(held) == 4 and len(plain[plain["weight"] > 0]) == 2
    assert held["weight"].is_monotonic_decreasing and np.isclose(held["weight"].sum(), 1.0)


def test_a_long_short_workspace_is_followed_with_the_referees_own_book(tmp_path):
    config = make_config(tmp_path, start="2015-01-01")  # the tests' long-short default
    session = Session.create(config)
    session.log.append("session", event="start", data=data_settings(config))
    outcome = train(
        session,
        TrainRequest(
            strategy_file=write_strategy(session, "mom.py", MOMENTUM),
            model="ridge",
            params={"alpha": 1.0},
            hypothesis="h",
        ),
    )
    assert outcome.ok, outcome.message
    assert run(config.workdir, "--run", outcome.record.run_id, "--as-of", DAY1) == 0
    following = predict.read_following(config.workdir / "predictions")
    assert following["book"] == "long_short" and following["rules"] is None
    picks = picks_of(config.workdir, DAY1)
    assert abs(picks["weight"].sum()) < 1e-6 and np.isclose(picks["weight"].abs().sum(), 1.0)
    assert set(picks["action"]) == {"buy", "short"}


def test_what_cannot_be_followed_is_refused_with_a_reason(workdir, tmp_path, capsys):
    cases = [
        (["--as-of", DAY1], "no model is followed here yet"),
        (["--run", "r099", "--as-of", DAY1], "there is no run 'r099'"),
        (["--run", "r001", "--as-of", DAY1], "is the market baseline"),
        (["--switch", "--as-of", DAY1], "--switch goes with --run"),
        (["--run", FITTED, "--as-of", "soon"], "--as-of must be a date"),
        (["--run", FITTED, "--as-of", DAY1, "--update"], "need no download"),
        (["--run", FITTED, "--train-timeout", "0"], "at least 1 second"),
        # Made-up prices end in 2025: without a day to pretend, the one entry
        # that could be made would be the last, and late.
        (["--run", FITTED], "Say which day to pretend it is"),
    ]
    for argv, message in cases:
        assert run(workdir, *argv) == 2, argv
        assert message in capsys.readouterr().err, argv
    assert not (workdir / "predictions").exists()
    assert run(tmp_path / "nowhere", "--run", FITTED) == 2
    assert "is not a workspace with research in it" in capsys.readouterr().err
    assert not (tmp_path / "nowhere").exists()
    assert run(workdir, "--status") == 0
    assert "No model is followed" in capsys.readouterr().out
    assert run(workdir, "--verify") == 0
    assert "there is no record yet" in capsys.readouterr().out


def test_strategy_code_is_kept_away_from_the_predictions(workdir, tmp_path):
    session, _, _ = open_session(workdir, tmp_path)
    assert session.config.predictions_dir in session.protected_dirs()
    assert session.config.predictions_dir == session.config.workdir / "predictions"


# --- real prices: the folder of their own -----------------------------------------
@pytest.fixture
def real_workspace(tmp_path, monkeypatch):
    """A workspace that was not started with --demo: its prices are a cache on disk."""
    from agent.demo_data import write_demo_cache

    research = write_demo_cache(tmp_path / "research_cache")
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(research))
    config = make_config(tmp_path, demo=False, **SETTINGS)
    session = Session.create(config)
    session.log.append("session", event="start", data=data_settings(config))
    outcome = train(
        session,
        TrainRequest(
            strategy_file=write_strategy(session, "look.py", LOOKBACKS),
            model="signal",
            params={"weights": {"m12": 1.0}},
            hypothesis="h",
        ),
    )
    assert outcome.ok, outcome.message
    return config, research, outcome.record.run_id


def test_real_prices_are_read_from_a_folder_of_their_own(real_workspace, tmp_path, capsys):
    config, research, run_id = real_workspace
    live = tmp_path / "live"
    assert run(config.workdir, "--run", run_id, "--live-dir", str(live)) == 2
    assert "Add --update" in capsys.readouterr().err
    assert run(config.workdir, "--run", run_id, "--as-of", DAY1, "--data-dir", str(research)) == 2
    assert "--as-of is for demo workspaces only" in capsys.readouterr().err

    shutil.copytree(research, live / "cache")
    research_log = research / store.TEST_ACCESS_LOG
    assert not research_log.exists()
    # The made-up prices end in 2025 and the clock is the real one: late, and said so.
    assert run(config.workdir, "--run", run_id, "--live-dir", str(live)) == 1
    out = capsys.readouterr().out
    assert "LATE" in out and "add --update" in out
    entry = record_of(config.workdir)[-1]
    assert entry["signal_date"] == "2025-12-31" and entry["trade_date"] == "2026-01-02"
    assert entry["on_time"] is False and entry["clock"] == "real"
    assert entry["fit_end"] == "2023-11-26"
    # The research cache was not opened past its seal; the folder of its own was.
    assert not research_log.exists()
    assert (live / "cache" / store.TEST_ACCESS_LOG).is_file()
    following = predict.read_following(config.workdir / "predictions")
    assert following["data"]["demo"] is False and following["check"]["status"] == "passed"
    assert following["settings_from"] == "the run's session"


def test_update_builds_the_folder_with_the_research_caches_stock_list(
    real_workspace, tmp_path, monkeypatch
):
    _config, research, _ = real_workspace
    live = tmp_path / "live"
    calls = []

    def loader(code, writes_cache=True, checks_ok=None):
        """Stands in for `python -m data.sharadar`: ends with ``code``."""

        def fake_run(command, cwd, env, check):
            calls.append((command, env[store.DATA_DIR_ENV_VAR]))
            if writes_cache:
                meta = {
                    "built_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                    # As the loader writes it: False when its checks found problems.
                    "checks_ok": code == 0 if checks_ok is None else checks_ok,
                }
                (live / "cache" / store.META_FILE).write_text(json.dumps(meta))
            return type("Done", (), {"returncode": code})()

        return fake_run

    monkeypatch.setattr(predict.subprocess, "run", loader(0))
    with pytest.raises(predict.PredictError, match="was not built by it"):
        predict.update_live_data(live, research, [])
    (research / store.META_FILE).write_text(
        json.dumps(
            {
                "source": "Sharadar bulk files (sharadar.com), adjusted",
                "start": "2007-01-01",
                "universe_size": 1500,
                "watchlist_size": 2000,
            }
        )
    )
    assert predict.update_live_data(live, research, ["fundamentals", "events"]) == []
    command, data_dir = calls[0]
    assert command[1:] == [
        "-m",
        "data.sharadar",
        "--start",
        "2007-01-01",
        "--size",
        "1500",
        "--watchlist",
        "2000",
        "--raw-dir",
        str(live / "raw"),
        "--fundamentals",
        "--events",
    ]
    # Built in the folder of its own, never in the research cache.
    assert data_dir == str(live / "cache") and data_dir != str(research)
    # The loader itself takes these arguments: with nothing downloaded it gets
    # as far as looking for its files (2), not stopping on an unknown flag.
    from data import sharadar

    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path / "scratch_cache"))
    assert sharadar.main([*command[3:], "--skip-download"]) == 2

    with pytest.raises(predict.PredictError, match="announcement scores"):
        predict.update_live_data(live, research, ["announcements"])
    monkeypatch.setattr(predict.subprocess, "run", loader(2))
    with pytest.raises(predict.PredictError, match=r"download or the build .* failed"):
        predict.update_live_data(live, research, [])
    # The loader ends with 1 when it wrote the cache and its checks found problems ...
    monkeypatch.setattr(predict.subprocess, "run", loader(1))
    assert predict.update_live_data(live, research, []) == [
        "the loader's checks found problems in the downloaded prices"
    ]
    # ... and so does a loader that crashed. After it wrote the prices (in the
    # financials, say), their checks had passed and it still ended with 1:
    monkeypatch.setattr(predict.subprocess, "run", loader(1, checks_ok=True))
    with pytest.raises(predict.PredictError, match="stopped with an error after it had written"):
        predict.update_live_data(live, research, [])
    # Before it wrote them, the cache is not from this run, whatever was in
    # the folder before, and nothing is predicted from it.
    old = {"built_at_utc": "2026-12-01T00:00:00+00:00"}
    (live / "cache" / store.META_FILE).write_text(json.dumps(old))
    for code in (0, 1):
        monkeypatch.setattr(predict.subprocess, "run", loader(code, writes_cache=False))
        with pytest.raises(predict.PredictError, match="are not from this run"):
            predict.update_live_data(live, research, [])


# --- found by the independent review -------------------------------------------------
def test_the_order_of_two_tickers_does_not_depend_on_the_others():
    names = [f"S{n:02d}" for n in range(30)]
    places = runner.shuffled_places(names, seed=5)
    assert sorted(places) == list(range(30)) and list(places) != list(range(30))
    assert list(runner.shuffled_places(names, seed=6)) != list(places)  # the seed decides
    order = [names[i] for i in np.argsort(places)]
    for extra in (["A00"], ["S99", "M50", "A00"]):
        more = sorted(names + extra)
        again = runner.shuffled_places(more, seed=5)
        kept = [more[i] for i in np.argsort(again) if more[i] in names]
        assert kept == order, extra
    fewer = [name for name in names if name not in ("S03", "S17")]
    left = [fewer[i] for i in np.argsort(runner.shuffled_places(fewer, seed=5))]
    assert left == [name for name in order if name in fewer]


def test_a_stock_that_comes_into_view_later_does_not_change_an_earlier_fit(
    workdir, tmp_path, monkeypatch
):
    """Real prices downloaded later hold stocks the research cache did not.
    Trees are fitted row by row, in the order of the hidden ticker ids, so a
    new ticker must not reshuffle the others: the scores of the run's own
    stocks stay the ones it stored, to the last digit."""
    from agent.interfaces import Backend

    real = Backend.load_recent_prices

    def one_more(self, tickers=None, **kwargs):
        panel = real(self, tickers=[*tickers, "S20"], **kwargs)
        late = (panel.index.get_level_values("ticker") == "S20") & (
            panel.index.get_level_values("date") < "2024-03-01"
        )
        return panel[~late]

    monkeypatch.setattr(Backend, "load_recent_prices", one_more)
    session, prices_path, days = open_session(workdir, tmp_path)
    panel = pd.read_parquet(prices_path)
    assert panel.index.get_level_values("ticker").nunique() == 13
    following, sources = predict.prepare_following(session.config, TREES, 1)
    check = predict.self_check(session, following, sources, prices_path, days)
    assert check["status"] == "passed" and check["rank_correlation"] == 1.0
    assert check["stocks_made"] == check["stocks_stored"] == 12
    made_scores, _ = predict.make_scores(
        session, following, sources, prices_path, days, pd.Timestamp("2023-11-24")
    )
    stored = load_predictions(session, TREES, "validation")
    pd.testing.assert_series_equal(
        predict.scores_on(made_scores, pd.Timestamp("2023-11-24")).sort_index(),
        stored.xs(pd.Timestamp("2023-11-24"), level="date").dropna().sort_index(),
        check_names=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_a_blend_smoothed_over_months_is_carried_across_a_change_of_model(
    workdir, tmp_path, monkeypatch
):
    """Six half-lives of 20 days reach far behind the day a period's model
    was fitted up to. Early in a period the blend's average therefore runs
    over scores of the model before, as it does in a test."""
    session, prices_path, days = open_session(workdir, tmp_path)
    following, sources = predict.prepare_following(session.config, LONG_BLEND, 1)
    assert following["recipe"]["blend"]["smooth_halflife"] == 20.0
    stored = load_predictions(session, LONG_BLEND, "validation")

    def compare(day):
        made_scores, fits = predict.make_scores(
            session, following, sources, prices_path, days, pd.Timestamp(day)
        )
        new = predict.scores_on(made_scores, pd.Timestamp(day)).sort_index()
        old = stored.xs(pd.Timestamp(day), level="date").dropna().sort_index()
        assert list(new.index) == list(old.index)
        return new, old, fits, made_scores.index.get_level_values("date").min()

    # A week into the second period: both models of each member are fitted.
    new, old, fits, first = compare("2022-01-10")
    assert [(fit["run"], fit["fit_end"]) for fit in fits] == [
        (FITTED, "2019-11-26"),
        (FITTED, "2021-11-26"),
        (SLOW, "2019-11-26"),
        (SLOW, "2021-11-26"),
    ]
    assert first == days[days.searchsorted(pd.Timestamp("2022-01-10")) - 120]
    # The stored average runs from the start of validation, this one over six
    # half-lives: they differ by the weight of what lies further back, 1/64.
    assert (new - old).abs().max() < 0.02 and new.rank().corr(old.rank()) > 0.99
    # Without the earlier model the average would start at the new period, a week old.
    cold = predict.blend_scores(
        {
            name: load_predictions(session, name, "validation").loc["2022-01-01":"2022-01-10"]
            for name in (FITTED, SLOW)
        },
        [((pd.Timestamp("2022-01-01"), pd.Timestamp("2022-01-10")), {FITTED: 0.5, SLOW: 0.5})],
        "rank",
    )
    cold = predict.scores_on(predict.smooth_scores(cold, 20.0), pd.Timestamp("2022-01-10"))
    assert (cold.sort_index() - old).abs().max() > 5 * (new - old).abs().max()

    # Late in the period one model serves, and the average has all it needs.
    new, old, fits, first = compare("2023-11-24")
    assert [fit["fit_end"] for fit in fits] == ["2021-11-26", "2021-11-26"]
    assert first == pd.Timestamp("2022-01-03") and (new - old).abs().max() < 1e-7
    # At the start of validation there is no model before: a cold start, as in the test.
    new, old, fits, first = compare("2020-01-10")
    assert len(fits) == 2 and first == pd.Timestamp("2020-01-01")
    assert (new - old).abs().max() < 1e-12


def test_a_blend_smoothed_over_months_can_be_followed(workdir):
    assert run(workdir, "--run", LONG_BLEND, "--as-of", "2024-01-10") == 0
    following = predict.read_following(workdir / "predictions")
    assert following["check"]["status"] == "passed"
    entry = record_of(workdir)[-1]
    # The walk begins with the test period: no model from before it is asked.
    assert [(fit["run"], fit["fit_end"]) for fit in entry["fits"]] == [
        (FITTED, "2023-11-26"),
        (SLOW, "2023-11-26"),
    ]


def test_no_model_is_followed_until_its_first_scores_exist(workdir, monkeypatch, capsys):
    def fails(*args, **kwargs):
        raise predict.PredictError("the model of r002 could not be fitted: out of memory")

    monkeypatch.setattr(predict, "make_scores", fails)
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check") == 2
    assert "could not be fitted" in capsys.readouterr().err
    assert not (workdir / "predictions").exists()


def test_the_description_of_the_model_is_part_of_the_record(three_days, capsys):
    folder = three_days / "predictions"
    path = folder / "following.json"
    following = json.loads(path.read_text())
    following["rules"]["hold"] = 0.5  # a wider book, after the fact
    path.write_text(json.dumps(following, indent=2) + "\n")
    assert run(three_days, "--verify") == 1
    out = capsys.readouterr().out
    assert "following.json is not the description that was written" in out
    assert run(three_days, "--as-of", DAY4) == 2
    assert "not as it was written" in capsys.readouterr().err
    assert not (folder / "picks" / f"{DAY4}.csv").exists()


def test_the_weights_of_a_blend_keep_their_order(workdir, tmp_path):
    """Members are combined in the order of the weights, and the last digit of
    a sum depends on it: the description must give them back as they were."""
    config = make_config(tmp_path, **SETTINGS)
    following, sources = predict.prepare_following(config, BLEND, 1)
    weights = following["recipe"]["blend"]["weights"]
    assert list(weights) == [SLOW, FAST] == sorted(weights)
    following["recipe"]["blend"]["weights"] = {FAST: weights[FAST], SLOW: weights[SLOW]}
    folder = tmp_path / "elsewhere"
    predict.commit_following(folder, following, sources, datetime.now(timezone.utc))
    assert list(predict.read_following(folder)["recipe"]["blend"]["weights"]) == [FAST, SLOW]
    assert predict.verify_record(folder) == ([], [])


def test_the_end_of_the_record_taken_off_cleanly_is_what_the_fingerprint_is_for(three_days, capsys):
    """The chain says nothing about what came after its last line. The
    fingerprint of the last line, kept somewhere else, does."""
    folder = three_days / "predictions"
    head = predict.record_head(folder)
    write_lines(folder, lines_of(folder)[:-1])
    (folder / "picks" / f"{DAY3}.csv").unlink()
    assert run(three_days, "--verify") == 0
    assert head not in capsys.readouterr().out


def test_a_record_cut_off_by_a_crash_can_be_repaired(three_days, capsys):
    folder = three_days / "predictions"
    whole = (folder / "record.jsonl").read_bytes()
    assert run(three_days, "--repair") == 0
    assert "nothing was taken off" in capsys.readouterr().out
    assert (folder / "record.jsonl").read_bytes() == whole

    # The power went while the fourth day's line was being written ...
    (folder / "record.jsonl").write_bytes(whole + b'{"kind":"picks","signal_da')
    assert run(three_days, "--verify") == 1
    assert "--repair" in capsys.readouterr().out
    assert run(three_days, "--repair") == 0
    out = capsys.readouterr().out
    assert "an unfinished last line" in out and "as it was written again" in out
    lines = lines_of(folder)
    assert b"\n".join(lines[:4]) + b"\n" == whole
    repair = json.loads(lines[4])
    assert repair["kind"] == "repair" and repair["taken_off"] == ["an unfinished last line"]
    assert (folder / repair["kept_in"]).read_bytes() == b'{"kind":"picks","signal_da\n'
    assert predict.verify_record(folder) == ([], [])

    # ... or after the line was written and before its picks file was whole.
    assert run(three_days, "--as-of", DAY4) == 0
    (folder / "picks" / f"{DAY4}.csv").write_bytes(b"")
    assert run(three_days, "--verify") == 1
    capsys.readouterr()
    assert run(three_days, "--repair") == 0
    assert f"the entry of {DAY4}" in capsys.readouterr().out
    assert predict.verify_record(folder) == ([], [])
    assert [e["kind"] for e in record_of(three_days)] == [
        "follow",
        "picks",
        "picks",
        "picks",
        "repair",
        "repair",
    ]
    # The day can be saved again, and the book goes on from the third day.
    assert run(three_days, "--as-of", DAY4) == 0
    three, four = picks_of(three_days, DAY3), picks_of(three_days, DAY4)
    assert (four["previous_weight"] == three["weight"].reindex(four.index).fillna(0)).all()
    assert predict.verify_record(folder) == ([], [])


def test_a_run_whose_session_is_not_in_the_log_is_followed_with_a_warning(workdir, capsys):
    log = workdir / "state" / "research_log.jsonl"
    lines = log.read_text().splitlines()
    start = next(line for line in lines if '"kind": "session"' in line)
    # The settings of another, later session stand in, and the person is told.
    other = json.loads(start)
    other["session"] = "another1"
    lines.remove(start)
    log.write_text("\n".join([*lines, json.dumps(other)]) + "\n")
    assert run(workdir, "--run", FITTED, "--as-of", DAY1) == 0
    assert "the log does not say which session made r002" in capsys.readouterr().out
    following = predict.read_following(workdir / "predictions")
    assert following["settings_from"] == "the last session of the workspace"

    # With no session's settings at all there is nothing to go by.
    shutil.rmtree(workdir / "predictions")
    log.write_text("\n".join(lines) + "\n")
    assert run(workdir, "--run", FITTED, "--as-of", DAY1) == 2
    assert "does not say which data r002 was made on" in capsys.readouterr().err
    assert not (workdir / "predictions").exists()


def test_a_wider_stock_list_than_the_run_was_tested_on_fails_the_check(
    workdir, tmp_path, monkeypatch
):
    session, prices_path, days = open_session(workdir, tmp_path, tickers=None)
    following, sources = predict.prepare_following(session.config, SLOW, 1)
    check = predict.self_check(session, following, sources, prices_path, days)
    # Every stored score is matched, among three times as many stocks.
    assert check["stocks_compared"] == check["stocks_stored"] == 12
    assert check["stocks_made"] == 40 and check["status"] == "failed"


def test_prices_of_a_day_in_progress_are_refused(real_workspace, capsys):
    config, research, run_id = real_workspace
    # The made-up prices end on 2025-12-31. At 10:00 in New York that day's close is ahead.
    morning = datetime(2025, 12, 31, 15, 0, tzinfo=timezone.utc)
    code = run(config.workdir, "--run", run_id, "--data-dir", str(research), now=morning)
    assert code == 2
    assert "a day whose close is still to come" in capsys.readouterr().err
    assert not (config.workdir / "predictions").exists()
    evening = datetime(2025, 12, 31, 22, 0, tzinfo=timezone.utc)
    assert run(config.workdir, "--run", run_id, "--data-dir", str(research), now=evening) == 0
    assert record_of(config.workdir)[-1]["on_time"] is True


def test_prices_with_no_new_day_are_reported_once_their_close_has_passed(real_workspace, capsys):
    config, research, run_id = real_workspace
    evening = datetime(2025, 12, 31, 22, 0, tzinfo=timezone.utc)
    assert run(config.workdir, "--run", run_id, "--data-dir", str(research), now=evening) == 0
    before = (config.workdir / "predictions" / "record.jsonl").read_bytes()
    capsys.readouterr()
    # The next morning the predictions are still ahead of their close: all is well.
    morning = datetime(2026, 1, 2, 14, 0, tzinfo=timezone.utc)
    assert run(config.workdir, "--data-dir", str(research), now=morning) == 0
    assert "MIND" not in capsys.readouterr().out
    # A day later the same prices mean a day is going missing: said, and not with a 0.
    stale = datetime(2026, 1, 5, 14, 0, tzinfo=timezone.utc)
    assert run(config.workdir, "--data-dir", str(research), now=stale) == 1
    assert "the prices hold no later day" in capsys.readouterr().out
    assert (config.workdir / "predictions" / "record.jsonl").read_bytes() == before


def test_a_held_stock_that_leaves_the_list_is_sold(tmp_path, monkeypatch):
    """A cache whose stock list changes over time (an ``in_universe`` column),
    as the Sharadar loader builds it."""
    from agent.demo_data import make_demo_prices

    panel = make_demo_prices(n_tickers=12)
    dates = panel.index.get_level_values("date")
    tickers = panel.index.get_level_values("ticker")
    panel[store.UNIVERSE_COLUMN] = ~((tickers == "S09") & (dates < "2021-01-01"))
    research = tmp_path / "research_cache"
    store.save_prices(panel, research)
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(research))
    config = make_config(tmp_path, demo=False, tickers=None, **SETTINGS)
    session = Session.create(config)
    session.log.append("session", event="start", data=data_settings(config))
    outcome = train(
        session,
        TrainRequest(
            strategy_file=write_strategy(session, "mom.py", MOMENTUM),
            model="lightgbm",
            params={"n_estimators": 30, "num_leaves": 7},
            hypothesis="h",
        ),
    )
    assert outcome.ok, outcome.message

    yesterday = tmp_path / "live1"
    store.save_prices(panel[dates <= "2025-12-30"], yesterday)
    at = datetime(2025, 12, 30, 23, 0, tzinfo=timezone.utc)
    argv = ["--run", outcome.record.run_id, "--data-dir", str(yesterday)]
    assert run(config.workdir, *argv, now=at) == 0
    following = predict.read_following(config.workdir / "predictions")
    # Trees on a changing list, checked against the scores stored in validation.
    assert following["check"]["status"] == "passed"
    assert following["check"]["rank_correlation"] == 1.0
    first = picks_of(config.workdir, "2025-12-30")
    held = first.index[first["weight"] > 0]
    assert len(first) == 12 and len(held) == 2

    # The next day one of the two is off the list.
    gone = held[0]
    today = panel.copy()
    today.loc[(pd.Timestamp("2025-12-31"), gone), store.UNIVERSE_COLUMN] = False
    live = tmp_path / "live2"
    store.save_prices(today, live)
    at = datetime(2025, 12, 31, 23, 0, tzinfo=timezone.utc)
    assert run(config.workdir, "--data-dir", str(live), now=at) == 0
    second = picks_of(config.workdir, "2025-12-31")
    assert len(second) == 12 and second["score"].notna().sum() == 11
    row = second.loc[gone]
    assert np.isnan(row["score"]) and np.isnan(row["rank"])
    assert row["weight"] == 0 and row["previous_weight"] == 0.5 and row["action"] == "sell"
    assert np.isclose(second["weight"].sum(), 1.0) and (second["weight"] > 0).sum() == 2
    entry = record_of(config.workdir)[-1]
    assert entry["n_scored"] == 11 and entry["on_time"] is True


def test_a_research_session_has_no_way_to_the_latest_prices(workdir, tmp_path):
    from agent.interfaces import BackendError

    config = make_config(tmp_path, **SETTINGS)
    session = Session.create(config)  # as agent.run makes it
    assert session.backend.recent_fn is None
    with pytest.raises(BackendError, match="only daily predictions"):
        session.backend.load_recent_prices(tickers=config.tickers, start=config.start)
    last = session.prices().index.get_level_values("date").max()
    assert last < pd.Timestamp(session.splits.test_start)


# --- found by the second independent review ------------------------------------------
def test_a_run_trained_with_the_earlier_ids_is_fitted_in_the_order_it_was_trained_in(
    workdir, tmp_path, monkeypatch, capsys
):
    """Before the ids were dealt out by keyed hash they were one shuffle of
    the whole list. Trees fitted in that order are fitted in it again."""
    from agent import training

    session, prices_path, days = open_session(workdir, tmp_path)
    prices = session.prices()
    old, _ = runner.hide_tickers(prices, 7, "whole_list")
    names = sorted(prices.index.get_level_values("ticker").unique())
    shuffle = np.random.default_rng(7).permutation(len(names))
    by_hand = prices.rename(
        index={name: f"id{place:03d}" for name, place in zip(names, shuffle, strict=True)},
        level="ticker",
    ).sort_index()
    pd.testing.assert_frame_equal(old, by_hand)
    new, _ = runner.hide_tickers(prices, 7)
    assert not new["close"].equals(old["close"])  # the same ids, on other stocks
    with pytest.raises(ValueError, match="id_order"):
        runner.hide_tickers(prices, 7, "alphabetical")

    assert session.log.runs()[TREES].train["id_order"] == "keyed"
    monkeypatch.setattr(training, "ID_ORDER", "whole_list")
    outcome = train(
        session,
        TrainRequest(
            strategy_file=write_strategy(session, "mom.py", MOMENTUM),
            model="lightgbm",
            params={"n_estimators": 31, "num_leaves": 7},
            hypothesis="h",
        ),
    )
    assert outcome.ok, outcome.message
    earlier = outcome.record.run_id
    following, sources = predict.prepare_following(session.config, earlier, 1)
    (part,) = following["recipe"]["components"]
    assert part["id_order"] == "whole_list"
    check = predict.self_check(session, following, sources, prices_path, days)
    assert check["status"] == "passed" and check["rank_correlation"] == 1.0
    # In the other order the same rows give other trees: this is what the note is for.
    part["id_order"] = "keyed"
    check = predict.self_check(session, following, sources, prices_path, days)
    assert check["rank_correlation"] < 1.0
    # A record that does not say (a run from before) means the earlier order.
    record = session.log.runs()[TREES]
    monkeypatch.setattr(record, "train", {})
    monkeypatch.setattr(predict.ResearchLog, "runs", lambda self: {TREES: record})
    unsaid, _ = predict.prepare_following(session.config, TREES, 1)
    assert unsaid["recipe"]["components"][0]["id_order"] == "whole_list"
    monkeypatch.undo()

    assert run(workdir, "--run", earlier, "--as-of", DAY1) == 0
    out = capsys.readouterr().out
    assert "Check passed: rank correlation 1.0" in out
    assert f"Mind: {earlier} was trained before the hidden ticker ids" in out
    assert run(workdir, "--run", TREES, "--switch", "--as-of", DAY2) == 0
    assert "was trained before the hidden ticker ids" not in capsys.readouterr().out


@pytest.mark.parametrize("stops", ["before the record", "after the record"])
def test_a_choice_of_model_cut_off_by_a_crash_is_put_right(three_days, stops, monkeypatch, capsys):
    folder = three_days / "predictions"
    before = (folder / "following.json").read_bytes()
    real = predict.append_entry if stops == "before the record" else predict.settle_pending

    def power_cut(*args, **kwargs):
        pending = folder / predict.PENDING_DIR
        if stops == "after the record":
            if not pending.is_dir():
                return real(*args, **kwargs)  # the look at the start of the command
            # The line is in the record; the files are on their way.
            shutil.rmtree(folder / "model")
            (pending / "model").rename(folder / "model")
        elif args[1]["kind"] != "follow":
            return real(*args, **kwargs)
        raise KeyboardInterrupt

    name = "append_entry" if stops == "before the record" else "settle_pending"
    monkeypatch.setattr(predict, name, power_cut)
    with pytest.raises(KeyboardInterrupt):
        run(three_days, "--run", SLOW, "--switch", "--as-of", DAY4, "--no-check")
    monkeypatch.setattr(predict, name, real)
    assert (folder / predict.PENDING_DIR).is_dir()
    assert (folder / "following.json").read_bytes() == before
    capsys.readouterr()
    run(three_days, "--verify")
    assert "a change of model was interrupted" in capsys.readouterr().out

    if stops == "before the record":
        # The choice never reached the record: it is dropped, and FITTED goes on.
        assert run(three_days, "--as-of", DAY4) == 0
        assert "never reached the record was dropped" in capsys.readouterr().out
        assert predict.read_following(folder)["run"] == FITTED
        assert record_of(three_days)[-1]["run"] == FITTED
        assert run(three_days, "--run", SLOW, "--switch", "--as-of", "2025-06-06") == 0
    else:
        # The record says SLOW: the files are moved into place, and SLOW goes on.
        assert run(three_days, "--as-of", DAY4) == 0
        assert f"the choice of {SLOW} was in the record and is now in place" in (
            capsys.readouterr().out
        )
    assert not (folder / predict.PENDING_DIR).exists()
    assert predict.read_following(folder)["run"] == SLOW
    assert record_of(three_days)[-1]["run"] == SLOW
    assert predict.verify_record(folder) == ([], [])
    assert sorted(p.name for p in (folder / "earlier").iterdir()) == [f"01-{FITTED}"]
    assert (folder / "earlier" / f"01-{FITTED}" / "following.json").read_bytes() == before


def test_a_first_choice_cut_off_by_a_crash_leaves_nothing_behind(workdir, monkeypatch, capsys):
    folder = workdir / "predictions"
    real = predict.append_entry

    def power_cut(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(predict, "append_entry", power_cut)
    with pytest.raises(KeyboardInterrupt):
        run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check")
    monkeypatch.setattr(predict, "append_entry", real)
    assert not (folder / "following.json").exists() and not (folder / "record.jsonl").exists()
    # A plain daily run has nothing to follow, and says so instead of saving a day.
    assert run(workdir, "--as-of", DAY1) == 2
    assert "no model is followed here yet" in capsys.readouterr().err
    assert not (folder / predict.PENDING_DIR).exists()
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check") == 0
    assert predict.verify_record(folder) == ([], [])
    # A description with no record behind it is a problem, not an empty record.
    (folder / "record.jsonl").unlink()
    problems, _ = predict.verify_record(folder)
    assert problems == ["following.json is there, but no line of the record chose a model"]
    assert run(workdir, "--as-of", DAY2) == 2


def test_a_repair_takes_off_one_day_at_most_and_deletes_nothing(three_days, capsys):
    folder = three_days / "predictions"
    assert run(three_days, "--as-of", DAY4) == 0
    lines = lines_of(folder)
    changed = (folder / "picks" / f"{DAY3}.csv").read_bytes() + b"X,1,1,0,0,\n"
    (folder / "picks" / f"{DAY3}.csv").write_bytes(changed)
    (folder / "picks" / f"{DAY2}.csv").unlink()
    half = (folder / "picks" / f"{DAY4}.csv").read_bytes()[:40]
    (folder / "picks" / f"{DAY4}.csv").write_bytes(half)
    capsys.readouterr()
    # The last day goes. The days before it are not a crash's doing, and stay a problem.
    assert run(three_days, "--repair") == 1
    out = capsys.readouterr().out
    assert f"the entry of {DAY4}" in out and DAY3 not in out.split("still has problems")[0]
    assert "still has problems that this cannot repair" in out
    after = lines_of(folder)
    assert after[:4] == lines[:4] and len(after) == 5
    repair = json.loads(after[4])
    assert repair["taken_off"] == [f"the entry of {DAY4}, whose picks file is not whole"]
    assert (folder / repair["kept_in"]).read_bytes() == lines[4] + b"\n"
    # The file that did not match is kept, not deleted.
    assert (folder / repair["picks_kept_in"]).read_bytes() == half
    assert (folder / "picks" / f"{DAY3}.csv").read_bytes() == changed
    problems, _ = predict.verify_record(folder)
    assert len(problems) == 2 and DAY2 in problems[0] and DAY3 in problems[1]
    # A second repair finds a whole end, takes nothing off, and still says 1.
    assert run(three_days, "--repair") == 1
    assert "nothing was taken off" in capsys.readouterr().out
    assert lines_of(folder) == after


def test_a_repair_touches_no_file_outside_the_picks_folder(three_days, capsys):
    folder = three_days / "predictions"
    log = three_days / "state" / "research_log.jsonl"
    before = log.read_bytes()
    entry = {
        "kind": "picks",
        "signal_date": DAY4,
        "picks_file": "../state/research_log.jsonl",
        "picks_sha256": "0" * 64,
        "prev": predict.record_head(folder),
    }
    line = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()
    write_lines(folder, [*lines_of(folder), line])
    assert run(three_days, "--repair") == 1
    assert "nothing was taken off" in capsys.readouterr().out
    assert log.read_bytes() == before
    problems, _ = predict.verify_record(folder)
    assert problems == [
        f"line 5: ../state/research_log.jsonl is not where the picks of {DAY4} are kept"
    ]


def test_a_switch_on_a_day_already_saved_fits_the_new_model_first(three_days, monkeypatch, capsys):
    folder = three_days / "predictions"
    real = predict.make_scores

    def fails(*args, **kwargs):
        raise predict.PredictError("the model of r003 could not be fitted: out of memory")

    monkeypatch.setattr(predict, "make_scores", fails)
    assert run(three_days, "--run", SLOW, "--switch", "--as-of", DAY3, "--no-check") == 2
    assert predict.read_following(folder)["run"] == FITTED
    assert not (folder / "earlier").exists()

    fitted = []
    monkeypatch.setattr(predict, "make_scores", lambda *a, **k: fitted.append(1) or real(*a, **k))
    capsys.readouterr()
    assert run(three_days, "--run", SLOW, "--switch", "--as-of", DAY3) == 0
    out = capsys.readouterr().out
    assert fitted == [1, 1]  # once for the check, once for the day
    assert "already saved by the model followed before" in out and "MIND" not in out
    assert predict.read_following(folder)["run"] == SLOW
    kinds = [(e["kind"], e["run"]) for e in record_of(three_days) if "run" in e]
    assert kinds[-2:] == [("picks", FITTED), ("follow", SLOW)]
    assert predict.verify_record(folder) == ([], [])


def test_prices_put_together_before_their_last_close_are_refused(real_workspace, tmp_path, capsys):
    """A cache built at noon holds half a day as its last row, whenever it is used."""
    config, research, run_id = real_workspace
    live = tmp_path / "noon"
    shutil.copytree(research, live)
    meta = store.read_meta(live)
    evening = datetime(2025, 12, 31, 22, 0, tzinfo=timezone.utc)
    argv = ["--run", run_id, "--data-dir", str(live)]
    meta["built_at_utc"] = "2025-12-31T17:00:00+00:00"  # noon in New York
    (live / store.META_FILE).write_text(json.dumps(meta))
    assert run(config.workdir, *argv, now=evening) == 2
    assert "before the close of their last day, 2025-12-31" in capsys.readouterr().err
    assert not (config.workdir / "predictions").exists()
    meta["built_at_utc"] = "2025-12-31T21:30:00+00:00"  # half an hour after the close
    (live / store.META_FILE).write_text(json.dumps(meta))
    assert run(config.workdir, *argv, now=evening) == 0
    assert record_of(config.workdir)[-1]["on_time"] is True

    # The folder of those prices is now out of reach of research in this workspace.
    listed = (config.workdir / "predictions" / predict.PRICE_FOLDERS_FILE).read_text()
    assert listed.splitlines() == [str(live.resolve())]
    assert live.resolve() in Session.create(config).protected_dirs()
    assert run(config.workdir, "--data-dir", str(live), now=evening) == 0
    assert listed == (config.workdir / "predictions" / predict.PRICE_FOLDERS_FILE).read_text()
    assert predict.verify_record(config.workdir / "predictions")[0] == []


def test_one_command_at_a_time(three_days, capsys):
    from agent.keepgoing import SearchLock

    before = (three_days / "predictions" / "record.jsonl").read_bytes()
    lock = SearchLock(three_days / "state" / predict.LOCK_FILE)
    assert lock.acquire()
    try:
        assert run(three_days, "--as-of", DAY4) == 2
        assert "another `python -m agent.predict` is at work" in capsys.readouterr().err
        assert run(three_days, "--repair") == 2
        # Reading is not held up.
        assert run(three_days, "--verify") == 0 and run(three_days, "--status") == 0
    finally:
        lock.release()
    assert (three_days / "predictions" / "record.jsonl").read_bytes() == before
    assert run(three_days, "--as-of", DAY4) == 0


def test_the_words_of_a_failed_fit_are_not_passed_on(workdir, monkeypatch, capsys):
    """Strategy code that fails here had the latest prices in front of it."""

    def fit(job, timeout_s, seed):
        told = {
            "ok": False,
            "error_type": "ValueError",
            "error": "ValueError: S03 closed at 181.25",
        }
        return ({**told, "traceback": "close 181.25"}, 1.0)

    monkeypatch.setattr(predict, "_run_phase", fit)
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check") == 2
    err = capsys.readouterr().err
    assert "could not be fitted: the fit stopped (ValueError)" in err
    assert "181.25" not in err and "S03" not in err
    # That the time limit ended the fit is the parent's own finding, and is said.
    told = {"ok": False, "error": "training timed out after 5s", "timed_out": True}
    monkeypatch.setattr(predict, "_run_phase", lambda *a: (told, 5))
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check") == 2
    # The limit named is the one in force, not a number from the result.
    assert "could not be fitted: training timed out after 1800s" in capsys.readouterr().err
    assert not (workdir / "predictions").exists()


@pytest.mark.parametrize(
    "told",
    [
        # An error whose text begins the way the parent's own word for the time limit does.
        {"error_type": "Late", "error": "training timed out. S03 closed at 181.25"},
        # The name of an error is a text of the code's choosing.
        {"error_type": "S03 closed at 181.25", "error": "S03 closed at 181.25: x"},
        {"error_type": ["S03 closed at 181.25"], "error": "x"},
        # The parent's word for a stop, to the letter, from the code.
        {"error_type": "cut short", "error": CUT_SHORT},
        # A result file that claims the parent's findings without the parent's say.
        {"error": "S03 closed at 181.25", "cut_short": "yes", "timed_out": 1},
    ],
)
def test_strategy_code_cannot_choose_the_words_about_a_failed_fit(
    workdir, monkeypatch, capsys, told
):
    """Neither the text of an error nor its name says how a fit ended: both
    are the code's, which could put the latest prices in either."""
    monkeypatch.setattr(predict, "_run_phase", lambda *a: ({"ok": False, **told}, 1.0))
    assert run(workdir, "--run", FITTED, "--as-of", DAY1, "--no-check") == 2
    err = capsys.readouterr().err
    assert "could not be fitted: the fit stopped (" in err
    assert "181.25" not in err and "S03" not in err
    assert "timed out" not in err and "cut short" not in err
    if told.get("error_type") is not None:
        assert "the fit stopped (an error of the strategy code's own kind)" in err


def test_a_fit_that_fails_on_the_latest_prices_says_nothing_of_them(workdir, tmp_path, capsys):
    """The same through the real training process: code that passes for a run
    that timed out, with the day's highest close in the name of its error."""
    session = Session.create(make_config(tmp_path, **SETTINGS))
    days = session.prices().index.get_level_values("date").unique()
    research_days = int((days <= pd.Timestamp(session.splits.validation_end)).sum())
    source = MOMENTUM.replace(
        '    close = prices["close"]',
        f"    if prices.index.get_level_values('date').nunique() > {research_days}:\n"
        '        last = prices["close"].groupby(level="ticker").last()\n'
        '        told = "training timed out. HIGHEST-CLOSE " + str(round(float(last.max()), 2))\n'
        "        raise type(told, (Exception,), {})('and more of the same')\n"
        '    close = prices["close"]',
    )
    request = TrainRequest(
        strategy_file=write_strategy(session, "tells.py", source),
        model="signal",
        params={"weights": {"mom": 1.0}},
        hypothesis="h",
    )
    outcome = train(session, request)
    assert outcome.ok and outcome.record.train["validation_fit"]["ok"], outcome.message
    assert run(workdir, "--run", outcome.record.run_id, "--as-of", DAY1, "--no-check") == 2
    err = capsys.readouterr().err
    assert "the fit stopped (an error of the strategy code's own kind)" in err
    assert "HIGHEST-CLOSE" not in err and "timed out" not in err and "more of the same" not in err


def test_scores_in_other_columns_are_refused_without_naming_the_columns(
    workdir, monkeypatch, capsys
):
    """The file of scores lies where the strategy code could write."""
    real = predict._run_phase

    def fit(job, timeout_s, seed):
        result = real(job, timeout_s, seed)
        path = Path(job["out_dir"]) / LIVE_PREDICTIONS
        pd.read_parquet(path).rename(columns={"score": "S03 closed at 181.25"}).to_parquet(path)
        return result

    monkeypatch.setattr(predict, "_run_phase", fit)
    assert run(workdir, "--run", SLOW, "--as-of", DAY1, "--no-check") == 2
    err = capsys.readouterr().err
    assert f"the scores of {SLOW} are not in the columns they should be" in err
    assert "181.25" not in err


def test_the_counts_kept_of_a_fit_are_counts(workdir, tmp_path, monkeypatch):
    session, prices_path, days = open_session(workdir, tmp_path)
    following, sources = predict.prepare_following(session.config, SLOW, 1)
    real = predict._run_phase

    def fit(job, timeout_s, seed):
        result, seconds = real(job, timeout_s, seed)
        return {**result, "n_features": "S03 closed at 181.25", "n_train_rows": True}, seconds

    monkeypatch.setattr(predict, "_run_phase", fit)
    _, fits = predict.make_scores(
        session, following, sources, prices_path, days, pd.Timestamp(DAY1)
    )
    assert [(fit["n_features"], fit["n_train_rows"]) for fit in fits] == [(None, None)]


def test_output_the_terminal_cannot_show_does_not_stop_the_command(tmp_path, monkeypatch):
    """On Windows a character outside the console's code page is an error in the
    middle of the output when that is piped or sent to a file."""
    import io
    import sys

    out = io.TextIOWrapper(
        io.BytesIO(), encoding="ascii", newline="\n"
    )  # errors="strict", as a pipe has
    monkeypatch.setattr(sys, "stdout", out)
    assert predict.main(["--workdir", str(tmp_path / "nothing here"), "--status"]) == 0
    print("r\u00e9sum\u00e9 \u2014 saved")
    out.flush()
    assert out.buffer.getvalue().endswith(b"r?sum? ? saved\n")

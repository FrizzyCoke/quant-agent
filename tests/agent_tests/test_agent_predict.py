"""Daily predictions (agent/predict.py), on demo prices.

One workspace is made once: a buy-only session with the market baseline, a
fitted model, two signals, two blends of the signals and a run that trades
the fitted model by other rules. Each test follows one of them on a copy.
The demo prices end in 2025, so "today" is a day given with ``--as-of``.
"""

import json
import shutil
from datetime import datetime, timezone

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
FITTED, SLOW, FAST, BLEND, SMOOTH_BLEND, OTHER_RULES = (
    "r002",
    "r003",
    "r004",
    "r005",
    "r006",
    "r007",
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
    assert list(session.log.runs()) == [f"r{n:03d}" for n in range(1, 8)]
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
    session = Session.create(config, load_backend(config.state_dir / "demo_cache"))
    panel = session.backend.load_recent_prices(tickers=config.tickers, start=config.start)
    path = config.state_dir / predict.WORK_DIR / "prices.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(path)
    days = panel.index.get_level_values("date").unique().sort_values()
    return session, path, days


# --- the scores are the tested ones -------------------------------------------------
@pytest.mark.parametrize("run_id", [FITTED, SLOW, BLEND, OTHER_RULES])
def test_the_live_path_makes_the_scores_the_run_was_tested_with(workdir, tmp_path, run_id):
    """Fed the days of validation, the code that makes tomorrow's scores gives
    back, to the last digit, what the run stored when it was trained."""
    session, prices_path, days = open_session(workdir, tmp_path)
    following, sources = predict.prepare_following(session.config, run_id, 1)
    last = session.splits.validation_periods[-1]
    stored = load_predictions(session, run_id, "validation")
    for day in ("2022-03-15", "2023-11-24"):  # early in the period, and its last day
        made_scores, _ = predict.make_scores(
            session, following, sources, prices_path, days, Period(last.fit_end, last.start, day)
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
        assert check["stocks_compared"] == check["stocks_stored"] == 12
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
        session,
        following,
        sources,
        prices_path,
        days,
        Period(period.fit_end, period.start, "2025-06-02"),
        [research],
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
        (session.config.state_dir / predict.WORK_DIR / FITTED / "result.json").read_text()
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
        "ok",
    }
    assert result["ok"] and result["phase"] == "live" and result["pred_coverage"] == 1.0
    assert fits == [{"run": FITTED, "n_train_rows": result["n_train_rows"], "n_features": 2}]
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
    assert late["signal_date"] == DAY2 and late["on_time"] is False and late["clock"] == "real"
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


def test_update_builds_the_folder_with_the_research_caches_stock_list(
    real_workspace, tmp_path, monkeypatch
):
    _config, research, _ = real_workspace
    live = tmp_path / "live"
    calls = []

    def fake_run(command, cwd, env, check):
        calls.append((command, env[store.DATA_DIR_ENV_VAR]))
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(predict.subprocess, "run", fake_run)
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
    with pytest.raises(predict.PredictError, match="announcement scores"):
        predict.update_live_data(live, research, ["announcements"])

    monkeypatch.setattr(
        predict.subprocess, "run", lambda *a, **k: type("Done", (), {"returncode": 2})()
    )
    with pytest.raises(predict.PredictError, match=r"download or the build .* failed"):
        predict.update_live_data(live, research, [])
    monkeypatch.setattr(
        predict.subprocess, "run", lambda *a, **k: type("Done", (), {"returncode": 1})()
    )
    assert predict.update_live_data(live, research, []) == [
        "the loader's checks found problems in the downloaded prices"
    ]

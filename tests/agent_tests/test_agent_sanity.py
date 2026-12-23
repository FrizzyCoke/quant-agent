"""The sanity check of the pipeline (``python -m agent.sanity``).

Three kinds of test. The copies of the prices are what they claim to be. The
check passes on a pipeline that is sound and leaves the real research alone.
And, the part that makes a pass worth something: when the pipeline is broken
on purpose, in the referee or in the process that fits the models, the check
that is there for that kind of break fails.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import referee.engine
from agent import sanity
from agent.demo_data import make_demo_prices
from agent.sanity import EARLY, LAG, LOUD, MODEST, PLANTED_COLUMNS, Check, Grid
from agent_tests.helpers import TICKERS, make_config
from data import store

DEV_END = "2019-11-26"


def demo_panel(n_tickers: int = 40, start: str = "2010-01-01") -> pd.DataFrame:
    prices = make_demo_prices(n_tickers)
    days = prices.index.get_level_values("date")
    return prices[(days >= start) & (days <= DEV_END)]


def changing_panel() -> pd.DataFrame:
    """Sixteen simulated stocks with late starts, an end, a wipe-out and a hole."""
    prices = demo_panel(16, "2014-01-01").copy()
    days = prices.index.get_level_values("date")
    tickers = prices.index.get_level_values("ticker")
    listed = np.ones(len(prices), dtype=bool)
    listed &= ~((tickers == "S12") & (days >= "2018-01-01"))  # drops off the list
    listed &= ~((tickers == "S13") & (days < "2018-01-01"))  # comes onto it
    prices[store.UNIVERSE_COLUMN] = listed
    keep = ~((tickers == "S14") & (days < "2016-07-01"))  # no rows before it came into view
    keep &= ~((tickers == "S15") & (days > "2018-06-15"))  # stops trading
    keep &= ~((tickers == "S03") & (days >= "2017-03-01") & (days <= "2017-03-07"))  # a hole
    prices = prices[keep].copy()
    # The last bar of S15 is a total loss, as the Sharadar build books a bankruptcy.
    last = prices.index[prices.index.get_level_values("ticker") == "S15"][-1]
    before = prices.loc[last, "close"]
    for column in ("open", "high", "low", "close"):
        prices.loc[last, column] = before * 1e-4
    return prices.sort_index()


def returns_by_day(prices: pd.DataFrame) -> pd.DataFrame:
    close = prices["close"].unstack("ticker")
    return close.ffill() / close.ffill().shift(1) - 1


# --- the shuffled copy -------------------------------------------------------------------------
@pytest.mark.parametrize("panel", [demo_panel(12, "2015-01-01"), changing_panel()])
def test_the_shuffled_copy_keeps_everything_but_who_gets_which_return(panel):
    worlds = sanity.make_worlds(panel, seed=3)
    shuffled = worlds.shuffled
    assert shuffled.index.equals(panel.index)
    assert list(shuffled.columns) == list(panel.columns)
    assert (shuffled.dtypes == panel.dtypes).all()
    for untouched in set(panel.columns) - {"open", "high", "low", "close"}:
        pd.testing.assert_series_equal(shuffled[untouched], panel[untouched])
    assert np.isfinite(shuffled["close"]).all() and (shuffled["close"] > 0).all()
    # Every ticker starts from its own first price.
    first = panel.groupby(level="ticker")["close"].first()
    pd.testing.assert_series_equal(shuffled.groupby(level="ticker")["close"].first(), first)
    # A bar keeps its shape around its close.
    for column in ("open", "high", "low"):
        np.testing.assert_allclose(
            shuffled[column] / shuffled["close"], panel[column] / panel["close"], rtol=1e-9
        )


def test_each_day_has_the_same_returns_dealt_out_differently():
    panel = changing_panel()
    close = panel["close"].unstack("ticker")
    present = close.notna()
    has = present & close.ffill().shift(1).notna()
    before = returns_by_day(panel).where(has)
    after = returns_by_day(sanity.make_worlds(panel, seed=1).shuffled).where(has)
    moved = 0
    for day in before.index[1:]:
        a, b = before.loc[day].dropna(), after.loc[day].dropna()
        assert list(a.index) == list(b.index)  # the same tickers have a return
        np.testing.assert_allclose(np.sort(a.to_numpy()), np.sort(b.to_numpy()), rtol=1e-7)
        moved += int(not np.allclose(a.to_numpy(), b.to_numpy()))
    assert moved > 0.99 * (len(before) - 1)


def test_shuffling_takes_away_what_the_past_says_about_the_future():
    # Prices in which yesterday's return says a great deal about today's.
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2012-01-02", periods=900)
    tickers = [f"T{i:02d}" for i in range(30)]
    returns = np.zeros((len(days), len(tickers)))
    for t in range(1, len(days)):
        returns[t] = 0.5 * returns[t - 1] + rng.normal(0, 0.01, len(tickers))
    close = 50 * np.exp(np.cumsum(returns, axis=0))
    index = pd.MultiIndex.from_product([days, tickers], names=["date", "ticker"])
    panel = pd.DataFrame(
        {name: close.ravel() for name in ("open", "high", "low", "close")}, index=index
    )
    panel["volume"] = 1e6
    grid = Grid(panel.index)
    everywhere = np.ones(grid.shape, dtype=bool)

    def carry_over(prices: pd.DataFrame) -> tuple[float, float, int]:
        table = grid.wide(prices["close"].to_numpy())
        yesterday = table / sanity._later(table, 1) - 1
        return sanity.planted_ic(table, yesterday, everywhere, lag=1)

    real_ic, real_t, _ = carry_over(panel)
    shuffled_ic, shuffled_t, _ = carry_over(sanity.make_worlds(panel, seed=0).shuffled)
    assert real_ic > 0.3 and real_t > 30
    assert abs(shuffled_t) < 3.5 and abs(shuffled_ic) < 0.02


def test_the_same_seed_gives_the_same_copies_and_another_seed_others():
    panel = demo_panel(12, "2016-01-01")
    one, again, other = (sanity.make_worlds(panel, seed) for seed in (5, 5, 6))
    pd.testing.assert_frame_equal(one.shuffled, again.shuffled)
    pd.testing.assert_frame_equal(one.planted, again.planted)
    pd.testing.assert_frame_equal(one.columns, again.columns)
    assert not np.allclose(one.shuffled["close"], other.shuffled["close"])


# --- the planted copy ----------------------------------------------------------------------------
def test_each_planted_column_moves_the_return_of_its_own_day_and_no_other():
    panel = demo_panel()
    worlds = sanity.make_worlds(panel, seed=2)
    assert list(worlds.columns.columns) == list(PLANTED_COLUMNS)
    assert worlds.columns.index.equals(panel.index)
    assert (worlds.columns.dtypes == "float64").all()
    grid = Grid(panel.index)
    allowed = sanity._allowed(panel, grid)
    close = grid.wide(worlds.planted["close"].to_numpy())

    def ic(column: str, lag: int) -> tuple[float, float]:
        return sanity.planted_ic(close, grid.wide(worlds.columns[column]), allowed, lag)[:2]

    # The loud and the early column are new every day: all of their strength
    # sits at one lag, and a day to either side there is nothing.
    assert ic(LOUD, LAG[LOUD])[0] == pytest.approx(sanity.LOUD_IC, abs=0.01)
    assert ic(EARLY, LAG[EARLY])[0] == pytest.approx(sanity.EARLY_IC, abs=0.01)
    for column in (LOUD, EARLY):
        for lag in {0, 1, 2, 3} - {LAG[column]}:
            assert abs(ic(column, lag)[1]) < 3.5, (column, lag)
    # The modest one is the size a rank-weighted book of 40 tickers needs for
    # a Sharpe of 2.5, well under what the referee calls implausible.
    assert worlds.targets[MODEST] == pytest.approx(2.5 / np.sqrt(40 * 252))
    value, tstat = ic(MODEST, LAG[MODEST])
    assert value == pytest.approx(worlds.targets[MODEST], abs=0.012) and tstat > 3.5
    assert value < referee.engine.IC_LIMIT / 2


def test_the_modest_signal_is_sized_by_the_number_of_tickers():
    assert sanity.modest_target(500) == pytest.approx(2.5 / np.sqrt(500 * 252))
    assert sanity.modest_target(500) < sanity.modest_target(40) < sanity.modest_target(5)
    assert sanity.modest_target(5) == sanity.MODEST_IC_CAP
    # Whatever the size, the Sharpe it aims at is under the referee's tripwire.
    assert sanity.MODEST_SHARPE < referee.engine.SHARPE_LIMIT
    assert sanity.EARLY_IC < referee.engine.IC_LIMIT < sanity.LOUD_IC


def test_a_changing_list_keeps_its_rows_and_flags_in_the_planted_copy():
    panel = changing_panel()
    worlds = sanity.make_worlds(panel, seed=0)
    assert worlds.planted.index.equals(panel.index)
    pd.testing.assert_series_equal(worlds.planted["in_universe"], panel["in_universe"])
    assert np.isfinite(worlds.planted["close"]).all() and (worlds.planted["close"] > 0).all()
    assert worlds.columns.notna().all().all()  # a value on every row the panel has
    assert worlds.names_per_day < 16


# --- reading a result ----------------------------------------------------------------------------
def scored(expect: str, **values) -> Check:
    base = dict(ic=0.0, ic_tstat=0.0, sharpe_gross=0.0, gross_tstat=0.0, flagged=False)
    base.update(values)
    return Check("planted", "a check", expect, happened="scored", **base)


@pytest.mark.parametrize(
    ("check", "verdict"),
    [
        (scored("zero", ic_tstat=3.4, gross_tstat=-3.4), "pass"),
        (scored("zero", ic_tstat=3.6), "fail"),
        (scored("zero", gross_tstat=-3.6), "fail"),
        (scored("zero", flagged=True), "fail"),
        (scored("zero", ic_tstat=None), "error"),
        (scored("found", ic=0.0098, planted_ic=0.01), "pass"),
        (scored("found", ic=0.0085, planted_ic=0.01), "fail"),
        (scored("found", ic=0.0, planted_ic=0.01), "fail"),
        (scored("found", ic=0.01, planted_ic=0.01, flagged=True), "fail"),
        (scored("found", ic=0.01, planted_ic=None), "error"),
        (scored("alarm", ic=0.2, planted_ic=0.2, flagged=True), "pass"),
        (scored("alarm", ic=0.2, planted_ic=0.2, flagged=False), "fail"),
        (scored("alarm", ic=0.0, planted_ic=0.2, flagged=True), "fail"),
        (scored("learned", ic=0.11, planted_ic=0.2), "pass"),
        (scored("learned", ic=0.09, planted_ic=0.2), "fail"),
        (scored("learned", ic=-0.2, planted_ic=0.2), "fail"),
        (Check("cheats", "a cheat", "refused", happened="refused"), "pass"),
        (scored("refused", ic=0.9), "fail"),
        (Check("cheats", "a cheat", "refused", happened="error"), "error"),
        (Check("shuffled", "honest", "zero", happened="refused"), "error"),
        (Check("shuffled", "honest", "zero", happened="error"), "error"),
    ],
)
def test_what_counts_as_a_pass(check, verdict):
    assert sanity.judge(check).verdict == verdict


def test_only_a_refusal_by_a_look_ahead_guard_counts_as_refused():
    assert sanity._is_guard("Look-ahead detected: these features change")
    assert sanity._is_guard("Price level used: these features change")
    assert not sanity._is_guard("training timed out after 900s")
    assert not sanity._is_guard("Strategy code rejected: import of 'os' is not allowed")


def test_the_report_says_plainly_whether_it_passed():
    good = sanity.Result(
        source="demo", dev_start="2017-01-01", dev_end=DEV_END, planted={MODEST: 0.02}
    )
    good.checks = [
        sanity.judge(scored("zero", ic_tstat=1.0)),
        sanity.judge(Check("cheats", "a cheat", "refused", happened="refused")),
    ]
    good.checks[0].group = "shuffled"
    assert good.passed
    text = sanity.report(good)
    assert "PASSED: all 2 checks" in text and "FAIL" not in text
    assert "validation and the sealed test were not looked at" in text

    bad = sanity.Result(source="demo")
    bad.checks = [sanity.judge(scored("zero", ic_tstat=9.0))]
    assert not bad.passed and "FAILED: 1 of 1" in sanity.report(bad)

    unfinished = sanity.Result(source="demo")
    unfinished.checks = [sanity.judge(Check("shuffled", "honest", "zero", happened="error"))]
    assert not unfinished.passed and "NOT FINISHED" in sanity.report(unfinished)
    assert not sanity.Result().passed  # nothing run is not a pass


def test_the_models_can_be_left_out_and_the_rest_still_runs():
    every = sanity.tasks(sanity.MODEL_CHOICES)
    assert len(every) == 14
    assert [task.expect for task in every if task.group == "cheats"] == ["refused"] * 3
    without = sanity.tasks(())
    assert {task.model for task in without} == {"signal"} and len(without) == 7
    assert all(task.horizon == sanity.LEARN_HORIZON for task in every if task.expect == "learned")


# --- the whole check, on a sound pipeline ------------------------------------------------------
def test_the_whole_check_passes_on_demo_prices_and_tidies_up(tmp_path, capsys):
    workdir = tmp_path / "sanity"
    small = ["--tickers", ",".join(TICKERS), "--start", "2015-01-01"]
    code = sanity.main(["--demo", "--workdir", str(workdir), *small])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "Sanity check PASSED: all 14 checks" in out
    result = json.loads((workdir / sanity.RESULT_FILE).read_text())
    assert result["passed"] is True and len(result["checks"]) == 14
    assert {check["verdict"] for check in result["checks"]} == {"pass"}
    by_name = {check["name"]: check for check in result["checks"]}
    # A model that memorises its rows scores them well and dev not at all.
    tree = by_name["a tree that memorises (custom model)"]
    assert tree["train_ic"] > 0.3 and abs(tree["ic_tstat"]) < 3.5
    # What the pipeline measures is what was planted, to the last digit shown.
    for name in ("modest signal, read directly", "loud signal, read directly"):
        assert by_name[name]["share_found"] == pytest.approx(1.0, abs=1e-6)
    assert by_name["modest signal, read directly"]["flagged"] is False
    assert by_name["loud signal, read directly"]["flagged"] is True
    report = (workdir / sanity.REPORT_FILE).read_text()
    assert "PASSED: all 14 checks" in report
    # The copies of the prices are gone; the code and the scores are kept.
    assert not (workdir / "shuffled" / "cache").exists()
    assert not (workdir / "planted" / "workspace" / "state" / "data").exists()
    assert not (workdir / "demo_prices").exists()
    assert (workdir / "planted" / "workspace" / "state" / "research_log.jsonl").is_file()
    assert (workdir / ".gitignore").read_text() == "*\n"


@pytest.fixture
def real_cache(tmp_path, monkeypatch) -> Path:
    """A price cache with a changing list and prices that run past dev into validation and test."""
    prices = make_demo_prices(16)
    late = prices[prices.index.get_level_values("date") > DEV_END]
    late = late.assign(**{store.UNIVERSE_COLUMN: True})
    directory = tmp_path / "real_cache"
    store.save_prices(pd.concat([changing_panel(), late]).sort_index(), directory)
    meta = {"source": "Sharadar bulk files", "kind": "point_in_time", "universe_note": "Top 16."}
    (directory / store.META_FILE).write_text(json.dumps(meta))
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))
    return directory


def test_the_real_research_is_left_alone_and_validation_is_never_read(tmp_path, real_cache):
    before = {path.name: path.read_bytes() for path in real_cache.iterdir()}
    base = make_config(tmp_path, demo=False, tickers=None, start=None)
    workdir = tmp_path / "sanity"
    result = sanity.run_sanity(base, workdir, models=("ridge",), keep_data=True)
    assert result.passed, [(c.name, c.verdict, c.detail) for c in result.checks]
    assert result.last_day <= DEV_END and result.dev_end == DEV_END

    # The real cache: the same files with the same bytes. No evaluation log
    # appeared there, so the referee has no look on record, of any split.
    assert {path.name: path.read_bytes() for path in real_cache.iterdir()} == before
    assert store.EVALUATION_LOG not in before
    # The data layer points at the real cache again.
    assert store.data_dir() == real_cache
    # No library and no workspace outside the folder of the check.
    assert not base.memory_dir.exists() and not base.workdir.exists()
    assert not any(workdir.rglob("no_library"))

    for name in ("shuffled", "planted"):
        cache = workdir / name / "cache"
        days = pd.read_parquet(cache / store.PRICES_FILE).index.get_level_values("date")
        assert days.max() <= pd.Timestamp(DEV_END)  # nothing of validation in the copy
        assert len(pd.read_parquet(cache / store.TEST_PRICES_FILE)) == 0
        # The copy's own referee log: every look was a look at dev.
        looks = pd.read_json(cache / store.EVALUATION_LOG, lines=True)
        assert set(looks["split"]) == {"dev"}
        assert pd.to_datetime(looks["end"]).max() <= pd.Timestamp(DEV_END)
        # The list changes over time in the copy as in the original.
        assert store.read_meta(cache)["kind"] == "point_in_time"
        log = workdir / name / "workspace" / "state" / "research_log.jsonl"
        events = [json.loads(line) for line in log.read_text().splitlines()]
        assert {e["split"] for e in events if e["kind"] == "eval"} == {"dev"}
    planted = pd.read_parquet(workdir / "planted" / "cache" / store.FUNDAMENTALS_FILE)
    assert list(planted.columns) == list(PLANTED_COLUMNS)
    assert not (workdir / "shuffled" / "cache" / store.FUNDAMENTALS_FILE).exists()
    # Fewer tickers are tradable than there are: the list was applied.
    assert result.names_per_day < result.tickers


def test_a_folder_it_did_not_make_is_left_alone(tmp_path, capsys):
    workdir = tmp_path / "mine"
    (workdir / "shuffled").mkdir(parents=True)
    (workdir / "shuffled" / "notes.txt").write_text("keep me")
    code = sanity.main(["--demo", "--workdir", str(workdir)])
    assert code == 2
    assert "was not made by this command" in capsys.readouterr().err
    assert (workdir / "shuffled" / "notes.txt").read_text() == "keep me"


def test_an_unknown_model_is_an_error_before_anything_runs(tmp_path, capsys):
    assert sanity.main(["--demo", "--workdir", str(tmp_path / "s"), "--models", "ridge,gpt"]) == 2
    assert "unknown --models" in capsys.readouterr().err
    assert not (tmp_path / "s").exists()


# --- the check on a pipeline that is broken on purpose ----------------------------------------
def run_only(tmp_path, *names: str, models=("ridge",)) -> dict[str, Check]:
    """Run the named checks on the small demo panel and return them by name."""
    base = make_config(tmp_path)
    result = sanity.run_sanity(base, tmp_path / "sanity", models=models, only=names)
    assert not result.errors, [(c.name, c.detail) for c in result.errors]
    return {check.name: check for check in result.checks}


def break_the_runner(monkeypatch, patch: str) -> None:
    """Run every training process with ``patch`` applied to ``agent.runner`` first."""
    real_run = subprocess.run
    code = (
        "import sys\nimport agent.runner as runner\n"
        + patch
        + "\nsys.exit(runner.main(['agent.runner', sys.argv[1]]))\n"
    )

    def run(command, **kwargs):
        if list(command[1:3]) == ["-m", "agent.runner"]:
            command = [command[0], "-c", code, command[3]]
        return real_run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)


NO_REPLAY_CHECK = """
import referee.lookahead
referee.lookahead.check_no_lookahead = lambda *a, **k: {"ok": True, "cuts": [], "violations": []}
"""


def test_a_referee_that_pays_the_return_of_the_signal_day_fails_the_shuffled_check(
    tmp_path, monkeypatch
):
    # Look-ahead in the referee: a score dated t is paid the return of day t,
    # which the features of day t were made from. A linear model shows it
    # best: whatever weight it happens to put on the last day's return, with
    # either sign, lines its scores up with what it is paid.
    monkeypatch.setattr(referee.engine, "EXECUTION_LAG", -1)
    checks = run_only(tmp_path, "ridge")
    ridge = checks["ridge"]
    assert ridge.verdict == "fail" and abs(ridge.ic_tstat) > 10


def test_a_referee_that_trades_a_day_early_fails_the_planted_checks(tmp_path, monkeypatch):
    # The trade at the close the signal was made from, instead of the next one.
    monkeypatch.setattr(referee.engine, "EXECUTION_LAG", 0)
    checks = run_only(tmp_path, "too early", "loud signal, read")
    early = checks["one day too early, read directly"]
    assert early.verdict == "fail" and early.ic_tstat > 3.5  # it earns what it should not
    loud = checks["loud signal, read directly"]
    assert loud.verdict == "fail" and abs(loud.share_found) < 0.2  # and misses what it should


def test_a_model_fitted_on_the_days_it_is_scored_on_fails_the_shuffled_check(tmp_path, monkeypatch):
    break_the_runner(
        monkeypatch,
        """
real_periods = runner.read_periods
def read_periods(job, phase):
    return [runner.Stretch(p.end, p.start, p.end) for p in real_periods(job, phase)]
runner.read_periods = read_periods
""",
    )
    checks = run_only(tmp_path, "memorises", models=("tree",))
    tree = checks["a tree that memorises (custom model)"]
    assert tree.verdict == "fail" and tree.ic_tstat > 10


def test_scores_made_from_the_next_days_features_fail_the_too_early_check(tmp_path, monkeypatch):
    # After the feature checks, and with the replay check off, so that the
    # sanity check is the only thing left to notice.
    break_the_runner(
        monkeypatch,
        NO_REPLAY_CHECK
        + """
real_list = runner.only_on_the_list
def only_on_the_list(features, prices):
    return real_list(features.groupby(level="ticker").shift(-1), prices)
runner.only_on_the_list = only_on_the_list
""",
    )
    checks = run_only(tmp_path, "too early")
    early = checks["one day too early, read directly"]
    assert early.verdict == "fail" and early.ic_tstat > 3.5


def test_labels_that_start_a_day_early_fail_the_learning_check(tmp_path, monkeypatch):
    # The label includes the return of day t+1, which is the early column's.
    break_the_runner(
        monkeypatch,
        """
def forward_returns(prices, horizon):
    marks = prices["close"].unstack("ticker").ffill()
    return marks.shift(-horizon) / marks - 1
runner.forward_returns = forward_returns
""",
    )
    checks = run_only(tmp_path, "learned by ridge")
    ridge = checks["loud signal, to be learned by ridge"]
    assert ridge.verdict == "fail" and ridge.share_found < sanity.FOUND_BY_A_MODEL


def test_cheats_that_get_past_the_guards_fail_the_cheat_checks(tmp_path, monkeypatch):
    break_the_runner(
        monkeypatch,
        NO_REPLAY_CHECK
        + """
runner.check_no_lookahead = lambda *a, **k: 0
runner.check_price_level = lambda *a, **k: None
""",
    )
    checks = run_only(tmp_path, "days after", "whole history", "level of the price")
    assert len(checks) == 3
    for check in checks.values():
        assert check.verdict == "fail" and check.happened == "scored"
        assert "the guards let it through" in check.detail

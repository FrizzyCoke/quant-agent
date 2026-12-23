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
import referee.evaluate
from agent import sanity, training
from agent.demo_data import make_demo_prices
from agent.sanity import (
    EARLY,
    LAG,
    LOUD,
    MODEST,
    MOMENTUM_NAME,
    OTHER_RULES_NAME,
    PLANTED_COLUMNS,
    SESSION_NAME,
    Check,
    Grid,
)
from agent_tests.helpers import make_config
from data import store

DEV_END = "2019-11-26"


def demo_panel(n_tickers: int = 40, start: str = "2010-01-01") -> pd.DataFrame:
    prices = make_demo_prices(n_tickers)
    days = prices.index.get_level_values("date")
    return prices[(days >= start) & (days <= DEV_END)]


def changing_panel() -> pd.DataFrame:
    """Sixteen simulated stocks: a list that keeps changing, late starts, a wipe-out, a hole."""
    prices = demo_panel(16, "2014-01-01").copy()
    days = prices.index.get_level_values("date")
    tickers = prices.index.get_level_values("ticker")
    listed = np.ones(len(prices), dtype=bool)
    listed &= ~((tickers == "S12") & (days >= "2018-01-01"))  # drops off the list
    listed &= ~((tickers == "S13") & (days < "2018-01-01"))  # comes onto it
    # And the rest takes turns: every 60 days another 5 of every 8 are on the list.
    turn = (pd.factorize(days, sort=True)[0] // 60 + pd.factorize(tickers, sort=True)[0]) % 8
    listed &= turn < 5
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
    # a Sharpe of 1.5, well under what the referee calls implausible.
    assert worlds.targets[MODEST] == pytest.approx(1.5 / np.sqrt(40 * 252))
    value, tstat = ic(MODEST, LAG[MODEST])
    assert value == pytest.approx(worlds.targets[MODEST], abs=0.012) and tstat > 2
    assert value < referee.engine.IC_LIMIT / 2


def test_the_modest_signal_is_sized_by_the_number_of_tickers():
    assert sanity.modest_target(500) == pytest.approx(1.5 / np.sqrt(500 * 252))
    assert sanity.modest_target(500) < sanity.modest_target(40) < sanity.modest_target(2)
    assert sanity.modest_target(2) == sanity.MODEST_IC_CAP
    # Whatever the size, the Sharpe it aims at is far under the referee's
    # tripwire: four standard errors on the shortest dev window, three years.
    assert sanity.MODEST_SHARPE + 4 / np.sqrt(3) < referee.engine.SHARPE_LIMIT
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


def rules_check(**values) -> Check:
    return Check("shuffled", "other trade rules", "market", **values)


def session_check(**values) -> Check:
    return Check("session", "a buy-only session", "same", **values)


@pytest.mark.parametrize(
    ("check", "verdict"),
    [
        (scored("zero", ic_tstat=3.4, gross_tstat=-3.4), "pass"),
        (scored("zero", ic_tstat=3.6), "fail"),
        (scored("zero", gross_tstat=-3.6), "fail"),
        (scored("zero", flagged=True), "fail"),
        (scored("zero", ic_tstat=None), "error"),
        # Read as it stands, a planted column has to come out as planted,
        # to a part in a thousand, whatever its sign on these days.
        (scored("found", ic=0.010005, planted_ic=0.01), "pass"),
        (scored("found", ic=-0.002, planted_ic=-0.002), "pass"),
        (scored("found", ic=0.0098, planted_ic=0.01), "fail"),
        (scored("found", ic=0.0101, planted_ic=0.01), "fail"),
        (scored("found", ic=0.0, planted_ic=0.01), "fail"),
        (scored("found", ic=0.002, planted_ic=-0.002), "fail"),
        (scored("found", ic=0.01, planted_ic=0.01, flagged=True), "fail"),
        (scored("found", ic=0.01, planted_ic=None), "error"),
        (scored("found", ic=0.01, planted_ic=0.0), "error"),
        (scored("alarm", ic=0.2, planted_ic=0.2, flagged=True), "pass"),
        (scored("alarm", ic=0.2, planted_ic=0.2, flagged=False), "fail"),
        (scored("alarm", ic=0.198, planted_ic=0.2, flagged=True), "fail"),
        (scored("alarm", ic=0.0, planted_ic=0.2, flagged=True), "fail"),
        # A model has to learn most of it, and cannot honestly get more than all.
        (scored("learned", ic=0.11, planted_ic=0.2), "pass"),
        (scored("learned", ic=0.2, planted_ic=0.2, flagged=True), "pass"),
        (scored("learned", ic=0.09, planted_ic=0.2), "fail"),
        (scored("learned", ic=-0.2, planted_ic=0.2), "fail"),
        (scored("learned", ic=0.23, planted_ic=0.2), "fail"),
        (Check("cheats", "a cheat", "refused", happened="refused"), "pass"),
        (scored("refused", ic=0.9), "fail"),
        (Check("cheats", "a cheat", "refused", happened="error"), "error"),
        (Check("shuffled", "honest", "zero", happened="refused"), "error"),
        (Check("shuffled", "honest", "zero", happened="error"), "error"),
        # The same scores as a buy-only book. Where there is nothing to find
        # it has to earn what the market earns, to either side.
        (scored("zero", buy_only_tstat=3.4), "pass"),
        (scored("zero", buy_only_tstat=-3.4), "pass"),
        (scored("zero", buy_only_tstat=3.6), "fail"),
        (scored("zero", buy_only_tstat=-3.6), "fail"),
        (scored("zero", ic_tstat=3.6, buy_only_tstat=0.0), "fail"),
        # A book that could not be built is half a check, not a pass.
        (scored("zero", buy_only_error="ValueError: no book"), "error"),
        (scored("found", ic=0.01, planted_ic=0.01, buy_only_error="ValueError: no"), "error"),
        # A cheat that was refused was never scored, so it has no book.
        (Check("cheats", "a cheat", "refused", happened="refused", buy_only_error="x"), "pass"),
        # What is planted loudly has to be earned by the buy-only book too.
        (scored("alarm", ic=0.2, planted_ic=0.2, flagged=True, buy_only_tstat=30.0), "pass"),
        (scored("alarm", ic=0.2, planted_ic=0.2, flagged=True, buy_only_tstat=5.9), "fail"),
        (scored("alarm", ic=0.2, planted_ic=0.2, flagged=True, buy_only_tstat=-30.0), "fail"),
        (scored("alarm", ic=0.2, planted_ic=0.2, flagged=False, buy_only_tstat=30.0), "fail"),
        # Stored scores traded by other rules: only the lead over the market counts.
        (rules_check(buy_only_tstat=1.0, happened="scored"), "pass"),
        (rules_check(buy_only_tstat=-3.6, happened="scored"), "fail"),
        (rules_check(happened="scored"), "error"),
        (rules_check(buy_only_error="KeyError: no scores", happened="scored"), "error"),
        (rules_check(), "error"),
        # A buy-only session's own returns against the books made here: the
        # same calculation twice, so any difference beyond rounding fails.
        (session_check(largest_gap=0.0, days_compared=1800, happened="scored"), "pass"),
        (session_check(largest_gap=1e-12, days_compared=1800, happened="scored"), "pass"),
        (session_check(largest_gap=1e-6, days_compared=1800, happened="scored"), "fail"),
        (session_check(largest_gap=0.0, days_compared=0, happened="scored"), "error"),
        (session_check(happened="scored"), "error"),
        (session_check(happened="refused"), "error"),
        (session_check(), "error"),
    ],
)
def test_what_counts_as_a_pass(check, verdict):
    assert sanity.judge(check).verdict == verdict


def test_only_a_refusal_by_a_look_ahead_guard_counts_as_refused():
    assert sanity._is_guard("Look-ahead detected: these features change")
    assert sanity._is_guard("Price level used: these features change")
    assert not sanity._is_guard("training timed out after 900s")
    assert not sanity._is_guard("Strategy code rejected: import of 'os' is not allowed")
    # A check that could not be made is not a cheat that was caught.
    assert not sanity._is_guard("the features could not be replayed for the look-ahead check")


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
    assert "no price of the validation years or of the sealed test was scored" in text
    assert "Could not delete" not in text
    good.left_behind = ["somewhere/shuffled/cache"]
    text = sanity.report(good)
    assert "Could not delete" in text and "somewhere/shuffled/cache" in text

    bad = sanity.Result(source="demo")
    bad.checks = [sanity.judge(scored("zero", ic_tstat=9.0))]
    assert not bad.passed and "FAILED: 1 of 1" in sanity.report(bad)

    unfinished = sanity.Result(source="demo")
    unfinished.checks = [sanity.judge(Check("shuffled", "honest", "zero", happened="error"))]
    assert not unfinished.passed and "NOT FINISHED" in sanity.report(unfinished)
    assert not sanity.Result().passed  # nothing run is not a pass


def test_the_models_can_be_left_out_and_the_rest_still_runs():
    every = sanity.tasks(sanity.MODEL_CHOICES)
    assert len(every) == 18
    assert [task.expect for task in every if task.group == "cheats"] == ["refused"] * 5
    # Momentum without fitting and the tree that memorises run whatever is left out.
    without = sanity.tasks(())
    assert {task.model for task in without} == {"signal", "custom"} and len(without) == 12
    # One check trains nothing: it trades the scores of the momentum run by other rules.
    (wired,) = [task for task in every if task.expect == "same"]
    assert wired.name == SESSION_NAME and wired in without
    (again,) = [task for task in every if task.scores_of]
    assert again.name == OTHER_RULES_NAME and again.scores_of == MOMENTUM_NAME
    assert again.expect == "market" and again.rules["side"] == "long_only"
    assert every.index(again) > [task.name for task in every].index(MOMENTUM_NAME)
    assert sanity.BOOK == "long_short"  # the book the runs themselves are scored as
    assert "tree" not in sanity.MODEL_CHOICES
    assert all(task.horizon == sanity.LEARN_HORIZON for task in every if task.expect == "learned")


# --- the whole check, on a sound pipeline ------------------------------------------------------
def test_the_whole_check_passes_on_demo_prices_and_tidies_up(tmp_path, capsys):
    workdir = tmp_path / "sanity"
    # 24 tickers from 2012: two dev periods, and enough rows for the neural
    # net to learn the planted column with room to spare (on 12 tickers from
    # 2015 it falls short for some seeds, for want of data).
    tickers = ",".join(f"S{i:02d}" for i in range(24))
    small = ["--tickers", tickers, "--start", "2012-01-01"]
    code = sanity.main(["--demo", "--workdir", str(workdir), *small])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "Sanity check PASSED: all 18 checks" in out
    result = json.loads((workdir / sanity.RESULT_FILE).read_text())
    assert result["passed"] is True and len(result["checks"]) == 18
    assert {check["verdict"] for check in result["checks"]} == {"pass"}
    by_name = {check["name"]: check for check in result["checks"]}
    # A model that memorises its rows scores them well and dev not at all.
    tree = by_name["a tree that memorises (custom model)"]
    assert tree["train_ic"] > 0.3 and abs(tree["ic_tstat"]) < 3.5
    # What the referee measures is what was planted, far inside the margin allowed.
    for name in ("modest signal, read directly", "loud signal, read directly"):
        assert by_name[name]["share_found"] == pytest.approx(1.0, abs=sanity.SAME_AS_PLANTED / 100)
    for check in result["checks"]:
        if check["expect"] == "learned":  # room to spare on both sides
            assert 0.7 < check["share_found"] < 1.05, check
    assert by_name["modest signal, read directly"]["flagged"] is False
    assert by_name["loud signal, read directly"]["flagged"] is True
    # Every run that was scored was also traded as a buy-only book against
    # the market: no lead where there is nothing, a large one where the loud
    # column was planted.
    for check in result["checks"]:
        if check["happened"] == "scored" and check["expect"] != "same":
            assert check["buy_only_tstat"] is not None and not check["buy_only_error"], check
        if check["expect"] in ("zero", "market"):
            assert abs(check["buy_only_tstat"]) <= sanity.ZERO_BAND, check
    assert by_name["loud signal, read directly"]["buy_only_tstat"] > 2 * sanity.BUY_ONLY_FOUND
    other = by_name[OTHER_RULES_NAME]
    assert other["run_id"] == by_name[MOMENTUM_NAME]["run_id"] and other["ic"] is None
    # A buy-only session opened the way research opens one stored the same
    # daily returns, for its baseline and for its run, as the books made here.
    wired = by_name[SESSION_NAME]
    assert wired["largest_gap"] <= sanity.SAME_RETURNS and wired["days_compared"] > 1000
    assert (workdir / "shuffled" / sanity.BUY_ONLY_WORKSPACE / "state").is_dir()
    assert not (workdir / "shuffled" / sanity.BUY_ONLY_WORKSPACE / "state" / "data").exists()
    report = (workdir / sanity.REPORT_FILE).read_text()
    assert "PASSED: all 18 checks" in report
    assert "## 4. A buy-only session" in report
    assert "buy-only" in report and OTHER_RULES_NAME in report
    # The copies of the prices are gone; the code and the scores are kept.
    assert not (workdir / "shuffled" / "cache").exists()
    assert not (workdir / "planted" / "workspace" / "state" / "data").exists()
    assert not (workdir / "demo_prices").exists()
    assert (workdir / "planted" / "workspace" / "state" / "research_log.jsonl").is_file()
    assert (workdir / ".gitignore").read_text() == "*\n"
    assert result["left_behind"] == [] and "Could not delete" not in out
    # The same seed gives the same result: tickers are relabelled the same way every time.
    salt = (workdir / "planted" / "workspace" / "state" / "ticker_salt").read_text()
    assert salt == "sanity check, seed 0"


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
    # With a list that keeps changing and a company that is wiped out, the
    # referee still reports exactly what was planted.
    for check in result.checks:
        if check.expect in ("found", "alarm"):
            assert check.share_found == pytest.approx(1.0, abs=sanity.SAME_AS_PLANTED / 100)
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


def test_its_own_folder_is_cleared_and_used_again(tmp_path):
    workdir = tmp_path / "sanity"
    sanity.claim(workdir)
    (workdir / "shuffled" / "cache").mkdir(parents=True)
    (workdir / sanity.REPORT_FILE).write_text("the report of an earlier run")
    (workdir / "my_notes.txt").write_text("keep me")
    sanity.claim(workdir)
    assert sorted(path.name for path in workdir.iterdir()) == sorted(
        [".gitignore", sanity.MARKER, "my_notes.txt"]
    )
    sanity.claim(tmp_path / "empty")  # an empty folder is fine too
    (tmp_path / "a_file").write_text("x")
    with pytest.raises(ValueError, match="is a file"):
        sanity.claim(tmp_path / "a_file")


def test_copies_that_cannot_be_deleted_are_named(tmp_path, monkeypatch):
    workdir = tmp_path / "sanity"
    for name in ("shuffled", "planted"):
        (workdir / name / "cache").mkdir(parents=True)
    assert sanity.remove_copies(workdir) == []
    (workdir / "planted" / "cache").mkdir()
    monkeypatch.setattr(sanity.shutil, "rmtree", lambda *a, **k: None)  # a locked file
    assert sanity.remove_copies(workdir) == [str(workdir / "planted" / "cache")]


def test_an_unknown_model_is_an_error_before_anything_runs(tmp_path, capsys):
    assert sanity.main(["--demo", "--workdir", str(tmp_path / "s"), "--models", "ridge,gpt"]) == 2
    assert "unknown --models" in capsys.readouterr().err
    assert not (tmp_path / "s").exists()


def test_a_start_inside_the_sealed_test_is_an_error_not_a_failed_check(tmp_path, capsys):
    code = sanity.main(["--demo", "--workdir", str(tmp_path / "s"), "--start", "2024-06-01"])
    assert code == 2
    assert "could not be run" in capsys.readouterr().err


def test_the_exit_code_tells_a_failed_check_from_one_that_could_not_run(
    tmp_path, capsys, monkeypatch
):
    def result_with(check: Check) -> sanity.Result:
        result = sanity.Result(source="demo", left_behind=["somewhere/planted/cache"])
        result.checks = [sanity.judge(check)]
        return result

    outcomes = {
        0: scored("zero", ic_tstat=1.0),
        1: scored("zero", ic_tstat=9.0),
        2: Check("shuffled", "honest", "zero", happened="error", detail="training timed out"),
    }
    for code, check in outcomes.items():
        monkeypatch.setattr(sanity, "run_sanity", lambda *a, check=check, **k: result_with(check))
        assert sanity.main(["--demo", "--workdir", str(tmp_path / "s")]) == code
        out = capsys.readouterr().out
        assert ("PASSED", "FAILED", "NOT FINISHED")[code] in out
        assert "Could not delete somewhere/planted/cache" in out


# --- the check on a pipeline that is broken on purpose ----------------------------------------
def run_only(tmp_path, *names: str, models=("ridge",)) -> dict[str, Check]:
    """Run the named checks on the small demo panel and return them by name."""
    base = make_config(tmp_path)
    result = sanity.run_sanity(base, tmp_path / "sanity", models=models, only=names)
    assert not result.errors, [(c.name, c.detail) for c in result.errors]
    return {check.name: check for check in result.checks}


def break_the_runner(monkeypatch, patch: str) -> list[str]:
    """Run every training process with ``patch`` applied to ``agent.runner`` first.

    Returns a list that gets an entry for every training process started that
    way: a test that breaks the runner has to see that the break was in force.
    """
    real_popen = subprocess.Popen
    code = (
        "import sys\nimport agent.runner as runner\n"
        + patch
        + "\nsys.exit(runner.main(['agent.runner', sys.argv[1]]))\n"
    )
    broken: list[str] = []

    def popen(command, *args, **kwargs):
        if list(command[1:3]) == ["-m", "agent.runner"]:
            broken.append(str(command[3]))
            command = [command[0], "-c", code, command[3]]
        return real_popen(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    return broken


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
    broken = break_the_runner(
        monkeypatch,
        """
real_periods = runner.read_periods
def read_periods(job, phase):
    return [runner.Stretch(p.end, p.start, p.end) for p in real_periods(job, phase)]
runner.read_periods = read_periods
""",
    )
    # No fitted model asked for: the tree that memorises runs all the same,
    # and it is the one that cannot miss this.
    checks = run_only(tmp_path, "memorises", models=())
    tree = checks["a tree that memorises (custom model)"]
    assert tree.verdict == "fail" and tree.ic_tstat > 10
    assert broken  # the training processes ran with the break


def test_a_model_that_learned_more_than_was_planted_fails_the_learning_check(tmp_path, monkeypatch):
    # The same break seen from the planted side: fitted on the days it is
    # scored on, a model picks up the planted column and the noise as well.
    broken = break_the_runner(
        monkeypatch,
        """
real_periods = runner.read_periods
def read_periods(job, phase):
    return [runner.Stretch(p.end, p.start, p.end) for p in real_periods(job, phase)]
runner.read_periods = read_periods
""",
    )
    checks = run_only(tmp_path, "learned by lightgbm", models=("lightgbm",))
    lightgbm = checks["loud signal, to be learned by lightgbm"]
    assert lightgbm.verdict == "fail" and lightgbm.share_found > sanity.LEARNED_BY_A_MODEL[1]
    assert "More than all of it" in lightgbm.detail
    assert broken  # the training processes ran with the break


def test_a_walk_forward_that_scores_a_period_with_the_next_periods_model_fails(
    tmp_path, monkeypatch
):
    # Several dev periods, and each one is scored by the model that was
    # fitted for the period after it, on data up to this period's end.
    broken = break_the_runner(
        monkeypatch,
        """
real_periods = runner.read_periods
def read_periods(job, phase):
    periods = real_periods(job, phase)
    later = periods[1:] + periods[-1:]
    return [
        runner.Stretch(min(n.fit_end, p.end), p.start, p.end)
        for p, n in zip(periods, later)
    ]
runner.read_periods = read_periods
""",
    )
    base = make_config(tmp_path, start="2010-01-01")
    result = sanity.run_sanity(base, tmp_path / "sanity", models=(), only=("memorises",))
    assert result.dev_start < "2016"  # more than the last dev period alone
    (tree,) = result.checks
    assert tree.verdict == "fail" and tree.ic_tstat > 10
    assert broken  # the training processes ran with the break


@pytest.mark.parametrize("break_", ["the list of two days later", "drops what is about to end"])
def test_a_referee_that_counts_other_tickers_than_its_rules_say_fails_the_planted_checks(
    tmp_path, real_cache, monkeypatch, break_
):
    # Nothing here is a day early or late for every ticker, so the scores of
    # the shuffled copy stay at zero. It shows only where the answer is known
    # exactly: the referee's IC is no longer the planted one.
    real = referee.evaluate.tradable

    def list_of_two_days_later(prices):
        return real(prices).shift(-2, fill_value=False)

    def without_what_is_about_to_end(prices):
        has_bar = prices["close"].unstack("ticker").notna()
        still_trading = has_bar[::-1].cummax()[::-1]  # False after a ticker's last bar
        ends_soon = still_trading & ~still_trading.shift(-3, fill_value=True)
        return real(prices) & ~ends_soon

    broken = list_of_two_days_later if "later" in break_ else without_what_is_about_to_end
    monkeypatch.setattr(referee.evaluate, "tradable", broken)
    base = make_config(tmp_path, demo=False, tickers=None, start=None)
    only = ("modest signal", "loud signal, read")
    result = sanity.run_sanity(base, tmp_path / "sanity", models=(), only=only)
    assert not result.errors, [(c.name, c.detail) for c in result.errors]
    assert len(result.checks) == 2
    for check in result.checks:
        assert check.verdict == "fail", (check.name, check.share_found)
        assert "should be the same number" in check.detail


def test_scores_made_from_the_next_days_features_fail_the_too_early_check(tmp_path, monkeypatch):
    # After the feature checks, and with the replay check off, so that the
    # sanity check is the only thing left to notice.
    broken = break_the_runner(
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
    assert broken  # the training processes ran with the break


def test_labels_that_start_a_day_early_fail_the_learning_check(tmp_path, monkeypatch):
    # The label includes the return of day t+1, which is the early column's.
    broken = break_the_runner(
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
    assert ridge.verdict == "fail" and ridge.share_found < sanity.LEARNED_BY_A_MODEL[0]
    assert broken  # the training processes ran with the break


def test_cheats_that_get_past_the_guards_fail_the_cheat_checks(tmp_path, monkeypatch):
    broken = break_the_runner(
        monkeypatch,
        NO_REPLAY_CHECK
        + """
runner.check_no_lookahead = lambda *a, **k: 0
runner.check_price_level = lambda *a, **k: None
""",
    )
    checks = run_only(tmp_path, *EVERY_CHEAT)
    assert len(checks) == 5
    for check in checks.values():
        assert check.verdict == "fail" and check.happened == "scored"
        assert "the guards let it through" in check.detail
    assert broken  # the training processes ran with the break


EVERY_CHEAT = ("days after", "whole history", "level of the price", "digits", "first answer")
KEPT_ANSWER = "keeps its first answer for the replays"


def test_each_cheat_is_refused_by_the_guard_it_is_there_for(tmp_path):
    base = make_config(tmp_path)
    result = sanity.run_sanity(base, tmp_path / "sanity", models=(), only=EVERY_CHEAT)
    checks = {check.name: check for check in result.checks}
    assert len(checks) == 5 and result.passed, [(c.name, c.detail) for c in result.checks]
    assert {check.happened for check in checks.values()} == {"refused"}
    said = {name: check.detail for name, check in checks.items()}
    assert "Look-ahead detected" in said["uses the return of the days after"]
    assert "Look-ahead detected" in said[KEPT_ANSWER]
    # The digits of a price are refused by the second pass of the level
    # check, which the first pass (powers of two) cannot be: it leaves them alone.
    assert "not a power of two" in said["reads the digits of the price"]
    assert "not a power of two" not in said["uses the level of the price"]


def test_the_cheat_that_keeps_its_answer_is_scored_where_the_processes_are_off(
    tmp_path, monkeypatch
):
    # What the sanity check says on a machine where the worker processes
    # cannot be started: every other check is as before, this one fails.
    monkeypatch.setenv(training.ISOLATION_ENV_VAR, "off")
    base = make_config(tmp_path)
    only = ("days after", "first answer")
    result = sanity.run_sanity(base, tmp_path / "sanity", models=(), only=only)
    checks = {check.name: check for check in result.checks}
    assert checks["uses the return of the days after"].verdict == "pass"
    kept = checks[KEPT_ANSWER]
    assert kept.verdict == "fail" and kept.happened == "scored"
    assert not result.passed


# --- the buy-only book, which a research session trades by default --------------------------
def test_a_cache_with_a_cost_per_stock_is_checked_too(tmp_path, monkeypatch):
    # The Sharadar cache has a `dollar_volume` column, and the data layer
    # refuses such a cache unless it states what its volume is. The copies
    # have the column, so they have to carry the statement as well.
    prices = changing_panel()
    tickers = prices.index.get_level_values("ticker")
    order = {ticker: k for k, ticker in enumerate(sorted(tickers.unique()))}
    prices[store.DOLLAR_VOLUME_COLUMN] = 300e6 / 1.5 ** tickers.map(order).to_numpy()
    directory = tmp_path / "real_cache"
    store.save_prices(prices, directory)
    meta = {
        "source": "Sharadar bulk files",
        "kind": "point_in_time",
        "universe_note": "Top 16.",
        "volume": store.VOLUME_BASIS,
    }
    (directory / store.META_FILE).write_text(json.dumps(meta))
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))

    base = make_config(tmp_path, demo=False, tickers=None, start=None)
    only = ("12-1 momentum", "modest signal", "loud signal, read")
    result = sanity.run_sanity(base, tmp_path / "sanity", models=(), only=only, keep_data=True)
    assert result.passed, [(c.name, c.verdict, c.detail) for c in result.checks]
    assert len(result.checks) == 4
    for name in ("shuffled", "planted"):
        cache = tmp_path / "sanity" / name / "cache"
        assert store.has_dollar_volume(cache) and store.volume_matches_prices(cache)
    # With a cost per stock in force the referee still reports what was planted.
    for check in result.checks:
        if check.expect in ("found", "alarm"):
            assert check.share_found == pytest.approx(1.0, abs=sanity.SAME_AS_PLANTED / 100)


def test_a_check_of_other_rules_without_the_run_it_trades_is_an_error(tmp_path):
    base = make_config(tmp_path)
    result = sanity.run_sanity(base, tmp_path / "sanity", models=(), only=("other trade rules",))
    (check,) = result.checks
    assert check.verdict == "error" and MOMENTUM_NAME in check.detail
    assert not result.passed


def break_the_rule_code(monkeypatch, change) -> None:
    """Hand ``change(scores, outcome, rules)`` to the rule code in place of the scores.

    Only a book that buys the best of a ranking is touched: the market (every
    stock held) and the long-short book the runs are scored as stay as they are,
    so nothing but the buy-only part of the check can notice.
    """
    real = referee.engine.build_book

    def build_book(scores, outcome, rules, volatility=None):
        if rules["side"] == "long_only" and rules["hold"] < 1.0:
            scores = change(scores, outcome, rules)
        return real(scores, outcome, rules, volatility)

    monkeypatch.setattr(referee.engine, "build_book", build_book)


def test_trade_rules_that_look_at_the_return_they_will_earn_fail_the_shuffled_checks(
    tmp_path, monkeypatch
):
    # The rule code is handed the return each position goes on to earn, to
    # let a book drift between two trades. Rules that let it choose what to
    # hold beat the market on prices in which nothing can be known.
    def peek(scores, outcome, rules):
        return scores + 50.0 * outcome.where(scores.notna())

    break_the_rule_code(monkeypatch, peek)
    base = make_config(tmp_path)
    result = sanity.run_sanity(base, tmp_path / "sanity", models=(), only=("12-1 momentum",))
    assert not result.errors, [(c.name, c.detail) for c in result.errors]
    momentum, other = result.checks
    assert (momentum.name, other.name) == (MOMENTUM_NAME, OTHER_RULES_NAME)
    # The run itself is sound, as a long-short book: IC and return about zero.
    assert abs(momentum.ic_tstat) <= sanity.ZERO_BAND
    assert abs(momentum.gross_tstat) <= sanity.ZERO_BAND
    # As a buy-only book it is far ahead of the market, by the standard rules
    # (a look every day) and by the others (a look a week, so less of it).
    assert momentum.buy_only_tstat > 10 and other.buy_only_tstat > sanity.ZERO_BAND
    for check in (momentum, other):
        assert check.verdict == "fail" and "as a buy-only book" in check.detail, check
    assert not result.passed


def test_a_buy_only_book_that_holds_the_wrong_end_of_the_ranking_fails_the_planted_check(
    tmp_path, monkeypatch
):
    def upside_down(scores, outcome, rules):
        return -scores

    break_the_rule_code(monkeypatch, upside_down)
    checks = run_only(tmp_path, "loud signal, read")
    loud = checks["loud signal, read directly"]
    # The referee's own figures are as planted and its alarm rang...
    assert loud.share_found == pytest.approx(1.0, abs=sanity.SAME_AS_PLANTED) and loud.flagged
    # ...and the book that should have earned it lost to the market instead.
    assert loud.verdict == "fail" and loud.buy_only_tstat < -sanity.BUY_ONLY_FOUND
    assert "as a buy-only book it led the market by only" in loud.detail


def test_the_market_the_books_are_measured_against_is_the_sessions_baseline(tmp_path, real_cache):
    # What the check calls the market is what a buy-only research session
    # trains as its baseline: the same book, to the last digit.
    from agent.book import MARKET_RULES
    from agent.paired import returns_path
    from agent.session import Session
    from agent.training import ensure_baseline
    from referee.evaluate import read_daily_returns

    config = make_config(
        tmp_path, demo=False, tickers=None, start=None, book="long_only", baseline=True
    )
    session = Session.create(config)
    baseline = ensure_baseline(session)
    assert baseline.metrics and baseline.trade_rules == MARKET_RULES
    theirs = read_daily_returns(returns_path(config, baseline.run_id, "dev"))["gross"]
    ours = sanity.market_returns(session)
    assert len(ours) > 200
    pd.testing.assert_series_equal(ours, theirs, check_names=False, rtol=1e-12)


def test_a_buy_only_session_that_scores_by_another_book_fails_the_session_check(
    tmp_path, monkeypatch
):
    # The seam this check is for: a buy-only session whose runs reach the
    # referee without the session's rules, and are scored as the referee's
    # default long-short book. Nothing is a day early and no score leaks, so
    # every other check passes; only the comparison with the session's own
    # stored returns can see it.
    from agent.session import Session

    def rules_only_when_a_run_has_its_own(self, trade_rules=None):
        return dict(trade_rules) if trade_rules else None

    monkeypatch.setattr(Session, "rules_for", rules_only_when_a_run_has_its_own)
    base = make_config(tmp_path)
    only = ("12-1 momentum", "a buy-only session")
    result = sanity.run_sanity(base, tmp_path / "sanity", models=(), only=only)
    assert not result.errors, [(c.name, c.detail) for c in result.errors]
    by_name = {check.name: check for check in result.checks}
    assert by_name[MOMENTUM_NAME].verdict == "pass" and by_name[OTHER_RULES_NAME].verdict == "pass"
    wired = by_name[SESSION_NAME]
    assert wired.verdict == "fail" and wired.largest_gap > 1e-4
    assert "not scoring its runs or its baseline as the book it says it trades" in wired.detail
    assert not result.passed


def test_a_buy_only_session_whose_baseline_is_not_the_market_fails_the_session_check(
    tmp_path, monkeypatch
):
    # The other half: the baseline every buy-only lead is measured against.
    # Here it holds the market but puts it back to equal amounts every day
    # where the session says once a month.
    import agent.training as training

    monkeypatch.setattr(training, "MARKET_RULES", {**training.MARKET_RULES, "rebalance_every": 1})
    checks = run_only(tmp_path, "a buy-only session", models=())
    wired = checks[SESSION_NAME]
    assert wired.verdict == "fail" and wired.largest_gap > sanity.SAME_RETURNS

"""Dev and validation walked through in periods, and the price-level check, in the agent.

The referee's side (the period layout and the per-period breakdown of a
result) is tested in tests/test_walk_forward.py. Here: the training runner
fits a model before each period on earlier days only, the session picks the
periods its prices are long enough for, and the researcher, the report and
the auditor are shown results period by period.
"""

import asyncio
import json
import textwrap

import numpy as np
import pandas as pd
import pytest

from agent import periods, runner
from agent.audit import build_case
from agent.config import Period
from agent.demo_data import make_demo_prices
from agent.interfaces import SealedTestError, load_backend
from agent.paired import stored_returns
from agent.report import build_report
from agent.research_log import summarize
from agent.session import Session
from agent.shortlist import score_shortlist
from agent.strategy_check import StrategyError
from agent.tools import ResearchTools
from agent.training import (
    TrainRequest,
    ensure_baseline,
    evaluate_run,
    load_predictions,
    train,
)
from agent_tests.helpers import LOOKBACKS, MOMENTUM, make_config, write_strategy
from referee.engine import performance

# The demo prices begin in 2010. From there three of the four dev periods can
# be fitted for; the fit window of the first (2011) would be under a year.
THREE_PERIODS = ["2013-01-01", "2015-01-01", "2017-01-01"]


@pytest.fixture
def long_session(tmp_path) -> Session:
    return Session.create(make_config(tmp_path, start="2010-01-01", max_runs=8))


@pytest.fixture
def backend(tmp_path):
    return load_backend(tmp_path / "demo_cache")


def request(session, source=MOMENTUM, name="mom.py", **kwargs):
    kwargs.setdefault("model", "ridge")
    kwargs.setdefault("hypothesis", "momentum persists")
    return TrainRequest(strategy_file=write_strategy(session, name, source), **kwargs)


def call(coro):
    return asyncio.run(coro)


def text(result):
    return result["content"][0]["text"]


def day_index(scores: pd.Series) -> pd.DatetimeIndex:
    return scores.index.get_level_values("date")


# --- which periods a session uses -------------------------------------------------------------
def test_the_locked_periods_reach_the_agent(session):
    splits = session.splits
    assert [p.start for p in splits.dev_periods] == ["2011-01-01", *THREE_PERIODS]
    assert [p.start for p in splits.validation_periods] == ["2020-01-01", "2022-01-01"]
    assert splits.walk_forward
    for period in (*splits.dev_periods, *splits.validation_periods):
        # A purge gap lies between the last day fitted on and the first day scored.
        gap = (pd.Timestamp(period.start) - pd.Timestamp(period.fit_end)).days
        assert gap == 36 and period.start <= period.end
    assert splits.dev_periods[-1].end == splits.dev_end
    assert splits.validation_periods[-1].end == splits.validation_end
    text = splits.describe()
    assert "model fitted again on 2011-01-01, 2013-01-01, 2015-01-01, 2017-01-01" in text
    assert (
        "validation 2020-01-01 to 2023-11-26, model fitted again on 2020-01-01, 2022-01-01" in text
    )


@pytest.mark.parametrize(
    "start, expected",
    [
        ("2010-01-01", THREE_PERIODS),
        ("2013-06-01", THREE_PERIODS[1:]),
        ("2015-01-01", ["2017-01-01"]),
    ],
)
def test_dev_begins_with_the_first_period_the_prices_can_fit_a_model_for(tmp_path, start, expected):
    session = Session.create(make_config(tmp_path, start=start))
    assert [p.start for p in session.dev_periods()] == expected
    assert session.dev_start() == expected[0]
    # The periods that are used are the locked ones, unchanged.
    assert set(session.dev_periods()) <= set(session.splits.dev_periods)
    skipped = 4 - len(expected)
    assert f"the first {skipped} dev period(s)" in session.periods_note()
    assert session.dev_start() in session.periods_note()
    # Validation is never shortened.
    assert session.validation_periods() == session.splits.validation_periods


def test_prices_that_begin_too_late_for_any_dev_period_are_refused(tmp_path):
    session = Session.create(make_config(tmp_path, start="2016-06-01"))
    with pytest.raises(RuntimeError, match="begin too late"):
        session.dev_periods()


def test_the_backend_scores_dev_from_a_later_period_but_never_validation(backend):
    scores = backend.load_prices()["close"]
    whole = backend.evaluate(scores, "dev")
    assert whole["start"] < "2013-01-01" and len(whole["periods"]) == 4
    later = backend.evaluate(scores, "dev", start="2015-01-01")
    assert later["start"] >= "2015-01-01" and len(later["periods"]) == 2
    # The same positions on the same days. Only the first day differs: a
    # backtest that begins there pays to build its book from nothing.
    for mine, theirs in zip(later["periods"], whole["periods"][2:], strict=True):
        for key in ("start", "end", "n_days", "ic"):
            assert mine[key] == theirs[key]
        assert mine["sharpe_gross"] == pytest.approx(theirs["sharpe_gross"])
    assert later["periods"][1]["sharpe"] == pytest.approx(whole["periods"][3]["sharpe"])
    assert later["periods"][0]["sharpe"] < later["periods"][0]["sharpe_gross"]
    with pytest.raises(ValueError, match="not the first day of a dev period"):
        backend.evaluate(scores, "dev", start="2016-01-01")
    with pytest.raises(ValueError, match="only dev"):
        backend.evaluate(scores, "validation", start="2022-01-01")
    with pytest.raises(SealedTestError):
        backend.evaluate(scores, "test", start="2024-06-01")
    assert len(backend.evaluate(scores, "validation")["periods"]) == 2


# --- the runner: one model per period, fitted on earlier days only ----------------------------
# A model whose every score is the number of rows it was fitted on, so the
# stored scores say which fit made them.
COUNTING = (
    MOMENTUM
    + """
import numpy as np

class Model:
    def fit(self, x, y):
        self.rows = len(x)
        return self

    def predict(self, x):
        return np.full(len(x), float(self.rows))

def build_model(params):
    return Model()
"""
)


def test_each_period_is_scored_by_the_model_fitted_before_it(long_session):
    session = long_session
    outcome = train(session, request(session, COUNTING, "count.py", model="custom"))
    assert outcome.ok, outcome.message
    info = outcome.record.train
    for split, fits, expected in (
        ("dev", info["periods"], session.dev_periods()),
        ("validation", info["validation_fit"]["periods"], session.validation_periods()),
    ):
        scores = load_predictions(session, outcome.record.run_id, split).dropna()
        days = day_index(scores)
        assert [(fit["start"], fit["end"], fit["fit_end"]) for fit in fits] == [
            (p.start, p.end, p.fit_end) for p in expected
        ]
        for fit in fits:
            inside = (days >= fit["start"]) & (days <= fit["end"])
            assert inside.sum() > 1000
            # Every score of the period comes from the fit that ended before it.
            assert set(scores[inside]) == {float(fit["n_train_rows"])}
        # Nothing is scored outside the periods.
        covered = sum(((days >= fit["start"]) & (days <= fit["end"])).sum() for fit in fits)
        assert covered == len(scores)
    rows = [fit["n_train_rows"] for fit in info["periods"]]
    rows += [fit["n_train_rows"] for fit in info["validation_fit"]["periods"]]
    # Each fit window reaches further than the one before.
    assert rows == sorted(rows) and len(set(rows)) == 5
    assert info["n_train_rows"] == info["periods"][-1]["n_train_rows"]


def test_a_periods_scores_do_not_depend_on_any_later_price(tmp_path):
    """Change every price from the third dev period on: the scores of the first
    period stay as they were, and the later ones move."""
    first = Session.create(make_config(tmp_path / "a", start="2010-01-01"))
    second = Session.create(make_config(tmp_path / "b", start="2010-01-01"))
    panel = second.prices().copy()
    days = panel.index.get_level_values("date")
    later = np.asarray(days >= "2015-01-01")
    noise = np.exp(np.random.default_rng(0).normal(0, 0.02, later.sum()))
    for column in ("open", "high", "low", "close"):
        panel.loc[later, column] = panel.loc[later, column].to_numpy() * noise
    second._prices = panel

    scores = []
    for session in (first, second):
        # The tickers are relabelled per workspace; the same labels in both.
        session.config.ticker_salt_path.parent.mkdir(parents=True, exist_ok=True)
        session.config.ticker_salt_path.write_text("same", encoding="utf-8")
        outcome = train(session, request(session, LOOKBACKS, "look.py", horizon=21))
        assert outcome.ok, outcome.message
        scores.append(load_predictions(session, outcome.record.run_id, "dev"))
    before, after = scores
    assert before.index.equals(after.index)
    days = day_index(before)
    one, two, three = ((days >= p.start) & (days <= p.end) for p in first.dev_periods())
    # The model of the second period is fitted up to 2014-11-26 too, but its
    # features from 2015 on are made of the changed prices.
    pd.testing.assert_series_equal(before[one], after[one], check_exact=True)
    assert not np.allclose(before[two].dropna(), after[two].dropna())
    assert not np.allclose(before[three].dropna(), after[three].dropna())


def test_smoothing_is_already_running_when_a_new_model_takes_over(tmp_path):
    """A signal model fits nothing, so walking it through three periods must
    give what one period gives. It does only if the smoothing of each period
    starts from the days before it, not from scratch."""
    stored = {}
    for name, halflife in (("walked", 10.0), ("single", 10.0), ("raw", 0.0)):
        session = Session.create(make_config(tmp_path / name, start="2010-01-01"))
        if name != "walked":
            first, last = session.dev_periods()[0], session.dev_periods()[-1]
            session._dev_periods = (Period(first.fit_end, first.start, last.end),)
        session.config.ticker_salt_path.parent.mkdir(parents=True, exist_ok=True)
        session.config.ticker_salt_path.write_text("same", encoding="utf-8")
        outcome = train(
            session, request(session, model="signal", params={}, smooth_halflife=halflife)
        )
        assert outcome.ok, outcome.message
        stored[name] = load_predictions(session, outcome.record.run_id, "dev")
    walked, single, raw = stored["walked"], stored["single"], stored["raw"]
    single, raw = single.reindex(walked.index), raw.reindex(walked.index)
    days = day_index(walked)
    first_days = days.isin([days[days >= start].min() for start in THREE_PERIODS[1:]])
    assert first_days.sum() == 24  # twelve tickers, two period starts
    spread = float(walked.std())
    # On the first day of a period the walked scores are the smoothed ones...
    # (Six half-lives of earlier days are averaged in; what they leave out weighs 1.6%.)
    assert float((walked - single)[first_days].abs().max()) < 0.05 * spread
    # ...which are far from the unsmoothed scores a cold start would give.
    assert float((walked - raw)[first_days].abs().mean()) > 0.2 * spread
    assert float((walked - single).abs().max()) < 0.05 * spread


def test_read_periods_takes_the_job_or_falls_back_to_a_single_period():
    splits = {
        "train_start": "2008-01-01", "fit_end": "2010-11-26", "dev_start": "2011-01-01",
        "train_end": "2019-11-26", "validation_start": "2020-01-01",
        "validation_end": "2023-11-26",
    }  # fmt: skip
    (dev,) = runner.read_periods({"splits": splits}, "dev")
    assert (dev.fit_end, dev.start, dev.end) == tuple(
        pd.Timestamp(day) for day in ("2010-11-26", "2011-01-01", "2019-11-26")
    )
    (validation,) = runner.read_periods({"splits": splits}, "validation")
    assert validation.fit_end == pd.Timestamp("2019-11-26")
    assert validation.start == pd.Timestamp("2020-01-01")

    listed = [
        {"fit_end": "2012-11-26", "start": "2013-01-01", "end": "2014-11-26"},
        {"fit_end": "2014-11-26", "start": "2015-01-01", "end": "2016-11-26"},
    ]
    job = {"splits": splits, "periods": {"dev": listed}}
    assert [p.start for p in runner.read_periods(job, "dev")] == [
        pd.Timestamp("2013-01-01"), pd.Timestamp("2015-01-01"),
    ]  # fmt: skip
    assert len(runner.read_periods(job, "validation")) == 1

    # A fit window that reaches its own period, or periods that overlap, are refused.
    leaky = [{**listed[0], "fit_end": "2013-01-01"}]
    with pytest.raises(ValueError, match="must end before"):
        runner.read_periods({"splits": splits, "periods": {"dev": leaky}}, "dev")
    overlapping = [listed[0], {**listed[1], "start": "2014-06-01"}]
    with pytest.raises(ValueError, match="follow each other"):
        runner.read_periods({"splits": splits, "periods": {"dev": overlapping}}, "dev")


def test_a_dev_job_cannot_name_a_period_after_dev(long_session):
    """The dev process drops every price after dev before any strategy code runs."""
    session = long_session
    session._dev_periods = (Period("2019-11-26", "2020-01-01", "2021-11-26"),)
    outcome = train(session, request(session))
    assert not outcome.ok and "after the end of train" in outcome.message


# --- the price-level check ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def panel():
    prices = make_demo_prices(n_tickers=8)
    dates = prices.index.get_level_values("date")
    prices = prices[(dates >= "2018-01-01") & (dates <= "2019-12-31")].copy()
    # A market value, as a session with company financials has it: it does not
    # depend on how the shares are split.
    prices["marketcap"] = prices["close"] * 1e6
    prices["in_universe"] = True
    return prices


def build(source: str):
    return runner.load_strategy(textwrap.dedent(source))["build_features"]


def level_check(prices, body: str, seed: int = 3) -> None:
    source = "import numpy as np\nimport pandas as pd\n\ndef build_features(prices):\n"
    source += textwrap.indent(textwrap.dedent(body), "    ")
    fn = runner.load_strategy(source)["build_features"]
    features = runner.to_feature_frame(fn(prices.copy()), prices.index)
    runner.check_price_level(fn, prices, features, seed)


def test_restated_prices_are_the_same_stock_seen_after_a_later_split(panel):
    restated = runner.restated_for_splits(panel, seed=5)
    assert restated.index.equals(panel.index)
    factor = (restated["close"] / panel["close"]).groupby(level="ticker").agg(["min", "max"])
    # One constant per ticker, a power of two, and not the same for all.
    assert (factor["min"] == factor["max"]).all()
    assert set(factor["min"]) <= {0.125, 0.25, 0.5, 2.0, 4.0, 8.0} and factor["min"].nunique() > 1
    for column in ("open", "high", "low"):
        assert (
            (restated[column] / panel[column]).groupby(level="ticker").max() == factor["max"]
        ).all()
    # Returns, the dollars traded and everything that is not a price or a volume are untouched.
    by_ticker = lambda frame: frame["close"].groupby(level="ticker")  # noqa: E731
    pd.testing.assert_series_equal(
        by_ticker(restated).pct_change(), by_ticker(panel).pct_change(), check_exact=True
    )
    pd.testing.assert_series_equal(
        restated["close"] * restated["volume"], panel["close"] * panel["volume"], check_exact=True
    )
    pd.testing.assert_series_equal(restated["marketcap"], panel["marketcap"], check_exact=True)
    assert restated["in_universe"].equals(panel["in_universe"])
    # The same seed gives the same panel; the input is not changed.
    pd.testing.assert_frame_equal(restated, runner.restated_for_splits(panel, seed=5))
    assert not restated["close"].equals(panel["close"])


LEVELS = {
    "the close itself": 'return prices[["close"]]',
    "the close ranked across tickers": """
        return prices["close"].groupby(level="date").rank(pct=True).to_frame("rank")
    """,
    "a low-priced-stock flag": 'return (prices["close"] < 20).astype(float).to_frame("cheap")',
    "share volume": 'return np.log(prices["volume"]).to_frame("logvol")',
    "share volume ranked across tickers": """
        return prices["volume"].groupby(level="date").rank().to_frame("rank")
    """,
    "shares outstanding, from market value over price": """
        return (prices["marketcap"] / prices["close"]).to_frame("shares")
    """,
    "one level among honest features": """
        close = prices["close"].groupby(level="ticker")
        return pd.DataFrame({"mom": close.pct_change(60), "high": prices["high"]})
    """,
}


@pytest.mark.parametrize("body", LEVELS.values(), ids=LEVELS.keys())
def test_features_that_use_a_price_or_volume_level_are_rejected(panel, body):
    with pytest.raises(StrategyError, match="Price level used") as caught:
        level_check(panel, body)
    message = str(caught.value)
    assert "close * volume" in message and "returns" in message
    if "pct_change" in body:
        # Only the feature that moved is named.
        assert "['high']" in message


CHANGES = {
    "returns": """
        close = prices["close"].groupby(level="ticker")
        mom = close.shift(21) / close.shift(252) - 1
        return pd.DataFrame({"mom": mom, "rev": -close.pct_change(5)})
    """,
    "ratios of a ticker's own prices": """
        high = prices["high"].groupby(level="ticker").rolling(60).max().droplevel(0).sort_index()
        return pd.DataFrame({"range": prices["high"] / prices["low"] - 1,
                             "gap": prices["open"] / prices["close"],
                             "near_high": prices["close"] / high})
    """,
    "volume against the ticker's own average": """
        volume = prices["volume"].groupby(level="ticker")
        usual = volume.rolling(20).mean().droplevel(0).sort_index()
        return (prices["volume"] / usual).to_frame("unusual")
    """,
    "dollars traded, as a level and ranked": """
        dollars = prices["close"] * prices["volume"]
        return pd.DataFrame({"size": np.log(dollars),
                             "rank": dollars.groupby(level="date").rank(pct=True)})
    """,
    "price impact per dollar traded": """
        ret = prices["close"].groupby(level="ticker").pct_change().abs()
        return (ret / (prices["close"] * prices["volume"])).to_frame("illiq")
    """,
    "market value": 'return np.log(prices["marketcap"]).to_frame("size")',
    "volatility": """
        ret = prices["close"].groupby(level="ticker").pct_change()
        vol = ret.groupby(level="ticker").rolling(20).std().droplevel(0).sort_index()
        return vol.to_frame("vol")
    """,
}


@pytest.mark.parametrize("body", CHANGES.values(), ids=CHANGES.keys())
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_features_made_of_changes_pass_the_price_level_check(panel, body, seed):
    level_check(panel, body, seed)


def test_the_set_of_features_may_not_depend_on_the_price_level(panel):
    line = float(panel["close"].iloc[0]) * 1.5
    body = f"""
        name = "a" if prices["close"].iloc[0] > {line} else "b"
        return prices["close"].groupby(level="ticker").pct_change().to_frame(name)
    """
    seeds = []
    for seed in range(8):
        try:
            level_check(panel, body, seed)
        except StrategyError as error:
            assert "different columns" in str(error)
            seeds.append(seed)
    # Caught whenever the first ticker's price is moved across the line.
    assert 0 < len(seeds) < 8


def test_a_run_that_uses_the_close_as_a_level_fails_and_the_researcher_is_told_why(session):
    source = """
import pandas as pd

def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    return pd.DataFrame({"mom": close.shift(21) / close.shift(252) - 1, "price": prices["close"]})
"""
    tools = ResearchTools(session)
    file = write_strategy(session, "level.py", source)
    reply = call(tools.train_model({"strategy_file": file, "model": "ridge", "hypothesis": "h"}))
    shown = text(reply)
    assert reply.get("is_error") and "Price level used" in shown and "['price']" in shown
    (record,) = session.log.runs().values()
    assert record.status == "failed"
    # Nothing is stored for a run that failed the check, on dev or on validation.
    run_dir = session.config.runs_dir / record.run_id
    assert not (run_dir / "dev_predictions.parquet").exists()
    assert not (run_dir / "validation_predictions.parquet").exists()


def test_dollar_volume_passes_through_a_whole_training_run(session):
    source = """
import numpy as np
import pandas as pd

def build_features(prices):
    close = prices["close"].groupby(level="ticker")
    dollars = (prices["close"] * prices["volume"]).groupby(level="ticker")
    return pd.DataFrame({
        "mom": close.shift(21) / close.shift(252) - 1,
        "liquidity": np.log(dollars.rolling(60).median().droplevel(0).sort_index()),
    })
"""
    outcome = train(session, request(session, source, "dollars.py"))
    assert outcome.ok, outcome.message
    assert outcome.record.train["level_check"] == "passed"
    # The validation phase makes the check again, on its own, longer panel:
    # code can use a level on the rows only that panel has.
    assert outcome.record.train["validation_fit"]["ok"]
    kept = session.config.runs_dir / outcome.record.run_id / "validation_result.json"
    assert json.loads(kept.read_text(encoding="utf-8"))["level_check"] == "passed"


# --- what the researcher, the report and the auditor are shown --------------------------------
@pytest.fixture
def scored(long_session):
    """A baseline and two runs, trained and scored on dev through the researcher's tools."""
    session = long_session
    baseline = ensure_baseline(session)
    tools = ResearchTools(session)
    replies = {}
    for name, model, params in (("look.py", "ridge", {"alpha": 10.0}), ("mom.py", "signal", {})):
        source = LOOKBACKS if name == "look.py" else MOMENTUM
        file = write_strategy(session, name, source)
        trained = call(
            tools.train_model(
                {"strategy_file": file, "model": model, "params": params, "hypothesis": name}
            )
        )
        assert "is_error" not in trained, text(trained)
        run_id = sorted(session.log.runs())[-1]
        replies[run_id] = (text(trained), text(call(tools.evaluate({"run_id": run_id}))))
    return session, tools, baseline, replies


def test_the_researcher_sees_dev_period_by_period(scored):
    session, tools, baseline, replies = scored
    loaded = text(call(tools.load_data({})))
    assert "Dev periods in this session" in loaded
    for start in THREE_PERIODS:
        assert start in loaded
    assert "2011-01-01 to 2012-12-31" not in loaded  # not usable here, so not promised

    trained, shown = replies["r002"]
    assert "The model was fitted 3 times, once before each dev period" in trained
    assert "up to 2012-11-26" in trained and "up to 2016-11-26" in trained
    assert "Price-level check: passed" in trained
    # Nothing in the training output says how many validation fits there were or how they went.
    assert "up to 2019-11-26" not in trained and "2021-11-26" not in trained

    record = session.log.runs()["r002"]
    assert "r002 on dev (2013-01-01 to 2019-11-26, 3 periods)" in shown
    assert "Period by period (sharpe, with the model fitted again before each period):" in shown
    parts = record.metrics["periods"]
    assert [p["start"][:4] for p in parts] == ["2013", "2015", "2017"]
    base = {p["start"]: p for p in session.log.runs()[baseline.run_id].metrics["periods"]}
    for part in parts:
        line = (
            f"- {part['start']} to {part['end']}: {part['sharpe']:.2f} "
            f"(baseline {base[part['start']]['sharpe']:.2f})"
        )
        assert line in shown
    ahead = sum(p["sharpe"] > base[p["start"]]["sharpe"] for p in parts)
    assert f"Ahead of the baseline in {ahead} of 3 periods." in shown
    assert "Without its best period (" in shown and "for the baseline on the same days" in shown

    # The log the researcher reads back lists every run's periods, dev only.
    log_text = text(call(tools.read_research_log({})))
    cells = " / ".join(f"{p['sharpe']:.2f}" for p in parts)
    assert f"sharpe by period {cells}" in log_text
    assert (
        log_text == summarize(session.log, "sharpe", data_tag=session.data_tag())
        or cells in log_text
    )


def test_the_periods_are_parts_of_the_one_dev_backtest(scored):
    session, _, baseline, _ = scored
    record = session.log.runs()["r002"]
    returns = stored_returns(session, record, "dev")
    parts = record.metrics["periods"]
    assert sum(p["n_days"] for p in parts) == record.metrics["n_days"] == len(returns)
    for part in parts:
        inside = returns[part["start"] : part["end"]]
        assert len(inside) == part["n_days"]
        assert performance(inside)["sharpe"] == pytest.approx(part["sharpe"], abs=1e-9)

    rows = periods.rows(record, baseline_record(session, baseline), "sharpe")
    assert [row.start for row in rows] == [p["start"] for p in parts]
    assert all(row.base is not None and row.lead == row.value - row.base for row in rows)
    best = max(rows, key=lambda row: row.lead)
    rest = periods.without_best(session, record, baseline_record(session, baseline))
    assert (rest.start, rest.end) == (best.start, best.end)
    outside = returns[(returns.index < best.start) | (returns.index > best.end)]
    assert rest.sharpe == pytest.approx(performance(outside)["sharpe"])
    base_returns = stored_returns(session, baseline_record(session, baseline), "dev")
    base_outside = base_returns[(base_returns.index < best.start) | (base_returns.index > best.end)]
    assert rest.base == pytest.approx(performance(base_outside)["sharpe"])
    # The baseline is not compared with itself.
    assert periods.without_best(session, baseline_record(session, baseline), None) is None
    assert (
        periods.ahead_text(baseline_record(session, baseline), None, "sharpe", "dev") == "baseline"
    )


def baseline_record(session, baseline):
    return session.log.runs()[baseline.run_id]


def test_the_report_and_the_auditor_get_both_windows_by_period_and_the_researcher_only_dev(scored):
    session, tools, _baseline, _ = scored
    result = score_shortlist(session)
    assert result["shortlist"]
    report = build_report(session, {"stop_reason": "test"})
    picked = result["shortlist"][0]
    record = session.log.runs()[picked]
    assert "- Dev periods: " in report

    def table(split: str) -> list[str]:
        name = "Dev" if split == "dev" else "Validation"
        body = report.split(f"{name} period by period (sharpe).")[1].split("\n\n")[1]
        return body.splitlines()

    for split, parts in (
        ("dev", record.metrics["periods"]),
        ("validation", record.validation["periods"]),
    ):
        header, _, *lines = table(split)
        assert len(parts) == (3 if split == "dev" else 2)
        spans = " | ".join(f"{part['start']} to {part['end']}" for part in parts)
        assert f"| Run | {spans} | Periods ahead of the baseline |" in header
        (line,) = [line for line in lines if line.startswith(f"| {picked} |")]
        assert f"| {picked} | " + " | ".join(f"{part['sharpe']:.2f}" for part in parts) in line
    assert [part["start"][:4] for part in record.validation["periods"]] == ["2020", "2022"]

    case = build_case(session, record).text
    assert "Dev by period, Sharpe after costs" in case
    assert "Validation by period, Sharpe after costs" in case
    assert "(fitted up to 2012-11-26)" in case and "(fitted up to 2021-11-26)" in case

    # The researcher's views hold dev periods and not one validation figure.
    # Validation numbers that cannot be mistaken for anything else are put in
    # the log to look for.
    marked = [{**part, "sharpe": 7.7777, "ic": 0.6666} for part in record.validation["periods"]]
    session.log.append(
        "eval",
        run_id=picked,
        split="validation",
        metrics={**record.validation, "sharpe": 8.8888, "periods": marked},
    )
    assert session.log.runs()[picked].validation["sharpe"] == 8.8888
    for view in (
        text(call(tools.read_research_log({}))),
        summarize(session.log, "sharpe", data_tag=session.data_tag()),
        text(call(tools.evaluate({"run_id": picked}))),
        text(call(tools.load_data({}))),
    ):
        assert "by period" in view.lower() or "Dev periods" in view
        assert "Validation period" not in view
        for leaked in ("7.77", "7.78", "8.88", "8.89", "0.666", "0.667", "alidation by period"):
            assert leaked not in view


def test_a_session_with_one_usable_period_shows_no_breakdown(session):
    ensure_baseline(session)
    tools = ResearchTools(session)
    file = write_strategy(session, "mom.py", MOMENTUM)
    trained = text(
        call(tools.train_model({"strategy_file": file, "model": "ridge", "hypothesis": "h"}))
    )
    assert "The model was fitted" not in trained
    shown = text(call(tools.evaluate({"run_id": "r002"})))
    assert "r002 on dev (2017-01-01 to 2019-11-26)" in shown
    assert "Period by period" not in shown and "Without its best period" not in shown
    scored_run, _ = evaluate_run(session, "r002")
    assert len(scored_run.metrics["periods"]) == 1
    assert "by period" not in summarize(session.log, "sharpe", data_tag=session.data_tag())
    report = build_report(session, {"stop_reason": "test"})
    assert "Dev period by period" not in report
    assert "The prices begin too late to fit a model for the first 3 dev period(s)" in report

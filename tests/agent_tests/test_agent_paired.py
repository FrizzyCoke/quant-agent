"""The paired test against the baseline, from scoring a run to the report.

When the harness has the referee score a run, the referee saves the run's
daily returns. From those the harness works out whether a lead over the
baseline is more than luck, and says so in the researcher's dev feedback, in
the auditor's case file and in the report. Validation returns are outcomes of
the period the researcher must not see, so where they are kept matters too.
"""

from __future__ import annotations

import asyncio
import shutil

import pandas as pd
import pytest

from agent.audit import (
    CLEAR_P_VALUE,
    audit_targets,
    build_case,
    noise_check,
    overall_verdict,
    validation_noise,
)
from agent.paired import best_of, lead_test, returns_path, stored_returns
from agent.report import build_report
from agent.research_log import ResearchLog, latest_baseline, summarize
from agent.session import Session
from agent.shortlist import score_shortlist
from agent.tools import ResearchTools
from agent.training import TrainRequest, ensure_baseline, evaluate_run, train, validate_run
from agent_tests.helpers import LOOKBACKS, add_audit, add_run, make_config, write_strategy
from referee.evaluate import read_daily_returns
from referee.significance import best_lead_test, lead_needed, sharpe_lead_test


def signal(session, weights):
    """Train and score on dev one weighting of the lookback features."""
    strategy = write_strategy(session, "looks.py", LOOKBACKS)
    request = TrainRequest(
        strategy_file=strategy, model="signal", params={"weights": weights}, hypothesis="h"
    )
    outcome = train(session, request)
    assert outcome.ok, outcome.message
    record, _ = evaluate_run(session, outcome.record.run_id)
    return record


@pytest.fixture(scope="module")
def workspace_config(tmp_path_factory):
    """A workspace after a session: a baseline, four ideas, the shortlist scored.

    Built once for the tests below, which work on copies of it.
    """
    config = make_config(tmp_path_factory.mktemp("paired"), max_runs=6)
    session = Session.create(config)
    ensure_baseline(session)  # r001
    signal(session, {"m24": 1.0})  # r002, the best on dev
    signal(session, {"m18": 1.0})  # r003
    signal(session, {"m3": 1.0})  # r004, loses to the baseline on dev
    signal(session, {"m9": 1.0, "m24": 1.0})  # r005

    # The researcher is done and nothing has been scored on validation yet:
    # so far only dev returns have been saved.
    saved = sorted(path.name for path in config.returns_dir.iterdir())
    assert saved == [f"r00{i}_dev.parquet" for i in range(1, 6)]

    done = score_shortlist(session)
    assert done["shortlist"] == ["r002", "r005", "r003"] and not done["errors"]
    return config


@pytest.fixture
def workspace(workspace_config, tmp_path):
    """A fresh session on a copy of that workspace."""
    shutil.copytree(workspace_config.workdir, tmp_path / "ws")
    return Session.create(make_config(tmp_path, max_runs=6))


def runs_and_baseline(session):
    runs = session.log.runs()
    return runs, latest_baseline(runs)


def text_of(result):
    return result["content"][0]["text"]


# --- what is saved, and where ----------------------------------------------------
def test_scoring_a_run_saves_the_daily_returns_behind_its_result(workspace):
    session = workspace
    config = session.config
    runs, _ = runs_and_baseline(session)

    saved = sorted(path.name for path in config.returns_dir.iterdir())
    # Dev for everything that was scored there; validation for the shortlist
    # and the baseline only, because nothing else was scored there.
    assert saved == sorted(
        [f"r00{i}_dev.parquet" for i in range(1, 6)]
        + [f"r00{i}_validation.parquet" for i in (1, 2, 3, 5)]
    )
    for run_id, split in [("r001", "dev"), ("r002", "dev"), ("r002", "validation")]:
        daily = read_daily_returns(returns_path(config, run_id, split))
        record = runs[run_id]
        assert len(daily) == record.metric("n_days", split)
        start, end = session.backend.window(split)
        assert start <= daily.index[0] and daily.index[-1] <= end
        # The file is the series the logged Sharpe ratio was computed from.
        kept = stored_returns(session, record, split)
        assert kept is not None and kept.equals(daily["net"])
        sharpe = kept.mean() / kept.std() * 252**0.5
        assert sharpe == pytest.approx(record.metric("sharpe", split))


def test_the_returns_are_out_of_reach_of_the_researcher_and_of_strategy_code(workspace):
    session = workspace
    config = session.config
    # Inside the harness's state folder, which strategy code may not read...
    assert config.state_dir in config.returns_dir.parents
    assert config.state_dir in session.protected_dirs()
    # ...not in any run directory, the one place strategy code can write...
    assert config.runs_dir not in config.returns_dir.parents
    assert not list(config.runs_dir.rglob("*returns*"))
    # ...and outside the sandbox, the one place the researcher's file tools reach.
    assert config.sandbox_dir not in config.returns_dir.parents
    assert not list(config.sandbox_dir.rglob("*.parquet"))


def test_the_researchers_own_scoring_never_produces_validation_returns(session):
    """Training and the evaluate tool end at dev. Validation returns appear with the shortlist."""
    ensure_baseline(session)
    record = signal(session, {"m24": 1.0})
    tools = ResearchTools(session)
    asyncio.run(tools.evaluate({"run_id": record.run_id}))
    names = sorted(path.name for path in session.config.returns_dir.iterdir())
    assert names == ["r001_dev.parquet", "r002_dev.parquet"]

    validate_run(session, "r001")
    assert returns_path(session.config, "r001", "validation").is_file()
    assert not returns_path(session.config, "r002", "validation").exists()


def test_a_file_left_by_an_unfinished_scoring_is_not_kept(session, monkeypatch):
    ensure_baseline(session)
    strategy = write_strategy(session, "looks.py", LOOKBACKS)
    request = TrainRequest(
        strategy_file=strategy, model="signal", params={"weights": {"m24": 1.0}}, hypothesis="h"
    )
    run_id = train(session, request).record.run_id
    leftover = returns_path(session.config, run_id, "dev")
    shutil.copy(returns_path(session.config, "r001", "dev"), leftover)  # another run's returns

    def broken(*args, **kwargs):
        raise ValueError("the referee fell over")

    monkeypatch.setattr(session.backend, "evaluate_fn", broken)
    with pytest.raises(ValueError):
        evaluate_run(session, run_id)
    assert not leftover.exists()
    assert not session.log.runs()[run_id].evaluated


def test_dev_returns_of_a_run_scored_before_they_were_kept_are_restored(workspace):
    """An older workspace: without the baseline's dev returns nothing could be tested."""
    session = workspace
    config = session.config
    shutil.rmtree(config.returns_dir)
    runs, baseline = runs_and_baseline(session)
    assert lead_test(session, runs["r002"], baseline, "dev") is None
    events = len(session.log.events())

    # A new session starts by making sure of the baseline, and the researcher
    # asks for a run it already scored.
    ensure_baseline(session)
    evaluate_run(session, "r002")

    names = sorted(path.name for path in config.returns_dir.iterdir())
    assert names == ["r001_dev.parquet", "r002_dev.parquet"]
    assert lead_test(session, runs["r002"], baseline, "dev") is not None
    assert len(session.log.events()) == events  # nothing was scored anew, as far as the log goes
    # Validation is never scored twice, so its returns stay gone.
    score_shortlist(session)
    assert not list(config.returns_dir.glob("*_validation.parquet"))
    assert lead_test(session, runs["r002"], baseline, "validation") is None

    # With the files in place a repeated call scores nothing at all.
    def forbidden(*args, **kwargs):
        raise AssertionError("nothing is left to restore")

    session.backend.evaluate_fn = forbidden
    evaluate_run(session, "r002")


# --- the tests, from the saved returns -------------------------------------------
def test_the_lead_test_is_the_referees_paired_test_on_the_saved_returns(workspace):
    session = workspace
    runs, baseline = runs_and_baseline(session)
    for split in ("dev", "validation"):
        record = runs["r002"]
        test = lead_test(session, record, baseline, split)
        ours = read_daily_returns(returns_path(session.config, "r002", split))["net"]
        base = read_daily_returns(returns_path(session.config, "r001", split))["net"]
        assert test == sharpe_lead_test(ours, base)
        # It is about the numbers in the log: the lead is the difference of the two.
        logged = record.metric("sharpe", split) - baseline.metric("sharpe", split)
        assert test["lead"] == pytest.approx(logged)
        assert test["n_days"] == record.metric("n_days", split)
        assert 0 < test["correlation"] < 1 and test["se"] > 0

    # Run r004 lost to the baseline on dev: a negative lead, a p-value above one half.
    behind = lead_test(session, runs["r004"], baseline, "dev")
    assert behind["lead"] < 0 and behind["p_value"] > 0.5


def test_no_test_is_made_on_returns_that_cannot_be_trusted(workspace):
    session = workspace
    runs, baseline = runs_and_baseline(session)
    record = runs["r002"]
    assert lead_test(session, record, baseline, "validation") is not None

    # The baseline against itself, and a run that was never scored there.
    assert lead_test(session, baseline, baseline, "validation") is None
    assert lead_test(session, runs["r004"], baseline, "validation") is None

    # A file that does not reproduce the logged Sharpe ratio belongs to some
    # other scoring, whoever put it there.
    path = returns_path(session.config, "r002", "validation")
    daily = pd.read_parquet(path)
    daily["net"] = daily["net"] + 0.0005
    daily.to_parquet(path, index=False)
    assert stored_returns(session, record, "validation") is None
    assert lead_test(session, record, baseline, "validation") is None
    assert lead_test(session, record, baseline, "dev") is not None  # dev is untouched

    # Not a returns file at all, then no file.
    path.write_bytes(b"not parquet")
    assert lead_test(session, record, baseline, "validation") is None
    path.unlink()
    assert lead_test(session, record, baseline, "validation") is None

    # The baseline's own returns are needed too.
    returns_path(session.config, "r001", "dev").unlink()
    assert lead_test(session, record, baseline, "dev") is None


def test_a_flagged_result_is_not_tested(workspace):
    session = workspace
    session.log.append(
        "eval",
        run_id="r002",
        split="validation",
        metrics={
            **session.log.runs()["r002"].validation,
            "valid": False,
            "flags": ["suspected look-ahead"],
        },
    )
    runs, baseline = runs_and_baseline(session)
    assert lead_test(session, runs["r002"], baseline, "validation") is None
    assert validation_noise(session, runs["r002"], baseline).state == "unknown"


def test_without_a_baseline_the_sharpe_ratio_is_tested_against_zero(workspace):
    session = workspace
    runs, _ = runs_and_baseline(session)
    alone = lead_test(session, runs["r002"], None, "validation")
    ours = read_daily_returns(returns_path(session.config, "r002", "validation"))["net"]
    assert alone == sharpe_lead_test(ours)
    assert alone["benchmark_sharpe"] is None
    assert alone["lead"] == pytest.approx(runs["r002"].metric("sharpe", "validation"))


def test_the_best_of_the_tries_is_tested_with_all_of_them(workspace):
    session = workspace
    config = session.config
    runs, baseline = runs_and_baseline(session)
    tries = [runs[f"r00{i}"] for i in (2, 3, 4, 5)]

    found = best_of(session, [*tries, baseline], baseline, "dev")  # the baseline is no try

    returns = {
        r.run_id: read_daily_returns(returns_path(config, r.run_id, "dev"))["net"] for r in tries
    }
    base = read_daily_returns(returns_path(config, "r001", "dev"))["net"]
    assert found == best_lead_test(returns, base)
    assert found["n_candidates"] == 4 and found["best"] in returns
    alone = lead_test(session, runs[found["best"]], baseline, "dev")
    assert found["best_tstat"] == pytest.approx(alone["tstat"])
    # Being the best of four is worth less than being the only one tried.
    assert found["p_value"] > alone["p_value"]

    # A try without stored returns cannot be left out quietly: that would make
    # the search look smaller than it was.
    returns_path(config, "r004", "dev").unlink()
    assert best_of(session, tries, baseline, "dev") is None
    assert best_of(session, tries[:2], baseline, "dev") is not None
    assert best_of(session, tries[:2], None, "dev") is None
    assert best_of(session, [], baseline, "dev") is None


# --- the noise check ---------------------------------------------------------------
@pytest.fixture
def log(tmp_path):
    return ResearchLog(tmp_path / "log.jsonl", session="s1")


def fake_test(lead, se, correlation=0.6):
    """What the paired test returns, for a lead and a standard error chosen by hand."""
    from statistics import NormalDist

    tstat = lead / se
    return {
        "lead": lead,
        "se": se,
        "tstat": tstat,
        "p_value": 1 - NormalDist().cdf(tstat),
        "correlation": correlation,
    }


def test_the_noise_check_goes_by_the_paired_p_value(log):
    add_run(log, "r001", 0.3, validation=0.20, baseline=True)
    add_run(log, "r002", 0.9, validation=0.80)
    runs = log.runs()
    record, baseline = runs["r002"], runs["r001"]

    # A lead of 0.60 with a standard error of 0.30: t = 2, p = 0.023.
    clear = noise_check(record, baseline, fake_test(0.60, 0.30))
    assert clear.state == "clear" and clear.method == "paired"
    assert clear.lead == pytest.approx(0.60) and clear.p_value == pytest.approx(0.0228, abs=1e-4)
    # The band is the lead it takes: 1.645 standard errors.
    assert clear.band == pytest.approx(lead_needed(0.30, CLEAR_P_VALUE))
    assert clear.band == pytest.approx(1.645 * 0.30, abs=1e-3)
    assert clear.label == "clear of noise (lead +0.60, p 0.02)"
    assert (
        "a lead of +0.60; paired test on the daily returns: standard error of the lead 0.30, "
        "t 2.00, p 0.02, daily returns correlate 0.60 with the baseline's (clear of noise "
        "takes p of 0.05 or less, here a lead of 0.49): clear of noise"
    ) in clear.text

    # The same lead, less precisely known (the two move together less): t = 1.2.
    within = noise_check(record, baseline, fake_test(0.60, 0.50, correlation=0.1))
    assert within.state == "within" and within.p_value == pytest.approx(0.115, abs=1e-3)
    assert within.label == "within noise (lead +0.60, p 0.12)"
    assert within.text.endswith("here a lead of 0.82): within noise")

    # Exactly on the line counts as clear; just short of it does not.
    edge = lead_needed(0.30, CLEAR_P_VALUE)
    on_the_line = {**fake_test(edge, 0.30), "p_value": CLEAR_P_VALUE}
    assert noise_check(record, baseline, on_the_line).state == "clear"
    assert noise_check(record, baseline, fake_test(edge - 0.01, 0.30)).state == "within"


def test_the_old_rule_of_thumb_was_too_easy_on_unrelated_strategies(log):
    """A lead of 0.60 on 1000 days passed the 0.50 band. Whether it is real depends on the pair."""
    add_run(log, "r001", 0.3, validation=0.20, baseline=True)
    add_run(log, "r002", 0.9, validation=0.80)
    runs = log.runs()
    record, baseline = runs["r002"], runs["r001"]

    yardstick = noise_check(record, baseline)
    assert yardstick.state == "clear" and yardstick.method == "yardstick"
    assert yardstick.p_value is None and yardstick.band == pytest.approx(0.502, abs=1e-3)
    assert yardstick.label == "clear of noise (lead +0.60, band 0.50)"
    assert "rule of thumb, as no daily returns are stored" in yardstick.text

    # Unrelated to the baseline, the lead has a standard error near 0.7.
    assert noise_check(record, baseline, fake_test(0.60, 0.70, 0.0)).state == "within"
    assert overall_verdict_for(log, record, fake_test(0.60, 0.70, 0.0)) == "caution"
    # A close variation of it, near 0.2: the same lead is then clear.
    assert noise_check(record, baseline, fake_test(0.60, 0.20, 0.9)).state == "clear"
    assert overall_verdict_for(log, record, fake_test(0.60, 0.20, 0.9)) == "pass"


def overall_verdict_for(log, record, test):
    add_audit(log, record.run_id)
    runs = log.runs()
    return overall_verdict(
        runs[record.run_id], noise_check(runs[record.run_id], runs["r001"], test)
    )


def test_a_run_that_is_not_ahead_is_behind_whatever_the_test_says(log):
    add_run(log, "r001", 0.3, validation=0.50, baseline=True)
    add_run(log, "r002", 0.9, validation=0.40)
    runs = log.runs()
    behind = noise_check(runs["r002"], runs["r001"], fake_test(-0.10, 0.30))
    assert behind.state == "behind" and behind.method == "paired"
    assert behind.label == "not ahead (lead -0.10, p 0.63)"
    assert "it is not ahead at all (paired test on the daily returns" in behind.text


def test_without_a_baseline_the_noise_check_reads_against_zero(log):
    add_run(log, "r002", 0.9, validation=0.90)
    record = log.runs()["r002"]
    test = {**fake_test(0.90, 0.50), "correlation": None}
    alone = noise_check(record, None, test)
    assert alone.state == "clear" and not alone.against_baseline
    assert alone.label == "clear of noise (Sharpe 0.90, p 0.04)"
    assert "held against zero as there is no baseline" in alone.text
    assert "correlate" not in alone.text and "here a Sharpe of 0.82" in alone.text


def test_a_test_does_not_rescue_a_result_that_cannot_be_compared(log):
    add_run(log, "r001", 0.3, baseline=True)  # the baseline has no validation result
    add_run(log, "r002", 0.9, validation=0.80)
    add_run(log, "r003", 0.8)  # never scored on validation
    runs = log.runs()
    test = fake_test(0.60, 0.20)
    assert noise_check(runs["r002"], runs["r001"], test).state == "unknown"
    assert noise_check(runs["r003"], runs["r001"], test).state == "unknown"


def test_the_noise_check_of_a_real_run_is_the_paired_one(workspace):
    session = workspace
    runs, baseline = runs_and_baseline(session)
    record = runs["r002"]
    test = lead_test(session, record, baseline, "validation")

    noise = validation_noise(session, record, baseline)

    assert noise.method == "paired" and noise.p_value == pytest.approx(test["p_value"])
    assert noise.lead == pytest.approx(test["lead"])
    assert noise.band == pytest.approx(lead_needed(test["se"], CLEAR_P_VALUE))
    expected = "behind" if test["lead"] <= 0 else "clear" if test["p_value"] <= 0.05 else "within"
    assert noise.state == expected
    assert f"p {test['p_value']:.2f}" in noise.label

    # Without the saved returns the rule of thumb stands in, and says so.
    returns_path(session.config, "r002", "validation").unlink()
    fallback = validation_noise(session, record, baseline)
    assert fallback.method == "yardstick" and fallback.p_value is None
    assert fallback.lead == pytest.approx(noise.lead)
    assert "band" in fallback.label or fallback.state == "behind"


# --- where it is shown -------------------------------------------------------------
def section(report: str, title: str) -> str:
    start = report.index(f"## {title}")
    end = report.find("\n## ", start + 1)
    return report[start : end if end != -1 else None]


def test_the_report_shows_the_paired_test_for_the_shortlist(workspace):
    session = workspace
    add_audit(session.log, "r002")  # reviewed, nothing found
    runs, baseline = runs_and_baseline(session)
    report = build_report(session)
    trust = section(report, "How much to trust this")

    assert "day by day (a paired test, see `referee/significance.py`)" in trust
    for run_id in ("r002", "r005", "r003"):  # the shortlist, best on dev first
        test = lead_test(session, runs[run_id], baseline, "validation")
        noise = validation_noise(session, runs[run_id], baseline)
        reading = {"clear": "clear of noise", "within": "within noise", "behind": "not ahead"}
        assert (
            f"| {run_id} | {test['lead']:+.2f} | {test['se']:.2f} | {test['tstat']:.2f} | "
            f"{test['p_value']:.2f} | {test['ci_low']:+.2f} to {test['ci_high']:+.2f} | "
            f"{test['correlation']:.2f} | {reading[noise.state]} |"
        ) in trust
    order = [trust.index(f"| {run_id} |") for run_id in ("r002", "r005", "r003")]
    assert order == sorted(order)
    assert "| r004 |" not in trust and "| r001 |" not in trust
    assert "The test that counts is the pick's (r002)" in trust

    # Choosing among the three by their validation result is a search too.
    picks = [runs[run_id] for run_id in ("r002", "r005", "r003")]
    best = best_of(session, picks, baseline, "validation")
    assert (
        f"Allowing for it, the strongest lead by t ({best['best']}, t "
        f"{best['best_tstat']:.2f}) has p {best['p_value']:.2f}."
    ) in trust
    assert "luck alone lifts the best of" not in trust

    # Dev: the best of every try, allowing for all of them.
    tries = [runs[f"r00{i}"] for i in (2, 3, 4, 5)]
    best_dev = best_of(session, tries, baseline, "dev")
    assert (
        "Measured in its own standard errors, the strongest lead over the baseline there is "
        f"{best_dev['best']}'s ({best_dev['best_lead']:+.2f} Sharpe, t "
        f"{best_dev['best_tstat']:.2f} in the paired test). If none of the 4 tries had any "
        "edge over the baseline, the best of them would still look at least that strong in "
        f"{best_dev['p_value']:.0%} of histories."
    ) in trust
    # The strongest lead is the one with the highest t, whichever has the highest Sharpe.
    tstats = {r.run_id: lead_test(session, r, baseline, "dev")["tstat"] for r in tries}
    assert best_dev["best"] == max(tstats, key=tstats.get)

    # The audit table's noise column and the ranked table carry it too.
    audit = section(report, "Independent audit")
    noise = validation_noise(session, runs["r002"], baseline)
    verdict = overall_verdict(runs["r002"], noise)
    assert verdict == ("pass" if noise.state == "clear" else "caution")
    assert f"| r002 | **{verdict}** | ok | ok | ok | {noise.label} |" in audit
    assert "p 0." in noise.label and f"- Noise (harness): {noise.text}." in audit
    ranked = section(report, "All configurations, ranked on dev by sharpe")
    dev_test = lead_test(session, runs["r002"], baseline, "dev")
    assert "| vs baseline (sharpe) | Paired t | In-sample IC |" in ranked
    assert f"| {dev_test['lead']:+.3f} | {dev_test['tstat']:.2f} |" in ranked
    assert "| baseline | n/a |" in ranked  # the baseline is not tested against itself


def test_the_report_falls_back_when_no_returns_are_stored(workspace):
    """A workspace scored before daily returns were kept still gets its report."""
    session = workspace
    add_audit(session.log, "r002")
    shutil.rmtree(session.config.returns_dir)
    report = build_report(session)
    trust = section(report, "How much to trust this")
    assert "| Run |" not in trust and "day by day" not in trust
    assert "No paired test against the baseline could be made" in trust
    assert "so a lead over the baseline smaller than that is within noise" in trust
    assert "luck alone lifts the best of 3 by about" in trust
    assert "the best of 4 tries with no real edge would still come out about" in trust
    assert "band 0." in section(report, "Independent audit")
    ranked = section(report, "All configurations, ranked on dev by sharpe")
    assert "| n/a |" in ranked


def test_the_report_names_a_shortlisted_run_that_could_not_be_tested(workspace):
    session = workspace
    returns_path(session.config, "r005", "validation").unlink()
    trust = section(build_report(session), "How much to trust this")
    assert (
        "| r005 | no paired test: its daily returns, or the baseline's, are not stored (they "
        "were scored before daily returns were kept) | | | | | | |"
    ) in trust
    assert "| r002 | +" in trust or "| r002 | -" in trust
    # With one of the three untested there is no honest "best of three".
    assert "Allowing for it" not in trust and "luck alone lifts the best of 3" in trust


def test_the_auditor_is_given_the_paired_tests(workspace):
    session = workspace
    runs, baseline = runs_and_baseline(session)
    record = audit_targets(session)[0]
    assert record.run_id == "r002"

    case = build_case(session, record)

    assert case.noise.method == "paired"
    assert f"- Validation: {case.noise.text}." in case.text
    dev_test = lead_test(session, record, baseline, "dev")
    assert case.search.dev_test == dev_test
    assert (
        f"This run's lead over the baseline on dev is {dev_test['lead']:+.2f} (paired test on "
        f"the daily returns, taken on its own: standard error {dev_test['se']:.2f}, t "
        f"{dev_test['tstat']:.2f}, p {dev_test['p_value']:.2f})."
    ) in case.text
    best = case.search.dev_best
    assert best == best_of(session, [runs[f"r00{i}"] for i in (2, 3, 4, 5)], baseline, "dev")
    # The figure quoted is this run's own, not that of whichever try is strongest.
    assert (
        "Allowing for the search: if none of the 4 tries had any edge over the baseline, the "
        "best of them would still show a lead at least as strong as this run's (t "
        f"{dev_test['tstat']:.2f}) in {best['p_values']['r002']:.0%} of histories"
    ) in case.text
    if best["best"] == "r002":
        assert "This run's is the strongest of them by t." in case.text
    else:
        assert best["p_values"]["r002"] >= best["p_value"]
        assert (
            f"The strongest of them by t is {best['best']}'s, at {best['best_tstat']:.2f}."
        ) in case.text
    other = build_case(session, audit_targets(session)[1])
    assert f"in {best['p_values'][other.run_id]:.0%} of histories" in other.text

    # Without stored returns the case file goes back to the rule of thumb.
    shutil.rmtree(session.config.returns_dir)
    plain = build_case(session, record)
    assert plain.noise.method == "yardstick" and plain.search.dev_best is None
    assert "The best of that many with no edge at all lands about" in plain.text
    assert "paired test on the daily returns" not in plain.text


def test_the_researcher_is_told_whether_its_dev_lead_is_more_than_luck(workspace):
    session = workspace
    runs, baseline = runs_and_baseline(session)
    tools = ResearchTools(session)

    body = text_of(asyncio.run(tools.evaluate({"run_id": "r002"})))

    test = lead_test(session, runs["r002"], baseline, "dev")
    assert (
        "Paired test against the baseline on the daily dev returns: Sharpe lead "
        f"{test['lead']:+.2f}, standard error {test['se']:.2f}, t {test['tstat']:.2f}."
    ) in body
    # The baseline is not tested against itself.
    assert "Paired test" not in text_of(asyncio.run(tools.evaluate({"run_id": "r001"})))

    # Validation has been scored in this workspace. None of it reaches the
    # researcher: not the Sharpe ratios, and not the paired test made on them.
    shown = (
        body
        + text_of(asyncio.run(tools.read_research_log({})))
        + summarize(session.log, "sharpe", data_tag=session.data_tag())
    )
    validation = lead_test(session, runs["r002"], baseline, "validation")
    for number in (
        f"{runs['r002'].metric('sharpe', 'validation'):.3f}",
        f"{baseline.metric('sharpe', 'validation'):.3f}",
        f"standard error {validation['se']:.2f}, t {validation['tstat']:.2f}",
    ):
        assert number not in shown
    assert "validation Sharpe" not in shown

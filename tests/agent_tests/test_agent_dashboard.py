"""The dashboard: a page of charts for the human, made by reading workspaces only.

It shows validation results, so the tests here are about three things: the
numbers on the page are the log's and the referee's, making the page changes
and scores nothing, and the file cannot land where the researcher could read
it. What the browser draws from the data is not tested here.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import agent.dashboard as dashboard
from agent.dashboard import (
    DATA_MARK,
    PAGE_MARK,
    TEMPLATE,
    build_data,
    find_workspaces,
    main,
    render,
    worst_drops,
)
from agent.research_log import ResearchLog
from agent.session import Session
from agent.shortlist import score_shortlist
from agent.training import TrainRequest, ensure_baseline, evaluate_run, train
from agent_tests.helpers import LOOKBACKS, add_audit, add_run, make_config, write_strategy
from referee.engine import performance
from referee.evaluate import read_daily_returns

HOSTILE = "</script><script>alert(1)</script><!-- <b>bold</b> & more"


def page_data(path):
    """The data a written page carries, read back out of its script element."""
    text = path.read_text(encoding="utf-8")
    before, after = TEMPLATE.read_text(encoding="utf-8").split(DATA_MARK)
    assert text.startswith(before) and text.endswith(after)
    return json.loads(text[len(before) : len(text) - len(after)])


def files_of(folder):
    """Every file under a folder with a hash of its content."""
    return {
        str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


# --- a real workspace: trained, scored and shortlisted through the harness ---------------
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A workspace after a session: a baseline, three ideas, the shortlist scored and audited."""
    config = make_config(tmp_path_factory.mktemp("dashboard"), max_runs=5)
    session = Session.create(config)
    ensure_baseline(session)  # r001
    strategy = write_strategy(session, "looks.py", LOOKBACKS)
    for weights in ({"m24": 1.0}, {"m18": 1.0}, {"m3": 1.0}):  # r002, r003, r004
        outcome = train(
            session,
            TrainRequest(strategy, "signal", {"weights": weights}, hypothesis=f"idea {HOSTILE}"),
        )
        assert outcome.ok, outcome.message
        evaluate_run(session, outcome.record.run_id)
    done = score_shortlist(session)
    assert done["shortlist"] == ["r002", "r003"] and not done["errors"]
    add_audit(session.log, "r002", snooping="concern")
    session.log.append("note", text=f"a note {HOSTILE}", run_id="r002")
    return config


@pytest.fixture
def workspace(trained, tmp_path, monkeypatch):
    """A copy of that workspace at runs/ws below the current directory."""
    workdir = tmp_path / "runs" / "ws"
    shutil.copytree(trained.workdir, workdir)
    monkeypatch.chdir(tmp_path)
    return workdir


def test_the_page_shows_what_the_log_and_the_referee_recorded(workspace):
    data, problems = build_data([workspace])
    assert not problems
    (study,) = data["studies"]
    assert study["label"] == "runs/ws"
    assert study["demo"] is True
    assert (study["baseline"], study["pick"]) == ("r001", "r002")
    assert study["shortlist"] == ["r002", "r003"]
    assert (study["tries"], study["validated"], study["failed"]) == (3, 2, 0)
    assert study["periods"]["dev"][0] < study["periods"]["validation"][0]

    logged = ResearchLog(workspace / "state" / "research_log.jsonl").runs()
    shown = {run["id"]: run for run in study["runs"]}
    # Best on dev first, and every run of the log is there.
    assert study["runs"][0]["id"] == "r002" and set(shown) == set(logged)
    for run_id, record in logged.items():
        for split in ("dev", "validation"):
            result = shown[run_id]["results"][split]
            if record.metric("sharpe", split) is None:
                assert result is None and run_id not in study["growth"][split]
                continue
            assert result["sharpe"] == record.metric("sharpe", split)
            # The curve is the stored daily returns, compounded: it ends where
            # the referee's yearly return says, and falls as far as its max drawdown.
            returns = read_daily_returns(
                workspace / "state" / "returns" / f"{run_id}_{split}.parquet"
            )["net"]
            curve = study["growth"][split][run_id]
            assert len(curve) == len(study["axis"][split]) == len(returns)
            assert curve[-1] == pytest.approx(float((1 + returns).prod()), abs=1e-5)
            years = len(returns) / 252
            assert curve[-1] ** (1 / years) - 1 == pytest.approx(result["cagr"], abs=1e-4)
            deepest = shown[run_id]["drops"][split][0]["depth"]
            assert deepest == pytest.approx(performance(returns)["max_drawdown"], abs=1e-12)
            assert deepest == pytest.approx(result["max_drawdown"], abs=1e-9)

    # Validation is there for the shortlist and the baseline, and for nothing else.
    assert set(study["growth"]["validation"]) == {"r001", "r002", "r003"}
    assert set(study["growth"]["dev"]) == {"r001", "r002", "r003", "r004"}
    pick = shown["r002"]
    assert pick["pick"] and pick["verdict"] == "caution"
    assert pick["audit"]["checks"]["snooping"]["result"] == "concern"
    assert pick["noise"]["state"] in ("clear", "within", "behind")
    assert pick["lead"]["validation"]["p"] is not None
    assert shown["r003"]["verdict"] == "not audited" and shown["r004"]["verdict"] is None
    assert "r002" in study["in_words"]
    assert study["search"]["tries"] == 3


def test_making_the_page_changes_nothing_and_scores_nothing(workspace, tmp_path, capsys):
    """No file of the workspace changes: not the log, not the referee's count of looks."""
    before = files_of(workspace)
    assert main(["--no-open"]) == 0
    assert files_of(workspace) == before
    # Only the page was written, and the workspace was not filed in the library.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dashboard.html", "runs"]
    assert "dashboard.html" in capsys.readouterr().out
    data = page_data(tmp_path / "dashboard.html")
    assert [study["label"] for study in data["studies"]] == ["runs/ws"]


def test_text_an_llm_wrote_cannot_act_as_markup(workspace, tmp_path):
    """Hypotheses and notes go into the page as data and can never end its script element."""
    assert main(["--no-open"]) == 0
    text = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    template = TEMPLATE.read_text(encoding="utf-8")
    for marker in ("</script", "<script", "<!--", "<b>"):
        assert text.count(marker) == template.count(marker)
    data = page_data(tmp_path / "dashboard.html")
    (study,) = data["studies"]
    assert HOSTILE in study["notes"][0]["text"]
    assert all(HOSTILE in run["hypothesis"] for run in study["runs"] if not run["baseline"])


@pytest.mark.parametrize("place", ["sandbox", "sandbox/strategies/deep", "library"])
def test_the_page_is_refused_where_the_researcher_could_read_it(workspace, tmp_path, capsys, place):
    """The page holds validation results: not in a sandbox, not in the library."""
    folder = dashboard.config_module.DEFAULT_MEMORY_DIR if place == "library" else workspace / place
    out = folder / "page.html"
    assert main(["--no-open", "--out", str(out)]) == 2
    assert not out.exists()
    assert "validation results" in capsys.readouterr().err


def test_a_file_of_another_kind_is_never_replaced(workspace, capsys):
    report = workspace / "report.md"
    report.write_text("# Research report\n", encoding="utf-8")
    assert main(["--no-open", "--out", str(report)]) == 2
    assert report.read_text(encoding="utf-8") == "# Research report\n"
    assert "left as it is" in capsys.readouterr().err
    # Its own earlier page is replaced.
    out = workspace.parent / "page.html"
    assert main(["--no-open", "--out", str(out)]) == 0
    assert main(["--no-open", "--out", str(out)]) == 0
    assert PAGE_MARK in out.read_text(encoding="utf-8")


def test_the_browser_is_opened_on_the_page_unless_told_not_to(workspace, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(dashboard.webbrowser, "open", lambda url: opened.append(url))
    assert main(["--no-open"]) == 0 and not opened
    assert main([]) == 0
    assert opened == [(tmp_path / "dashboard.html").as_uri()]


def test_a_place_the_training_sandbox_does_not_wall_off_gets_a_note(
    workspace, tmp_path, monkeypatch, capsys
):
    """Strategy code is kept out of the repository and the home folder, not out of anywhere."""
    # On Windows the temporary folder lies in the home folder, so neither is named here.
    monkeypatch.setattr(dashboard, "_private_dirs", lambda: [tmp_path / "home"])
    assert main(["--no-open"]) == 0
    assert "outside the repository and your home folder" in capsys.readouterr().out
    monkeypatch.setattr(dashboard, "_private_dirs", lambda: [tmp_path])
    assert main(["--no-open"]) == 0
    assert "outside the repository" not in capsys.readouterr().out


# --- logs written by hand: the cases a real session rarely leaves behind -------------------
def returns_file(workdir, run_id, split, seed, days=300, start="2017-01-02"):
    """Write daily returns for a run as the referee does, and return their Sharpe ratio."""
    rng = np.random.default_rng(seed)
    net = pd.Series(rng.normal(0.0004, 0.01, days), index=pd.bdate_range(start, periods=days))
    frame = pd.DataFrame({"date": net.index, "gross": net + 0.0001, "net": net, "traded": 0.1})
    path = workdir / "state" / "returns" / f"{run_id}_{split}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return performance(net)["sharpe"]


def hand_log(workdir):
    workdir.mkdir(parents=True)
    return ResearchLog(workdir / "state" / "research_log.jsonl", session="s1")


def test_runs_without_stored_returns_are_listed_without_a_curve(tmp_path):
    """Runs scored before daily returns were kept, a failed run and a flagged one."""
    workdir = tmp_path / "old"
    log = hand_log(workdir)
    add_run(log, "r001", 0.2, baseline=True, validation=0.1)
    add_run(log, "r002", 0.9, validation=0.4)
    add_run(log, "r003", status="failed", error="KeyError: 'nope'\nTraceback ...")
    add_run(log, "r004", 3.0, valid=False)
    add_run(log, "r005")  # trained, never scored
    (study,) = build_data([workdir])[0]["studies"]
    assert study["growth"] == {"dev": {}, "validation": {}} and study["search"] is None
    shown = {run["id"]: run for run in study["runs"]}
    assert [shown[i]["status"] for i in ("r002", "r003", "r004", "r005")] == [
        "scored",
        "failed",
        "flagged",
        "not scored",
    ]
    assert shown["r003"]["error"] == "KeyError: 'nope'"
    # The flagged run is not ranked and is not the pick; no paired test, so the rule of thumb.
    assert study["pick"] == "r002" and shown["r004"]["rank"] is None
    assert shown["r002"]["lead"] == {"dev": None, "validation": None}
    assert shown["r002"]["noise"]["state"] == "within"
    assert study["periods"] == {} and study["dataset"] == {}
    assert (study["tries"], study["failed"]) == (1, 1)


def test_a_curve_is_drawn_only_from_returns_that_match_the_logged_result(tmp_path):
    workdir = tmp_path / "ws"
    log = hand_log(workdir)
    add_run(log, "r001", returns_file(workdir, "r001", "dev", seed=1), baseline=True)
    add_run(log, "r002", returns_file(workdir, "r002", "dev", seed=2))
    returns_file(workdir, "r003", "dev", seed=3)
    add_run(log, "r003", 0.123)  # the file on disk belongs to some other scoring
    (study,) = build_data([workdir])[0]["studies"]
    assert set(study["growth"]["dev"]) == {"r001", "r002"}
    assert len(study["axis"]["dev"]) == 300
    shown = {run["id"]: run for run in study["runs"]}
    assert shown["r002"]["lead"]["dev"]["t"] is not None and shown["r003"]["lead"]["dev"] is None
    assert study["pick"] is None and "held-out data" in study["in_words"]


def test_without_a_baseline_nothing_is_called_a_lead(tmp_path):
    """The paired test is then of the run against zero, which is not a lead over anything."""
    workdir = tmp_path / "ws"
    log = hand_log(workdir)
    dev = returns_file(workdir, "r001", "dev", seed=1)
    validation = returns_file(workdir, "r001", "validation", seed=2, start="2020-01-01")
    add_run(log, "r001", dev)
    log.append(
        "eval",
        run_id="r001",
        split="validation",
        metrics={"sharpe": validation, "n_days": 300, "valid": True, "flags": []},
    )
    (study,) = build_data([workdir])[0]["studies"]
    (run,) = study["runs"]
    assert study["baseline"] is None and study["pick"] == "r001"
    assert run["lead"] == {"dev": None, "validation": None}
    assert run["noise"]["state"] in ("clear", "within", "behind")
    assert "held against zero" in run["noise"]["text"]
    assert "no baseline here" in study["in_words"] and "lead" not in study["in_words"]
    assert set(study["growth"]["validation"]) == {"r001"}


def test_a_rerun_says_what_it_repeats_and_names_no_researcher(tmp_path):
    workdir = tmp_path / "ws"
    log = hand_log(workdir)
    log.append("session", event="start", model="(none: rerun)", goal="rerun of r014")
    add_run(log, "r001", 0.2, baseline=True, validation=0.0)
    add_run(log, "r002", 0.9, validation=0.1)
    log.append("rerun", run_id="r002", source_run="r014", source_workdir="/x/runs/real1")
    (study,) = build_data([workdir])[0]["studies"]
    assert study["models"] == [] and study["goal"] == "rerun of r014"
    shown = {run["id"]: run for run in study["runs"]}
    assert shown["r002"]["rerun"] == {"run": "r014", "workdir": "/x/runs/real1"}
    assert shown["r001"]["rerun"] is None


def test_each_dataset_a_workspace_has_used_is_shown_on_its_own(tmp_path):
    """Results on different data are not comparable, so they are never put in one table."""
    workdir = tmp_path / "ws"
    log = hand_log(workdir)
    log.append(
        "session",
        event="start",
        model="claude-haiku-5-5",
        goal="g",
        data={"universe": "stocks", "tickers": ["A", "B"], "start": "2012-01-01", "demo": False},
    )
    add_run(log, "r001", 0.2, baseline=True, data_tag="old")
    add_run(log, "r002", 0.9, data_tag="old")
    log.session = "s2"
    splits = (
        "fit 2010-01-01 to 2016-11-26, dev 2017-01-01 to 2019-11-26, "
        "validation 2020-01-01 to 2023-11-26, test from 2024-01-01 (sealed)"
    )
    log.append(
        "session",
        event="start",
        model="claude-opus-5-6",
        goal="g",
        dataset={"tag": "new", "universe": "stocks", "tickers": 500, "splits": splits,
                 "list": "the 500 most traded", "demo": False},
    )  # fmt: skip
    add_run(log, "r003", 0.1, baseline=True, data_tag="new")
    log.append("session", event="end", reported_usd=0.5, stop_reason="the agent finished")
    old, new = build_data([workdir])[0]["studies"]
    assert (old["label"], new["label"]) == ("ws (data 1 of 2)", "ws (data 2 of 2)")
    assert [run["id"] for run in old["runs"]] == ["r002", "r001"]
    assert [run["id"] for run in new["runs"]] == ["r003"]
    assert old["dataset"]["tickers"] == 2 and old["models"] == ["claude-haiku-5-5"]
    assert new["dataset"]["tickers"] == 500 and new["spent_usd"] == 0.5
    assert new["periods"]["fit"] == ["2010-01-01", "2016-11-26"]
    assert new["periods"]["test_start"] == "2024-01-01"
    assert "refits" not in new["periods"]


def test_runs_are_ranked_by_the_metric_their_shortlist_was_chosen_by(tmp_path):
    """Also when the shortlist was scored by a session that trained nothing, as it usually is."""
    workdir = tmp_path / "ws"
    log = hand_log(workdir)
    recorded = {"universe": "stocks", "rank_by": "cagr"}
    log.append("session", event="start", model="m", goal="g", data=recorded)
    add_run(log, "r001", 0.2, baseline=True, cagr=0.01, ic=0.01)
    add_run(log, "r002", 0.9, cagr=0.02, ic=0.03)
    add_run(log, "r003", 0.5, cagr=0.08, ic=0.02)

    def study():
        (found,) = build_data([workdir])[0]["studies"]
        return found["metric"], found["runs"][0]["id"]

    # No shortlist yet: what the session that made the runs recorded when it started.
    assert study() == ("cagr", "r003")
    # The end of a search that keeps going, --finish, --score-shortlist: a
    # session of its own that made none of the runs it lists.
    finisher = ResearchLog(log.path, session="finisher")
    finisher.append("shortlist", metric="ic", shortlist=["r002"], baseline="r001")
    assert study() == ("ic", "r002")
    # A shortlist of runs that are not this study's says nothing about it.
    finisher.append("shortlist", metric="sharpe", shortlist=["r900"], baseline=None)
    assert study() == ("ic", "r002")
    # A log from before sessions recorded how they ranked: sharpe, as before.
    old = tmp_path / "old"
    add_run(hand_log(old), "r001", 0.2)
    assert build_data([old])[0]["studies"][0]["metric"] == "sharpe"


def test_what_a_session_cost_is_counted_as_the_budget_and_the_report_count_it(tmp_path):
    """The larger of the estimate and Claude Code's own total (agent.keepgoing.spend_of)."""
    from agent.budget import BudgetTracker
    from agent.keepgoing import spend_of

    workdir = tmp_path / "ws"
    log = hand_log(workdir)
    log.append("session", event="start", model="m", goal="g")
    add_run(log, "r001", 0.2)
    end = {"estimated_usd": 0.8, "reported_usd": 0.5}
    log.append("session", event="end", stop_reason="the agent finished", **end)
    (study,) = build_data([workdir])[0]["studies"]
    assert study["spent_usd"] == spend_of(end) == 0.8
    budget = BudgetTracker(max_runs=1, max_usd=5.0)
    budget.record_reported_cost(0.5)
    assert budget.spent_usd == 0.5  # the same rule: the larger, with no estimate here

    # A session that recorded neither figure has no known cost, which is not zero.
    silent = tmp_path / "silent"
    log = hand_log(silent)
    log.append("session", event="start", model="m", goal="g")
    add_run(log, "r001", 0.2)
    log.append("session", event="end", stop_reason="the agent finished")
    assert build_data([silent])[0]["studies"][0]["spent_usd"] is None


def test_the_periods_of_a_walked_dev_are_read_from_the_session(tmp_path):
    """Since dev is walked through in periods the session describes its boundaries
    another way, and prices that begin late lose the first dev periods."""
    described = Session.create(make_config(tmp_path)).splits.describe()
    for scored_from, dev, refits in (
        ("2011-01-03", "2011-01-01", ["2013-01-01", "2015-01-01", "2017-01-01"]),
        ("2013-01-02", "2013-01-01", ["2015-01-01", "2017-01-01"]),
    ):
        workdir = tmp_path / scored_from
        log = hand_log(workdir)
        log.append(
            "session",
            event="start",
            model="claude-opus-5-6",
            goal="g",
            dataset={"tag": "d1", "universe": "stocks", "tickers": 500, "splits": described},
        )
        add_run(log, "r001", 0.1, baseline=True, start=scored_from, end="2019-11-26")
        (study,) = build_data([workdir])[0]["studies"]
        assert study["periods"] == {
            "fit": ["2008-01-01", str(pd.Timestamp(dev).date() - pd.Timedelta(days=1))],
            "dev": [dev, "2019-11-26"],
            "validation": ["2020-01-01", "2023-11-26"],
            "test_start": "2024-01-01",
            "refits": {"dev": refits, "validation": ["2020-01-01", "2022-01-01"]},
        }
    page = (Path(dashboard.__file__).parent / "dashboard_page.html").read_text(encoding="utf-8")
    assert "p.refits" in page and "trained again on everything before" in page


def test_workspaces_are_found_in_the_folders_named(tmp_path, monkeypatch, capsys):
    for name in ("runs/b", "runs/a", "elsewhere/c"):
        add_run(hand_log(tmp_path / name), "r001", 0.2, baseline=True)
    (tmp_path / "runs" / "not_a_workspace").mkdir()
    monkeypatch.chdir(tmp_path)
    found = find_workspaces([tmp_path / "runs", tmp_path / "elsewhere" / "c", tmp_path / "runs/a"])
    assert [path.name for path in found] == ["a", "b", "c"]
    assert main(["--no-open"]) == 0  # runs/ here, by default
    assert {s["label"] for s in page_data(tmp_path / "dashboard.html")["studies"]} == {
        "runs/a",
        "runs/b",
    }
    assert main(["--no-open", "elsewhere"]) == 0
    (only,) = page_data(tmp_path / "dashboard.html")["studies"]
    assert only["label"] == "elsewhere/c"
    capsys.readouterr()
    assert main(["--no-open", "elsewhere", "runs/not_a_workspace"]) == 0
    assert f"no workspace in {Path('runs/not_a_workspace')}" in capsys.readouterr().err
    assert main(["--no-open", "nowhere"]) == 2
    assert "not a folder" in capsys.readouterr().err


def test_no_workspace_is_an_error_that_says_what_one_is(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["--no-open"]) == 2
    assert "state/research_log.jsonl" in capsys.readouterr().err
    assert not (tmp_path / "dashboard.html").exists()


def test_a_workspace_that_cannot_be_read_does_not_cost_the_page(tmp_path, monkeypatch, capsys):
    add_run(hand_log(tmp_path / "runs" / "good"), "r001", 0.2, baseline=True)
    log = hand_log(tmp_path / "runs" / "bad")
    log.append("run", run_id="r001", status="trained", train="not a dict", data_tag="d1")
    monkeypatch.chdir(tmp_path)
    assert main(["--no-open"]) == 0
    data = page_data(tmp_path / "dashboard.html")
    assert [study["label"] for study in data["studies"]] == ["runs/good"]
    assert len(data["problems"]) == 1 and data["problems"][0].startswith("runs/bad")
    assert "runs/bad" in capsys.readouterr().err


# --- the falls ---------------------------------------------------------------------------------
def test_worst_drops_are_the_deepest_spells_below_an_earlier_high():
    days = pd.bdate_range("2020-01-01", periods=8)
    #        1.10   0.88  0.968  1.1616  1.0454  0.9409  1.2232  1.1009
    moves = [0.10, -0.20, 0.10, 0.20, -0.10, -0.10, 0.30, -0.10]
    drops = worst_drops(pd.Series(moves, index=days))
    assert [round(drop["depth"], 4) for drop in drops] == [-0.2, -0.19, -0.1]
    first, second, last = drops
    assert [first[key] for key in ("from", "low", "back")] == [
        "2020-01-01",
        "2020-01-02",
        "2020-01-06",
    ]
    assert (first["days_down"], first["days"]) == (1, 3)
    assert [second[key] for key in ("from", "low", "back")] == [
        "2020-01-06",
        "2020-01-08",
        "2020-01-09",
    ]
    assert (second["days_down"], second["days"]) == (2, 3)
    # Still below its high when the period ends.
    assert (last["from"], last["low"], last["back"], last["days"]) == (
        "2020-01-09",
        "2020-01-10",
        None,
        None,
    )
    assert worst_drops(pd.Series(moves, index=days), limit=1) == [first]


def test_a_fall_from_the_first_day_is_measured_from_the_starting_dollar():
    days = pd.bdate_range("2020-01-01", periods=3)
    (drop,) = worst_drops(pd.Series([-0.05, -0.05, 0.02], index=days))
    assert drop["depth"] == pytest.approx(0.95 * 0.95 - 1)
    assert (drop["from"], drop["low"], drop["back"]) == ("2020-01-01", "2020-01-02", None)
    assert worst_drops(pd.Series([0.01, 0.0, 0.02], index=days)) == []
    assert worst_drops(pd.Series([], index=pd.DatetimeIndex([]), dtype="float64")) == []


def test_the_template_is_filled_exactly_once():
    text = render({"written": "now", "studies": [], "problems": []})
    assert DATA_MARK not in text and PAGE_MARK in text
    assert '{"written":"now","studies":[],"problems":[]}' in text

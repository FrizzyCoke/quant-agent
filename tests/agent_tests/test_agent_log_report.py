"""The research log, the ranking and the report."""

import json

import pytest

from agent.report import build_report, write_report
from agent.research_log import ResearchLog, fingerprint, on_data, ranked, summarize
from agent.run import main
from agent.session import Session
from agent_tests.helpers import make_config


def add_run(log, run_id, sharpe=None, *, status="trained", data_tag="d1", valid=True, **extra):
    log.append(
        "run",
        run_id=run_id,
        status=status,
        strategy_file=f"strategies/{run_id}.py",
        fingerprint=run_id,
        data_tag=data_tag,
        model="ridge",
        params={"alpha": 1.0},
        target="xs_demean",
        horizon=21,
        smooth_halflife=0.0,
        hypothesis=f"idea | {run_id}",
        baseline=extra.pop("baseline", False),
        error=extra.pop("error", None),
        train={"train_ic": 0.03, "features": ["a", "b"]},
    )
    if sharpe is not None:
        log.append(
            "eval",
            run_id=run_id,
            metrics={
                "sharpe": sharpe,
                "ic": 0.01,
                "cagr": 0.02,
                "max_drawdown": -0.1,
                "turnover": 12.0,
                "valid": valid,
                "flags": [] if valid else ["suspected look-ahead"],
                **extra,
            },
        )


@pytest.fixture
def log(tmp_path):
    return ResearchLog(tmp_path / "state" / "log.jsonl", session="s1")


def test_log_round_trip_and_ranking(log):
    add_run(log, "r001", 0.3, baseline=True)
    add_run(log, "r002", 0.9)
    add_run(log, "r003", None)  # trained, never evaluated
    add_run(log, "r004", None, status="failed", error="Look-ahead detected\nmore")
    add_run(log, "r005", 5.0, valid=False)  # flagged by the referee
    add_run(log, "r006", float("nan"))  # metric undefined
    add_run(log, "r007", 2.0, data_tag="other")  # different dataset
    runs = log.runs()
    assert list(runs) == [f"r00{i}" for i in range(1, 8)]
    assert runs["r002"].evaluated and not runs["r003"].evaluated
    assert runs["r005"].evaluated and not runs["r005"].valid
    assert runs["r006"].metric("sharpe") is None

    mine = on_data(runs, "d1")
    assert [r.run_id for r in ranked(mine, "sharpe")] == ["r002", "r001"]
    assert ranked(runs, "sharpe")[0].run_id == "r007"
    assert log.next_run_id() == "r008"
    assert log.find_fingerprint("r002").run_id == "r002"
    assert log.find_fingerprint("r004") is None  # failed runs are not reused

    text = summarize(log, "sharpe", data_tag="d1")
    assert text.index("r002") < text.index("r001")
    assert "Flagged invalid" in text and "r005" in text
    assert "Trained but not evaluated: r003" in text
    assert "no usable sharpe (not ranked): r006" in text
    assert (
        "Look-ahead detected" in text and "more" not in text.split("Failed runs")[1].split("\n")[1]
    )
    assert "1 older runs used a different dataset" in text


def test_log_survives_a_torn_line(log):
    add_run(log, "r001", 0.3)
    with log.path.open("a") as handle:
        handle.write('{"kind": "run", "run_id": "r00')  # crash mid-write
    assert list(log.runs()) == ["r001"]
    log.append("note", text="still works")
    log.append("note", text="and again")
    assert [n["text"] for n in log.notes()] == ["still works", "and again"]
    assert list(log.runs()) == ["r001"]


def test_empty_log_summary(log):
    assert "empty" in summarize(log, "sharpe")
    assert log.next_run_id() == "r001" and log.runs() == {}


def test_fingerprint_depends_on_everything():
    base = dict(
        source="code",
        model="ridge",
        params={"alpha": 1.0},
        target="xs_demean",
        horizon=21,
        smooth_halflife=0.0,
        data_tag="d1",
    )
    reference = fingerprint(**base)
    assert reference == fingerprint(**base)
    for key, value in [
        ("source", "code2"),
        ("model", "lasso"),
        ("params", {"alpha": 2.0}),
        ("target", "raw"),
        ("horizon", 5),
        ("smooth_halflife", 3.0),
        ("data_tag", "d2"),
    ]:
        assert fingerprint(**{**base, key: value}) != reference


def make_session(tmp_path, **overrides):
    session = Session.create(make_config(tmp_path, **overrides))
    session._data_tag = "d1"
    return session


def test_report_contents(tmp_path):
    session = make_session(tmp_path)
    log = session.log
    add_run(log, "r001", 0.3, baseline=True)
    add_run(log, "r002", 0.9)
    add_run(log, "r003", None, status="failed", error="Look-ahead detected: ['x']")
    add_run(log, "r004", 7.0, valid=False)
    add_run(log, "r005", 9.0, data_tag="other")
    log.append("note", text="momentum | works\nsecond line", run_id="r002", verdict="supported")
    log.append("blocked", tool="Read", reason="Access outside the sandbox is blocked: /etc/passwd")
    session.budget.use_run()
    session.budget.record_reported_cost(0.1234)

    report = build_report(session, {"stop_reason": "the agent finished", "final_text": "All done."})
    table = [line for line in report.splitlines() if line.startswith("| ")]
    assert table[1].startswith("| 1 | r002 |") and "+0.600" in table[1]
    assert table[2].startswith("| 2 | r001 |") and "baseline" in table[2]
    assert len(table) == 3  # header + two ranked rows only
    assert "idea \\| r002" in table[1]  # pipes cannot break the table
    assert "Best: **r002** with sharpe 0.900, against 0.300" in report
    assert "## Flagged invalid by the referee" in report and "- r004" in report
    assert "## Failed or rejected runs" in report and "Look-ahead detected" in report
    assert "The guard refused 1 tool call(s)" in report
    assert "momentum \\| works second line" in report and "hypothesis supported" in report
    assert "$0.1234 of $1.00" in report and "1 of 5" in report
    assert "All done." in report
    assert "1 run(s) in the log used a different dataset" in report
    assert "r005" not in report
    assert "Demo run on synthetic prices" in report
    assert "2 configuration(s) were scored" in report


def test_report_with_nothing_run(tmp_path):
    session = make_session(tmp_path)
    text = write_report(session, {})
    assert "No configuration has been evaluated yet." in text
    assert "The guard refused no tool calls." in text
    assert session.config.report_path.read_text() == text


def test_report_ranks_by_the_chosen_metric(tmp_path):
    session = make_session(tmp_path, rank_by="ic")
    add_run(session.log, "r001", 0.9, ic=0.01)
    add_run(session.log, "r002", 0.1, ic=0.05)
    report = build_report(session)
    assert "by ic" in report
    assert report.index("| 1 | r002 |") < report.index("| 2 | r001 |")


def test_report_only_cli(tmp_path, capsys):
    workdir = tmp_path / "ws"
    code = main(["--report-only", "--demo", "--workdir", str(workdir), "--quiet"])
    assert code == 0 and (workdir / "report.md").is_file()
    assert "report:" in capsys.readouterr().out


def test_cli_argument_errors(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["--budget", "2"])  # no goal
    assert main(["--goal", "g", "--budget", "0", "--demo", "--workdir", str(tmp_path)]) == 2
    assert main(["--goal", "g", "--horizon", "99", "--demo", "--workdir", str(tmp_path)]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_without_a_price_cache_explains(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("QUANT_DATA_DIR", str(tmp_path / "no_cache_here"))
    assert main(["--goal", "g", "--workdir", str(tmp_path / "ws")]) == 2
    err = capsys.readouterr().err
    assert "data.download" in err and "--demo" in err


def test_cli_refuses_to_run_with_the_test_period_unsealed(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("QUANT_UNSEAL_TEST", "1")
    assert main(["--goal", "g", "--demo", "--workdir", str(tmp_path / "ws")]) == 2
    assert "sealed test period" in capsys.readouterr().err


@pytest.mark.parametrize(
    "outcome, code",
    [
        ({"stop_reason": "the agent finished", "failed": False}, 0),
        ({"stop_reason": "the dollar budget was reached", "failed": False, "error": "exit 1"}, 0),
        ({"stop_reason": "an API error ended the session (status 401)", "failed": True}, 1),
        ({"stop_reason": "the session failed: boom", "failed": True, "error": "boom"}, 1),
    ],
)
def test_cli_exit_code_says_whether_the_session_ran(tmp_path, monkeypatch, outcome, code):
    import agent.run

    monkeypatch.setattr(agent.run, "run_research", lambda config: (None, outcome))
    assert main(["--goal", "g", "--demo", "--quiet", "--workdir", str(tmp_path / "ws")]) == code


def test_log_lines_are_plain_json(log):
    add_run(log, "r001", 0.3)
    for line in log.path.read_text().splitlines():
        assert isinstance(json.loads(line), dict)

"""The research log, the ranking and the report."""

import json

import pytest

from agent.report import build_report, write_report
from agent.research_log import ResearchLog, fingerprint, on_data, ranked, summarize
from agent.run import main
from agent.session import Session
from agent_tests.helpers import add_run, make_config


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
    assert not runs["r002"].validated and runs["r002"].metric("sharpe", "validation") is None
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


def test_dev_and_validation_results_are_kept_apart(log):
    add_run(log, "r001", 0.9, validation=0.2)
    add_run(log, "r002", 0.5)
    # A log line from before the dev period existed: no split, and it was validation.
    log.append("eval", run_id="r002", metrics={"sharpe": 1.7, "valid": True})
    runs = log.runs()
    assert runs["r001"].metric("sharpe") == 0.9
    assert runs["r001"].metric("sharpe", "validation") == 0.2
    assert runs["r001"].validated and runs["r001"].validation_valid
    assert runs["r002"].metric("sharpe") == 0.5
    assert runs["r002"].metric("sharpe", "validation") == 1.7
    # Ranking, and everything the LLM reads, goes by dev alone.
    assert [r.run_id for r in ranked(runs, "sharpe")] == ["r001", "r002"]
    text = summarize(log, "sharpe")
    assert "Ranked by dev sharpe" in text
    assert "0.200" not in text and "1.700" not in text and "validation" not in text.lower()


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


def section(report: str, title: str) -> str:
    """The text of one '## ' section of the report."""
    return report.split(f"## {title}")[1].split("\n## ")[0]


def rows(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("| ")]


def test_report_contents(tmp_path):
    session = make_session(tmp_path)
    log = session.log
    add_run(log, "r001", 0.3, validation=0.5, baseline=True)
    add_run(log, "r002", 0.9, validation=0.7)
    add_run(log, "r003", None, status="failed", error="Look-ahead detected: ['x']")
    add_run(log, "r004", 7.0, valid=False)
    add_run(log, "r005", 9.0, data_tag="other")
    add_run(log, "r006", 0.6)  # scored on dev, never shortlisted
    log.append("note", text="momentum | works\nsecond line", run_id="r002", verdict="supported")
    log.append("blocked", tool="Read", reason="Access outside the sandbox is blocked: /etc/passwd")
    session.budget.use_run()
    session.budget.record_reported_cost(0.1234)

    report = build_report(session, {"stop_reason": "the agent finished", "final_text": "All done."})
    assert "- Universe: individual stocks only." in report

    # The shortlist: runs with a validation result, in dev order, then the baseline.
    shortlist = section(report, "Shortlist on validation")
    table = rows(shortlist)
    assert len(table) == 3  # header, r002, baseline
    assert table[1].startswith("| 1 | r002 |") and "| 0.900 | 0.700 |" in table[1]
    assert table[1].rstrip().endswith("| +0.200 |")
    assert table[2].startswith("| 3 | r001 (baseline) |") and "| 0.300 | 0.500 |" in table[2]
    assert "The pick is **r002**" in shortlist and "0.700, against 0.500" in shortlist
    assert "r006" not in shortlist

    # Everything, ranked on dev.
    dev_table = rows(section(report, "All configurations, ranked on dev by sharpe"))
    assert dev_table[1].startswith("| 1 | r002 |") and "+0.600" in dev_table[1]
    assert dev_table[2].startswith("| 2 | r006 |")
    assert dev_table[3].startswith("| 3 | r001 |") and "baseline" in dev_table[3]
    assert len(dev_table) == 4  # header + three ranked rows only
    assert "idea \\| r002" in dev_table[1]  # pipes cannot break the table
    assert "Best on dev: **r002** with sharpe 0.900, against 0.300" in report

    assert "## Flagged invalid by the referee" in report and "- r004" in report
    assert "## Failed or rejected runs" in report and "Look-ahead detected" in report
    assert "The guard refused 1 tool call(s)" in report
    assert "momentum \\| works second line" in report and "hypothesis supported" in report
    assert "$0.1234 of $1.00" in report and "1 of 5" in report
    assert "All done." in report
    assert "1 run(s) in the log used a different dataset" in report
    assert "r005" not in report
    assert "Demo run on synthetic prices" in report
    details = section(report, "Run details")
    assert "- Dev: " in details and "- Validation: " in details


def test_report_says_how_much_luck_could_explain(tmp_path):
    session = make_session(tmp_path)
    add_run(session.log, "r001", 0.3, validation=0.5, baseline=True)
    for number, dev in enumerate([0.9, 0.8, 0.7, 0.6, 0.5], start=2):
        add_run(session.log, f"r00{number}", dev, validation=0.4 if number <= 3 else None)
    trust = section(build_report(session), "How much to trust this")

    # Validation: 2 looks on 1000 days. SE = sqrt(252 / 1000) = 0.50; best of 2 = 0.56 SE.
    assert "2 configuration(s) have been scored there" in trust
    assert "(1000 trading days) has a standard error of about 0.50" in trust
    assert "luck alone lifts the best of 2 by about 0.28" in trust
    # Dev: 5 tries on 750 days. SE = sqrt(252 / 750) = 0.58; best of 5 = 1.16 SE.
    assert "5 configuration(s) were scored there" in trust
    assert "(750 trading days) a Sharpe has a standard error of about 0.58" in trust
    assert "about 0.67 above the typical one" in trust
    assert "Hindsight" in trust and "has not been touched" in trust


def test_report_when_nothing_reached_validation(tmp_path):
    session = make_session(tmp_path)
    add_run(session.log, "r001", 0.3, baseline=True)
    add_run(session.log, "r002", 0.1)
    report = build_report(session)
    assert "Nothing was scored on validation: no configuration beat the baseline on dev." in report
    assert "Validation: nothing has been scored there yet." in report
    assert "Nothing tried so far beats the 12-1 momentum baseline on dev." in report

    off = make_session(tmp_path / "off", shortlist=0)
    add_run(off.log, "r001", 0.3)
    assert "switched off (`--shortlist 0`)" in build_report(off)


def test_report_shows_a_run_the_referee_flagged_on_validation(tmp_path):
    session = make_session(tmp_path)
    add_run(session.log, "r001", 0.3, validation=0.5, baseline=True)
    add_run(session.log, "r002", 0.9)
    session.log.append(
        "eval",
        run_id="r002",
        split="validation",
        metrics={"sharpe": 9.0, "valid": False, "flags": ["too good | to be true"]},
    )
    shortlist = section(build_report(session), "Shortlist on validation")
    assert "flagged invalid" in shortlist and "too good \\| to be true" in shortlist
    assert "9.000" not in shortlist
    assert "was flagged invalid by the referee on validation" in shortlist


def test_report_says_when_the_dev_leader_has_no_validation_result(tmp_path):
    session = make_session(tmp_path)
    add_run(session.log, "r001", 0.3, validation=0.5, baseline=True)
    add_run(session.log, "r002", 0.9, validation=0.7)
    add_run(session.log, "r003", 1.2)  # found later, by a session that did not end normally
    add_run(session.log, "r004", 1.5, refit_error="ValueError: boom | bang")
    add_run(session.log, "r005", 0.6)  # behind the pick: not worth a line
    shortlist = section(build_report(session), "Shortlist on validation")
    assert "The pick is" not in shortlist
    assert "Of the configurations scored on validation, **r002** is the best on dev." in shortlist
    assert (
        "- r003: it has not been scored yet (`python -m agent.run --score-shortlist`" in shortlist
    )
    assert "- r004: its refit on all of train failed (ValueError: boom \\| bang)." in shortlist
    assert "r005" not in shortlist
    details = build_report(session).split("### r004")[1].split("###")[0]
    assert "Refit on all of train (for validation) failed" in details


def test_report_explains_why_nothing_reached_validation(tmp_path):
    # No baseline result, although the baseline is switched on.
    missing = make_session(tmp_path / "missing")
    add_run(missing.log, "r001", 0.9)
    text = section(build_report(missing), "Shortlist on validation")
    assert "Nothing was scored on validation: the baseline has no valid dev result" in text

    # Runs that qualify, not scored yet.
    waiting = make_session(tmp_path / "waiting")
    add_run(waiting.log, "r001", 0.3, baseline=True)
    add_run(waiting.log, "r002", 0.9)
    add_run(waiting.log, "r003", 0.8, refit_error="timed out")
    text = section(build_report(waiting), "Shortlist on validation")
    assert "No configuration has been scored on validation yet." in text
    assert "- r002: it has not been scored yet" in text
    assert "- r003: its refit on all of train failed (timed out)." in text

    # Nothing with a dev result at all.
    empty = make_session(tmp_path / "empty")
    add_run(empty.log, "r001", None)
    text = section(build_report(empty), "Shortlist on validation")
    assert "Nothing was scored on validation: no configuration has a valid dev result." in text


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
    assert "ranked on dev by ic" in report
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


def test_the_report_counts_looks_made_on_an_earlier_download(tmp_path):
    session = Session.create(make_config(tmp_path))
    tag = session.data_tag()
    add_run(session.log, "run_001", 0.4, baseline=True, data_tag=tag)
    add_run(session.log, "run_002", 0.6, data_tag=tag)
    assert "- Earlier data:" not in build_report(session)

    # Two runs from before a re-download: both scored on dev, one on validation.
    add_run(session.log, "run_003", 0.9, validation=0.7, data_tag="older")
    add_run(session.log, "run_004", 0.5, data_tag="older")
    report = build_report(session)
    line = next(text for text in report.splitlines() if text.startswith("- Earlier data:"))
    assert "2 other run(s)" in line
    assert "2 of them were scored on dev and 1 on validation" in line
    # They are counted, not ranked: the leaderboard is on the current data only.
    assert "run_003" not in report

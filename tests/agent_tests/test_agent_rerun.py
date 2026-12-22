"""An earlier configuration is trained again, unchanged, on other data."""

import pytest

from agent.config import AgentConfig
from agent.rerun import RerunError, read_source, rerun_events, strategy_name
from agent.research_log import ResearchLog, fingerprint
from agent.run import main
from agent.session import Session
from agent.training import TrainRequest, ensure_baseline, evaluate_run, train
from agent_tests.helpers import LOOKBACKS, TICKERS, add_run, make_config, write_strategy

# Other data than the earlier workspace has: more tickers and an earlier start.
NEW_TICKERS = [f"S{i:02d}" for i in range(16)]
NEW_START = "2014-01-01"
PARAMS = {"weights": {"m3": 1.0, "m9": 0.5}}
SMOOTH = 5.0


@pytest.fixture(scope="module")
def earlier(tmp_path_factory):
    """A workspace with a baseline and one evaluated run (r002), made as a session makes them."""
    config = make_config(tmp_path_factory.mktemp("earlier"))
    session = Session.create(config)
    ensure_baseline(session)
    request = TrainRequest(
        strategy_file=write_strategy(session, "lookbacks.py", LOOKBACKS),
        model="signal",
        params=PARAMS,
        smooth_halflife=SMOOTH,
        hypothesis="short momentum, smoothed",
    )
    outcome = train(session, request)
    assert outcome.ok, outcome.message
    evaluate_run(session, outcome.record.run_id)
    # The researcher goes on editing its file after the run.
    write_strategy(session, "lookbacks.py", LOOKBACKS + "\n# a later idea\n")
    return config


def arguments(earlier, workdir, *extra, tickers=NEW_TICKERS, start=NEW_START):
    return [
        "--rerun",
        str(earlier.workdir),
        "r002",
        "--workdir",
        str(workdir),
        "--demo",
        "--tickers",
        ",".join(tickers),
        "--start",
        start,
        "--quiet",
        "--no-audit",
        *extra,
    ]


def events(config, kind, **match):
    return [
        event
        for event in ResearchLog(config.log_path).events()
        if event["kind"] == kind and all(event.get(k) == v for k, v in match.items())
    ]


def test_a_rerun_trains_the_same_code_and_settings_and_scores_it_everywhere(earlier, tmp_path):
    before = earlier.log_path.read_bytes()
    there = ResearchLog(earlier.log_path).runs()["r002"]
    new = AgentConfig(goal="x", workdir=tmp_path / "new")

    assert main(arguments(earlier, new.workdir)) == 0

    runs = ResearchLog(new.log_path).runs()
    assert list(runs) == ["r001", "r002"] and runs["r001"].baseline
    again = runs["r002"]
    # The same configuration, on other data.
    assert (again.model, again.params, again.target, again.horizon, again.smooth_halflife) == (
        there.model,
        there.params,
        there.target,
        there.horizon,
        there.smooth_halflife,
    )
    assert again.params == PARAMS and again.smooth_halflife == SMOOTH
    assert again.data_tag != there.data_tag
    assert again.hypothesis.startswith(f"Rerun of r002 from {earlier.workdir}, unchanged.")
    # The code is the code that was run, not the file the researcher edited later.
    code = (new.runs_dir / "r002" / "strategy.py").read_text()
    assert code == LOOKBACKS == (earlier.runs_dir / "r002" / "strategy.py").read_text()
    assert (new.sandbox_dir / again.strategy_file).read_text() == LOOKBACKS
    assert again.strategy_file == "strategies/rerun_r002_lookbacks.py"

    # Both are scored on dev and on validation, whatever the rerun did on dev.
    assert again.valid and again.validation_valid
    assert runs["r001"].valid and runs["r001"].validation_valid
    assert [e["run_id"] for e in events(new, "eval", split="validation")] == ["r001", "r002"]

    # The pair is on record, with the earlier results beside it.
    (event,) = rerun_events(ResearchLog(new.log_path))
    assert event["run_id"] == "r002" and event["baseline"] == "r001"
    assert event["source_run"] == "r002" and event["source_workdir"] == str(earlier.workdir)
    assert event["source_data_tag"] == there.data_tag and event["source_matches_log"] is True
    assert event["source_dev"]["sharpe"] == there.metric("sharpe")
    assert event["source_validation"] is None  # it was never shortlisted there
    assert event["source_baseline_dev"]["sharpe"] is not None

    report = new.report_path.read_text()
    assert "- Goal: rerun of r002 from" in report
    assert "## Rerun of an earlier result" in report
    assert f"**r002** is r002 from `{earlier.workdir}`, trained again on this data" in report
    assert f"| r002, on the earlier data | {there.metric('sharpe'):.3f} | n/a |" in report
    assert f"| r002, on this data | {again.metric('sharpe'):.3f} | " in report
    assert "| the baseline here (r001) | " in report
    assert "| r002 (rerun of r002) |" in report and "The exception is r002: a rerun" in report
    assert report.index("## Rerun of an earlier result") < report.index("## Shortlist on")

    # The earlier workspace was only read.
    assert earlier.log_path.read_bytes() == before

    # Asked again, nothing is trained or scored a second time.
    assert main(arguments(earlier, new.workdir)) == 0
    assert list(ResearchLog(new.log_path).runs()) == ["r001", "r002"]
    assert len(events(new, "run")) == 2
    assert len(events(new, "eval", split="validation")) == 2
    assert len(rerun_events(ResearchLog(new.log_path))) == 1

    # The report can be rebuilt from the log, and still tells the rerun apart.
    assert main(["--workdir", str(new.workdir), "--report-only", "--quiet"]) == 0
    assert "## Rerun of an earlier result" in new.report_path.read_text()


def test_validation_stays_closed_when_scoring_it_is_switched_off(earlier, tmp_path):
    new = AgentConfig(goal="x", workdir=tmp_path / "new")
    assert main(arguments(earlier, new.workdir, "--shortlist", "0")) == 0
    runs = ResearchLog(new.log_path).runs()
    assert runs["r002"].valid and not runs["r002"].validated and not runs["r001"].validated
    assert "## Rerun of an earlier result" in new.report_path.read_text()


def test_a_rerun_on_the_same_data_is_refused(earlier, tmp_path, capsys):
    new = AgentConfig(goal="x", workdir=tmp_path / "new")
    code = main(arguments(earlier, new.workdir, tickers=TICKERS, start="2015-01-01"))
    assert code == 2 and "A rerun is for new data" in capsys.readouterr().err
    assert not new.log_path.exists() or not ResearchLog(new.log_path).runs()


def test_a_rerun_that_cannot_be_trained_says_so(earlier, tmp_path, capsys, monkeypatch):
    import agent.run as run_module
    from agent.training import TrainOutcome

    monkeypatch.setattr(
        run_module, "train_again", lambda session, source: TrainOutcome(False, "Run r002 failed")
    )
    new = AgentConfig(goal="x", workdir=tmp_path / "new")
    args = [a for a in arguments(earlier, new.workdir) if a != "--quiet"]
    assert main(args) == 1
    assert "Run r002 failed" in capsys.readouterr().out
    assert new.report_path.is_file() and not events(new, "eval", split="validation")


def test_the_command_refuses_what_does_not_go_with_a_rerun(earlier, tmp_path):
    with pytest.raises(SystemExit):
        main(arguments(earlier, tmp_path / "new", "--report-only"))
    with pytest.raises(SystemExit):
        main(["--rerun", str(earlier.workdir), "--workdir", str(tmp_path / "new")])  # no run id


# --- finding the earlier run: logs written by hand, no training ---
def rewrite(config, old, new):
    """Change a field that ``add_run`` fills in by itself."""
    text = config.log_path.read_text()
    assert old in text
    config.log_path.write_text(text.replace(old, new))


def source_workspace(tmp_path, code="def build_features(prices):\n    return prices[['close']]\n"):
    config = make_config(tmp_path / "there")
    config.ensure_dirs()
    log = ResearchLog(config.log_path)
    add_run(log, "r001", 0.1, baseline=True, model="signal", params={})
    add_run(log, "r002", 0.9, validation=0.4)
    add_run(log, "r003", status="failed", error="boom")
    mark = fingerprint(code, "ridge", {"alpha": 1.0}, "xs_demean", 21, 0.0, "d1")
    rewrite(config, '"fingerprint": "r002"', f'"fingerprint": "{mark}"')
    for run_id in ("r001", "r002", "r003"):
        (config.runs_dir / run_id).mkdir(parents=True)
    (config.runs_dir / "r002" / "strategy.py").write_text(code)
    (config.sandbox_dir / "strategies" / "r002.py").write_text(code)
    return config, code


def test_the_earlier_run_is_read_with_its_code_and_its_baseline(tmp_path):
    config, code = source_workspace(tmp_path)
    source = read_source(config.workdir, "r002")
    assert source.code == code and source.matches_log
    assert source.record.metric("sharpe") == 0.9
    assert source.record.metric("sharpe", "validation") == 0.4
    assert source.baseline.run_id == "r001"
    assert strategy_name(source) == "strategies/rerun_r002_r002.py"


def test_code_that_no_longer_matches_the_log_is_used_and_flagged(tmp_path):
    config, code = source_workspace(tmp_path)
    (config.runs_dir / "r002" / "strategy.py").write_text(code + "# touched\n")
    source = read_source(config.workdir, "r002")
    assert source.code.endswith("# touched\n") and not source.matches_log


def test_the_sandbox_file_stands_in_only_when_it_is_provably_the_code_that_ran(tmp_path):
    config, code = source_workspace(tmp_path)
    (config.runs_dir / "r002" / "strategy.py").unlink()
    assert read_source(config.workdir, "r002").code == code

    (config.sandbox_dir / "strategies" / "r002.py").write_text(code + "# edited later\n")
    with pytest.raises(RerunError, match="has been changed since the run"):
        read_source(config.workdir, "r002")
    (config.sandbox_dir / "strategies" / "r002.py").unlink()
    with pytest.raises(RerunError, match="was not kept"):
        read_source(config.workdir, "r002")


def test_a_signal_run_logged_before_labels_left_its_fingerprint_still_matches(tmp_path):
    config = make_config(tmp_path / "there")
    config.ensure_dirs()
    code = "def build_features(prices):\n    return prices[['close']]\n"
    old_style = fingerprint(code, "signal", {}, "xs_demean", 21, 42.0, "d1")
    log = ResearchLog(config.log_path)
    add_run(log, "r014", 1.0, model="signal", params={})
    rewrite(config, '"fingerprint": "r014"', f'"fingerprint": "{old_style}"')
    rewrite(config, '"smooth_halflife": 0.0', '"smooth_halflife": 42.0')
    (config.runs_dir / "r014").mkdir(parents=True)
    (config.runs_dir / "r014" / "strategy.py").write_text(code)
    source = read_source(config.workdir, "r014")
    assert source.matches_log and source.record.smooth_halflife == 42.0


def test_what_cannot_be_repeated_is_explained(tmp_path):
    config, _ = source_workspace(tmp_path)
    with pytest.raises(RerunError, match="is not a workspace with a research log"):
        read_source(tmp_path / "nowhere", "r002")
    with pytest.raises(RerunError, match=r"has no run 'r9'. Its trained runs: r002"):
        read_source(config.workdir, "r9")
    with pytest.raises(RerunError, match="is the 12-1 momentum baseline"):
        read_source(config.workdir, "r001")
    with pytest.raises(RerunError, match="failed in training there"):
        read_source(config.workdir, "r003")

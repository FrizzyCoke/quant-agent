"""The library keeps what was tried across workspaces and data, and never a validation result."""

import dataclasses
import json
import re
import shutil
from pathlib import Path

import anyio
import pytest

from agent import library
from agent.audit import build_case
from agent.config import AgentConfig
from agent.library import (
    Library,
    attach,
    build_snapshot,
    earlier_search,
    file_workspace,
    read_memory,
    workspace_id,
)
from agent.prompts import kickoff_prompt, system_prompt
from agent.recall import MARK, prepare_sandbox
from agent.report import build_report
from agent.research_log import ResearchLog
from agent.run import config_from, data_settings, main, parse_args
from agent.session import Session
from agent.shortlist import score_shortlist
from agent.tools import ResearchTools
from agent.training import TrainRequest, ensure_baseline, evaluate_run, train
from agent_tests.helpers import LOOKBACKS, add_audit, add_run, make_config, write_strategy

REPO = Path(__file__).resolve().parents[2]
# Other data than the earlier workspace has: more tickers and an earlier start.
NEW_TICKERS = [f"S{i:02d}" for i in range(16)]
NEW_START = "2014-01-01"
BROKEN = """
def build_features(prices):
    raise ValueError("no such column: vwap")
"""
# What the researcher wrote there. A session that starts from scratch must see none of it.
LONG, SHORT, BLEND = (
    "two-year momentum is steadier than one",
    "three-month momentum reacts faster",
    "a blend of the long lookbacks",
)
NOTE = "Long lookbacks beat the baseline on dev; the short one loses to costs."
# What the auditor wrote there, with validation in view.
AUDITOR_WORDS = "the edge faded on validation"


def started(config) -> Session:
    """A session that has logged its start, as every session and rerun does."""
    session = Session.create(config)
    session.log.append(
        "session",
        event="start",
        goal=config.goal,
        data=data_settings(config),
        dataset=library.describe_dataset(session),
        recall=config.recall,
    )
    return session


def train_one(session, weights, hypothesis, name="lookbacks.py", source=LOOKBACKS):
    request = TrainRequest(
        strategy_file=write_strategy(session, name, source),
        model="signal",
        params={"weights": weights},
        hypothesis=hypothesis,
    )
    outcome = train(session, request)
    if outcome.ok:
        evaluate_run(session, outcome.record.run_id)
    return outcome


@pytest.fixture(scope="module")
def earlier(tmp_path_factory):
    """A workspace as a finished session leaves it.

    A baseline (r001), three scored configurations (r002 to r004), one that
    failed (r005), a note, a shortlist scored on validation and an audit.
    """
    root = tmp_path_factory.mktemp("earlier")
    config = make_config(root, workdir=root / "real1", max_runs=8)
    session = started(config)
    ensure_baseline(session)
    assert train_one(session, {"m24": 1.0}, LONG).ok
    assert train_one(session, {"m3": 1.0}, SHORT).ok
    assert train_one(session, {"m18": 1.0, "m24": 0.5}, BLEND).ok
    assert not train_one(session, {"x": 1.0}, "a price the data lacks", "broken.py", BROKEN).ok
    session.log.append("note", text=NOTE, run_id="r002", verdict="supported")
    scored = score_shortlist(session)
    assert scored["shortlist"] == ["r002", "r004"] and not scored["errors"]
    add_audit(session.log, "r002", snooping="concern", summary=AUDITOR_WORDS)
    return config


def validation_figures(config) -> set[str]:
    """Every validation number in a workspace's log that is not a dev number too, as JSON text."""
    runs = ResearchLog(config.log_path).runs().values()

    def floats(metrics):
        """The numbers of a result, those of each of its periods included."""
        found = {json.dumps(v) for v in (metrics or {}).values() if isinstance(v, float)}
        for period in (metrics or {}).get("periods") or []:
            found |= {json.dumps(v) for v in period.values() if isinstance(v, float)}
        return found

    on_dev = set().union(*(floats(r.metrics) for r in runs))
    on_validation = set().union(*(floats(r.validation) for r in runs))
    assert len(on_validation - on_dev) > 10  # the workspace does have validation results
    return on_validation - on_dev


def elsewhere(tmp_path, earlier, name="new1", **overrides) -> Session:
    """A session in another workspace, on other data, with ``earlier`` on file in its library."""
    values = dict(workdir=tmp_path / name, tickers=NEW_TICKERS, start=NEW_START)
    config = make_config(tmp_path, **{**values, **overrides})
    file_workspace(AgentConfig(goal="x", workdir=earlier.workdir, memory_dir=config.memory_dir))
    session = started(config)
    attach(session)
    return session


def tree(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


# --- what is kept ------------------------------------------------------------------------


def test_a_filed_workspace_holds_dev_results_and_nothing_of_validation(earlier, tmp_path):
    config = AgentConfig(goal="x", workdir=earlier.workdir, memory_dir=tmp_path / "library")
    before = tree(earlier.workdir)
    snapshot = file_workspace(config)
    # The workspace was only read: not a byte changed and no file was added.
    assert tree(earlier.workdir) == before

    (file,) = (tmp_path / "library" / "workspaces").glob("*.json")
    text = file.read_text()
    there = ResearchLog(earlier.log_path).runs()
    assert json.dumps(there["r002"].metrics["sharpe"]) in text  # dev results are there
    for figure in validation_figures(earlier):
        assert figure not in text
    assert AUDITOR_WORDS not in text and "shortlist" not in text
    for run in snapshot["runs"]:
        assert not {"validation", "audit", "train"} & set(run)
    # The one thing kept about validation: how many configurations were scored there.
    tag = there["r002"].data_tag
    assert snapshot["validation_looks"] == {tag: 2}

    by_id = {run["run_id"]: run for run in snapshot["runs"]}
    assert list(by_id) == ["r001", "r002", "r003", "r004", "r005"]
    kept = by_id["r002"]
    assert kept["hypothesis"] == LONG and kept["code"] == LOOKBACKS
    assert kept["params"] == {"weights": {"m24": 1.0}} and kept["features"][0] == "m3"
    assert kept["dev"]["sharpe"] == there["r002"].metrics["sharpe"]
    assert kept["dev_test"]["tstat"] is not None  # the paired test against the baseline, on dev
    assert by_id["r001"]["baseline"] and by_id["r001"]["dev_test"] is None
    assert by_id["r005"]["status"] == "failed" and "no such column: vwap" in by_id["r005"]["error"]
    assert by_id["r005"]["dev"] is None
    assert [note["text"] for note in snapshot["notes"]] == [NOTE]
    # Generated code and results stay out of git, like a workspace.
    assert (tmp_path / "library" / ".gitignore").read_text() == "*\n"


def test_a_workspace_is_one_entry_however_often_and_from_wherever_it_is_filed(earlier, tmp_path):
    config = AgentConfig(goal="x", workdir=earlier.workdir, memory_dir=tmp_path / "library")
    first = file_workspace(config)
    file_workspace(config)
    moved = tmp_path / "renamed"
    shutil.copytree(earlier.workdir, moved)
    again = file_workspace(AgentConfig(goal="x", workdir=moved, memory_dir=tmp_path / "library"))
    assert again["id"] == first["id"]
    (held,) = Library(tmp_path / "library").read()
    assert held["label"] == "renamed" and len(held["runs"]) == 5

    # An empty workspace has nothing to file, and nothing is created for it.
    empty = AgentConfig(goal="x", workdir=tmp_path / "empty", memory_dir=tmp_path / "other")
    assert file_workspace(empty) is None and not (tmp_path / "other").exists()
    assert workspace_id([]) is None


def test_a_log_from_before_the_library_is_placed_by_what_its_session_recorded(tmp_path):
    config = make_config(tmp_path, workdir=tmp_path / "old")
    log = ResearchLog(config.log_path, session="s1")
    # What a session start looked like before it described its data.
    log.append("session", event="start", goal="g", data={"universe": "stocks", "demo": True})
    add_run(log, "r001", 0.1, baseline=True, train={"n_train_rows": 4000, "n_train_days": 100})
    add_run(log, "r002", 0.9, validation=0.2)
    # A run whose session recorded nothing cannot be placed.
    add_run(ResearchLog(config.log_path, session="s0"), "r003", 0.5, data_tag="unknown")
    log.append("note", text="worth another look", run_id="r002", verdict="supported")

    snapshot = file_workspace(config, note="40 of today's large stocks. ")
    (dataset,) = snapshot["datasets"].values()
    assert dataset["universe"] == "stocks" and dataset["demo"] is True and not dataset["exact"]
    assert dataset["note"] == "40 of today's large stocks." and dataset["about_per_day"] == 40
    # The period boundaries are taken to be the ones in force when such logs
    # were written: one fit and one dev window.
    assert dataset["splits"] == library.SPLITS_BEFORE_PERIODS
    assert library.how_scored(dataset["splits"], Session.create(config).splits) == "earlier way"
    assert [run["run_id"] for run in snapshot["runs"]] == ["r001", "r002"]
    assert snapshot["unplaced"] == 1 and snapshot["validation_looks"] == {"d1": 1}
    assert len(snapshot["notes"]) == 1
    line = library.dataset_line(dataset)
    assert line == (
        "simulated demo prices, stocks; long-short book; about 40 tickers a day; "
        "40 of today's large stocks; "
        "scored the earlier way: one model, fitted on 2010-01-01 to 2016-11-26 and scored on "
        "2017-01-01 to 2019-11-26 only, never fitted again"
    )

    # Filed again without the note, what the person said about the data stays.
    file_workspace(config)
    (held,) = Library(config.memory_dir).read()
    assert held["datasets"]["d1"]["note"] == "40 of today's large stocks."


def test_a_session_records_its_data_for_the_library(tmp_path):
    config = make_config(tmp_path)
    session = Session.create(config)
    described = library.describe_dataset(session)
    assert described["tag"] == session.data_tag() and described["universe"] == "stocks"
    assert described["demo"] is True and described["tickers"] == 12 and described["list"] == ""
    assert described["splits"] == session.splits.describe()
    assert described["first"] >= "2015-01-01" and described["last"] < session.splits.test_start
    # Strategy code may not read the library any more than the rest of the harness's state.
    assert config.memory_dir in session.protected_dirs()


# --- what bears on a session ---------------------------------------------------------------


def test_earlier_tries_are_counted_and_a_repeat_counts_once(earlier, tmp_path):
    session = elsewhere(tmp_path, earlier)
    memory = session.memory
    assert [p.run_id for p in memory.scored()] == ["r002", "r003", "r004"]
    assert all(p.label == "real1" and not p.same_data and not p.own for p in memory.past)
    assert memory.looks == [("real1", False, 2)] and memory.withheld == 0
    assert memory.verdicts() == {(memory.past[0].workspace, "r002"): "supported"}

    search = earlier_search(session)
    assert (search.here, search.earlier, search.total) == (0, 3, 3)
    assert not search.shown and not search.repeated and not search.builds_on_it

    ensure_baseline(session)
    # The same code and settings as r002 there, on this data: one idea, counted once.
    assert train_one(session, {"m24": 1.0}, "again, on other data").ok
    search = earlier_search(session)
    assert (search.here, search.earlier, search.total) == (1, 2, 3)
    # Arrived at without being shown it: one idea, but not a result that builds on the other.
    assert search.repeated == ["r002"] and not search.reruns and not search.builds_on_it
    # A setting written as 1 where it was 1.0 is the same setting (JSON makes either).
    record = session.log.runs()["r002"]
    as_json = dataclasses.replace(record, params={"weights": {"m24": 1}})
    assert library.idea_key(as_json, LOOKBACKS) == library.idea_key(record, LOOKBACKS)
    assert library.idea_key(record, LOOKBACKS + "# changed\n") != library.idea_key(
        record, LOOKBACKS
    )
    # Something new adds a try.
    assert train_one(session, {"m9": 1.0}, "nine months").ok
    search = earlier_search(session)
    assert (search.here, search.earlier, search.total) == (2, 2, 4)
    # The yardstick is the one the report uses, for the whole count.
    days = int(session.log.runs()["r002"].metric("n_days"))
    assert search.allowance == pytest.approx(library.luck_allowance(4, days))

    # Without a library there is nothing to count.
    session.memory = None
    assert earlier_search(session) is None


def test_only_comparable_research_bears_on_a_session(earlier, tmp_path):
    session = elsewhere(tmp_path, earlier)
    assert len(session.memory.past) == 5
    files = session.config.memory_dir.glob("workspaces/*.json")
    (file,) = (f for f in files if json.loads(f.read_text())["label"] == "real1")
    original = file.read_text()

    def with_dataset(**changes):
        snapshot = json.loads(original)
        for dataset in snapshot["datasets"].values():
            dataset.update(changes)
        file.write_text(json.dumps(snapshot))
        return read_memory(session)

    # Real prices and simulated ones, stocks and ETFs, never count for each other.
    for changes in ({"demo": False}, {"universe": "etfs"}):
        memory = with_dataset(**changes)
        assert not memory.past and not memory.notes and not memory.looks
        assert memory.withheld == 5
    # Other period boundaries: that dev period could be this session's validation.
    session.memory = with_dataset(splits=session.splits.describe().replace("2019", "2021"))
    assert not session.memory.past and session.memory.withheld == 5
    assert earlier_search(session).earlier == 0
    # A file that is not a workspace on file is skipped, not fatal.
    file.write_text("{ not json")
    assert read_memory(session).past == []


def test_results_scored_before_dev_was_walked_in_periods_count_as_tries(earlier, tmp_path):
    """Research filed when dev was one window (2017 to 2019) and the model was
    fitted once. Those years are part of dev now, so each result was a look at
    them: it is counted, marked wherever it is shown, and never ranked with
    results scored the way they are now."""
    session = elsewhere(tmp_path, earlier, recall=True)
    files = session.config.memory_dir.glob("workspaces/*.json")
    (file,) = (f for f in files if json.loads(f.read_text())["label"] == "real1")
    original = file.read_text()

    def with_splits(text):
        snapshot = json.loads(original)
        for dataset in snapshot["datasets"].values():
            dataset["splits"] = text
            dataset.pop("dev_periods", None)
        file.write_text(json.dumps(snapshot))
        return read_memory(session)

    old = library.SPLITS_BEFORE_PERIODS
    splits = session.splits
    assert library.how_scored(splits.describe(), splits) == "same"
    assert library.how_scored(old, splits) == "earlier way"
    # Only when its dev window lies inside today's train period and validation
    # and test are where they are now. Anything else could have looked at
    # days this session keeps for validation.
    for other in (
        old.replace("dev 2017-01-01 to 2019-11-26", "dev 2017-01-01 to 2021-11-26"),
        old.replace("validation 2020-01-01", "validation 2019-01-01"),
        old.replace("test from 2024-01-01", "test from 2025-01-01"),
        old.replace("fit 2010-01-01 to 2016-11-26, dev 2017-01-01", "fit x to y, dev 2007-01-01"),
        "no description at all",
        None,
    ):
        assert library.how_scored(other, splits) is None
        memory = with_splits(other)
        assert not memory.past and memory.withheld == 5

    session.memory = with_splits(old)
    memory = session.memory
    assert len(memory.past) == 5 and all(p.earlier_way for p in memory.past)
    assert [p.run_id for p in memory.scored_the_earlier_way()] == ["r002", "r003", "r004"]
    # The validation looks made there are still looks at this validation period.
    assert memory.looks == [("real1", False, 2)]
    search = earlier_search(session)
    assert (search.here, search.earlier, search.earlier_way, search.total) == (0, 3, 3, 3)

    # The researcher who is shown them is told what the numbers are.
    seen = shown_to_the_researcher(session)
    how = (
        "scored the earlier way: one model, fitted on 2010-01-01 to 2016-11-26 and scored on "
        "2017-01-01 to 2019-11-26 only, never fitted again"
    )
    tried = (session.config.sandbox_dir / "memory" / "tried.md").read_text()
    assert f"These runs were {how}." in tried and "cannot be set against yours" in tried
    kickoff = kickoff_prompt(session)
    assert "- real1 r002 (other data, scored the earlier way): signal" in kickoff
    assert f"3 of these runs were {how}." in kickoff
    assert "marked as scored the earlier way" in system_prompt(session)
    # They are tries all the same, and its luck line counts them.
    assert "and 3 more in the earlier research this work builds on" in seen

    # The same code and settings again, scored the way it is now: one idea, counted once,
    # and no longer one that was only ever scored the earlier way.
    assert train_one(session, {"m24": 1.0}, "again").ok
    search = earlier_search(session)
    assert (search.here, search.earlier, search.earlier_way, search.total) == (2, 2, 2, 4)

    report = build_report(session)
    assert f"3 of the earlier runs were {how}." in report
    assert "do not set them against a result here" in report
    case = build_case(session, session.log.runs()["r003"]).text
    assert "2 of the earlier ones were scored another way" in case
    assert "are counted, but their dev results are not comparable" in case


def test_validation_looks_from_before_the_periods_still_count_on_the_same_prices(earlier, tmp_path):
    """The same price cache has another data tag since the boundaries changed. Looks at
    validation made on it before are still looks at this session's validation."""
    session = elsewhere(tmp_path, earlier, tickers=earlier.tickers, start=earlier.start)
    files = session.config.memory_dir.glob("workspaces/*.json")
    (file,) = (f for f in files if json.loads(f.read_text())["label"] == "real1")
    snapshot = json.loads(file.read_text())
    for dataset in snapshot["datasets"].values():
        dataset["splits"] = library.SPLITS_BEFORE_PERIODS
    # As a workspace filed before the change has it: under a tag of its own.
    (old_tag,) = snapshot["datasets"]
    snapshot["datasets"] = {"before": {**snapshot["datasets"][old_tag], "tag": "before"}}
    snapshot["runs"] = [{**run, "data_tag": "before"} for run in snapshot["runs"]]
    snapshot["validation_looks"] = {"before": 2}
    file.write_text(json.dumps(snapshot))

    session.memory = read_memory(session)
    assert session.memory.looks == [("real1", True, 2)]
    assert all(p.same_data and p.earlier_way for p in session.memory.past)
    ensure_baseline(session)
    assert train_one(session, {"m9": 1.0}, "nine months").ok
    report = build_report(session)
    assert "real1: 3 on this data" in report
    assert "2 of those validation scores were made on these same prices" in report

    # Other prices (more tickers, another start) are other data, as before.
    other = elsewhere(tmp_path, earlier, name="new2")
    other.memory = read_memory(other)
    assert other.memory.looks == [("real1", False, 2)]
    assert not any(p.same_data for p in other.memory.past)
    # And a dataset nobody described is never taken for this one.
    described = dict(snapshot["datasets"]["before"])
    assert library.same_prices(described, library.describe_dataset(session))
    assert not library.same_prices({**described, "exact": False}, library.describe_dataset(session))
    assert not library.same_prices(
        {**described, "first": "2001-01-01"}, library.describe_dataset(session)
    )


def test_a_filed_dev_result_keeps_its_periods_and_only_the_fields_named(tmp_path):
    session = started(make_config(tmp_path, start="2010-01-01"))
    ensure_baseline(session)
    assert train_one(session, {"m24": 1.0}, LONG).ok
    assert score_shortlist(session)["shortlist"] == ["r002"]
    record = session.log.runs()["r002"]
    assert len(record.metrics["periods"]) == 3 and len(record.validation["periods"]) == 2

    snapshot = file_workspace(session.config)
    (dataset,) = snapshot["datasets"].values()
    assert dataset["splits"] == session.splits.describe()
    assert dataset["dev_periods"] == [[p.start, p.end] for p in session.dev_periods()]
    kept = {run["run_id"]: run for run in snapshot["runs"]}["r002"]["dev"]["periods"]
    assert [p["start"] for p in kept] == [p["start"] for p in record.metrics["periods"]]
    assert all(set(p) <= set(library.PERIOD_FIELDS) for p in kept)
    assert kept[0]["sharpe"] == record.metrics["periods"][0]["sharpe"]
    # Not one number of validation, whole or by period.
    filed = json.dumps(snapshot)
    figures = validation_figures(session.config)
    assert len(figures) > 15 and not [figure for figure in figures if figure in filed]


def test_a_workspace_counts_its_own_runs_on_earlier_data(tmp_path):
    first = started(make_config(tmp_path))
    ensure_baseline(first)
    assert train_one(first, {"m24": 1.0}, LONG).ok
    # The same workspace, later, on other data. Nobody filed anything by hand.
    later = Session.create(make_config(tmp_path, tickers=NEW_TICKERS, start=NEW_START))
    memory = attach(later)
    assert [(p.run_id, p.own, p.same_data) for p in memory.scored()] == [("r002", True, False)]
    assert memory.own_run_ids() == {"r001", "r002"}
    ensure_baseline(later)
    assert train_one(later, {"m9": 1.0}, "nine months").ok
    # Runs on the session's own data are in its log, and are not counted twice.
    assert [p.run_id for p in attach(later).scored()] == ["r002"]
    search = earlier_search(later)
    assert (search.here, search.earlier) == (1, 1)

    report = build_report(later)
    assert "- Earlier research: the library holds 1 run(s) scored on dev" in report
    assert "ws: 1 on other data" in report
    # The older note about this workspace's earlier data would count the same runs again.
    assert "- Earlier data:" not in report


def test_validation_looks_on_the_same_data_elsewhere_are_reported(earlier, tmp_path):
    # Another workspace on the very data of the earlier one.
    session = elsewhere(tmp_path, earlier, tickers=earlier.tickers, start=earlier.start)
    assert all(p.same_data for p in session.memory.past)
    assert session.memory.looks == [("real1", True, 2)]
    ensure_baseline(session)
    assert train_one(session, {"m9": 1.0}, "nine months").ok
    report = build_report(session)
    assert "real1: 3 on this data" in report and "2 of them scored on validation too" in report
    assert (
        "2 of those validation scores were made on these same prices (in another workspace, "
        "or with another kind of book or cost rule): add them to the validation count above."
        in report
    )


# --- from scratch unless asked ----------------------------------------------------------------


def shown_to_the_researcher(session) -> str:
    """Everything a session puts in front of the researcher before and after a first run."""
    prepare_sandbox(session)
    ensure_baseline(session)
    outcome = train_one(session, {"m9": 1.0}, "nine months")
    assert outcome.ok
    tools = ResearchTools(session)
    said = [
        anyio.run(tools.evaluate, {"run_id": outcome.record.run_id}),
        anyio.run(tools.read_research_log, {}),
        anyio.run(tools.load_data, {}),
    ]
    files = [p.read_text() for p in session.config.sandbox_dir.rglob("*") if p.is_file()]
    texts = [system_prompt(session), kickoff_prompt(session), *files]
    return "\n".join(texts + [result["content"][0]["text"] for result in said])


def test_by_default_the_researcher_starts_from_scratch(earlier, tmp_path):
    session = elsewhere(tmp_path, earlier)
    assert not session.config.recall and not session.config.references
    assert earlier_search(session).earlier == 3  # on file, and counted for the human
    seen = shown_to_the_researcher(session)
    for words in (LONG, SHORT, BLEND, NOTE, "real1", "Earlier research", "earlier research"):
        assert words not in seen
    assert "Reading list" not in seen and "references/" not in seen
    assert not (session.config.sandbox_dir / "memory").exists()
    assert not (session.config.sandbox_dir / "references").exists()
    # Its own tries are all it is told to allow for.
    assert "2 configurations have now been scored on the same dev data;" in seen

    # The human's report counts them all the same, and says the researcher was not shown them.
    report = build_report(session)
    assert "Earlier research there is counted in this report. It was not shown to the" in report
    assert "The researcher was not shown any of it" in report
    assert "Counting each configuration once, 4 have been scored on dev over these years" in report
    # Its own search stands on its own, so the dev figures need no pointer to the longer one.
    assert "see Earlier research below" not in report


def test_recall_shows_earlier_research_and_never_a_validation_result(earlier, tmp_path):
    session = elsewhere(tmp_path, earlier, recall=True)
    seen = shown_to_the_researcher(session)
    for words in (LONG, SHORT, BLEND, NOTE, "# Earlier research", "no such column: vwap"):
        assert words in seen
    for figure in validation_figures(earlier):
        assert figure not in seen
    assert AUDITOR_WORDS not in seen

    folder = session.config.sandbox_dir / "memory"
    tried = (folder / "tried.md").read_text()
    there = ResearchLog(earlier.log_path).runs()
    assert "## real1: other data than this session's" in tried
    assert "a fixed list of 12 tickers" in tried
    assert f"| r002 | {there['r002'].metric('sharpe'):.3f} |" in tried
    assert "| supported | memory/strategies/real1_r002.py |" in tried
    assert tried.index("| r002 |") < tried.index("| r004 |") < tried.index("| r003 |")  # by dev
    assert "- r005 failed or was rejected" in tried
    assert f"[real1 r002, hypothesis supported]: {NOTE}" in (folder / "notes.md").read_text()
    # The code of each configuration as it ran, ready to be trained again; no baseline.
    assert (folder / MARK).is_file()
    assert sorted(p.name for p in (folder / "strategies").iterdir()) == [
        "real1_r002.py",
        "real1_r003.py",
        "real1_r004.py",
        "real1_r005.py",
    ]
    assert (folder / "strategies" / "real1_r002.py").read_text() == LOOKBACKS

    kickoff = kickoff_prompt(session)
    assert "3 run(s) were scored on dev over these same years in earlier research" in kickoff
    assert "real1: 3 on other data" in kickoff and "- real1 r002 (other data): signal" in kickoff
    # Those tries are its own now, and the luck figure says so.
    assert (
        "2 configurations have now been scored on the same dev data, and 3 more in the earlier "
        "research this work builds on" in seen
    )
    search = earlier_search(session)
    assert search.shown and search.builds_on_it and search.total == 4

    # Taking one of them up again is a run like any other, and is recognised as a repeat.
    request = TrainRequest(
        strategy_file="memory/strategies/real1_r002.py",
        model="signal",
        params={"weights": {"m24": 1.0}},
        hypothesis="repeat of real1 r002",
    )
    outcome = train(session, request)
    assert outcome.ok, outcome.message
    evaluate_run(session, outcome.record.run_id)
    assert earlier_search(session).repeated == [outcome.record.run_id]

    report = build_report(session)
    assert "It was shown to the researcher (`--recall`)." in report
    assert "see Earlier research below" in report

    # A later command in this workspace that does not ask for recall clears the folder away,
    # and still knows what this workspace's results were built on.
    later = Session.create(dataclasses.replace(session.config, recall=False))
    attach(later)
    prepare_sandbox(later)
    assert not folder.exists()
    assert earlier_search(later).shown


def switched_on(session) -> list[str]:
    """What prepare_sandbox wrote because a switch asked for it (every session gets examples/)."""
    return [line for line in prepare_sandbox(session) if not line.startswith("examples/")]


def test_the_reading_list_is_given_only_when_asked_for(earlier, tmp_path):
    session = elsewhere(tmp_path, earlier, references=True)
    assert switched_on(session) == ["references/ (ideas.md)"]
    assert (session.config.sandbox_dir / "references" / MARK).is_file()
    copied = session.config.sandbox_dir / "references" / "ideas.md"
    assert copied.read_text() == (REPO / "agent" / "references" / "ideas.md").read_text()
    prompt = system_prompt(session)
    assert "# Reading list" in prompt and "# Earlier research" not in prompt
    assert "- Reading list: given to the researcher (`--references`)." in build_report(session)

    off = Session.create(dataclasses.replace(session.config, references=False))
    assert switched_on(off) == [] and not copied.exists()
    assert "Reading list" not in system_prompt(off)

    # A folder of that name that the researcher made itself is never deleted: it is left
    # alone while the switch is off, and moved aside when the harness needs the name.
    own = session.config.sandbox_dir / "references"
    own.mkdir()
    (own / "mine.md").write_text("my own notes")
    assert switched_on(off) == [] and (own / "mine.md").is_file()
    assert switched_on(session) == ["references/ (ideas.md)"]
    assert copied.is_file() and not (own / "mine.md").exists()
    assert (session.config.sandbox_dir / "references_own" / "mine.md").read_text() == "my own notes"


def test_the_reading_list_keeps_hindsight_apart(session):
    """Part 1 was published before the last dev period began; anything later is in part 2.

    Dev reaches back to 2011, so part 1 says that its papers from 2011 on are
    tested fairly only by the dev periods after they were published.
    """
    text = (REPO / "agent" / "references" / "ideas.md").read_text()
    before, after = text.split("## Part 2")
    intro, table = before.split("## Part 1")[1].split("| Idea |")
    last_period = int(session.splits.dev_periods[-1].start[:4])
    assert last_period == 2017 and "before 2017" in intro and "per-period results" in intro
    assert str(int(session.splits.dev_start[:4])) in intro
    years = [int(year) for year in re.findall(r"\b(?:19|20)\d\d\b", table)]
    assert len(years) > 20 and max(years) < last_period
    assert min(int(year) for year in re.findall(r"\b(?:19|20)\d\d\b", after)) >= last_period
    # It names mechanisms, never what happened in the periods the researcher is scored on.
    for word in ("crash of", "pandemic", "covid", "2020", "2021", "2022 bear"):
        assert word not in before.lower()


# --- the report and the auditor ------------------------------------------------------------------


def test_a_rerun_is_counted_with_the_search_it_was_chosen_from(earlier, tmp_path):
    """The case this was built for: the best of several tries, repeated on new data."""
    new = tmp_path / "sharadar1"
    arguments = ["--rerun", str(earlier.workdir), "r002", "--workdir", str(new), "--demo"]
    arguments += ["--tickers", ",".join(NEW_TICKERS), "--start", NEW_START, "--quiet", "--no-audit"]
    before = tree(earlier.workdir)
    assert main(arguments) == 0
    assert tree(earlier.workdir) == before  # the earlier workspace was only read

    # Both workspaces are on file, in the default library, without anyone adding them.
    held = {s["label"]: s for s in Library(tmp_path / "library").read()}
    assert set(held) == {"real1", "sharadar1"}
    assert [r["run_id"] for r in held["sharadar1"]["runs"]] == ["r001", "r002"]
    assert list(held["sharadar1"]["validation_looks"].values()) == [1]

    report = (new / "report.md").read_text()
    assert "- Library:" in report and "It was not shown to the researcher." in report
    assert (
        "- Earlier research: the library holds 3 run(s) scored on dev over these same years in "
        "other workspaces or on other data (real1: 3 on other data), 2 of them scored on "
        "validation too." in report
    )
    assert "r002 here repeat(s) a configuration from that research" in report
    assert "Counting each configuration once, 3 have been scored on dev over these years" in report
    assert "The one try, r002, leads the baseline by" in report
    assert "These figures count the tries in the tables of this report only" in report

    # The auditor's case file says the same, as arithmetic.
    # (The rerun took the long-short book from the workspace the run comes from.)
    config = config_from(parse_args([*arguments, "--book", "long_short"]))
    session = Session.create(config)
    attach(session)
    case = build_case(session, session.log.runs()["r002"])
    assert case.search.tries == 1 and case.search.earlier.total == 3
    assert case.search.earlier.reruns == ["r002"] and case.search.earlier.builds_on_it
    assert (
        "- Earlier research: 2 other configuration(s) were scored on dev over these same years "
        "before" in case.text
    )
    assert "repeated here unchanged" in case.text and "that is 3 tries" in case.text
    # None of the earlier researcher's words, and none of its results, reach the auditor.
    for words in (LONG, SHORT, BLEND, NOTE):
        assert words not in case.text

    # Reporting again counts nothing twice.
    assert main(["--workdir", str(new), "--report-only", "--quiet"]) == 0
    assert "Counting each configuration once, 3 have been scored" in (new / "report.md").read_text()


def test_the_auditor_is_told_when_earlier_tries_do_not_bear_on_a_run(earlier, tmp_path):
    session = elsewhere(tmp_path, earlier)
    ensure_baseline(session)
    assert train_one(session, {"m9": 1.0}, "nine months").ok
    case = build_case(session, session.log.runs()["r002"])
    assert "3 other configuration(s) were scored on dev over these same years before" in case.text
    assert "The researcher was not shown them, so they bear on this run only when" in case.text

    shown = elsewhere(tmp_path, earlier, name="new2", recall=True)
    ensure_baseline(shown)
    assert train_one(shown, {"m9": 1.0}, "nine months").ok
    case = build_case(shown, shown.log.runs()["r002"])
    assert "The researcher was shown them with their dev results" in case.text
    # With an empty library the case file is what it was.
    empty = make_config(tmp_path, workdir=tmp_path / "alone", memory_dir=tmp_path / "empty")
    alone = Session.create(empty)
    attach(alone)
    ensure_baseline(alone)
    assert train_one(alone, {"m9": 1.0}, "nine months").ok
    assert "Earlier research" not in build_case(alone, alone.log.runs()["r002"]).text
    assert "- Earlier research:" not in build_report(alone)


def test_a_library_that_cannot_be_read_does_not_stop_the_session(tmp_path, capsys):
    blocked = tmp_path / "library"
    blocked.write_text("a file where the folder should be")
    arguments = ["--workdir", str(tmp_path / "ws"), "--demo", "--tickers", "S00,S01,S02,S03"]
    config = config_from(parse_args([*arguments, "--goal", "g"]))
    session = Session.create(config)
    ensure_baseline(session)
    assert main([*arguments, "--report-only"]) == 0
    said = capsys.readouterr().out
    assert "could not be read" in said and "could not be filed in the library" in said
    report = config.report_path.read_text()
    assert "- Library: could not be read (" in report and "cover this workspace only" in report


# --- the command line -----------------------------------------------------------------------------


def test_the_library_command_adds_shows_and_removes(earlier, tmp_path, capsys):
    folder = tmp_path / "shelf"
    base = ["--memory-dir", str(folder)]
    assert library.main([*base, "show"]) == 0
    assert capsys.readouterr().out.strip() == "The library is empty."

    assert library.main([*base, "add", str(earlier.workdir), "--note", "a first list"]) == 0
    said = capsys.readouterr().out
    assert "filed 5 run(s), 3 of them scored on dev" in said and str(folder) in said

    assert library.main([*base, "show"]) == 0
    shown = capsys.readouterr().out
    there = ResearchLog(earlier.log_path).runs()
    assert shown.startswith("real1  (")
    assert "3 configuration(s) scored on dev, 1 failed or rejected, 2 scored on validation" in shown
    assert f"dev sharpe {there['r002'].metric('sharpe'):>7.3f}" in shown and LONG in shown
    assert "The library never holds a validation result" in shown
    for figure in validation_figures(earlier):
        assert figure not in shown

    assert library.main([*base, "remove", "nothing-by-that-name"]) == 2
    assert library.main([*base, "add", str(tmp_path / "not-a-workspace")]) == 2
    assert "not a workspace with a research log" in capsys.readouterr().err
    assert library.main([*base, "remove", "real1"]) == 0
    assert Library(folder).read() == []
    assert (earlier.workdir / "state" / "research_log.jsonl").is_file()  # only the entry went


def test_the_library_folder_comes_from_a_flag_the_settings_file_or_the_default(tmp_path):
    settings = tmp_path / "mine.toml"
    settings.write_text(f'[memory]\ndir = "{(tmp_path / "from-file").as_posix()}"\nrecall = true\n')
    config = config_from(parse_args(["--goal", "g", "--settings", str(settings)]))
    assert config.memory_dir == tmp_path / "from-file" and config.recall and not config.references
    flagged = ["--memory-dir", str(tmp_path / "flag"), "--no-recall", "--references"]
    config = config_from(parse_args(["--goal", "g", "--settings", str(settings), *flagged]))
    assert config.memory_dir == tmp_path / "flag" and not config.recall and config.references
    # With neither, the default: off, off, and a folder beside the workspaces.
    config = config_from(parse_args(["--goal", "g"]))
    assert config.memory_dir == tmp_path / "library" and not config.recall
    assert AgentConfig(goal="g").memory_dir == Path("research_memory").resolve()
    assert library._memory_dir(None, settings) == tmp_path / "from-file"
    assert library._memory_dir(None, None) == tmp_path / "library"
    assert "research_memory/" in (REPO / ".gitignore").read_text().splitlines()


def test_the_snapshot_of_a_live_session_describes_its_data_exactly(tmp_path):
    session = Session.create(make_config(tmp_path))
    ensure_baseline(session)
    snapshot = build_snapshot(session.config, session)
    (dataset,) = snapshot["datasets"].values()
    assert dataset["exact"] and dataset["tickers"] == 12 and dataset["tag"] == session.data_tag()
    # No session event was logged here: the session that files knows its own data.
    assert snapshot["unplaced"] == 0 and len(snapshot["runs"]) == 1

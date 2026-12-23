"""Every feature in one session, through the real Claude Code binary, against a mock API.

The features were built apart and each has its own tests. This is the session
a person actually starts once they are all there: a buy-only book measured
against the market, a search that keeps going over two rounds, company
financials, events and announcement scores read by one strategy file, a model
the researcher wrote itself, a blend, other trade rules for a model it already
has, then the one look at validation and the audit, and after it the daily
predictions of two of its runs. The researcher is a script
(together_driver.py). No API key and no network. Set AGENT_SKIP_E2E=1 to skip.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent_tests.test_agent_e2e import _bundled_cli
from agent_tests.test_agent_keepgoing_e2e import clean_env, summary_of

HERE = Path(__file__).resolve().parent

pytestmark = pytest.mark.skipif(
    os.environ.get("AGENT_SKIP_E2E") == "1" or _bundled_cli() is None,
    reason="end-to-end tests skipped (AGENT_SKIP_E2E=1 or no bundled Claude Code binary)",
)


@pytest.fixture(scope="module")
def summary(tmp_path_factory) -> dict:
    tmp_path = tmp_path_factory.mktemp("together")
    done = subprocess.run(
        [sys.executable, str(HERE / "together_driver.py"), str(tmp_path / "work")],
        env=clean_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=1800,
    )
    return summary_of(done)


def test_the_search_ran_its_rounds_and_finished(summary):
    assert summary["rounds"] == 2 and summary["total_runs"] == 7
    assert summary["state"] == "finished" and "--total-runs" in summary["reason"]
    assert not summary["outcome"]["failed"] and not summary["outcome"]["shortlist_errors"]
    assert summary["search_events"] == ["start", "finish"]
    runs = summary["runs"]
    assert list(runs) == [f"r{n:03d}" for n in range(1, 9)]
    assert {run["status"] for run in runs.values()} == {"trained"}, runs
    assert all(run["dev"] and run["dev"]["valid"] for run in runs.values())


def test_every_kind_of_run_was_made_in_the_one_session(summary):
    runs = summary["runs"]
    # The baseline of a buy-only session is the market, not momentum.
    market = runs["r001"]
    assert market["baseline"] and market["file"] == "strategies/baseline_market.py"
    assert market["trade_rules"]["side"] == "long_only" and market["trade_rules"]["hold"] == 1.0
    assert market["dev"]["ic"] is None  # a constant score ranks nothing
    # A built-in model, a model of the researcher's own, a signal, a blend of the three.
    assert [runs[r]["model"] for r in ("r002", "r003", "r004", "r005")] == [
        "lightgbm",
        "custom",
        "signal",
        "blend",
    ]
    assert runs["r005"]["blend"] and runs["r005"]["file"] == "r002+r003+r004"
    # Other trade rules for a model it already has: a run of its own, nothing trained.
    again = runs["r006"]
    assert again["based_on"] == "r002" and again["file"] == runs["r002"]["file"]
    assert again["trade_rules"]["hold"] == 0.3 and again["trade_rules"]["rebalance_every"] == 5
    assert again["dev"]["ic"] == runs["r002"]["dev"]["ic"]  # the same scores
    assert again["dev"]["sharpe"] != runs["r002"]["dev"]["sharpe"]  # another book
    # Every run without rules of its own was scored as the standard buy-only book.
    for run_id in ("r002", "r003", "r004", "r005", "r007", "r008"):
        assert runs[run_id]["trade_rules"] is None
        assert runs[run_id]["dev"]["rules"]["side"] == "long_only", run_id
        assert runs[run_id]["dev"]["rules"]["hold"] == 0.2


def test_all_three_groups_of_columns_reached_the_strategy_code(summary):
    columns = set(summary["panel_columns"])
    assert {"netinc", "marketcap", "revenue_q_yago"} <= columns  # financials
    assert {"earnings_reaction", "insider_buyers_90d", "sector"} <= columns  # events
    assert {"earn_text_tone", "earn_text_tone_change"} <= columns  # announcement scores
    # One strategy file read all of them, and the run trained and was scored.
    described = summary["tool_results"][0]
    for words in ("Company financials:", "Company events:", "Announcement scores:"):
        assert words in described, words
    features = next(text for text in summary["tool_results"] if text.startswith("Trained r002"))
    for feature in ("earnings_yield", "earnings_reaction", "insiders", "tone", "mom_in_sector"):
        assert feature in features


def test_the_researcher_was_told_of_every_feature_at_once(summary):
    prompt = summary["first_system"]
    for words in (
        "buy-only",
        "the market",
        "# A search that keeps going",
        "blend",
        "trade_rules",
        "build_model",
        "netinc",
        "earnings_reaction",
        "earn_text_tone",
    ):
        assert words in prompt, words
    offered = summary["tools_offered"]
    for tool in ("blend", "trade_rules", "train_model", "evaluate", "load_data"):
        assert f"mcp__quant__{tool}" in offered
    first, second = summary["kickoffs"]
    assert "This is round 1 of a search" in first and "This is round 2 of a search" in second
    assert "the market" in first and "12-1 momentum, the benchmark" not in first


def test_validation_was_looked_at_once_and_only_after_the_search_ended(summary):
    splits = [split for _, split in summary["evals"]]
    if "validation" not in splits:  # other library versions can fit other trees
        pytest.skip("no run beat the market on the simulated prices, so nothing was shortlisted")
    first_look = splits.index("validation")
    assert set(splits[:first_look]) == {"dev"} and len(splits[:first_look]) == 8
    assert set(splits[first_look:]) == {"validation"}
    looked = [run_id for run_id, split in summary["evals"] if split == "validation"]
    assert len(looked) == len(set(looked)) and "r001" in looked  # the market, for the comparison
    validated = [run_id for run_id, run in summary["runs"].items() if run["validated"]]
    assert sorted(validated) == sorted(looked)
    # A run with rules of its own is scored on validation by those rules, the
    # others by the standard book, the market by its own.
    for run_id in looked:
        run = summary["runs"][run_id]
        expected = (run["trade_rules"] or {}).get("hold", 0.2)
        assert run["validation_rules"]["hold"] == expected, run_id
        assert run["validation_rules"]["side"] == "long_only"
    # In a search that keeps going, a round is told that the look comes when
    # the search ends, not when its own session does.
    told = [text for text in summary["tool_results"] if "scores them on validation" in text]
    assert told and all("When the person ends the search" in text for text in told)
    assert not any("When the session ends" in text for text in summary["tool_results"])


def test_nothing_of_validation_or_the_audit_reaches_whoever_researches_next(summary):
    # The search is over and its shortlist has validation results and an
    # audit. The driver then collected what the next round here would be
    # handed, and what a session elsewhere with --recall would be shown.
    view, figures = summary["next_view"], summary["validation_figures"]
    assert len(view) > 20_000 and "of a search that keeps going" in view
    for part in ("# What this search has tried so far", "Earlier research", "Runs so far: 8"):
        assert part in view, part
    # The figures are the right ones to look for: the human's report prints them.
    assert len(figures) >= 6 and any(figure in summary["report"] for figure in figures)
    leaked = [figure for figure in figures if figure in view]
    assert leaked == [], leaked
    for words in summary["audit_words"]:
        assert words in summary["report"] and words not in view
    assert "Validation Sharpe" not in view and "Validation Sharpe" not in summary["seen"]


def test_the_history_of_a_buy_only_search_names_its_own_baseline(summary):
    tried = summary["tried"]  # what round 2 was given: the runs of round 1
    assert "The baseline (the market: every stock on the list held in equal amounts, r001)" in tried
    assert "12-1 momentum baseline" not in tried
    assert "| r002 | 1 |" in tried and "(blends of earlier runs): 1 run(s)" in tried
    # A blend is described by its members, a run of other rules by its rules.
    now = summary["tried_now"]
    assert "blend of None" not in now and "blend of r002+r003+r004" in now
    assert "hold 0.3, keep 0.5, rank, inverse_vol, every 5 days, band 0.25" in now
    assert "scores of r002" in now and "| r006 | 2 |" in now


def test_the_auditor_was_briefed_on_the_book_and_on_the_announcement_scores(summary):
    audit = summary["outcome"]["audit"]
    if not audit["targets"]:  # other library versions can fit other trees
        pytest.skip("no run beat the market on the simulated prices, so nothing was audited")
    assert audit["audited"] and not audit["errors"]
    brief = summary["audit_system"]
    for words in (
        "This was a buy-only session",
        "The baseline is the market",
        "company financials as columns",
        "company events as columns",
        "scores of company announcements as columns",
        'at least \\"concern\\"',
    ):
        assert words in brief, words
    # Which run comes out best differs from workspace to workspace (tickers
    # are relabelled at random), so the audited run is taken from the summary.
    for run_id in audit["audited"]:
        audited = summary["runs"][run_id]["audit"]
        assert audited["status"] == "done"
        assert audited["checks"]["leakage"]["result"] == "concern"  # and its concern was kept
        assert f"### Audit of {run_id}: " in summary["report"]
        assert f"### Audit of {run_id}: pass" not in summary["report"]


def test_the_report_holds_all_of_it_together(summary):
    report = summary["report"]
    for words in (
        "- Book: buy-only",
        "Baseline: the market",
        "- Company financials: available to strategies",
        "- Company events: available to strategies",
        "- Announcement scores: available to strategies",
        "**Caution.** The scores were made by a language model",
        "- Trading costs:",
        "Search that keeps going (`--keep-going`): 2 round(s) so far, 7 training run(s)",
        "## Shortlist on validation",
        "## How the scores are traded",
        "## Independent audit",
    ):
        assert words in report, words
    assert "12-1 momentum" not in report.split("## Shortlist on validation")[0]
    # The workspace is filed in the library as buy-only research with its data groups.
    (filed,) = summary["library"]
    (dataset,) = filed["datasets"].values()
    assert dataset["book"] == "long_only"
    assert dataset["fundamentals"] and dataset["events"] and dataset["announcements"]


def test_runs_of_that_session_are_followed_day_by_day(summary):
    """Daily predictions (agent/predict.py) for a run that reads every group of
    columns and trades by rules of its own, then for the blend."""
    made = summary["predictions"]
    assert made["codes"] == [0, 0, 0, 0], made["printed"]
    assert summary["log_untouched"] and not made["work_left"]
    kinds = [(e["kind"], e["run"], e.get("signal_date")) for e in made["record"]]
    assert kinds == [
        ("follow", made["other_rules"], None),
        ("picks", made["other_rules"], "2025-06-02"),
        ("picks", made["other_rules"], "2025-06-03"),
        ("follow", made["blend"], None),
        ("picks", made["blend"], "2025-06-04"),
    ]
    assert all(e["on_time"] for e in made["record"] if e["kind"] == "picks")
    assert "is as it was written" in made["printed"]
    assert made["earlier"] == [f"01-{made['other_rules']}"]

    # The blend is followed with the session's data, book and members.
    following = made["following"]
    assert following["run"] == made["blend"] and following["segment"] == 2
    assert following["book"] == "long_only" and following["rules"]["hold"] == 0.2
    assert following["data"]["groups"] == ["fundamentals", "events", "announcements"]
    assert following["data"]["demo"] is True
    members = [part["run"] for part in following["recipe"]["components"]]
    assert members == ["r002", "r003", "r004"]
    assert [part["model"] for part in following["recipe"]["components"]] == [
        "lightgbm",
        "custom",
        "signal",
    ]
    # Each was checked against the scores it stored in validation when it was
    # trained: the path that makes tomorrow's scores is the one that was tested.
    assert following["check"]["status"] == "passed", following["check"]
    assert following["check"]["rank_correlation"] > 0.999
    assert "Check passed" in made["printed"]

    # The run with rules of its own: three tenths of the names, kept to half,
    # weighed by rank and by volatility, looked at every fifth day.
    first, second = made["picks"]["2025-06-02"], made["picks"]["2025-06-03"]
    held = [row for row in first if row["weight"] > 0]
    assert 3 <= len(held) <= 6 and abs(sum(row["weight"] for row in held) - 1) < 1e-6
    assert len({round(row["weight"], 6) for row in held}) > 1  # not equal amounts
    assert all(row["action"] == "buy" and row["previous_weight"] == 0 for row in held)
    # The day after is not a day the ranking is looked at: the book stands.
    then = {row["ticker"]: row for row in second}
    assert all(abs(then[row["ticker"]]["weight"] - row["weight"]) < 1e-9 for row in held)
    assert {row["action"] for row in second if row["weight"] > 0} == {"hold"}
    # The blend starts from an empty book, by the standard rules: equal amounts.
    third = [row for row in made["picks"]["2025-06-04"] if row["weight"] > 0]
    assert len({round(row["weight"], 6) for row in third}) == 1
    assert all(row["action"] == "buy" and row["previous_weight"] == 0 for row in third)
    for word in ("sharpe", "Sharpe", "return of", "validation result"):
        assert word not in made["printed"], word

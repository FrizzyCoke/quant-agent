"""The scoring job: the estimate, stopping and going on, and what is really sent to the model.

The model is a stand-in everywhere except in the last test, which runs the
real Claude Code binary against a local server to see the request itself.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import anyio
import pandas as pd
import pytest
from sec_stand_in import FakeSec, filing_text, filing_url, submissions

from agent import text_scoring as T
from agent.budget import PRICES_PER_MTOK
from data import announcements as A
from data import edgar

HERE = Path(__file__).resolve().parent
MODEL = "claude-haiku-5-5"
SCORER = edgar.scorer_name(MODEL)
N = 8  # results announcements in the made-up archive, one per quarter


def make_archive(path: Path, n: int = N) -> None:
    quarters = pd.date_range("2017-02-09", periods=n, freq="91D")
    rows = [
        (f"0001111111-17-{i:06d}", day.date().isoformat(), "8-K", "2.02,9.01")
        for i, day in enumerate(quarters)
    ]
    pages = {edgar.SUBMISSIONS_URL.format(cik=1111): submissions(1111, "Acme Holdings, Inc.", rows)}
    for i, (accession, day, _, _) in enumerate(rows):
        pages[filing_url(1111, accession)] = filing_text(
            accession, "Acme Holdings", int(day[:4]), good=i % 2 == 0
        )
    days = pd.bdate_range("2017-01-02", quarters[-1] + pd.Timedelta(days=30))
    index = pd.MultiIndex.from_product([days, ["ACME"]], names=["date", "ticker"])
    companies = pd.DataFrame({"ticker": ["ACME"], "cik": [1111], "name": ["ACME HOLDINGS INC"]})
    sec = edgar.Sec("Test Person test@person.org", opener=FakeSec(pages), sleep=lambda s: None)
    with edgar.Archive(path) as archive:
        archive.set_tickers(companies, edgar.scope(pd.DataFrame({"close": 1.0}, index=index)))
        edgar.download(archive, sec, say=lambda line: None)


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "a.sqlite"
    make_archive(path)
    with edgar.Archive(path) as found:
        yield found


def answer(**changes) -> str:
    return json.dumps({"usable": True, **dict.fromkeys(A.FIELDS, 0), **changes})


class Model:
    """Stands in for the model: reads the text it is sent and answers from a script."""

    def __init__(self, reply=None, cost: float = 0.001) -> None:
        self.reply = reply
        self.cost = cost
        self.messages: list[str] = []
        self.models: list[str] = []
        self.running = 0
        self.most_at_once = 0

    async def __call__(self, model: str, message: str) -> T.Reply:
        self.models.append(model)
        self.messages.append(message)
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        await anyio.sleep(0.01)
        self.running -= 1
        if self.reply is not None:
            found = self.reply(len(self.messages), message)
            if isinstance(found, T.Reply):
                return found
            text = found
        else:
            text = answer(tone=2 if "exceeded" in message else -1)
        return T.Reply(text=text, input_tokens=3000, output_tokens=40, cost_usd=self.cost)


def run(archive, model, pending=None, **more) -> T.Outcome:
    if pending is None:
        pending = archive.texts_without_score((A.EARNINGS,), SCORER)
    more.setdefault("say", lambda line: None)
    return anyio.run(lambda: T.score(archive, pending, MODEL, ask=model, **more))


# --- the estimate --------------------------------------------------------------------------
def test_the_estimate_counts_texts_tokens_and_dollars(archive):
    pending = archive.texts_without_score((A.EARNINGS,), SCORER)
    found = T.estimate(pending, MODEL)
    assert found["texts"] == N and found["model"] == MODEL
    assert (found["first"], found["last"]) == (pending["filed"].min(), pending["filed"].max())
    assert sum(found["by_year"].values()) == N
    chars = int(pending["narrative_chars"].sum())
    per_text = len(A.PROMPT) / T.CHARS_PER_TOKEN + T.OVERHEAD_TOKENS
    expected = chars / T.CHARS_PER_TOKEN * T.CACHE_WRITE + N * per_text
    assert found["input_tokens"] == round(expected)
    assert found["output_tokens"] == N * T.ANSWER_TOKENS
    price_in, price_out, _ = PRICES_PER_MTOK[MODEL]
    assert found["usd"] == pytest.approx(
        (found["input_tokens"] * price_in + found["output_tokens"] * price_out) / 1e6, rel=1e-3
    )
    # The same job with a larger model is shown beside it, and costs more.
    assert set(found["other_models_usd"]) == {"claude-sonnet-5-6", "claude-opus-5-6"}
    assert all(usd > found["usd"] for usd in found["other_models_usd"].values())


def test_the_estimate_counts_no_more_of_a_text_than_the_model_is_shown(archive):
    pending = archive.texts_without_score((A.EARNINGS,), SCORER)
    long = pending.assign(narrative_chars=10 * A.MAX_CHARS)
    capped = pending.assign(narrative_chars=A.MAX_CHARS)
    assert T.estimate(long, MODEL)["input_tokens"] == T.estimate(capped, MODEL)["input_tokens"]


def test_the_estimate_is_printed_in_plain_numbers(archive):
    pending = archive.texts_without_score((A.EARNINGS,), SCORER)
    printed = T.format_estimate(T.estimate(pending, MODEL), parallel=4)
    assert f"to score: {N} announcements filed 2017-02-09 to" in printed
    assert "tokens with claude-haiku-5-5" in printed and "0.0 million" not in printed
    assert "about less than $0.01 at" in printed and "$0.00" not in printed
    assert "at Anthropic's list prices" in printed and "usage limits" in printed
    assert "the same job with claude-opus-5-6: about $" in printed
    assert "can be stopped at any time" in printed
    unknown = T.format_estimate(T.estimate(pending, "some-other-model"), parallel=4)
    assert "no price is known for this model" in unknown
    nothing = T.format_estimate(T.estimate(pending.head(0), MODEL), parallel=4)
    assert nothing.startswith("There is nothing to score")
    big = pending.loc[pending.index.repeat(20_000)].assign(narrative_chars=9000)
    printed = T.format_estimate(T.estimate(big, MODEL), parallel=4)
    assert "160,000 announcements" in printed and "million tokens" in printed
    assert "hours" in printed


# --- what the model is sent ----------------------------------------------------------------
def test_the_model_is_sent_the_text_without_names_years_or_tables(archive):
    model = Model()
    run(archive, model)
    assert len(model.messages) == N and set(model.models) == {MODEL}
    for message in model.messages:
        assert message.startswith("This announcement reports the results of a quarter")
        assert "<announcement>" in message and A.COMPANY in message
        assert "acme" not in message.lower() and "ACME" not in message
        assert "2017" not in message and "2018" not in message and "2019" not in message
        assert "year T" in message and "year T-1" in message
        assert A.TABLE_NOTE in message and "Gross profit" not in message
        assert "example.org" not in message
    job = archive.texts_without_score((A.EARNINGS,), "another").iloc[0]
    shown = T.prepared(archive, job.accession, int(job.cik), job.filed)
    assert A.message_for(A.EARNINGS, shown) in model.messages
    assert T.prepared(archive, "0000000000-00-000000", 1111, "2018-01-01") is None


# --- the job -------------------------------------------------------------------------------
def test_every_answer_is_saved_and_a_second_run_sends_nothing(archive):
    model = Model()
    outcome = run(archive, model)
    assert (outcome.scored, outcome.unusable, outcome.unreadable, outcome.failed) == (N, 0, 0, 0)
    assert outcome.done == N and outcome.stopped == ""
    assert outcome.input_tokens == N * 3000 and outcome.output_tokens == N * 40
    assert outcome.cost_usd == pytest.approx(N * 0.001)
    saved = archive.scored(SCORER)
    assert len(saved) == N and set(saved["tone"]) == {2, -1}
    assert saved.sort_values("filed")["tone"].tolist() == [2, -1] * (N // 2)

    again = Model()
    outcome = run(archive, again)
    assert again.messages == [] and outcome.done == 0
    printed = T.format_outcome(outcome, remaining=0)
    assert "Every downloaded announcement is scored" in printed and "--build" in printed


def test_a_stopped_job_goes_on_where_it_stopped_newest_first(archive):
    first = Model()
    pending = archive.texts_without_score((A.EARNINGS,), SCORER)
    run(archive, first, pending.head(3))
    left = archive.texts_without_score((A.EARNINGS,), SCORER)
    assert len(left) == N - 3
    assert left["filed"].max() < pending["filed"].iloc[2]  # the newest three are done
    second = Model()
    run(archive, second)
    assert len(first.messages) + len(second.messages) == N  # nothing was sent twice
    assert len(archive.scored(SCORER)) == N


def test_requests_run_side_by_side_up_to_the_number_asked_for(archive):
    model = Model()
    run(archive, model, parallel=3)
    assert model.most_at_once == 3
    alone = Model()
    archive.db.execute("DELETE FROM scores")
    run(archive, alone, parallel=1)
    assert alone.most_at_once == 1 and len(alone.messages) == N


def test_an_answer_that_cannot_be_read_is_asked_for_once_more(archive):
    model = Model(lambda n, message: "I would say it is good." if n == 1 else answer(tone=1))
    outcome = run(archive, model, parallel=1)
    assert len(model.messages) == N + 1 and model.messages[0] == model.messages[1]
    assert outcome.scored == N and outcome.unreadable == 0
    assert outcome.input_tokens == (N + 1) * 3000  # the second try is counted too


def test_twice_unreadable_is_recorded_and_kept_out_of_the_table(archive):
    def reply(n, message):
        return "no numbers here" if "exceeded" in message else answer(tone=-1)

    model = Model(reply)
    outcome = run(archive, model, parallel=1)
    assert outcome.unreadable == N // 2 and outcome.scored == N // 2
    assert len(model.messages) == N + N // 2
    assert archive.scored(SCORER)["tone"].notna().sum() == N // 2  # only the ones with numbers
    assert len(archive.texts_without_score((A.EARNINGS,), SCORER)) == 0  # the job is finished
    printed = T.format_outcome(outcome, remaining=0)
    assert "could not be read twice" in printed and "--retry-unreadable" in printed
    # They are told apart from "no news", and can be asked for again.
    assert archive.unreadable(SCORER) == N // 2
    again = archive.texts_without_score((A.EARNINGS,), SCORER, retry_unreadable=True)
    outcome = run(archive, Model(), again, parallel=1)
    assert outcome.scored == N // 2 and archive.unreadable(SCORER) == 0
    assert archive.scored(SCORER)["tone"].notna().sum() == N


def test_answers_that_cannot_be_read_many_times_in_a_row_stop_the_job(tmp_path):
    # One slip is a slip. A dozen in a row means the model, or the way it is
    # asked, is broken: do not mark a hundred thousand texts as unreadable.
    path = tmp_path / "many.sqlite"
    make_archive(path, n=T.MAX_FAILURES_IN_A_ROW + 6)
    with edgar.Archive(path) as archive:
        model = Model(lambda n, message: "I cannot help with that.")
        outcome = run(archive, model, parallel=1)
        assert outcome.unreadable == T.MAX_FAILURES_IN_A_ROW
        assert "texts in a row got no usable answer" in outcome.stopped
        assert "I cannot help with that." in outcome.stopped
        assert "--retry-unreadable" in outcome.stopped
        assert len(model.messages) == 2 * T.MAX_FAILURES_IN_A_ROW


def test_an_error_that_comes_as_the_text_of_an_answer_is_an_error(archive):
    def reply(n, message):
        if n == 2:
            return 'API Error: 500 {"type":"error","error":{"type":"api_error"}}'
        if n == 4:
            return "API Error: 429 rate limit reached for this account"
        return answer(tone=1)

    model = Model(reply)
    outcome = run(archive, model, parallel=1)
    assert outcome.failed == 2 and outcome.unreadable == 0 and outcome.scored == 2
    assert outcome.stopped.startswith("Claude refused further requests: API Error: 429")
    assert archive.scorers() == {SCORER: 2}  # nothing was saved for the two errors


def test_a_usage_limit_told_in_plain_words_is_not_an_answer_about_the_text(archive):
    # Claude Code can say this as the text of a normal reply. It must stop the
    # job, not be saved as "the model's answer could not be read".
    def reply(n, message):
        return answer(tone=1) if n < 2 else "You've hit your usage limit. It resets at 5pm."

    model = Model(reply)
    outcome = run(archive, model, parallel=1)
    assert outcome.scored == 1 and outcome.unreadable == 0 and outcome.failed == 1
    assert outcome.stopped.startswith("Claude refused further requests: You've hit your usage")
    assert archive.scorers() == {SCORER: 1}
    # A real answer may speak of limits: it has the numbers in it.
    spoken = T._checked(T.Reply(text='The company hit a credit limit. {"tone": -1}'))
    assert not spoken.error


def test_a_text_the_model_calls_no_news_is_recorded_as_such(archive):
    model = Model(lambda n, message: answer(usable=False) if n == 1 else answer(tone=1))
    outcome = run(archive, model, parallel=1)
    assert outcome.unusable == 1 and outcome.scored == N - 1
    assert archive.scored(SCORER)["tone"].notna().sum() == N - 1
    assert len(archive.scored(SCORER)) == N  # the eighth is there, without scores
    assert "1 the model found to hold no news" in T.format_outcome(outcome, remaining=0)


def test_a_usage_limit_stops_the_job_and_keeps_what_was_scored(archive):
    def reply(n, message):
        if n <= 3:
            return answer(tone=1)
        return T.Reply(error="You have hit your usage limit. Resets at 3pm.", stop=True)

    model = Model(reply)
    outcome = run(archive, model, parallel=1)
    assert outcome.stopped.startswith("Claude refused further requests: You have hit your usage")
    assert outcome.scored == 3 and outcome.failed == 1
    assert len(model.messages) == 4  # nothing more was sent after the refusal
    assert len(archive.texts_without_score((A.EARNINGS,), SCORER)) == N - 3
    printed = T.format_outcome(outcome, remaining=N - 3)
    assert (
        "stopped early" in printed and f"{N - 3} announcements are still without a score" in printed
    )
    assert "Run the same command again" in printed


def test_a_request_that_fails_is_left_for_the_next_run(archive):
    model = Model(lambda n, message: T.Reply(error="network") if n == 2 else answer(tone=1))
    outcome = run(archive, model, parallel=1)
    assert outcome.failed == 1 and outcome.scored == N - 1 and outcome.stopped == ""
    assert len(archive.texts_without_score((A.EARNINGS,), SCORER)) == 1


def test_many_failures_in_a_row_stop_the_job(tmp_path):
    path = tmp_path / "many.sqlite"
    make_archive(path, n=T.MAX_FAILURES_IN_A_ROW + 6)
    with edgar.Archive(path) as archive:
        model = Model(lambda n, message: T.Reply(error="connection reset"))
        outcome = run(archive, model, parallel=1)
        assert outcome.failed == T.MAX_FAILURES_IN_A_ROW == len(model.messages)
        assert "requests in a row failed, the last with: connection reset" in outcome.stopped
        # One answer in between and the count starts again.
        some = Model(lambda n, m: answer() if n % 5 == 0 else T.Reply(error="flaky"))
        assert run(archive, some, parallel=1).stopped == ""


def test_the_job_stops_when_the_dollar_limit_of_the_run_is_spent(archive):
    model = Model(cost=0.5)
    outcome = run(archive, model, parallel=1, max_usd=1.2)
    assert outcome.scored == 3 and outcome.cost_usd == pytest.approx(1.5)
    assert outcome.stopped == "the limit of $1.20 for this run is spent"


def test_progress_is_reported_and_the_caller_keeps_the_counts(tmp_path):
    path = tmp_path / "many.sqlite"
    make_archive(path, n=24)
    said: list[str] = []
    mine = T.Outcome()
    with edgar.Archive(path) as archive:
        pending = archive.texts_without_score((A.EARNINGS,), SCORER)
        many = pd.concat([pending] * 10, ignore_index=True)  # 240 jobs
        outcome = run(archive, Model(), many, parallel=4, say=said.append, outcome=mine)
    assert outcome is mine and mine.done == 240
    assert len(said) == 2
    # After the first texts: what they took, and what all of them will. Roughly:
    # an answer or two that arrived while this was printed is counted in.
    assert re.search(
        rf"the first {T.MEASURE_AFTER} texts took 3,[01]\d\d tokens read and 4\d written each; "
        r"at that rate all 240 take about 7\d\d,\d\d\d tokens, about \$0\.2\d at list prices",
        said[0],
    )
    assert "of 240 scored" in said[1] and "left" in said[1]


def test_what_the_first_texts_took_is_priced_from_the_tokens_when_no_cost_is_reported():
    outcome = T.Outcome(scored=50, input_tokens=50 * 4000, output_tokens=50 * 600)
    line = T.measured(outcome, 100_000, MODEL)
    assert "4,000 tokens read and 600 written each" in line and "460.0 million tokens" in line
    haiku = PRICES_PER_MTOK[MODEL]
    usd = (4000 * T.CACHE_WRITE * haiku[0] + 600 * haiku[1]) / 1e6 * 100_000
    assert f"about ${usd:,.0f} at list prices" in line
    assert "at list prices" not in T.measured(outcome, 100_000, "a-model-without-a-price")


@pytest.mark.parametrize(
    ("status", "text", "stop"),
    [
        (429, "", True),
        (401, "", True),
        (529, "", True),
        (None, "Claude usage limit reached. Try again later.", True),
        (None, "Credit balance is too low", True),
        (500, "internal error", False),
        (None, "connection reset by peer", False),
    ],
)
def test_limits_and_login_problems_are_told_from_passing_trouble(status, text, stop):
    assert T._is_stop(status, text) is stop


# --- the command ---------------------------------------------------------------------------
@pytest.fixture
def command(tmp_path, monkeypatch):
    path = tmp_path / "a.sqlite"
    make_archive(path)
    model = Model()
    monkeypatch.setattr(T, "ask_claude", model)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    return ["--archive", str(path)], model, path


def test_the_estimate_command_sends_nothing(command, capsys):
    args, model, _ = command
    assert T.main([*args, "--estimate"]) == 0
    out = capsys.readouterr().out
    assert f"to score: {N} announcements" in out and "Start scoring" not in out
    assert model.messages == []


def test_without_a_yes_nothing_is_sent(command, capsys):
    args, model, _ = command
    assert T.main(args) == 0  # the tests have no keyboard: the question counts as "no"
    out = capsys.readouterr().out
    assert "API key: none found" in out and "Nothing was sent" in out
    assert model.messages == []


def test_with_a_yes_the_job_runs_and_reports(command, capsys):
    args, model, path = command
    assert T.main([*args, "--yes", "--limit", "3"]) == 0
    out = capsys.readouterr().out
    assert "to score: 3 announcements" in out
    assert "scored 3 announcements: 3 with scores" in out
    assert f"{N - 3} announcements are still without a score" in out
    assert T.main([*args, "--yes", "--since", "2018-01-01", "--until", "2018-12-31"]) == 0
    assert T.main([*args, "--yes"]) == 0
    assert "Every downloaded announcement is scored" in capsys.readouterr().out
    assert len(model.messages) == N
    assert T.main([*args, "--yes"]) == 0
    assert "There is nothing to score" in capsys.readouterr().out
    with edgar.Archive(path) as archive:
        assert archive.scorers() == {SCORER: N}


def test_another_model_keeps_its_scores_apart(command, capsys):
    args, model, path = command
    assert T.main([*args, "--yes", "--model", "claude-opus-5-6", "--limit", "2"]) == 0
    assert set(model.models) == {"claude-opus-5-6"}
    capsys.readouterr()
    # Named again, the default model starts from nothing: scores are kept per model.
    assert T.main([*args, "--estimate", "--model", MODEL]) == 0
    assert f"to score: {N} announcements" in capsys.readouterr().out
    # Not named, the job goes on with the model it was started with.
    assert T.main([*args, "--estimate"]) == 0
    out = capsys.readouterr().out
    assert "going on with claude-opus-5-6, the model that scored the texts so far" in out
    assert f"to score: {N - 2} announcements" in out and "with claude-opus-5-6" in out
    with edgar.Archive(path) as archive:
        assert archive.scorers() == {edgar.scorer_name("claude-opus-5-6"): 2}


def test_a_job_that_stops_early_says_so_with_its_exit_code(command, capsys, monkeypatch):
    args, _, _ = command
    refusing = Model(lambda n, message: T.Reply(error="rate limit reached", stop=True))
    monkeypatch.setattr(T, "ask_claude", refusing)
    assert T.main([*args, "--yes"]) == 3
    assert "stopped early: Claude refused further requests: rate limit" in capsys.readouterr().out


def test_show_prints_what_would_be_sent_and_sends_nothing(command, capsys):
    args, model, _ = command
    assert T.main([*args, "--show", "2"]) == 0
    out = capsys.readouterr().out
    assert out.count("===== earnings announcement filed") == 2
    assert out.count("<announcement>") == 2 and A.COMPANY in out and "Acme" not in out
    assert model.messages == []


def test_show_still_works_when_every_text_is_scored(command, capsys):
    args, model, _ = command
    assert T.main([*args, "--yes"]) == 0
    capsys.readouterr()
    assert T.main([*args, "--show", "1"]) == 0
    assert capsys.readouterr().out.count("<announcement>") == 1
    assert len(model.messages) == N


def test_the_hiding_check_reads_texts_and_sends_nothing(command, capsys):
    args, model, path = command
    assert T.main([*args, "--check-hiding", "5"]) == 0
    out = capsys.readouterr().out
    assert "checked 5 announcements" in out and "nothing was sent" in out
    assert "a word of the company's name still shows in 0 (0%)" in out
    assert "a calendar year still shows in 0 (0%)" in out
    assert model.messages == []
    # A name written in a way the hiding does not know, and a year it leaves: both are shown.
    with edgar.Archive(path) as archive:
        texts = archive.texts_without_score((A.EARNINGS,), None)
        row = texts.iloc[0]
        archive.add_text(
            row.accession, edgar.OK, "EX-99.1", "Acmecare grew. About 2017 people came. " * 20
        )
        found = T.check_hiding(archive, texts, N)
        nothing = T.check_hiding(archive, texts[:0], 5)
    assert found["texts"] == N and found["with_name"] == 1 and found["with_year"] == 1
    assert "Acmecare" in found["names"][0] and row.filed in found["names"][0]
    assert "2017 people" in found["years"][0]
    assert "tell me the examples" in T.format_hiding(found)
    assert "no downloaded announcements" in T.format_hiding(nothing)


def test_the_closing_count_is_of_the_days_that_were_asked_for(command, capsys):
    args, _, _ = command
    assert T.main([*args, "--yes", "--since", "2018-01-01", "--until", "2018-12-31"]) == 0
    out = capsys.readouterr().out
    assert "Every downloaded announcement is scored" in out


def test_texts_that_could_not_be_read_are_asked_for_again_on_request(command, capsys, monkeypatch):
    args, model, path = command
    slipping = Model(lambda n, message: "?" if "exceeded" in message else answer())
    monkeypatch.setattr(T, "ask_claude", slipping)
    assert T.main([*args, "--yes"]) == 0
    assert f"{N // 2} whose answer could not be read twice" in capsys.readouterr().out
    monkeypatch.setattr(T, "ask_claude", model)
    assert T.main([*args, "--yes"]) == 0
    assert "There is nothing to score" in capsys.readouterr().out
    assert T.main([*args, "--yes", "--retry-unreadable"]) == 0
    assert f"to score: {N // 2} announcements" in capsys.readouterr().out
    with edgar.Archive(path) as archive:
        assert archive.unreadable(SCORER) == 0


def test_without_an_archive_the_command_says_what_comes_first(tmp_path, capsys):
    assert T.main(["--archive", str(tmp_path / "none.sqlite"), "--estimate"]) == 2
    assert "python -m data.edgar" in capsys.readouterr().err
    assert not (tmp_path / "none.sqlite").exists()


def test_a_date_that_is_not_one_is_refused(command, capsys):
    args, _, _ = command
    assert T.main([*args, "--since", "last year", "--estimate"]) == 2
    assert "--since and --until take a day" in capsys.readouterr().err


# --- the real request ----------------------------------------------------------------------
def _bundled_cli() -> Path | None:
    import claude_agent_sdk

    folder = Path(claude_agent_sdk.__file__).parent / "_bundled"
    for name in ("claude", "claude.exe"):
        if (folder / name).is_file():
            return folder / name
    return None


@pytest.mark.skipif(
    os.environ.get("AGENT_SKIP_E2E") == "1" or _bundled_cli() is None,
    reason="end-to-end tests skipped (AGENT_SKIP_E2E=1 or no bundled Claude Code binary)",
)
def test_claude_code_sends_one_request_per_text_with_nothing_added(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    keep = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG", "VIRTUAL_ENV")
    env = {key: os.environ[key] for key in keep if key in os.environ}
    # No setting here that trims Claude Code's requests: the job must do that itself.
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        ANTHROPIC_API_KEY="sk-ant-mock-not-a-real-key",
        DISABLE_TELEMETRY="1",
        DISABLE_AUTOUPDATER="1",
        NO_PROXY="127.0.0.1,localhost",
    )
    done = subprocess.run(
        [sys.executable, str(HERE / "scoring_driver.py"), str(tmp_path / "work")],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("SCORING_SUMMARY ")]
    assert done.returncode == 0 and lines, f"{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
    summary = json.loads(lines[-1][len("SCORING_SUMMARY ") :])

    assert summary["exit"] == 0
    requests = summary["requests"]
    assert len(requests) == 2  # two texts, two requests: no side requests, no second turn
    today = datetime.date.today()
    for request in requests:
        assert request["model"] == MODEL
        assert request["tools"] == []
        assert summary["prompt"] in request["system"]
        # Nothing that tells the model when "now" is, or what it is expected to know.
        everything = request["system"] + "\n".join(m["text"] for m in request["messages"])
        assert today.isoformat() not in everything and str(today.year) not in everything
        assert "knowledge cutoff" not in everything.lower()
        # The text, and after it at most Claude Code's own note on tokens left.
        assert [m["role"] for m in request["messages"]][:1] == ["user"]
        assert sum(m["role"] == "user" for m in request["messages"]) == 1
        assert sum(len(m["text"]) for m in request["messages"][1:]) < 200
        text = request["messages"][0]["text"]
        assert "<announcement>" in text and A.COMPANY in text
        assert "acme" not in text.lower()
        assert request["effort"] == T.EFFORT
    assert len(summary["saved"]) == 2
    assert {row["tone"] for row in summary["saved"]} == {1}
    assert {row["surprise"] for row in summary["saved"]} == {2}
    assert summary["session_files"] == []  # no transcript is left behind for each text

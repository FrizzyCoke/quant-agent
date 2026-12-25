"""Score company announcements: a model reads each press release and answers with five numbers.

Run:  python -m agent.text_scoring --estimate   how many texts, how many tokens, what it costs
      python -m agent.text_scoring              score what has not been scored yet
      python -m agent.text_scoring --show 3     print three texts as the model would see them

This is the second of three steps (``data.edgar`` has the first and the
third). It is a fixed step, not an agent: every text gets the same instruction
(``data.announcements.PROMPT``), the model has no tools and no memory of the
other texts, and its answer is five whole numbers that are checked and saved.
Nothing here decides anything about research.

What it uses
------------
Each text is one request to Claude, made through Claude Code the same way the
research agent's are: with the API key in ``.env`` if there is one, otherwise
with the login Claude Code has on this machine, where it counts against that
plan's usage limits. ``--estimate`` prints the size of the job before
anything is sent, and the job itself asks before it starts.

Stopping and going on
---------------------
Every answer is saved the moment it arrives, in the archive
(``data/raw/edgar/announcements.sqlite``). Stop the job with Ctrl-C whenever
you like, or let it stop itself when a usage limit is reached, and run the same
command again later: it goes on with the texts that have no score yet, the
newest first. A text is never paid for twice.

What the model is shown
-----------------------
Not the company's name, its stock symbol, any link, or any calendar year
(``data.announcements.prepare_text``), and tables of numbers are left out.
``--show`` prints texts exactly as they are sent, so you can see for yourself.
The reasons, and what this does not fix, are in ``data.announcements``.
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import anyio
import pandas as pd

from data import announcements as rules
from data import edgar

from .budget import PRICES_PER_MTOK, price_for

# How hard the model is asked to think about each text. Part of what a score
# is: raise ``data.announcements.PROMPT_VERSION`` when this changes.
EFFORT = "medium"
# For the estimate only. English prose is about 4 characters a token; text
# full of figures is less, so this errs on the expensive side.
CHARS_PER_TOKEN = 3.5
# Tokens around each text that are not the text: Claude Code's own few lines.
OVERHEAD_TOKENS = 250
# Tokens of an answer, with the model's thinking before it. A guess until
# the job has run: after the first texts it prints what they really took.
ANSWER_TOKENS = 400
# After this many texts the job says what they took and what the rest will.
MEASURE_AFTER = 50
# Claude Code marks each request for caching, and a text that is new to the
# cache is billed at 1.25 times the input price.
CACHE_WRITE = 1.25
# One request may take this long before it counts as failed.
REQUEST_TIMEOUT_S = 180
# Stop when this many requests in a row fail: something is wrong.
MAX_FAILURES_IN_A_ROW = 12
# Settings of Claude Code, found by watching its requests, that keep a scoring
# call to exactly one request holding the instruction and the text: no second
# request to name the session, and no note about this machine and today's
# date in front of the model. A test checks the request against a local server.
LEAN_ENV = {
    "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
    "CLAUDE_CODE_DISABLE_ENVIRONMENT_INFO": "1",
    "CLAUDE_CODE_DISABLE_CURRENT_DATE": "1",
}
_LIMIT_WORDS = re.compile(
    r"usage limit|rate limit|limit reached|out of (?:extra )?usage|credit balance|"
    r"quota|too many requests|overloaded",
    re.IGNORECASE,
)


@dataclass
class Reply:
    """What came back for one text."""

    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    # Set when the request did not produce an answer.
    error: str = ""
    # The error is a usage limit or a refused login: the job must stop.
    stop: bool = False


Ask = Callable[[str, str], Awaitable[Reply]]


def _is_stop(status: int | None, text: str) -> bool:
    return status in (401, 403, 429, 529) or bool(_LIMIT_WORDS.search(text))


async def ask_claude(model: str, message: str) -> Reply:
    """One text to the model, one answer back, through Claude Code."""
    from claude_agent_sdk import (
        AssistantMessage,
        ClaudeAgentOptions,
        ClaudeSDKError,
        ResultMessage,
        TextBlock,
        query,
    )

    options = ClaudeAgentOptions(
        model=model,
        system_prompt=rules.PROMPT,
        # No tools of any kind: the model can only answer.
        tools=[],
        allowed_tools=[],
        mcp_servers={},
        strict_mcp_config=True,
        permission_mode="dontAsk",
        # Ignore the user's own Claude Code settings, CLAUDE.md files and hooks.
        setting_sources=[],
        max_turns=1,
        effort=EFFORT,
        cwd=_empty_dir(),
        env=dict(LEAN_ENV),
        # Without this, every text would leave a session file in ~/.claude.
        extra_args={"no-session-persistence": None},
    )
    reply = Reply()
    parts: list[str] = []
    try:
        with anyio.fail_after(REQUEST_TIMEOUT_S):
            async for item in query(prompt=message, options=options):
                if isinstance(item, AssistantMessage):
                    parts.extend(b.text for b in item.content if isinstance(b, TextBlock))
                elif isinstance(item, ResultMessage):
                    usage = item.usage or {}
                    reply.input_tokens = sum(
                        int(usage.get(key) or 0)
                        for key in (
                            "input_tokens",
                            "cache_read_input_tokens",
                            "cache_creation_input_tokens",
                        )
                    )
                    reply.output_tokens = int(usage.get("output_tokens") or 0)
                    reply.cost_usd = float(item.total_cost_usd or 0.0)
                    if item.is_error:
                        words = " ".join([*(item.errors or []), str(item.result or "")]).strip()
                        reply.error = words or f"the request failed ({item.subtype})"
                        reply.stop = _is_stop(item.api_error_status, words)
                    elif not parts and item.result:
                        parts.append(str(item.result))
    except TimeoutError:
        reply.error = f"no answer within {REQUEST_TIMEOUT_S} seconds"
    except ClaudeSDKError as error:
        reply.error = str(error) or type(error).__name__
        reply.stop = _is_stop(None, reply.error)
    reply.text = "".join(parts)
    return reply


# Claude Code sometimes hands a failed request back as the text of the answer.
_ERROR_AS_TEXT = re.compile(r"\s*(?:API Error|Error:|Invalid API key|Please run /login)")


def _checked(reply: Reply) -> Reply:
    """``reply``, with an error message that came as the answer's text made an error."""
    if reply.error:
        return reply
    # A short answer without any JSON that speaks of a limit is the service
    # saying no ("You've hit your usage limit"), not a score for the text.
    said_no = len(reply.text) < 400 and "{" not in reply.text and _LIMIT_WORDS.search(reply.text)
    if _ERROR_AS_TEXT.match(reply.text) or said_no:
        reply.error = " ".join(reply.text.split())[:300]
        reply.stop = _is_stop(None, reply.error)
    return reply


_EMPTY_DIR: list[str] = []


def _empty_dir() -> str:
    """A folder with nothing in it for Claude Code to start in, made once per process."""
    if not _EMPTY_DIR:
        _EMPTY_DIR.append(tempfile.mkdtemp(prefix="text_scoring_"))
    return _EMPTY_DIR[0]


# --- what is to do, and what it will take -------------------------------------
def estimate(pending: pd.DataFrame, model: str) -> dict:
    """The size of a scoring job: texts, tokens, and dollars at Anthropic's list prices.

    An estimate from the lengths of the texts, on the expensive side. The
    job prints what it really used as it goes.
    """
    n = len(pending)
    shown = pending["narrative_chars"].clip(upper=rules.MAX_CHARS).sum() if n else 0
    text_tokens = float(shown) / CHARS_PER_TOKEN
    fixed_tokens = n * (len(rules.PROMPT) / CHARS_PER_TOKEN + OVERHEAD_TOKENS)
    input_tokens = text_tokens * CACHE_WRITE + fixed_tokens
    output_tokens = float(n * ANSWER_TOKENS)

    def dollars(name: str) -> float | None:
        price = price_for(name)
        if price is None:
            return None
        return (input_tokens * price[0] + output_tokens * price[1]) / 1e6

    others = {
        name: dollars(name)
        for name in ("claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6")
        if name in PRICES_PER_MTOK and name != model
    }
    by_year = pending.groupby(pending["filed"].str[:4]).size() if n else pd.Series(dtype=int)
    return {
        "model": model,
        "texts": n,
        "input_tokens": round(input_tokens),
        "output_tokens": round(output_tokens),
        "usd": dollars(model),
        "other_models_usd": others,
        "first": pending["filed"].min() if n else None,
        "last": pending["filed"].max() if n else None,
        "by_year": {str(year): int(count) for year, count in by_year.items()},
    }


def format_estimate(found: dict, parallel: int) -> str:
    if not found["texts"]:
        return "There is nothing to score: every downloaded announcement has its score."
    tokens = found["input_tokens"] + found["output_tokens"]
    lines = [
        f"to score: {found['texts']:,} announcements filed {found['first']} to {found['last']}",
        f"  about {_tokens(tokens)} tokens with {found['model']} "
        f"({_tokens(found['input_tokens'])} read, {_tokens(found['output_tokens'])} written)",
    ]
    if found["usd"] is None:
        lines.append("  no price is known for this model, so there is no dollar estimate")
    else:
        lines.append(
            f"  about {_dollars(found['usd'])} at Anthropic's list prices if you pay per "
            "token (an API key). With a Claude login instead it counts against your plan's "
            "usage limits by the same amount of tokens."
        )
    for name, usd in found["other_models_usd"].items():
        if usd is not None:
            lines.append(f"  the same job with {name}: about {_dollars(usd)}")
    seconds = found["texts"] * 6.0 / max(1, parallel)
    lines.append(
        f"  time: roughly {_duration(seconds)} with {parallel} at a time, if no limit interrupts it"
    )
    lines.append(
        "  These are estimates from the lengths of the texts. The job shows what it really "
        "uses as it goes, can be stopped at any time, and goes on where it stopped."
    )
    return "\n".join(lines)


def _tokens(count: float) -> str:
    if count >= 1e6:
        return f"{count / 1e6:,.1f} million"
    return f"{count:,.0f}"


def _dollars(usd: float) -> str:
    if usd < 0.005:
        return "less than $0.01"
    return f"${usd:,.0f}" if usd >= 10 else f"${usd:,.2f}"


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} seconds"
    if seconds < 5400:
        return f"{seconds / 60:.0f} minutes"
    return f"{seconds / 3600:.1f} hours"


def prepared(archive: edgar.Archive, accession: str, cik: int, filed: str) -> str | None:
    """One text as the model is shown it, or None if the archive has no text for it."""
    text = archive.text(accession)
    if text is None:
        return None
    names, tickers = archive.names_of(cik)
    return rules.prepare_text(text, names=names, tickers=tickers, year=int(str(filed)[:4]))


def check_hiding(archive: edgar.Archive, texts: pd.DataFrame, n: int) -> dict:
    """Prepare ``n`` texts spread evenly over ``texts`` and look for what should be hidden.

    Nothing is sent anywhere. Returns how many texts were looked at, how many
    still show a word of the company's name and how many a calendar year,
    with up to twelve examples of each.
    """
    found = {"texts": 0, "with_name": 0, "with_year": 0, "names": [], "years": []}
    if not len(texts) or n <= 0:
        return found
    step = max(1, len(texts) // n)
    for job in texts.iloc[::step].head(n).itertuples(index=False):
        text = archive.text(job.accession)
        if text is None:
            continue
        names, tickers = archive.names_of(int(job.cik))
        shown = rules.prepare_text(text, names=names, tickers=tickers, year=int(job.filed[:4]))
        left = rules.left_showing(shown, names, tickers)
        found["texts"] += 1
        for key, counter, bucket in (
            ("names", "with_name", "names"),
            ("years", "with_year", "years"),
        ):
            if left[key]:
                found[counter] += 1
                if len(found[bucket]) < 12:
                    found[bucket].append(
                        f"{job.filed} {names[0] if names else job.cik}: " + left[key][0]
                    )
    return found


def format_hiding(found: dict) -> str:
    if not found["texts"]:
        return "There are no downloaded announcements to check: `python -m data.edgar`."
    n = found["texts"]
    lines = [
        f"checked {n:,} announcements as the model would be shown them; nothing was sent",
        f"  a word of the company's name still shows in {found['with_name']:,} "
        f"({found['with_name'] / n:.0%})",
        *(f"    {example}" for example in found["names"]),
        f"  a calendar year still shows in {found['with_year']:,} ({found['with_year'] / n:.0%})",
        *(f"    {example}" for example in found["years"]),
        "  A name can show because the company goes by a brand that is in neither the SEC's "
        "nor Sharadar's records (they are hidden from those), or because a word of its name "
        "or its symbol is also an everyday word and was left where the text does not use it "
        'as the name ("Third quarter", "LNG cargoes"). A few percent is expected. If it is '
        "many, tell me the examples.",
        "  This check cannot see a nickname, a year written with two digits, or an everyday "
        "word replaced by mistake: read a few texts with --show as well.",
    ]
    return "\n".join(lines)


# --- the job ------------------------------------------------------------------
@dataclass
class Outcome:
    scored: int = 0
    unusable: int = 0  # the model said the text was not news
    unreadable: int = 0  # the answer was not the five numbers, twice; --retry-unreadable
    failed: int = 0  # no answer; the next run tries again
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    stopped: str = ""  # why the job ended early, if it did

    @property
    def done(self) -> int:
        return self.scored + self.unusable + self.unreadable


async def score(
    archive: edgar.Archive,
    pending: pd.DataFrame,
    model: str,
    *,
    ask: Ask | None = None,
    parallel: int = 4,
    max_usd: float | None = None,
    say: Callable[[str], None] = print,
    clock: Callable[[], float] = time.monotonic,
    outcome: Outcome | None = None,
) -> Outcome:
    """Score the texts in ``pending`` and save each answer as it arrives.

    ``pending`` is ``Archive.texts_without_score``'s table. Stops early when
    the model's provider refuses further requests (a usage limit, a login
    problem), when ``max_usd`` is spent, or when too many requests in a row
    fail; ``Outcome.stopped`` then says why. What was saved stays saved.
    ``outcome``, when given, is filled in as the job goes, so that a caller
    still has the counts when the job is interrupted.
    """
    ask = ask_claude if ask is None else ask
    scorer = edgar.scorer_name(model)
    outcome = Outcome() if outcome is None else outcome
    total = len(pending)
    failures_in_a_row = 0
    started = clock()
    jobs = list(pending.itertuples(index=False))
    lock = anyio.Lock()

    async def one(job) -> None:
        nonlocal failures_in_a_row
        message_text = prepared(archive, job.accession, int(job.cik), job.filed)
        if message_text is None:
            return
        message = rules.message_for(job.kind, message_text)
        scores = None
        reply = Reply()
        for _attempt in range(2):  # an answer that cannot be read is asked for once more
            reply = _checked(await ask(model, message))
            outcome.input_tokens += reply.input_tokens
            outcome.output_tokens += reply.output_tokens
            outcome.cost_usd += reply.cost_usd
            if reply.error:
                break
            scores = rules.parse_scores(reply.text)
            if scores is not None:
                break
        async with lock:
            if reply.error:
                outcome.failed += 1
                failures_in_a_row += 1
                if reply.stop and not outcome.stopped:
                    outcome.stopped = f"Claude refused further requests: {reply.error}"
                elif failures_in_a_row >= MAX_FAILURES_IN_A_ROW and not outcome.stopped:
                    outcome.stopped = (
                        f"{failures_in_a_row} requests in a row failed, the last with: "
                        f"{reply.error}"
                    )
                return
            if scores is None:
                # Twice not the five numbers. Recorded as such, so that the job
                # can finish; it does not enter the daily table. One of these
                # now and then is a model's slip. Many in a row mean that
                # something is wrong, and the job stops as it does for errors.
                outcome.unreadable += 1
                failures_in_a_row += 1
                archive.add_unreadable(
                    job.accession, scorer, reply.input_tokens, reply.output_tokens
                )
                if failures_in_a_row >= MAX_FAILURES_IN_A_ROW and not outcome.stopped:
                    outcome.stopped = (
                        f"{failures_in_a_row} texts in a row got no usable answer, the last "
                        f"one beginning: {reply.text.strip()[:120]!r}. Find the cause, then "
                        "run again with --retry-unreadable"
                    )
                return
            failures_in_a_row = 0
            if not scores["usable"]:
                outcome.unusable += 1
            else:
                outcome.scored += 1
            archive.add_score(
                job.accession, scorer, scores, reply.input_tokens, reply.output_tokens
            )

    def progress() -> str:
        seconds = clock() - started
        left = total - outcome.done - outcome.failed
        pace = seconds / max(1, outcome.done + outcome.failed)
        spent = f", ${outcome.cost_usd:,.2f} so far" if outcome.cost_usd else ""
        return f"  {outcome.done:,} of {total:,} scored{spent}, about {_duration(left * pace)} left"

    # A few workers take the texts in order, each starting its next one as soon
    # as it has an answer, so that one slow request does not hold the others up.
    queue = iter(jobs)
    said = {"at": 0, "rate": total < MEASURE_AFTER}

    async def worker() -> None:
        for job in queue:
            if outcome.stopped:
                return
            if max_usd is not None and outcome.cost_usd >= max_usd:
                outcome.stopped = f"the limit of ${max_usd:,.2f} for this run is spent"
                return
            await one(job)
            if not said["rate"] and outcome.done >= min(MEASURE_AFTER, total):
                said["rate"] = True
                say(measured(outcome, total, model))
            if outcome.done - said["at"] >= 200:
                said["at"] = outcome.done
                say(progress())

    async with anyio.create_task_group() as group:
        for _ in range(max(1, min(int(parallel), total))):
            group.start_soon(worker)
    return outcome


def measured(outcome: Outcome, total: int, model: str) -> str:
    """What the texts scored so far took each, and what the whole job will at that rate."""
    done = max(1, outcome.done)
    read, written = outcome.input_tokens / done, outcome.output_tokens / done
    line = (
        f"  the first {outcome.done:,} texts took {read:,.0f} tokens read and {written:,.0f} "
        f"written each; at that rate all {total:,} take about "
        f"{_tokens((read + written) * total)} tokens"
    )
    price = price_for(model)
    if outcome.cost_usd:
        line += f", about {_dollars(outcome.cost_usd / done * total)} at list prices"
    elif price is not None:
        usd = (read * CACHE_WRITE * price[0] + written * price[1]) / 1e6 * total
        line += f", about {_dollars(usd)} at list prices"
    return line + ". Ctrl-C stops the job; what is scored is kept."


def format_outcome(outcome: Outcome, remaining: int) -> str:
    lines = [
        f"scored {outcome.done:,} announcements: {outcome.scored:,} with scores, "
        f"{outcome.unusable:,} the model found to hold no news"
        + (
            f", {outcome.unreadable:,} whose answer could not be read twice (kept out of the "
            "table; --retry-unreadable asks for them again)"
            if outcome.unreadable
            else ""
        ),
        f"  used {_tokens(outcome.input_tokens)} tokens read and "
        f"{_tokens(outcome.output_tokens)} written"
        + (f", {_dollars(outcome.cost_usd)} at list prices" if outcome.cost_usd else ""),
    ]
    if outcome.failed:
        lines.append(f"  {outcome.failed:,} requests got no answer; the next run tries them again")
    if outcome.stopped:
        lines.append(f"  stopped early: {outcome.stopped}")
    if remaining:
        lines.append(
            f"{remaining:,} announcements are still without a score. Run the same command "
            "again to go on; nothing that is scored is sent twice."
        )
    else:
        lines.append(
            "Every downloaded announcement is scored. Next: `python -m data.edgar --build` "
            "makes the daily table."
        )
    return "\n".join(lines)


# --- command line -------------------------------------------------------------
def _confirm(question: str) -> bool:
    if not sys.stdin or not sys.stdin.isatty():
        return False
    try:
        return input(question).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def main(argv=None) -> int:
    from .settings import describe_api_key, load_api_key

    parser = argparse.ArgumentParser(
        prog="python -m agent.text_scoring",
        description="Have a Claude model read each downloaded company announcement and score "
        "it with five numbers. Resumable; shows the size of the job before it starts.",
    )
    parser.add_argument(
        "--estimate",
        action="store_true",
        help="print how many texts, tokens and dollars the job is, and stop",
    )
    parser.add_argument(
        "--kinds",
        type=edgar._parse_kinds,
        default=(rules.EARNINGS,),
        metavar="LIST",
        help="which announcements: earnings, other, or earnings,other (default: earnings)",
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="NAME",
        help=f"the model that reads the texts (default: {edgar.DEFAULT_MODEL}, or the model "
        "that scored the texts so far if a job was started with another)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="score at most N texts in this run, the newest first",
    )
    parser.add_argument(
        "--since",
        default=None,
        metavar="DATE",
        help="only announcements filed on or after this day",
    )
    parser.add_argument(
        "--until",
        default=None,
        metavar="DATE",
        help="only announcements filed on or before this day",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=4,
        metavar="N",
        help="requests at the same time (default: 4)",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=None,
        metavar="X",
        help="stop this run once it has used this many dollars at list prices",
    )
    parser.add_argument("--yes", action="store_true", help="start without asking")
    parser.add_argument(
        "--retry-unreadable",
        action="store_true",
        help="also score again the texts whose answer could not be read in an earlier run",
    )
    parser.add_argument(
        "--check-hiding",
        type=int,
        default=0,
        metavar="N",
        help="prepare N texts spread over the years, without sending anything, and report "
        "how many still show a word of the company's name or a calendar year",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=0,
        metavar="N",
        help="print N texts exactly as the model would be sent them, and stop",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        metavar="FILE",
        help=f"the archive file (default: data/raw/edgar/{edgar.ARCHIVE_FILE})",
    )
    args = parser.parse_args(argv)

    edgar.plain_output()
    path = args.archive or edgar.raw_dir() / edgar.ARCHIVE_FILE
    if not path.is_file():
        print(
            f"There is no archive of announcements at {path}. Download them first: "
            "`python -m data.edgar`.",
            file=sys.stderr,
        )
        return 2
    try:
        for name in ("since", "until"):
            if getattr(args, name):
                pd.Timestamp(getattr(args, name))
    except ValueError:
        print("error: --since and --until take a day such as 2019-01-01", file=sys.stderr)
        return 2
    try:
        with edgar.Archive(path) as archive:
            model = edgar.model_in_use(archive, args.model)
            scorer = edgar.scorer_name(model)
            if model != (args.model or edgar.DEFAULT_MODEL):
                print(f"going on with {model}, the model that scored the texts so far")
            window = {"since": args.since, "until": args.until}
            pending = archive.texts_without_score(
                args.kinds, scorer, retry_unreadable=args.retry_unreadable, **window
            )
            if args.limit is not None:
                pending = pending.head(max(0, args.limit))
            if args.show or args.check_hiding:
                # Texts that are scored already can be looked at just as well.
                every = archive.texts_without_score(args.kinds, None, **window)
                if args.check_hiding:
                    print(format_hiding(check_hiding(archive, every, args.check_hiding)))
                    return 0
                shown = pending if len(pending) else every
                if not len(shown):
                    print("There are no downloaded announcements to show: `python -m data.edgar`.")
                for job in shown.head(args.show).itertuples(index=False):
                    print(f"===== {job.kind} announcement filed {job.filed} =====")
                    text = prepared(archive, job.accession, int(job.cik), job.filed) or ""
                    print(rules.message_for(job.kind, text))
                    print()
                return 0
            found = estimate(pending, model)
            print(format_estimate(found, args.parallel))
            if args.estimate or not found["texts"]:
                return 0
            source, file = load_api_key()
            print(describe_api_key(source, file))
            if not args.yes and not _confirm("Start scoring? [y/N] "):
                print("Nothing was sent. Add --yes to start without this question.")
                return 0
            outcome = Outcome()
            try:
                anyio.run(
                    lambda: score(
                        archive,
                        pending,
                        model,
                        parallel=args.parallel,
                        max_usd=args.max_usd,
                        outcome=outcome,
                    )
                )
            finally:
                remaining = len(archive.texts_without_score(args.kinds, scorer, **window))
                print(format_outcome(outcome, remaining))
            return 3 if outcome.stopped else 0
    except KeyboardInterrupt:
        print(
            "\nstopped. Every answer that arrived is saved: run the command again to go on.",
            file=sys.stderr,
        )
        return 130
    except sqlite3.Error as error:
        print(f"error: {edgar.archive_problem(path, error)}", file=sys.stderr)
        return 2
    except edgar.EdgarError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

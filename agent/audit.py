"""What the auditor is shown, and how its answer becomes a verdict. No LLM in here.

The auditor (``agent.auditor``) is a second model that reviews each
shortlisted configuration after the researcher has stopped. This module is
the part of that which is plain Python:

* the case file: the code as run, the settings, the harness's own training
  figures, the referee's results and a record of the search. It leaves out
  everything the researcher wrote to explain itself (hypotheses, notes, the
  closing summary, file names, and the comments and docstrings in its code),
  so the auditor judges what the code does and not the case made for it;
* the noise check: whether the lead over the baseline on validation is more
  than luck, by a paired test on the two strategies' daily returns
  (``agent.paired``). That is arithmetic, so the harness does it and the
  auditor is not asked to;
* the rule that turns the auditor's three checks and the noise check into one
  verdict per configuration.

Nothing here scores anything or reads a price. Every number comes from the
research log, from the dev scores a run already stored, or from the daily
returns the referee saved when it scored the run, so an audit never adds a
look at validation and cannot reach the test period.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from . import periods
from .blend import asked_for_text, check_lines, composition_lines
from .book import baseline_label, rules_text
from .isolated import is_off
from .library import EarlierSearch, ablation_here_count, earlier_search
from .noise import luck_allowance, sharpe_standard_error
from .paired import best_of, lead_needed, lead_test, tries_tested, typical_lead_error
from .research_log import RunRecord, latest_baseline, on_data, own_rules_note, ranked
from .session import Session
from .traderules import book_lines, variants
from .training import prediction_similarity

# The three things the auditor is asked to judge, in the order they are shown.
CHECKS = ("leakage", "snooping", "bugs")
CHECK_TITLES = {"leakage": "Leakage", "snooping": "Snooping", "bugs": "Bugs"}
# "ok": looked and found nothing. "concern": something weakens the result or
# cannot be ruled out. "fail": the result should not be trusted because of it.
RESULTS = ("ok", "concern", "fail")
MAX_WHY_CHARS = 900
MAX_SUMMARY_CHARS = 900

# The lead over the baseline is clear of noise when the paired test gives it a
# p-value of this or less: a lead that large would turn up this rarely if the
# run and the baseline were equally good. One-sided, the usual 5%.
CLEAR_P_VALUE = 0.05
# The rule of thumb for a run that has no daily returns stored (it was scored
# before they were kept): a lead no larger than this many standard errors of a
# single Sharpe ratio counts as noise.
NOISE_BAND_SE = 1.0
# Two runs whose dev scores rank the tickers this alike are versions of one bet.
NEAR_COPY = 0.9
MAX_SEARCH_ROWS = 60


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


# --- the code, without the researcher's commentary ----------------------------
# A statement made of nothing but these is text that does nothing when it
# runs: a docstring, a bare string or f-string, a tuple of strings. A name or
# a call inside it could matter, so anything else is kept.
_INERT_NODES = (
    ast.Constant,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.Tuple,
    ast.List,
    ast.Set,
    ast.expr_context,
)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _is_inert(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and all(
        isinstance(part, _INERT_NODES) for part in ast.walk(node.value)
    )


def _annotations(node: ast.AST) -> list[ast.expr]:
    """The type annotations a node carries. They are free text when written as strings."""
    if isinstance(node, _FUNCTIONS):
        arguments = node.args
        named = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
        named += [a for a in (arguments.vararg, arguments.kwarg) if a is not None]
        found = [a.annotation for a in named] + [node.returns]
    elif isinstance(node, ast.AnnAssign):
        found = [node.annotation]
    else:
        found = []
    return [annotation for annotation in found if annotation is not None]


def strip_commentary(source: str) -> str:
    """The same program without the text in it that does nothing.

    Comments are where the researcher explains itself ("this is not
    look-ahead because ..."), and they are the easiest place to put words
    aimed at a reviewer. The code is parsed and written back out, which drops
    comments. Statements that are only literals (docstrings, bare strings and
    f-strings) are taken out, and text inside type annotations is blanked.
    What is left computes exactly what the original does.

    Strings the code uses stay, since they are part of what it does: feature
    names, dictionary keys, values. Those are still the researcher's words.
    """
    tree = ast.parse(source)
    for node in ast.walk(tree):
        for name in ("body", "orelse", "finalbody"):
            block = getattr(node, name, None)
            if not isinstance(block, list) or not block:
                continue
            kept = [statement for statement in block if not _is_inert(statement)]
            setattr(node, name, kept or [ast.Pass()])
        for annotation in _annotations(node):
            for part in ast.walk(annotation):
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    part.value = "..."
    return ast.unparse(ast.fix_missing_locations(tree))


def numbered(code: str) -> str:
    """Code with line numbers, so findings can point at a line."""
    lines = code.splitlines()
    width = len(str(len(lines)))
    return "\n".join(f"{n:>{width}} | {line}" for n, line in enumerate(lines, 1))


def run_source(session: Session, run_id: str) -> str:
    """The strategy code exactly as the run executed it."""
    path = session.config.runs_dir / run_id / "strategy.py"
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=256)
def _code_tag(source: str) -> str:
    """Tag of a program, the same for two files that differ only in commentary.

    The auditor is shown code without comments, so "the same code" has to
    mean the same thing here: a researcher that rewrites the docstring for
    every new try has still run one program many times.
    """
    try:
        source = strip_commentary(source)
    except (SyntaxError, ValueError, RecursionError):
        pass  # cannot be normalised: tag the text as it is
    return "c" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:5]


def _code_id(session: Session, run_id: str) -> str | None:
    """Short tag shared by runs that executed the same strategy code."""
    try:
        return _code_tag(run_source(session, run_id))
    except OSError:
        return None


# --- the noise check ----------------------------------------------------------
@dataclass(frozen=True)
class NoiseCheck:
    """Is the validation result distinguishable from luck? Worked out by the harness.

    ``state`` is "clear" (the lead is more than luck would give), "within",
    "behind" (no lead at all) or "unknown" (not scored, or not measurable).
    """

    state: str
    text: str  # a full clause, for the case file and the report's detail
    # The Sharpe lead over the baseline, or over zero when there is no baseline.
    lead: float | None = None
    # The lead it would have taken to be clear of noise.
    band: float | None = None
    against_baseline: bool = True
    # "paired": the test on daily returns. "yardstick": the rule of thumb,
    # for a run that has no daily returns stored.
    method: str = "yardstick"
    p_value: float | None = None

    @property
    def label(self) -> str:
        """A few words for a table cell."""
        if self.lead is None or self.band is None:
            return "not measurable"
        words = {"clear": "clear of noise", "within": "within noise", "behind": "not ahead"}
        what = f"lead {self.lead:+.2f}" if self.against_baseline else f"Sharpe {self.lead:.2f}"
        how = f"band {self.band:.2f}" if self.p_value is None else f"p {self.p_value:.2f}"
        return f"{words[self.state]} ({what}, {how})"


def noise_check(
    record: RunRecord, baseline: RunRecord | None, test: dict[str, Any] | None = None
) -> NoiseCheck:
    """Decide whether a run's validation Sharpe is ahead of the baseline's by more than luck.

    ``test`` is the paired test of the two on their daily validation returns
    (``agent.paired.lead_test``; ``validation_noise`` fetches it). The lead is
    clear of noise when its p-value is ``CLEAR_P_VALUE`` or less.

    Without a test (a run scored before daily returns were kept) the old rule
    of thumb stands in: the lead is held against the standard error of one
    Sharpe ratio on a window that long (``agent.noise``). That ignores how
    much the run and the baseline move together, so it is too strict for a
    variation on the baseline and too lenient for an unrelated strategy.

    Sharpe is used whatever metric the runs are ranked by, because that is
    what both are defined for.
    """
    if not record.validated:
        return NoiseCheck("unknown", "it has no validation result")
    if not record.validation_valid:
        return NoiseCheck("unknown", "the referee flagged its validation result as invalid")
    sharpe = record.metric("sharpe", "validation")
    days = record.metric("n_days", "validation")
    error = sharpe_standard_error(int(days or 0))
    if sharpe is None or (error is None and test is None):
        return NoiseCheck("unknown", "its validation result has no usable Sharpe ratio")
    if baseline is None:
        # No baseline in this workspace at all (`--no-baseline`): the question
        # left is whether the result differs from nothing.
        lead = sharpe
        compared = f"validation Sharpe {sharpe:.2f}, held against zero as there is no baseline"
    else:
        base = baseline.metric("sharpe", "validation")
        if not baseline.validation_valid or base is None:
            # A baseline exists but cannot be compared with. Holding the run
            # against zero instead would flatter it, so nothing is claimed.
            return NoiseCheck(
                "unknown",
                f"validation Sharpe {sharpe:.2f}, but the baseline ({baseline.run_id}) has no "
                "valid validation result to hold it against",
            )
        lead = sharpe - base
        compared = (
            f"validation Sharpe {sharpe:.2f} against {base:.2f} for the baseline, "
            f"a lead of {lead:+.2f}"
        )
    versus = baseline is not None
    if test is not None:
        return _paired_noise(compared, lead, test, versus)
    band = NOISE_BAND_SE * error
    if lead <= 0:
        return NoiseCheck("behind", f"{compared}; it is not ahead at all", lead, band, versus)
    ratio = f"{lead / band:.1f} times the noise band of {band:.2f}"
    how = "a rule of thumb, as no daily returns are stored for a paired test"
    if lead <= band:
        return NoiseCheck(
            "within", f"{compared}, {ratio} ({how}): within noise", lead, band, versus
        )
    return NoiseCheck("clear", f"{compared}, {ratio} ({how}): clear of it", lead, band, versus)


def _paired_noise(compared: str, lead: float, test: dict[str, Any], versus: bool) -> NoiseCheck:
    """The noise check when the paired test on daily returns is there to decide it."""
    p_value, error = float(test["p_value"]), float(test["se"])
    band = lead_needed(error, CLEAR_P_VALUE)
    alike = test.get("correlation")
    detail = (
        f"paired test on the daily returns: standard error of the lead {error:.2f}, "
        f"t {test['tstat']:.2f}, p {p_value:.2f}"
    )
    if alike is not None:
        detail += f", daily returns correlate {alike:.2f} with the baseline's"
    needed = (
        f"clear of noise takes p of {CLEAR_P_VALUE:g} or less, here a "
        f"{'lead' if versus else 'Sharpe'} of {band:.2f}"
    )
    common = {
        "lead": lead,
        "band": band,
        "against_baseline": versus,
        "method": "paired",
        "p_value": p_value,
    }
    if lead <= 0:
        return NoiseCheck("behind", f"{compared}; it is not ahead at all ({detail})", **common)
    if p_value <= CLEAR_P_VALUE:
        return NoiseCheck("clear", f"{compared}; {detail} ({needed}): clear of noise", **common)
    return NoiseCheck("within", f"{compared}; {detail} ({needed}): within noise", **common)


def validation_noise(session: Session, record: RunRecord, baseline: RunRecord | None) -> NoiseCheck:
    """The noise check of a run, with the paired test when its returns are stored."""
    return noise_check(record, baseline, lead_test(session, record, baseline, "validation"))


# --- the verdict --------------------------------------------------------------
VERDICTS = ("pass", "caution", "reject", "not audited")
VERDICT_RULE = (
    "reject if one of the auditor's checks failed or the referee flagged the result; "
    "caution if a check raised a concern or the lead over the baseline on validation is "
    "not clear of noise; pass otherwise"
)


def parse_verdict(args: Any) -> dict[str, Any]:
    """Check what the auditor submitted. Raises ValueError naming what is wrong."""
    if not isinstance(args, dict):
        raise ValueError("the verdict must be an object")
    unknown = sorted(set(args) - {*CHECKS, "summary"})
    if unknown:
        raise ValueError(f"unknown fields: {unknown}")
    checks: dict[str, dict[str, str]] = {}
    for name in CHECKS:
        entry = args.get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"'{name}' is required: an object with 'result' and 'why'")
        result, why = entry.get("result"), entry.get("why")
        if result not in RESULTS:
            raise ValueError(f"'{name}.result' must be one of {', '.join(RESULTS)}")
        if not isinstance(why, str) or not why.strip():
            raise ValueError(f"'{name}.why' must say what you checked and what you found")
        checks[name] = {"result": result, "why": why.strip()[:MAX_WHY_CHARS]}
    summary = args.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("'summary' is required: two or three sentences for the human")
    return {"checks": checks, "summary": summary.strip()[:MAX_SUMMARY_CHARS]}


def check_result(record: RunRecord, name: str) -> str | None:
    """The auditor's result for one check, or None if it gave none."""
    if not record.audited:
        return None
    entry = ((record.audit or {}).get("checks") or {}).get(name)
    result = entry.get("result") if isinstance(entry, dict) else None
    return result if result in RESULTS else None


def overall_verdict(record: RunRecord, noise: NoiseCheck) -> str:
    """One word per configuration, by the rule in ``VERDICT_RULE``.

    The auditor does not choose this word. It answers three questions, the
    harness adds the noise check, and the rule is the same for every run.
    """
    if record.validated and not record.validation_valid:
        return "reject"
    results = [check_result(record, name) for name in CHECKS]
    if None in results:
        return "not audited"
    if "fail" in results:
        return "reject"
    if "concern" in results or noise.state != "clear":
        return "caution"
    return "pass"


# --- the case file ------------------------------------------------------------
@dataclass
class SearchRecord:
    """What the log says about the search a run came out of."""

    tries: int = 0  # configurations with a valid dev result, baseline aside
    dev_rank: int | None = None
    dev_lead: float | None = None  # Sharpe lead over the baseline on dev
    dev_allowance: float | None = None  # what the best of `tries` gets from luck
    # Paired tests on the daily dev returns (see agent/paired.py), when they
    # are stored: this run against the baseline, and the best of all tries.
    dev_test: dict[str, Any] | None = None
    dev_best: dict[str, Any] | None = None
    near_copies: list[str] = field(default_factory=list)
    same_code: list[str] = field(default_factory=list)
    baseline_similarity: float | None = None
    failed: int = 0
    lookahead_rejections: int = 0
    # The tries made before this workspace's, from the library (agent/library.py).
    earlier: EarlierSearch | None = None
    # Variants the ablation report scored on dev in this workspace on this
    # data (agent/ablation.py), and the luck figure with them counted in.
    # Used when no library is attached; with one, ``earlier`` has both.
    ablation_here: int = 0
    ablation_allowance: float | None = None


def search_record(session: Session, record: RunRecord) -> SearchRecord:
    """Count the tries, and find the other runs that are this bet again."""
    cfg = session.config
    runs = on_data(session.log.runs(), session.data_tag())
    order = ranked(runs, cfg.rank_by)
    tries = [r for r in order if not r.baseline]
    baseline = latest_baseline(runs)
    found = SearchRecord(tries=len(tries))
    found.dev_rank = next((i for i, r in enumerate(tries, 1) if r.run_id == record.run_id), None)
    sharpe = record.metric("sharpe")
    base = baseline.metric("sharpe") if baseline is not None else None
    if sharpe is not None and base is not None:
        found.dev_lead = sharpe - base
    if baseline is not None:
        found.dev_test = lead_test(session, record, baseline, "dev")
        found.dev_best = best_of(session, tries, baseline, "dev")
    # Buy-only books all move with the market: the error of a lead over it is
    # the paired test's, far below that of a Sharpe ratio on its own.
    lead_error = typical_lead_error(session, tries, baseline)
    found.dev_allowance = luck_allowance(len(tries), int(record.metric("n_days") or 0), lead_error)
    own_code = _code_id(session, record.run_id)
    for other in runs.values():
        if other.run_id == record.run_id:
            continue
        if other.status == "failed":
            found.failed += 1
            if "Look-ahead detected" in (other.error or ""):
                found.lookahead_rejections += 1
            continue
        if other.baseline:
            continue
        if own_code is not None and _code_id(session, other.run_id) == own_code:
            found.same_code.append(other.run_id)
        if other.evaluated:
            alike = prediction_similarity(session, record.run_id, other.run_id)
            if alike is not None and alike > NEAR_COPY:
                found.near_copies.append(other.run_id)
    if baseline is not None:
        found.baseline_similarity = prediction_similarity(session, record.run_id, baseline.run_id)
    found.earlier = earlier_search(session, int(record.metric("n_days") or 0))
    found.ablation_here = ablation_here_count(session)
    found.ablation_allowance = luck_allowance(
        len(tries) + found.ablation_here, int(record.metric("n_days") or 0), lead_error
    )
    return found


MAX_SETTINGS_CHARS = 3000  # a hundred hand-set weights fit; a pasted essay does not
MAX_TABLE_SETTINGS_CHARS = 240


def _json(value: Any, limit: int) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _given(record: RunRecord, limit: int) -> str:
    """The settings the researcher chose, without the defaults it left alone.

    These are what was tuned, so they are what tells one try from the next.
    """
    return _json(record.params, limit) if record.params else "defaults"


def _referee_line(record: RunRecord, split: str) -> str:
    metrics = record.metrics if split == "dev" else record.validation
    if not metrics:
        return "not scored"

    def get(name: str) -> float | None:
        return record.metric(name, split)

    text = (
        f"Sharpe {_num(get('sharpe'))} after costs and {_num(get('sharpe_gross'))} before, "
        f"IC {_num(get('ic'), 4)} (t {_num(get('ic_tstat'), 1)}), CAGR {_pct(get('cagr'))}, "
        f"max drawdown {_pct(get('max_drawdown'))}, turnover {_num(get('turnover'), 1)}x a year, "
        f"coverage {_num(get('coverage'), 2)}, {int(get('n_days') or 0)} trading days"
    )
    if metrics.get("valid") is False:
        text += f". FLAGGED INVALID by the referee: {metrics.get('flags') or 'no reason given'}"
    if metrics.get("warnings"):
        text += f". Referee warnings: {metrics['warnings']}"
    return text


def _period_lines(session: Session, record: RunRecord, baseline: RunRecord | None) -> list[str]:
    """The run's Sharpe ratio period by period, on dev and on validation, next to the baseline's.

    Each period was scored by a model fitted on the days before it. Nothing
    is listed for a window that was scored as a single period.
    """
    lines: list[str] = []
    fits = {
        "dev": record.train.get("periods") or [],
        "validation": (record.train.get("validation_fit") or {}).get("periods") or [],
    }
    for split in ("dev", "validation"):
        period_rows = periods.rows(record, baseline, "sharpe", split)
        if len(period_rows) < 2:
            continue
        fitted_up_to = sorted(
            (str(fit.get("start")), str(fit.get("fit_end")))
            for fit in fits[split]
            if isinstance(fit, dict) and fit.get("start") and fit.get("fit_end")
        )
        how = (
            "the members' models were fitted again before each period"
            if record.blend is not None
            else "each period was scored by a model fitted on the days up to the date given"
        )
        lines.append(f"- {split.capitalize()} by period, Sharpe after costs ({how}):")
        for row in period_rows:
            # The referee names a period by its first scored day, the runner by
            # the calendar day it begins on, which is the same day or a few
            # days earlier: the fit of a period is the last one begun by then.
            fitted = [end for start, end in fitted_up_to if start <= row.start]
            versus = "" if row.base is None else f", baseline {_num(row.base, 2)}"
            lines.append(
                f"  - {row.start} to {row.end}: {_num(row.value, 2)}{versus}"
                + (f" (fitted up to {fitted[-1]})" if fitted else "")
            )
        found = periods.ahead(period_rows)
        if found is not None:
            lines.append(f"  - Ahead of the baseline in {found[0]} of {found[1]} periods.")
        rest = periods.without_best_text(session, record, baseline, split)
        if rest:
            lines.append(f"  - {rest}")
    return lines


def _traded(session: Session, record: RunRecord, runs: dict[str, RunRecord]) -> str:
    """A run's trade rules in words and, when it shares its scores, with which runs."""
    text = rules_text(session.config.book, record.trade_rules) + "."
    family = variants(runs, record)
    if record.based_on and record.based_on != record.run_id:
        text += (
            f" Nothing was trained for this run: it trades the stored scores of "
            f"{record.based_on}, and the code and settings above are that run's."
        )
    if len(family) > 1:
        text += (
            f" {len(family)} sets of trade rules were scored on dev for these scores "
            f"({', '.join(r.run_id for r in family)}); each is a try, and all are in the "
            "search table below."
        )
    return text


def _search_table(session: Session, record: RunRecord) -> list[str]:
    runs = on_data(session.log.runs(), session.data_tag())
    rows = list(runs.values())
    lines = [
        "| Run | Code | Model | Settings chosen | Label | Horizon | Smoothing | Dev Sharpe | "
        "Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for other in rows[-MAX_SEARCH_ROWS:]:
        if other.status == "failed":
            status = "failed or rejected"
        elif not other.evaluated:
            status = "trained, never scored"
        elif not other.valid:
            status = "flagged invalid by the referee"
        else:
            status = "scored"
        mark = " (this run)" if other.run_id == record.run_id else ""
        name = other.run_id + (" (baseline)" if other.baseline else mark)
        settings = _given(other, MAX_TABLE_SETTINGS_CHARS).replace("|", "/")
        settings += own_rules_note(other).replace("|", "/")
        if other.blend is not None:
            # A blend has no code, label or horizon of its own: its members have.
            lines.append(
                f"| {name} | none | blend | {settings} | its members' | its members' | "
                f"{other.smooth_halflife:g} | {_num(other.metric('sharpe'))} | {status} |"
            )
            continue
        lines.append(
            f"| {name} | {_code_id(session, other.run_id) or 'n/a'} | {other.model} | "
            f"{settings} | {other.target} | {other.horizon} | {other.smooth_halflife:g} | "
            f"{_num(other.metric('sharpe'))} | {status} |"
        )
    if len(rows) > MAX_SEARCH_ROWS:
        lines.append(f"(the {len(rows) - MAX_SEARCH_ROWS} earliest runs are not shown)")
    return lines


def _dev_noise_lines(search: SearchRecord, run_id: str) -> list[str]:
    """What the dev result is worth, given how many tries it was chosen from."""
    seen = (
        f"- Dev: {search.tries} configuration(s) were scored there and the researcher saw "
        "every result."
    )
    lead = (
        f"this run's lead over the baseline on dev is {search.dev_lead:+.2f}"
        if search.dev_lead is not None
        else "there is no baseline to measure this run's dev lead against"
    )
    test, best = search.dev_test, search.dev_best
    if test is not None:
        lead += (
            f" (paired test on the daily returns, taken on its own: standard error "
            f"{test['se']:.2f}, t {test['tstat']:.2f}, p {test['p_value']:.2f})"
        )
    if best is not None and best["n_candidates"] == 1 and test is not None:
        return [
            f"{seen} {lead[0].upper()}{lead[1:]}. It is the only try, so no search to allow for."
        ]
    if best is not None and test is not None and run_id in best["p_values"]:
        strongest = (
            "This run's is the strongest of them by t"
            if best["best"] == run_id
            else f"The strongest of them by t is {best['best']}'s, at {best['best_tstat']:.2f}"
        )
        return [
            f"{seen} {lead[0].upper()}{lead[1:]}. Allowing for the search: if none of the "
            f"{tries_tested(best)} had any edge over the baseline, the best of them would "
            f"still show a lead at least as strong as this run's (t {test['tstat']:.2f}) in "
            f"{best['p_values'][run_id]:.0%} of histories (the tries' daily returns redrawn "
            f"together in blocks, so tries that are alike count as alike). {strongest}."
        ]
    if search.dev_allowance is not None:
        return [
            f"{seen} The best of that many with no edge at all lands about "
            f"{search.dev_allowance:.2f} Sharpe above the typical one; {lead}."
        ]
    return []


def _earlier_research_lines(search: SearchRecord, run_id: str) -> list[str]:
    """The tries that came before this workspace's, and whether they bear on this run."""
    earlier = search.earlier
    if earlier is None or not earlier.earlier:
        return []
    if run_id in earlier.reruns:
        bearing = (
            "This run is one of that research's own configurations, repeated here unchanged, "
            "so it was chosen from among them and the larger count is the one that applies to it"
        )
    elif earlier.shown:
        bearing = (
            "The researcher was shown them with their dev results, so any run here may build "
            "on them and the larger count applies"
        )
    else:
        bearing = (
            "The researcher was not shown them, so they bear on this run only when it is "
            "compared with results from that research"
        )
    allowance = (
        f" The best of {earlier.total} with no edge lands about {earlier.allowance:.2f} Sharpe "
        "above the typical one on this window (somewhat less where the earlier tries were on "
        "another set of stocks)."
        if earlier.allowance is not None
        else ""
    )
    older = (
        f" {earlier.earlier_way} of the earlier ones were scored another way: one model, "
        "fitted once and scored on the last part of today's dev only. They were looks at "
        "these years and are counted, but their dev results are not comparable with this run's."
        if earlier.earlier_way
        else ""
    )
    return [
        f"- Earlier research: {earlier.earlier} other configuration(s) were scored on dev over "
        "these same years before, in other workspaces or on other data. They are not in the "
        f"table below and not in the figures above. {bearing}. Counting each configuration "
        f"once, that is {earlier.total} tries.{allowance}{older}"
    ]


def _ablation_lines(search: SearchRecord) -> list[str]:
    """The variants the ablation report scored on dev, which no table here shows."""
    earlier = search.earlier
    if earlier is not None:
        here, before = earlier.ablation_here, earlier.ablation_earlier
        total = earlier.total + here + before
        luck = earlier.allowance_with_ablation
    else:
        # No library attached: this workspace's own log still has its count.
        here, before = search.ablation_here, 0
        total = search.tries + here
        luck = search.ablation_allowance
    if not here + before:
        return []
    where = f"{here} in this workspace on this data"
    if earlier is not None:
        where += f", {before} in earlier research"
    allowance = (
        f", and the best of {total} with no edge lands about {luck:.2f} Sharpe above the "
        "typical one"
        if luck is not None
        else ""
    )
    return [
        f"- Input comparisons: {here + before} more configuration(s) were scored on dev by "
        "the ablation report: a run trained again with one group of inputs scrambled, to see "
        f"which inputs it leans on ({where}). None of them could be picked and no "
        "researcher saw them, so they are not in the table below and not in the figures above. "
        "They bear on this run if the person chose which inputs the session got from such a "
        f"report, which the log cannot tell. Counted in, that is {total} tries{allowance}."
    ]


@dataclass
class Case:
    """Everything the auditor is given about one run."""

    run_id: str
    text: str  # the case file, as sent
    code: str  # the code inside it, comments removed, without line numbers
    noise: NoiseCheck
    search: SearchRecord
    blend: bool = False  # the run is a blend: the code is its members'


def _what_was_run(session: Session, record: RunRecord, runs: dict[str, RunRecord]) -> list[str]:
    """The settings of a trained run and what the harness measured while training it."""
    info = record.train
    refit = info.get("validation_fit") or {}
    features = [str(name) for name in info.get("features") or []]
    lines = [
        f"- Model: {record.model}",
        f"- Settings the researcher chose: {_given(record, MAX_SETTINGS_CHARS)}",
        "- Settings in full, defaults included: "
        f"{_json(info.get('params_used') or record.params, MAX_SETTINGS_CHARS)}",
        f"- Label (built by the harness): {record.target}, {record.horizon}-day horizon",
        f"- Smoothing half-life applied to the scores: {record.smooth_halflife:g} days",
        f"- How the scores are traded: {_traded(session, record, runs)}",
        # The names are the researcher's own words: quoted, so that one cannot
        # pass for a line of this file.
        f"- Features ({len(features)}): {json.dumps(features[:40])}",
        f"- Share of missing values per feature on the last dev fit window: "
        f"{info.get('feature_nan_frac_train')}",
        f"- Rows the model was fitted on, last dev fit: {info.get('n_train_rows')} over "
        f"{info.get('n_train_days')} days",
        f"- In-sample rank IC on the last dev fit window: {info.get('train_ic')} over "
        f"{info.get('train_ic_days')} days",
    ]
    if info.get("importance"):
        lines.append(f"- Importance or coefficients: {info['importance']}")
    lines += [
        f"- Dev scores: {info.get('n_pred_rows')} on {info.get('pred_days')} of "
        f"{info.get('dev_days')} dev days, coverage {info.get('pred_coverage')}",
        f"- The harness's look-ahead replay, dev fits: {info.get('lookahead_check')}",
        f"- The harness's price-level check (features recomputed on prices restated for a "
        f"later split of every ticker): {info.get('level_check', 'not run')}",
    ]
    if refit.get("ok"):
        lines.append(
            "- The harness's look-ahead replay, fits for validation: "
            f"{refit.get('lookahead_check')}"
        )
    lines.append(isolation_line(info, refit if refit.get("ok") else {}))
    return lines


def isolation_line(info: dict[str, Any], refit: dict[str, Any]) -> str:
    """What the auditor is told about where a run's features were computed."""
    notes = {"dev fits": info.get("isolation"), "fits for validation": refit.get("isolation")}
    off = {name: note for name, note in notes.items() if is_off(note)}
    if off:
        which = "; ".join(f"{name}: {note}" for name, note in off.items())
        return (
            "- NOT in force for this run: a process of its own for every computation of the "
            f"features ({which}). The computations that the replay and price-level checks "
            "compared were made one after another in a single process, where code can keep a "
            "result from one call and return it in the next. For this run those checks prove "
            "less than usual: read build_features for anything it keeps between calls."
        )
    if info.get("isolation") is None:
        return (
            "- Every computation of the features in a process of its own: not recorded for "
            "this run (it was trained before that was done)."
        )
    return f"- Where the features were computed: {info.get('isolation')}"


def _code_block(code: str) -> list[str]:
    return ["```", numbered(code), "```"]


def _blend_parts(
    session: Session, record: RunRecord, runs: dict[str, RunRecord], baseline: RunRecord | None
) -> tuple[list[str], str]:
    """What a blend is made of: the recipe, what came of it, and every member.

    Returns the lines for the case file and the members' code in one piece. A
    blend has no code of its own, so its members' code is what there is to
    read. Members are shown with their dev results only: a member that was
    also shortlisted has a case file of its own.
    """
    info = record.blend or {}
    members = [str(name) for name in info.get("members") or []]
    lines = [
        "- Model: a blend. It has no code of its own. Its score for a ticker on a day is a "
        "weighted average of the scores that other runs of this search, its members, gave "
        "that ticker on that day, each member's scores first put on one scale within the day.",
        f"- The recipe the researcher chose: {asked_for_text(record)}.",
        f"- The recipe as given to the harness: {_given(record, MAX_SETTINGS_CHARS)}",
        "- What came of it. Where a recipe leaves a choice to results (which members to keep, "
        "fitted weights), the harness made that choice before each dev period from the daily "
        "returns of the periods before it, and for validation from all of dev:",
        *(f"  {line}" for line in composition_lines(record)),
        "- Two checks the harness ran on the last dev period, which the choices for that "
        "period were made without. The researcher was shown both:",
        *(f"  - {line}" for line in check_lines(record)),
        f"- Dev scores: {record.train.get('n_pred_rows')} on {record.train.get('pred_days')} days",
        f"- How the blend's scores are traded: {_traded(session, record, runs)}",
        "",
        "## The members",
        "",
        "Each is a run of this search, trained and scored by the harness like any other, and "
        "each passed the harness's look-ahead replay and price-level check when it was "
        "trained. The researcher chose the pool after seeing every member's dev result in "
        "every period, the last one included.",
    ]
    sources: list[str] = []
    shown: dict[str, str] = {}  # code tag -> the member it was printed under
    for name in members:
        member = runs.get(name)
        lines += ["", f"### Member {name}", ""]
        if member is None:
            lines.append("- Not found in the log.")
            continue
        code = strip_commentary(run_source(session, name))
        lines += _what_was_run(session, member, runs)
        lines.append(f"- On dev: {_referee_line(member, 'dev')}")
        by_period = periods.rows(member, baseline, "sharpe", "dev")
        if len(by_period) > 1:
            lines.append(
                "- Dev Sharpe by period: "
                + ", ".join(f"{row.start} {_num(row.value, 2)}" for row in by_period)
            )
        tag = _code_tag(code)
        if tag in shown:
            lines.append(f"- Code: the same as member {shown[tag]}'s, shown there.")
            continue
        shown[tag] = name
        lines += [f"- Code of member {name} (tag {tag}), comments removed:", "", *_code_block(code)]
        sources.append(f"# --- member {name} ---\n{code}")
    return lines, "\n\n".join(sources)


def build_case(session: Session, record: RunRecord) -> Case:
    """Write the case file for one run. Raises if its code cannot be read or parsed.

    Deliberately absent: ``record.hypothesis``, the notes in the log, the
    researcher's closing summary, the name it gave the strategy file, error
    text from its failed runs, and the comments in its code.

    A blend has no code of its own. Its case file gives the recipe, what the
    harness made of it period by period, and each member with its code.
    """
    splits = session.splits
    runs = on_data(session.log.runs(), session.data_tag())
    baseline = latest_baseline(runs)
    is_blend = record.blend is not None
    if is_blend:
        what, code = _blend_parts(session, record, runs, baseline)
    else:
        code = strip_commentary(run_source(session, record.run_id))
        what = [
            *_what_was_run(session, record, runs),
            "",
            "## Strategy code",
            "",
            "As the run executed it. The harness removed comments and docstrings; nothing "
            "else was changed.",
            "",
            *_code_block(code),
        ]
    noise = validation_noise(session, record, baseline)
    search = search_record(session, record)

    lines = [
        f"# Audit case: run {record.run_id}",
        "",
        "## What was run",
        "",
        *what,
        "",
        "## Referee results",
        "",
        f"- This run on dev ({session.dev_start()} to {splits.dev_end}): "
        f"{_referee_line(record, 'dev')}",
        f"- This run on validation ({splits.validation_start} to {splits.validation_end}): "
        f"{_referee_line(record, 'validation')}",
    ]
    if baseline is not None:
        lines += [
            f"- Baseline ({baseline_label(baseline)}, run {baseline.run_id}) on dev: "
            f"{_referee_line(baseline, 'dev')}",
            f"- Baseline on validation: {_referee_line(baseline, 'validation')}",
        ]
    else:
        lines.append("- There is no baseline run to compare with.")
    for split in ("dev", "validation"):
        lines += [f"- On {split}. {line}" for line in book_lines(session, record, baseline, split)]
    lines += _period_lines(session, record, baseline)

    lines += ["", "## Noise yardsticks (arithmetic by the harness)", ""]
    lines.append(f"- Validation: {noise.text}.")
    lines += _dev_noise_lines(search, record.run_id)
    lines += _earlier_research_lines(search, record.run_id)
    lines += _ablation_lines(search)

    rank = f"{search.dev_rank} of {search.tries}" if search.dev_rank else "not ranked"
    lines += [
        "",
        "## The search this came out of",
        "",
        f"- Rank on dev by {session.config.rank_by}: {rank}.",
        f"- Runs that failed or were rejected: {search.failed}, of which "
        f"{search.lookahead_rejections} were rejected by the harness for look-ahead.",
        "- Other runs whose dev scores rank the tickers almost as this one does (daily rank "
        f"correlation above {NEAR_COPY}): {', '.join(search.near_copies) or 'none'}.",
    ]
    if not is_blend:
        lines.append(
            f"- Other runs that executed this same code with other settings: "
            f"{', '.join(search.same_code) or 'none'}."
        )
    if search.baseline_similarity is not None:
        lines.append(
            "- Daily rank correlation of this run's dev scores with the baseline's: "
            f"{search.baseline_similarity:.2f}."
        )
    lines += [
        "",
        "Every run on this data, oldest first. Runs with the same tag under Code executed "
        "the same code, comments aside. Settings chosen leaves out the defaults.",
        "",
        *_search_table(session, record),
        "",
    ]
    return Case(record.run_id, "\n".join(lines), code, noise, search, blend=is_blend)


def audit_targets(session: Session) -> list[RunRecord]:
    """The runs an audit covers: every shortlisted run with a validation result.

    Best on dev first. The baseline is the harness's own code and is not
    audited.
    """
    runs = on_data(session.log.runs(), session.data_tag())
    order = ranked(runs, session.config.rank_by)
    return [r for r in order if r.validated and not r.baseline]

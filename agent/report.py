"""The final report: the shortlist on validation, the audit, then everything tried.

Built from the research log, which the harness writes. The LLM's own notes
appear in their own section and are labelled as such, and so does what the
auditor wrote. The report also says how much of each headline number luck
alone could account for.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import periods as by_period
from .audit import (
    CHECK_TITLES,
    CHECKS,
    CLEAR_P_VALUE,
    VERDICT_RULE,
    check_result,
    overall_verdict,
    validation_noise,
)
from .blend import BLEND_FILE, asked_for_text, check_lines, composition_lines
from .book import baseline_label, rules_text
from .column_groups import SPECS
from .isolated import is_off
from .keepgoing import report_lines as search_lines
from .library import (
    EarlierSearch,
    ablation_here_count,
    earlier_search,
    earlier_way_note,
    sources,
    was_shown,
)
from .noise import luck_allowance, sharpe_standard_error
from .paired import best_of, lead_test, tries_tested, typical_lead_error
from .rerun import reruns_by_run
from .research_log import RunRecord, latest_baseline, on_data, own_rules_note, ranked
from .session import Session
from .shortlist import contenders
from .traderules import report_section as trade_rules_section


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _cell(text: Any, limit: int = 140) -> str:
    """Make free text safe inside a markdown table cell."""
    flat = " ".join(str(text or "").split()).replace("|", "\\|")
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _params(record: RunRecord) -> str:
    used = record.train.get("params_used") or record.params
    bits = [f"{k}={v}" for k, v in sorted(used.items())]
    if record.smooth_halflife:
        bits.append(f"smooth_halflife={record.smooth_halflife:g}")
    return (", ".join(bits) or "defaults") + own_rules_note(record)


def _versus(record: RunRecord, baseline: RunRecord | None, metric: str, split: str) -> str:
    """A run's lead over the baseline on one metric, as a table cell."""
    if record.baseline:
        return "baseline"
    value = record.metric(metric, split)
    base = baseline.metric(metric, split) if baseline is not None else None
    if value is None or base is None:
        return "n/a"
    return f"{value - base:+.3f}"


def _days(records: list[RunRecord], split: str) -> int | None:
    """Trading days the referee scored on ``split``, taken from any result that has it."""
    for record in records:
        value = record.metric("n_days", split)
        if value:
            return int(value)
    return None


def _unscored_reason(record: RunRecord) -> str:
    """Why a run that qualified on dev has no validation result."""
    refit = record.train.get("validation_fit") or {}
    if refit.get("ok") is False:
        return f"its fit for validation failed ({_cell(refit.get('error'), 300)})"
    return "it has not been scored yet (`python -m agent.run --score-shortlist` does that)"


def _earlier(metrics: dict[str, Any] | None, name: str) -> str:
    """A result that a rerun event kept from the earlier workspace."""
    value = (metrics or {}).get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return _num(float(value))


def _rerun_section(
    runs: dict[str, RunRecord],
    reruns: dict[str, dict[str, Any]],
    metric: str,
) -> list[str]:
    """Each run that repeats an earlier result, next to that result (see agent/rerun.py)."""
    lines: list[str] = []
    for run_id, event in reruns.items():
        record = runs.get(run_id)
        if record is None:  # made on other data than this report is about
            continue
        there = event.get("source_run")
        here_baseline = runs.get(str(event.get("baseline")))
        if not lines:
            lines += ["## Rerun of an earlier result", ""]
        lines += [
            f"**{run_id}** is {there} from `{event.get('source_workdir')}`, trained again on this "
            "data with the same code and the same settings. Nothing was tuned. It was scored on "
            "validation whatever it did on dev, because the question is whether the earlier "
            "result holds up, not which of several tries is best.",
            "",
            f"| | Dev {metric} | Validation {metric} |",
            "|---|---|---|",
            f"| {there}, on the earlier data | {_earlier(event.get('source_dev'), metric)} | "
            f"{_earlier(event.get('source_validation'), metric)} |",
            f"| the baseline there | {_earlier(event.get('source_baseline_dev'), metric)} | "
            f"{_earlier(event.get('source_baseline_validation'), metric)} |",
            f"| {run_id}, on this data | {_num(record.metric(metric))} | "
            f"{_num(record.metric(metric, 'validation'))} |",
        ]
        if here_baseline is not None:
            lines.append(
                f"| the baseline here ({here_baseline.run_id}) | "
                f"{_num(here_baseline.metric(metric))} | "
                f"{_num(here_baseline.metric(metric, 'validation'))} |"
            )
        lines += [
            "",
            "The two datasets differ, so the numbers are not expected to match. What counts is "
            "whether the configuration still beats the baseline on this data, on dev and on "
            "validation, and by more than the noise described below.",
            "",
        ]
        if event.get("source_matches_log") is False:
            lines += [
                "The stored code of the earlier run could not be matched with the fingerprint "
                "in its log (a log from an earlier version of this program can cause that). It "
                "was used as it was stored.",
                "",
            ]
    return lines


def _period_table(
    session: Session,
    records: list[RunRecord],
    baseline: RunRecord | None,
    metric: str,
    split: str,
) -> list[str]:
    """Each run's result in every period of ``split``, and two figures on how evenly it is spread.

    Empty when the window was scored as a single period.
    """
    header = next((found for r in records if len(found := by_period.breakdown(r, split)) > 1), None)
    if header is None:
        return []
    starts = [str(period["start"]) for period in header]
    name = "Dev" if split == "dev" else "Validation"
    lines = [
        f"{name} period by period ({metric}). The model was fitted again before each period, "
        "on everything up to about five weeks before it:",
        "",
        "| Run | "
        + " | ".join(f"{period['start']} to {period['end']}" for period in header)
        + " | Periods ahead of the baseline | Sharpe without its best period (baseline) |",
        "|---|" + "---|" * len(header) + "---|---|",
    ]
    for record in records:
        found = {row.start: row for row in by_period.rows(record, baseline, metric, split)}
        cells = [_num(found[start].value, 2) if start in found else "n/a" for start in starts]
        rest = by_period.without_best(session, record, baseline, split)
        if rest is None:
            left = "baseline" if record.baseline else "n/a"
        else:
            left = _num(rest.sharpe, 2) + (
                f" ({_num(rest.base, 2)})" if rest.base is not None else ""
            )
        label = f"{record.run_id} (baseline)" if record.baseline else record.run_id
        lines.append(
            f"| {label} | "
            + " | ".join(cells)
            + f" | {by_period.ahead_text(record, baseline, metric, split)} | {left} |"
        )
    lines += [
        "",
        "A period is two or three years, and a Sharpe ratio measured on two years has a "
        "standard error of about 0.7. So one lost period does not refute a configuration, and "
        "the numbers of a single period mean little. What the table is for is the opposite "
        'case: a result that one period carries while the others give nothing. "Without its '
        'best period" is the Sharpe ratio on the other periods together, leaving out the one '
        "where the lead over the baseline was largest, with the baseline's on the same days in "
        "brackets.",
        "",
    ]
    return lines


def _blend_section(runs: dict[str, RunRecord]) -> list[str]:
    """Every blend: what was asked for, and how the two checks on the last dev period came out."""
    blends = [r for r in runs.values() if r.blend is not None and r.status != "failed"]
    if not blends:
        return []
    lines = [
        "## Blends",
        "",
        "A blend is the average of several runs' scores, made by the harness from a recipe "
        "the researcher gave: the pool of runs, whether all are kept or the best few, the "
        "weights, the smoothing. Where a recipe leaves a choice to results (the best few, "
        "fitted weights), the harness made that choice again before each dev period, from the "
        "periods before it, and for validation from all of dev. The last dev period then "
        "serves as the check: a recipe that is not ahead of the plain mean of its pool there "
        "is replaced by the plain mean, and a blend that is not ahead of its best member "
        "there takes no place on the shortlist. Every blend counts as a try. What the checks "
        "cannot cover: the researcher chose each pool having seen every member's result in "
        "every dev period.",
        "",
    ]
    for record in blends:
        lines.append(f"- **{record.run_id}**: {_cell(asked_for_text(record), 500)}.")
        lines += [f"  - {line}" for line in check_lines(record)]
    lines.append("")
    return lines


def _run_identity(record: RunRecord) -> list[str]:
    """What a run is, for its entry under run details."""
    if record.blend is None:
        return [
            f"- Strategy: `{record.strategy_file}`, code as run in "
            f"`state/runs/{record.run_id}/strategy.py`",
            f"- Model: {record.model} ({_cell(_params(record), 300)})",
            f"- Label: {record.target}, {record.horizon}-day horizon",
        ]
    return [
        f"- A blend of other runs: {_cell(asked_for_text(record), 500)}. The record of what "
        f"the harness made of it is in `state/runs/{record.run_id}/{BLEND_FILE}`.",
        "- Who was in it, and with what weight:",
        *(f"  {line}" for line in composition_lines(record)),
        *(f"- {line}" for line in check_lines(record)),
    ]


def _validation_section(
    session: Session,
    order: list[RunRecord],
    baseline: RunRecord | None,
    metric: str,
    shortlist: int,
    qualified: list[RunRecord],
    none_qualified: str | None,
    reruns: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """The shortlist table: runs chosen on dev, with their one validation score each.

    ``qualified`` are the runs that may take a place (see
    ``agent.shortlist.contenders``), best on dev first; ``none_qualified`` is
    the reason when there are none.
    """
    lines = ["## Shortlist on validation", ""]
    picks = [r for r in order if r.validated and not r.baseline]
    if not picks:
        if shortlist == 0:
            reason = "Validation scoring is switched off (`--shortlist 0`)."
        elif none_qualified:
            reason = f"Nothing was scored on validation: {none_qualified}."
        else:
            reason = (
                "No configuration has been scored on validation yet. A configuration is "
                "scored there when a session ends normally, if it is among the best on dev "
                "and beats the baseline there."
            )
        lines += [reason, ""]
        if shortlist and not none_qualified:
            lines += [f"- {r.run_id}: {_unscored_reason(r)}." for r in qualified[:shortlist]]
            lines.append("")
        return lines

    dev_rank = {r.run_id: position for position, r in enumerate(order, 1)}
    reruns = reruns or {}
    repeated = [r.run_id for r in picks if r.run_id in reruns]
    lines += [
        "These configurations were chosen by their dev result alone and then scored on "
        "validation once, with the model fitted again before each validation period on "
        "everything before it. The researcher never saw these numbers.",
        "",
    ]
    if repeated:
        lines += [
            f"The exception is {', '.join(repeated)}: a rerun of an earlier result (see above), "
            "which was fixed before this data was looked at and is scored here whatever its "
            "dev result.",
            "",
        ]
    lines += [
        f"| Dev rank | Run | Strategy | Model | Dev {metric} | Validation Sharpe | IC | CAGR | "
        f"Max DD | Turnover | vs baseline (validation {metric}) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    rows = picks + ([baseline] if baseline is not None and baseline.validated else [])
    for record in rows:
        name = f"{record.run_id} (baseline)" if record.baseline else record.run_id
        if record.run_id in reruns:
            name = f"{record.run_id} (rerun of {reruns[record.run_id].get('source_run')})"
        start = (
            f"| {dev_rank.get(record.run_id, 'n/a')} | {name} | "
            f"{_cell(record.strategy_file, 60)} | {record.model} | "
            f"{_num(record.metric(metric))} | "
        )
        if not record.validation_valid:
            flags = (record.validation or {}).get("flags") or []
            lines.append(start + f"flagged invalid: {_cell(flags, 200)} | | | | | |")
            continue
        lines.append(
            start + f"{_num(record.metric('sharpe', 'validation'))} | "
            f"{_num(record.metric('ic', 'validation'), 4)} | "
            f"{_pct(record.metric('cagr', 'validation'))} | "
            f"{_pct(record.metric('max_drawdown', 'validation'))} | "
            f"{_num(record.metric('turnover', 'validation'), 1)} | "
            f"{_versus(record, baseline, metric, 'validation')} |"
        )
    lines.append("")
    lines += _period_table(session, rows, baseline, metric, "validation")

    pick = picks[0]
    # Runs that did better on dev than the pick but have no validation result.
    ahead = [
        r
        for r in qualified
        if not r.validated and dev_rank.get(r.run_id, 0) < dev_rank.get(pick.run_id, 0)
    ]
    called = (
        f"Of the configurations scored on validation, **{pick.run_id}** is the best on dev."
        if ahead
        else f"The pick is **{pick.run_id}**, the best on dev."
    )
    if pick.validation_valid and baseline is not None and baseline.validation_valid:
        lines.append(
            f"{called} On validation its {metric} is "
            f"{_num(pick.metric(metric, 'validation'))}, against "
            f"{_num(baseline.metric(metric, 'validation'))} for the baseline "
            f"({baseline_label(baseline)}, {baseline.run_id})."
        )
    elif pick.validation_valid:
        lines.append(
            f"{called} On validation its {metric} is "
            f"{_num(pick.metric(metric, 'validation'))}. There is no baseline to compare with."
        )
    else:
        lines.append(
            f"{called} It was flagged invalid by the referee on validation. Do not use it."
        )
    lines.append("")
    if ahead:
        lines.append("Ahead of it on dev, but without a validation result:")
        lines.append("")
        lines += [f"- {r.run_id}: {_unscored_reason(r)}." for r in ahead]
        lines.append("")
    return lines


def _not_audited_reason(record: RunRecord, errors: dict[str, str]) -> str:
    """Why a shortlisted run has no review."""
    error = errors.get(record.run_id) or (record.audit or {}).get("error")
    if error:
        return f"the review did not finish: {_cell(error, 300)}"
    return "it has not been reviewed yet (`python -m agent.run --audit-shortlist` does that)"


def _audit_section(
    session: Session,
    order: list[RunRecord],
    baseline: RunRecord | None,
    audit_on: bool,
    audit_outcome: dict[str, Any],
) -> list[str]:
    """One verdict per shortlisted configuration, with the auditor's reasons.

    The verdict word is worked out here from the auditor's three checks and
    the harness's noise check, by ``agent.audit.overall_verdict``.
    """
    lines = ["## Independent audit", ""]
    picks = [r for r in order if r.validated and not r.baseline]
    if not picks:
        lines += ["Nothing was audited: no configuration has been scored on validation.", ""]
        return lines
    errors = dict(audit_outcome.get("errors") or {})
    if errors.get("audit"):
        lines += [f"The audit could not be run: {_cell(errors['audit'], 300)}", ""]
    reviewed = [r for r in picks if r.audited]
    if not reviewed and not audit_on and not errors:
        lines += [
            "The audit is switched off (`--no-audit`). `python -m agent.run --audit-shortlist` "
            "reviews the shortlist without running the researcher.",
            "",
        ]
        return lines

    models = sorted({str(r.audit.get("model")) for r in reviewed if r.audit.get("model")})
    lines += [
        "Each shortlisted configuration was reviewed by a second model"
        + (f" ({', '.join(models)})" if models else "")
        + " that works apart from the researcher. It was given the code as run with the "
        "comments removed, the settings, the harness's training figures, the referee's "
        "results and a record of the search. It was not given the researcher's hypotheses, "
        "notes or summary, and it had no access to prices or to the referee. What it was "
        "shown is kept in `state/audits/<run>/case.md`.",
        "",
        "| Run | Verdict | " + " | ".join(CHECK_TITLES[n] for n in CHECKS) + " | Noise |",
        "|---|---|" + "---|" * len(CHECKS) + "---|",
    ]
    tries = sum(1 for r in order if not r.baseline)
    verdicts: dict[str, str] = {}
    noises = {}
    for record in picks:
        noise = noises[record.run_id] = validation_noise(session, record, baseline)
        verdict = verdicts[record.run_id] = overall_verdict(record, noise)
        cells = " | ".join(check_result(record, name) or "n/a" for name in CHECKS)
        lines.append(f"| {record.run_id} | **{verdict}** | {cells} | {noise.label} |")
    lines += [
        "",
        f"How the verdict is formed: {VERDICT_RULE}. Leakage, snooping and bugs are the "
        "auditor's reading of the code and the results: an LLM's judgement, not a proof, "
        "and a pass means it found nothing, not that nothing is there. The noise column is "
        "arithmetic done by the harness: a paired test of the configuration against the "
        "baseline on their daily returns (see the next section).",
        "",
    ]
    pick = picks[0]
    if verdicts[pick.run_id] == "reject":
        lines += [
            f"**The pick, {pick.run_id}, was rejected by the audit. Read the findings below "
            "before using it.**",
            "",
        ]
    for record in picks:
        lines += [f"### Audit of {record.run_id}: {verdicts[record.run_id]}", ""]
        if record.validated and not record.validation_valid:
            flags = (record.validation or {}).get("flags") or []
            lines.append(f"- The referee flagged its validation result: {_cell(flags, 300)}")
        if record.audited:
            checks = record.audit.get("checks") or {}
            for name in CHECKS:
                entry = checks.get(name) or {}
                lines.append(
                    f"- {CHECK_TITLES[name]}, {check_result(record, name)}: "
                    f"{_cell(entry.get('why'), 900)}"
                )
            lines.append(f"- Auditor's summary: {_cell(record.audit.get('summary'), 900)}")
            seen = record.audit.get("tries")
            if isinstance(seen, int) and tries > seen:
                lines.append(
                    f"- This review was written when {seen} configuration(s) had been tried "
                    f"on dev. {tries} have been now, and it does not take the later ones "
                    "into account."
                )
        else:
            lines.append(f"- Not audited: {_not_audited_reason(record, errors)}.")
        lines.append(f"- Noise (harness): {noises[record.run_id].text}.")
        lines.append("")
    return lines


def _paired_section(
    session: Session, picks: list[RunRecord], baseline: RunRecord | None
) -> tuple[list[str], dict[str, Any] | None]:
    """The paired tests on validation, as a table. Returns it with the best-of test.

    Empty when no shortlisted run has daily returns stored to test with.
    """
    tests = {r.run_id: lead_test(session, r, baseline, "validation") for r in picks}
    if not any(tests.values()):
        return [], None
    versus = "the baseline" if baseline is not None else "zero"
    lines = [
        f"Is a lead over {versus} more than luck? Two Sharpe ratios measured on the same days "
        "are not independent, so holding each against its own error bar does not answer that. "
        "The harness compares the daily returns of the two, day by day (a paired test, see "
        "`referee/significance.py`). The more a configuration moves with the baseline, the "
        "more precisely its lead is known.",
        "",
        "| Run | Validation Sharpe lead | Standard error | t | p | 95% interval of the lead | "
        "Correlation of daily returns | Reading |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for record in picks:
        test = tests[record.run_id]
        if test is None:
            lines.append(
                f"| {record.run_id} | no paired test: {_no_test_reason(record, baseline)} "
                "| | | | | | |"
            )
            continue
        noise = validation_noise(session, record, baseline)
        words = {"clear": "clear of noise", "within": "within noise", "behind": "not ahead"}
        alike = test.get("correlation")
        lines.append(
            f"| {record.run_id} | {test['lead']:+.2f} | {test['se']:.2f} | "
            f"{test['tstat']:.2f} | {test['p_value']:.2f} | "
            f"{test['ci_low']:+.2f} to {test['ci_high']:+.2f} | "
            f"{'n/a' if alike is None else f'{alike:.2f}'} | "
            f"{words.get(noise.state, 'not measurable')} |"
        )
    pick = picks[0]
    lines += [
        "",
        "p is how often a lead at least this large would turn up if the configuration and "
        f"{'the baseline were' if baseline is not None else 'doing nothing were'} in truth "
        f"equally good. {CLEAR_P_VALUE:g} or less is read as clear of noise, which is the "
        "usual line and still wrong one time in twenty. The standard error allows for "
        "returns on neighbouring days being alike.",
        "",
    ]
    best = best_of(session, picks, baseline, "validation") if len(picks) > 1 else None
    counts = (
        f"The test that counts is the pick's ({pick.run_id}): it was chosen on dev, before "
        "validation was looked at."
    )
    if best is not None:
        counts += (
            f" Taking whichever of the {best['n_candidates']} does best on validation is a "
            f"search of its own. Allowing for it, the strongest lead by t ({best['best']}, t "
            f"{best['best_tstat']:.2f}) has p {best['p_value']:.2f}."
        )
    lines += [counts, ""]
    return lines, best


def _no_test_reason(record: RunRecord, baseline: RunRecord | None) -> str:
    if not record.validation_valid:
        return "the referee flagged its validation result"
    if baseline is not None and not baseline.validation_valid:
        return "the baseline has no valid validation result"
    return (
        "its daily returns, or the baseline's, are not stored (they were scored before "
        "daily returns were kept)"
    )


def _earlier_looks(left_out: list[RunRecord]) -> str | None:
    """What the runs on other data in this workspace add to the counts of looks.

    Results on other data are not comparable and stay out of the tables. But
    when the other data is the same market over the same years (an earlier
    download of the prices, most often), those runs were looks at the same dev
    and validation periods, and leaving them out of the count would make the
    search look shorter than it was.
    """
    on_dev = [r for r in left_out if r.evaluated and not r.baseline]
    on_validation = [r for r in left_out if r.validated and not r.baseline]
    if not on_dev and not on_validation:
        return None
    return (
        f"- Earlier data: {len(left_out)} other run(s) in this workspace were made on other "
        "data (an earlier download of the prices, another universe, or other tickers or "
        f"dates). {len(on_dev)} of them were scored on dev and {len(on_validation)} on "
        "validation. They are left out of the tables and of the counts and luck figures in "
        "this section. If the data differed only by a newer download, they were looks at "
        "these same periods: add them to the counts above when you judge how much searching "
        "a result has survived."
    )


def _earlier_research(session: Session, search: EarlierSearch | None) -> str | None:
    """What the library adds to the counts of tries: research in other workspaces or on other data.

    The tables above hold this workspace's runs on its current data. A result
    that was chosen with earlier results in view has survived a longer search
    than those tables show.
    """
    memory = session.memory
    if memory is None or search is None:
        return None
    scored = memory.scored()
    looks = sum(count for _, _, count in memory.looks)
    if not scored and not looks:
        return None
    text = (
        f"- Earlier research: the library holds {len(scored)} run(s) scored on dev over these "
        "same years in other workspaces or on other data"
        + (f" ({sources(memory)})" if scored else "")
        + f", {looks} of them scored on validation too. They are not in the tables of this "
        "report."
    )
    if search.reruns:
        text += (
            f" {', '.join(search.reruns)} here repeat(s) a configuration from that research, "
            "which was chosen there with those results in view."
        )
    elif search.shown:
        text += " The researcher was shown that research and could build on it."
    else:
        text += (
            " The researcher was not shown any of it, so the search behind this session's "
            f"results is the {search.here} tries counted above. The earlier ones count when "
            "you choose between a result here and a result there."
        )
        if search.repeated:
            text += (
                f" ({', '.join(search.repeated)} here came out the same, code and settings, "
                "as a configuration there; it is one idea and is counted once.)"
            )
    if search.earlier and search.allowance is not None:
        text += (
            f" Counting each configuration once, {search.total} have been scored on dev over "
            f"these years. The best of {search.total} with no real edge lands about "
            f"{search.allowance:.2f} Sharpe above the typical one on a window this long. Where "
            "the earlier tries were on other data that overstates it somewhat, because luck "
            "found on one set of stocks carries over to another only in part."
        )
    older = memory.scored_the_earlier_way()
    if older:
        how = earlier_way_note(older[0].dataset)
        text += (
            f" {len(older)} of the earlier runs were {how}. That window is part of dev as it "
            "is scored now, so each was a look at these years and is counted. Their dev "
            "numbers are for that one window and one fit: do not set them against a result "
            "here, which covers every period with the model fitted again before each."
        )
    same = sum(count for _, same_data, count in memory.looks if same_data)
    if same:
        text += (
            f" {same} of those validation scores were made on these same prices (in another "
            "workspace, or with another kind of book or cost rule): add them to the validation "
            "count above."
        )
    return text


def _ablation_line(
    session: Session, tries: list[RunRecord], baseline: RunRecord | None, dev_days: int | None
) -> str | None:
    """The variants the ablation report scored on dev, and what they do to the count of tries.

    None of them is in a table of this report: a variant is a run trained
    again with a group of inputs scrambled (``agent/ablation.py``), it cannot
    be picked, and no researcher saw it. But a table of them is made to
    choose the inputs of a search, which is a choice made on dev.
    """
    search = earlier_search(session, dev_days)
    here = search.ablation_here if search is not None else ablation_here_count(session)
    before = search.ablation_earlier if search is not None else 0
    if not here + before:
        return None
    where = []
    if here:
        where.append(f"{here} in this workspace on this data")
    if before:
        where.append(f"{before} in earlier research on file in the library")
    runs = search.total if search is not None else len(tries)
    total = runs + here + before
    if search is not None:
        allowance = search.allowance_with_ablation
    else:
        allowance = luck_allowance(total, dev_days, typical_lead_error(session, tries, baseline))
    text = (
        f"- Input comparisons: `python -m agent.ablation` scored {here + before} variant(s) of "
        f"a run on dev, each with a group of inputs scrambled ({', '.join(where)}). None of "
        "them could be picked or shortlisted and no researcher was shown them, so they are not "
        "among the tries counted above. If the inputs of this search were chosen from such a "
        f"table, they are tries all the same: with them, {total} configurations have been "
        "scored on dev over these years"
    )
    if allowance is not None:
        text += (
            f", and the best of {total} with no real edge lands about {allowance:.2f} Sharpe "
            "above the typical one"
        )
    return text + "."


def _trust_section(
    session: Session,
    order: list[RunRecord],
    baseline: RunRecord | None,
    test_start: str,
    left_out: list[RunRecord] | None = None,
) -> list[str]:
    """How much luck and hindsight could be in the numbers above.

    ``left_out`` are the runs in the log that were made on other data.
    """
    lines = ["## How much to trust this", ""]
    picks = [r for r in order if r.validated and not r.baseline]
    reference = picks + ([baseline] if baseline is not None else [])

    paired, best_validation = _paired_section(session, picks, baseline) if picks else ([], None)
    lines += paired

    val_days = _days(reference, "validation")
    val_error = sharpe_standard_error(val_days or 0)
    if picks and val_error is not None:
        if paired:
            scale = (
                f"One Sharpe ratio measured on that window ({val_days} trading days) has a "
                f"standard error of about {val_error:.2f}; the standard error of a lead over "
                "the baseline is in the table above."
            )
        else:
            scale = (
                "No paired test against the baseline could be made: no usable daily "
                "validation returns are stored for these runs or for the baseline (runs "
                "scored before daily returns were kept have none, and validation is not "
                "scored twice). As a rule of thumb instead: a Sharpe measured on that window "
                f"({val_days} trading days) has a standard error of about {val_error:.2f}, so "
                "a lead over the baseline smaller than that is within noise."
            )
        if best_validation is not None:
            luck = "the table above says what the best of them is worth once that is allowed for"
        else:
            best_of_k = luck_allowance(len(picks), val_days)
            luck = f"luck alone lifts the best of {len(picks)} by about {best_of_k:.2f}"
        lines.append(
            f"- Validation: {len(picks)} configuration(s) have been scored there on this data, "
            f"over all sessions, each once. {scale} The pick's number is a fair "
            "estimate, because it was chosen on dev. Choosing the best of the shortlist by "
            f"its validation score is not: {luck}. Running further sessions until validation "
            "looks good is the same mistake one level up, and every new shortlist entry adds "
            "a look."
        )
    else:
        lines.append("- Validation: nothing has been scored there yet.")

    dev_days = _days(order, "dev")
    dev_error = sharpe_standard_error(dev_days or 0)
    tries = [r for r in order if not r.baseline]
    if tries and dev_error is not None:
        best_dev = best_of(session, tries, baseline, "dev")
        if best_dev is not None and best_dev["n_candidates"] == 1:
            search = (
                f"The one try, {best_dev['best']}, leads the baseline by "
                f"{best_dev['best_lead']:+.2f} Sharpe (t {best_dev['best_tstat']:.2f} in the "
                f"paired test). With no real edge a lead that strong turns up in "
                f"{best_dev['p_value']:.0%} of histories."
            )
        elif best_dev is not None:
            search = (
                "Measured in its own standard errors, the strongest lead over the baseline "
                f"there is {best_dev['best']}'s ({best_dev['best_lead']:+.2f} Sharpe, t "
                f"{best_dev['best_tstat']:.2f} in the paired test). If none of the "
                f"{tries_tested(best_dev)} had any edge over the baseline, the best of them "
                f"would still look at least that strong in {best_dev['p_value']:.0%} of "
                "histories. (The tries' daily returns are redrawn together, so variations of "
                "one idea count as alike.)"
            )
        else:
            # In a buy-only session, the error of a lead over the market where
            # some of the tries have a paired test (see agent/paired.py).
            lead_error = typical_lead_error(session, tries, baseline)
            luck = luck_allowance(len(tries), dev_days, lead_error)
            scale = (
                f"a lead over the market has a standard error of about {lead_error:.2f} "
                "(buy-only books all move with the market, so far less than a Sharpe ratio "
                "on its own)"
                if lead_error is not None
                else f"a Sharpe has a standard error of about {dev_error:.2f}"
            )
            search = (
                f"On that window ({dev_days} trading days) {scale}, and the best of "
                f"{len(tries)} tries with no real edge would still come out about {luck:.2f} "
                "above the typical one (less if the tries are variations of one idea)."
            )
        before = earlier_search(session, dev_days)
        longer = (
            " These figures count the tries in the tables of this report only; see Earlier "
            "research below."
            if before is not None and before.earlier and before.builds_on_it
            else ""
        )
        lines.append(
            f"- Dev: {len(tries)} configuration(s) were scored there, and the researcher saw "
            f"every result. {search}{longer} Dev numbers are for steering, not for believing."
        )
    research = _earlier_research(session, earlier_search(session, dev_days))
    if research:
        lines.append(research)
    ablated = _ablation_line(session, tries, baseline, dev_days)
    if ablated:
        lines.append(ablated)
    # This workspace's own runs on other data are part of that research when
    # the library could place them. The rest are counted here as before.
    on_file = session.memory.own_run_ids() if session.memory is not None else set()
    earlier = _earlier_looks([r for r in left_out or [] if r.run_id not in on_file])
    if earlier:
        lines.append(earlier)
    not_isolated = _not_isolated_line(order)
    if not_isolated:
        lines.append(not_isolated)
    lines += [
        "- Hindsight: the LLM has read about these years. Its code never saw a ticker name "
        "and was not allowed to name a date, which stops the obvious ways of using that. It "
        "is not watertight: code can still work out roughly where it is in history (by "
        "counting days from the start of the data, say), and the choice of ideas can be "
        "coloured by knowing what worked. Only results on data from after the model's "
        "training cutoff are free of that.",
        f"- The test period (from {test_start}) has not been touched. Use it once, on one "
        "chosen configuration. If it lies before the model's training cutoff, the hindsight "
        "caveat applies to it too.",
        "- Sharpe, CAGR, drawdown and turnover are after the referee's trading costs. "
        "In-sample IC is measured on the last and longest fit window against the run's own "
        "label horizon and is shown only to spot overfitting.",
        "",
    ]
    return lines


def _not_isolated_line(records: list[RunRecord]) -> str | None:
    """A caveat for runs whose features were all computed in one process, if there are any."""
    marked = [
        record.run_id
        for record in records
        if is_off(record.train.get("isolation"))
        or is_off((record.train.get("validation_fit") or {}).get("isolation"))
    ]
    if not marked:
        return None
    first = next(
        note
        for record in records
        for note in (
            record.train.get("isolation"),
            (record.train.get("validation_fit") or {}).get("isolation"),
        )
        if is_off(note)
    )
    shown = ", ".join(marked[:12]) + (f" and {len(marked) - 12} more" if len(marked) > 12 else "")
    return (
        f"- A guard was not in force for {len(marked)} of the runs above ({shown}): their "
        "features were computed in one process, not in a process of its own for every "
        f"computation ({first}). The look-ahead checks ran, but in one process code that keeps "
        "a result from one call to the next can pass them. The auditor was told for each run "
        "it read. If that was not meant, see 'A process for every computation' in "
        "agent/README.md, and run `python -m agent.sanity`, whose last cheat shows whether "
        "the processes work on this machine."
    )


def _dev_periods_line(session: Session) -> str:
    """The dev periods this session scored, or why that cannot be said."""
    try:
        used = session.dev_periods()
    except Exception as exc:
        return f"not known ({exc})"
    note = session.periods_note()
    return "; ".join(f"{p.start} to {p.end} (model fitted up to {p.fit_end})" for p in used) + (
        f". {note}." if note else "."
    )


def costs_line(session: Session) -> str:
    """What a trade costs in this session's backtests, for the head of the report."""
    note = session.backend.cost_note
    if not note:
        return "the same for every stock (the referee's flat rate per dollar traded)."
    return f"by stock: {note}."


def build_report(session: Session, outcome: dict[str, Any] | None = None) -> str:
    cfg, splits, budget = session.config, session.splits, session.budget
    outcome = outcome or {}
    all_runs = session.log.runs()
    try:
        data_tag: str | None = session.data_tag()
    except Exception:
        data_tag = None
    runs = on_data(all_runs, data_tag)
    metric = cfg.rank_by
    order = ranked(runs, metric)
    baseline = latest_baseline(runs)

    lines: list[str] = ["# Research report", ""]
    if session.backend.synthetic:
        lines += [
            "> **Demo run on synthetic prices.** These numbers say nothing about real markets.",
            "",
        ]
    lines += [
        f"- Goal: {cfg.goal}",
        f"- Written: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Data: {session.backend.name}",
        f"- Universe: {session.backend.universe_note(cfg.universe)}.",
        f"- Book: {rules_text(cfg.book, None)}. Baseline: {baseline_label(baseline, cfg.book)}.",
        *column_group_lines(session),
        f"- Trading costs: {costs_line(session)}",
        f"- Splits: {splits.describe()}",
        f"- Dev periods: {_dev_periods_line(session)}",
        f"- Model: {cfg.model}",
        f"- Training runs this session: {budget.runs_used} of {cfg.max_runs}",
    ]
    if budget.reported_usd is not None:
        lines.append(
            f"- Spend this session: ${budget.reported_usd:.4f} of ${cfg.budget_usd:.2f} "
            f"(as reported by Claude Code; our own estimate was ${budget.estimated_usd:.4f})"
        )
    else:
        lines.append(
            f"- Spend this session: about ${budget.estimated_usd:.4f} of ${cfg.budget_usd:.2f} "
            "(estimated from token usage)"
        )
    audit_outcome = outcome.get("audit") or {}
    if audit_outcome.get("audited") or audit_outcome.get("spent_usd"):
        lines.append(
            f"- Audit this session: {len(audit_outcome.get('audited') or [])} configuration(s) "
            f"reviewed by {audit_outcome.get('model') or cfg.audit_model}, about "
            f"${float(audit_outcome.get('spent_usd') or 0.0):.4f} of "
            f"${cfg.audit_budget_usd:.2f}"
        )
    if session.memory is not None:
        lines.append(
            f"- Library: {cfg.memory_dir}. Earlier research there is counted in this report. "
            + (
                "It was shown to the researcher (`--recall`)."
                if was_shown(session)
                else "It was not shown to the researcher."
            )
        )
    elif session.memory_error:
        lines.append(
            f"- Library: could not be read ({_cell(session.memory_error, 200)}), so the counts "
            "of tries in this report cover this workspace only."
        )
    if cfg.references:
        lines.append("- Reading list: given to the researcher (`--references`).")
    if outcome.get("stop_reason"):
        lines.append(f"- Session ended: {outcome['stop_reason']}")
    lines += search_lines(session)
    lines.append("")

    reruns = reruns_by_run(session.log)
    lines += _rerun_section(runs, reruns, metric)
    qualified, none_qualified = contenders(session)
    lines += _validation_section(
        session, order, baseline, metric, cfg.shortlist, qualified, none_qualified, reruns
    )
    for run_id, error in (outcome.get("shortlist_errors") or {}).items():
        lines += [f"Could not score {run_id} on validation: {_cell(error, 300)}", ""]
    lines += trade_rules_section(session, order, baseline)
    lines += _audit_section(session, order, baseline, cfg.audit, audit_outcome)
    left_out = [record for run_id, record in all_runs.items() if run_id not in runs]
    lines += _trust_section(session, order, baseline, splits.test_start, left_out)

    lines += [f"## All configurations, ranked on dev by {metric}", ""]
    if not order:
        lines += ["No configuration has been evaluated yet.", ""]
    else:
        lines += [
            f"| Rank | Run | Strategy | Model | Sharpe | IC | CAGR | Max DD | Turnover | "
            f"vs baseline ({metric}) | Paired t | In-sample IC | Hypothesis |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for position, record in enumerate(order, 1):
            dev_test = lead_test(session, record, baseline, "dev") if baseline else None
            lines.append(
                f"| {position} | {record.run_id} | {_cell(record.strategy_file, 60)} | "
                f"{record.model} | {_num(record.metric('sharpe'))} | "
                f"{_num(record.metric('ic'), 4)} | {_pct(record.metric('cagr'))} | "
                f"{_pct(record.metric('max_drawdown'))} | {_num(record.metric('turnover'), 1)} | "
                f"{_versus(record, baseline, metric, 'dev')} | "
                f"{_num(dev_test['tstat'], 2) if dev_test else 'n/a'} | "
                f"{_num(record.train.get('train_ic'), 4)} | {_cell(record.hypothesis)} |"
            )
        lines.append("")
        if baseline is not None:
            lines += [
                "Paired t is the Sharpe lead over the baseline on dev divided by its standard "
                "error, from the two strategies' daily returns. Below about 1.6 a lead is not "
                "distinguishable from luck, and that is before allowing for the number of "
                "tries.",
                "",
            ]
        best = order[0]
        if baseline is not None and best.run_id != baseline.run_id:
            lines.append(
                f"Best on dev: **{best.run_id}** with {metric} {_num(best.metric(metric))}, "
                f"against {_num(baseline.metric(metric))} for the baseline "
                f"({baseline_label(baseline)}, {baseline.run_id})."
            )
        elif baseline is not None:
            lines.append(
                f"Nothing tried so far beats the baseline ({baseline_label(baseline)}) on dev."
            )
        lines.append("")
        lines += _period_table(session, order, baseline, metric, "dev")

    lines += _blend_section(runs)
    flagged = [r for r in runs.values() if r.evaluated and not r.valid]
    if flagged:
        lines += ["## Flagged invalid by the referee (not ranked)", ""]
        for record in flagged:
            flags = (record.metrics or {}).get("flags") or []
            lines.append(
                f"- {record.run_id} ({_cell(record.strategy_file, 60)}): {_cell(flags, 300)}"
            )
        lines.append("")

    ranked_ids = {r.run_id for r in order}
    unranked = [r for r in runs.values() if r.valid and r.run_id not in ranked_ids]
    if unranked:
        lines += [
            f"## Evaluated, but with no usable {metric} (not ranked)",
            "",
            ", ".join(r.run_id for r in unranked) + ". See the run details below.",
            "",
        ]

    failed = [r for r in runs.values() if r.status == "failed"]
    if failed:
        lines += ["## Failed or rejected runs", ""]
        for record in failed:
            reason = (record.error or "").strip().splitlines()[0] if record.error else "unknown"
            lines.append(
                f"- {record.run_id} ({record.model} on {_cell(record.strategy_file, 60)}): "
                f"{_cell(reason, 300)}"
            )
        lines.append("")

    pending = [r for r in runs.values() if r.status == "trained" and not r.evaluated]
    if pending:
        lines += [
            "## Trained but never evaluated",
            "",
            ", ".join(r.run_id for r in pending),
            "",
        ]

    blocked = [e for e in session.log.blocked() if e.get("session") == session.session_id]
    lines += ["## Guard events this session", ""]
    if blocked:
        lines.append(f"The guard refused {len(blocked)} tool call(s):")
        lines.append("")
        for event in blocked[:30]:
            who = "the auditor, " if event.get("agent") == "auditor" else ""
            lines.append(
                f"- {who}`{_cell(event.get('tool'), 60)}`: {_cell(event.get('reason'), 240)}"
            )
        if len(blocked) > 30:
            lines.append(f"- (and {len(blocked) - 30} more in the log)")
    else:
        lines.append("The guard refused no tool calls.")
    lines.append("")

    notes = session.log.notes()
    if notes:
        lines += [
            "## Researcher's notes",
            "",
            "Written by the LLM. They are its reasoning, not verified results.",
            "",
        ]
        for note in notes[-40:]:
            ref = ""
            if note.get("run_id"):
                verdict = f", hypothesis {note['verdict']}" if note.get("verdict") else ""
                ref = f" ({note['run_id']}{verdict})"
            lines.append(f"- {str(note.get('ts', ''))[:16]}{ref}: {_cell(note.get('text'), 1200)}")
        lines.append("")

    if outcome.get("final_text"):
        lines += ["## Researcher's closing summary", "", str(outcome["final_text"]).strip(), ""]

    if runs:
        lines += ["## Run details", ""]
        for record in runs.values():
            status = "evaluated" if record.evaluated else record.status
            features = record.train.get("features") or []
            lines += [
                f"### {record.run_id}{' (baseline)' if record.baseline else ''}",
                "",
                f"- Status: {status}",
                *_run_identity(record),
            ]
            if features:
                lines.append(f"- Features ({len(features)}): {_cell(', '.join(features), 400)}")
            if record.hypothesis:
                lines.append(f"- Hypothesis: {_cell(record.hypothesis, 600)}")
            refit = record.train.get("validation_fit") or {}
            if refit.get("ok") is False:
                lines.append(
                    "- The fit for validation failed, so this run cannot be "
                    f"shortlisted: {_cell(refit.get('error'), 400)}"
                )
            fits = [f for f in record.train.get("periods") or [] if isinstance(f, dict)]
            if len(fits) > 1:
                lines.append(
                    "- Fitted for dev "
                    + f"{len(fits)} times: "
                    + "; ".join(
                        f"up to {f.get('fit_end')} ({f.get('n_train_rows')} rows) for the period "
                        f"from {f.get('start')}"
                        for f in fits
                    )
                )
            for label, metrics in (("Dev", record.metrics), ("Validation", record.validation)):
                if not metrics:
                    continue
                shown = {
                    k: v
                    for k, v in metrics.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                lines.append(
                    f"- {label}: "
                    + ", ".join(f"{k} {_num(float(v), 4)}" for k, v in sorted(shown.items()))
                )
            lines.append("")

    other = len(all_runs) - len(runs)
    if other:
        lines += [
            f"_{other} run(s) in the log used a different dataset or different splits and are "
            "left out of this report because their results are not comparable._",
            "",
        ]
    return "\n".join(lines)


def runs_on_other_data_only(session: Session) -> int:
    """How many runs the log holds when none of them was made on the current data, else 0.

    That is a workspace whose data has changed under it: the prices were
    downloaded again, the code that identifies a dataset changed, or the
    command names another universe, other tickers or another start. A report
    written now would be empty.
    """
    runs = session.log.runs()
    if not runs:
        return 0
    try:
        tag = session.data_tag()
    except Exception:
        return 0  # no prices to compare with: the report then shows every run
    return 0 if on_data(runs, tag) else len(runs)


def set_aside_report(session: Session) -> Path | None:
    """Move the existing report out of the way, under a name that says what it is.

    For a new session in a workspace whose runs were all made on other data:
    its report is about those runs and is the only readable record of them, so
    the new report must not replace it.
    """
    path = session.config.report_path
    if not path.is_file():
        return None
    kept = path.with_name("report_earlier_data.md")
    number = 2
    while kept.exists():
        kept = path.with_name(f"report_earlier_data_{number}.md")
        number += 1
    path.rename(kept)
    return kept


def column_group_lines(session: Session) -> list[str]:
    """Per group of columns: whether strategies could read it, and under which rule."""
    active = {group.spec.key: group for group in session.column_groups()}
    lines = []
    for key, spec in SPECS.items():
        label = f"{spec.label[0].upper()}{spec.label[1:]}"
        if key not in active:
            lines.append(f"- {label}: not used.")
            continue
        group = active[key]
        caution = f" **Caution.** {spec.caution}" if spec.caution else ""
        lines.append(
            f"- {label}: available to strategies, next to prices and volume. {group.rule}. "
            f"Source: {group.source.rstrip('.')}.{caution}"
        )
    return lines


def write_report(session: Session, outcome: dict[str, Any] | None = None) -> str:
    text = build_report(session, outcome)
    path = session.config.report_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text

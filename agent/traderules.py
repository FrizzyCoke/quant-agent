"""Other trade rules for a run that is already trained: a new run on the same scores.

A trained run is a set of scores, one per ticker and day. How they are traded
(which part of the ranking is held, how the money is spread, how often the
book is changed) is a second decision, made by the rules in
``referee/portfolio.py``. Every run starts with the standard rules of its
session (``agent/book.py``). The researcher's ``trade_rules`` tool tries
others: it makes a new run that uses the stored scores of an existing one,
dev and validation alike, and is scored on dev with the rules asked for.

What the harness holds to:

* **Other rules are a try.** The new run costs a run of the budget, gets a
  run id, is ranked with every other run and is counted wherever tries are
  counted. Twenty sets of rules on one model are twenty looks at dev.
* **Nothing is trained and no strategy code runs.** The scores are copied as
  they are, so a run and the runs made from it differ in the rules only, and
  the difference between their results is the effect of the rules.
* **The kind of book is the session's.** A buy-only session stays buy-only:
  ``side`` is not for the researcher to set.
* **Validation stays out of sight.** The copied validation scores are looked
  at only if the new run makes the shortlist, with the rules it was given
  on dev.

This module also has the text that says how a run was traded and how it did
against the market, for the researcher (dev only) and for the human's report.
"""

from __future__ import annotations

import copy
import json
import math
import shutil
from typing import Any

import numpy as np

from referee.portfolio import (
    MAX_BAND,
    MAX_HOLD,
    MAX_REBALANCE_EVERY,
    MIN_MAX_WEIGHT,
    RISKS,
    RULE_HELP,
    RULE_KEYS,
    WEIGHTINGS,
    check_rules,
    describe_rules,
)

from .blend import BLEND_FILE, check_under_rules, is_blend
from .book import (
    baseline_label,
    is_long_only,
    is_market,
    rules_of,
    rules_text,
    run_fingerprint,
    starting_rules,
)
from .paired import stored_returns
from .research_log import RunRecord, on_data
from .runner import DEV_PREDICTIONS, VALIDATION_PREDICTIONS
from .session import Session
from .training import RequestError, TrainOutcome, _claim_run_dir, _trained_run, evaluate_run

TRADING_DAYS_PER_YEAR = 252
# What the researcher may set. The side of the book belongs to the session.
SETTINGS = tuple(key for key in RULE_KEYS if key != "side")
# Files of a run folder that say what the scores are, copied along with them.
_COPIED_FILES = ("strategy.py", "blend.json")


def schema(book: str) -> dict[str, Any]:
    """The input schema of the ``trade_rules`` tool for a session of this book."""
    standard = starting_rules(book)
    most = MAX_HOLD[standard["side"]]

    def default(key: str) -> str:
        value = standard[key]
        return "none" if value is None else f"{value:g}" if isinstance(value, float) else str(value)

    def text(key: str) -> str:
        return f"{RULE_HELP[key][0].upper()}{RULE_HELP[key][1:]}. Standard: {default(key)}."

    return {
        "type": "object",
        "properties": {
            "run_id": {
                "type": "string",
                "description": "The trained run whose scores are traded, e.g. r003.",
            },
            "hold": {
                "type": "number",
                "exclusiveMinimum": 0,
                "maximum": most,
                "description": text("hold") + f" A share between 0 and {most:g}.",
            },
            "keep": {
                "type": "number",
                "exclusiveMinimum": 0,
                "maximum": most,
                "description": text("keep")
                + (
                    " Left out, it is the standard or hold, whichever is larger."
                    if standard["keep"] > standard["hold"]
                    else " Left out, it is the same as hold: no buffer."
                ),
            },
            "weighting": {
                "type": "string",
                "enum": list(WEIGHTINGS),
                "description": text("weighting"),
            },
            "risk": {"type": "string", "enum": list(RISKS), "description": text("risk")},
            "max_weight": {
                "type": "number",
                "minimum": MIN_MAX_WEIGHT,
                "maximum": 1,
                "description": text("max_weight"),
            },
            "rebalance_every": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_REBALANCE_EVERY,
                "description": text("rebalance_every"),
            },
            "band": {
                "type": "number",
                "minimum": 0,
                "maximum": MAX_BAND,
                "description": text("band"),
            },
            "hypothesis": {
                "type": "string",
                "description": (
                    "One or two sentences: why these rules should suit these scores, and "
                    "what you expect to change."
                ),
            },
        },
        "required": ["run_id", "hypothesis"],
        "additionalProperties": False,
    }


def rules_asked_for(book: str, args: dict[str, Any]) -> dict[str, Any]:
    """The complete rules a call of the tool asks for: the standard book with its changes.

    A setting that is left out keeps its standard value, not the value of the
    run the scores come from, so a call says everything that is not standard.
    Raises RequestError for rules that cannot be.
    """
    rules = starting_rules(book)
    given = {key: args[key] for key in SETTINGS if args.get(key) is not None}
    if not given:
        raise RequestError(
            "name at least one setting to change: " + ", ".join(SETTINGS) + ". Settings you "
            "leave out keep their standard value."
        )
    buffered = rules["keep"] > rules["hold"]  # the standard book keeps names past its edge
    rules.update(given)
    if "keep" not in given:
        # The standard buffer, unless more than that is held in the first
        # place. A standard book without a buffer gets none from a change of
        # hold either: keep follows hold.
        try:
            hold = float(rules["hold"])
            rules["keep"] = max(float(rules["keep"]), hold) if buffered else hold
        except (TypeError, ValueError):
            pass  # hold is not a number; check_rules says so below
    try:
        return check_rules(rules, to_trade=True)
    except ValueError as exc:
        raise RequestError(str(exc)) from exc


def _scores_owner(runs: dict[str, RunRecord], record: RunRecord) -> RunRecord:
    """The run whose scores ``record`` holds: itself, or the run it was made from."""
    origin = runs.get(record.based_on or "")
    return origin if origin is not None and origin.status == "trained" else record


def variants(runs: dict[str, RunRecord], record: RunRecord) -> list[RunRecord]:
    """Every run that trades the same stored scores as ``record``, itself included."""
    owner = _scores_owner(runs, record).run_id
    return [
        r
        for r in runs.values()
        if r.status == "trained" and (r.run_id == owner or r.based_on == owner)
    ]


def _check_cap_against_list(session: Session, rules: dict[str, Any]) -> None:
    """Refuse a ``max_weight`` that no choice of names from this session's list can fill.

    A side of the book is given its share of the capital (all of it buy-only,
    half each long-short) and no name takes more than the cap, so a side
    holding k names has at most k times the cap invested. The most names a
    side can ever hold is every stock of the list buy-only, and half of them
    on each side long-short: with n stocks that is a book of at most n times
    the cap either way. Below 1/n the rest sits in cash on every day,
    whatever ``hold`` is, and that is a smaller bet, not other rules.

    A cap that is only too tight for the names these rules hold (a tenth in
    each of five names) is let through, as before: the result says how much
    of the capital was invested.
    """
    cap = rules.get("max_weight")
    if cap is None:
        return
    names = int(session.prices().index.get_level_values("ticker").nunique())
    if names and cap * names < 1.0 - 1e-9:
        raise RequestError(
            f"max_weight {cap:g} cannot give an invested book here: this session has {names} "
            f"stocks, and with at most {cap:.3g} of the capital in each, even a book that "
            f"holds every one of them has only {cap * names:.1%} of the capital at work. The "
            f"rest would sit in cash on every day. The smallest cap that can fill a book of "
            f"this list is {1.0 / names:.3g}, and one that holds fewer names needs more: at "
            "least the side's share of the capital divided by the names it holds."
        )


def apply_rules(
    session: Session, run_id: str, args: dict[str, Any], hypothesis: str = ""
) -> TrainOutcome:
    """Make a run that trades the scores of ``run_id`` by other rules, and score it on dev.

    Blocking; call from a worker thread. Raises RequestError when it cannot be
    done; nothing was made then and no budget was used.
    """
    cfg = session.config
    book = cfg.book
    if cfg.rank_by == "ic":
        # The IC is of the scores: how well they order the stocks, whatever
        # is then bought. Every way of trading the same scores has the same
        # IC, so here each would cost a run, count as a try, and tie exactly
        # with the run it was made from. (For the same reason a buy-only
        # session cannot be ranked by IC at all: see Session.create.)
        raise RequestError(
            "this session ranks its runs by ic, the information coefficient of the scores, "
            "and trade rules do not change the scores: a run made here would have exactly the "
            "IC of the run it comes from, and would cost a training run and count as a try "
            "for nothing. Nothing was made and no budget was used. To compare ways of trading "
            "the same scores, the session has to be ranked by sharpe or cagr (--rank-by)."
        )
    parent = _trained_run(session, run_id)
    data_tag = session.data_tag()
    if parent.data_tag != data_tag:
        raise RequestError(
            f"{run_id} was made on other data than this session's, so its scores cannot be "
            "traded here. Train it again first."
        )
    if is_market(parent):
        raise RequestError(
            f"{run_id} is the market baseline: every stock has the same score there, so there "
            "is no ranking to trade by other rules. Use a run you trained."
        )
    rules = rules_asked_for(book, args)
    _check_cap_against_list(session, rules)
    runs = session.log.runs()
    owner = _scores_owner(runs, parent)
    if rules == rules_of(book, owner.trade_rules):
        standard = "the standard rules" if owner.trade_rules is None else "the rules"
        raise RequestError(
            f"these are {standard} {owner.run_id} is already scored with "
            f"({describe_rules(rules)}). Change at least one setting."
        )
    # The scores are the owner's. A run without rules of its own has a
    # fingerprint that stands for its scores alone; one with rules (a rerun of
    # a run that had some) recorded the fingerprint of its scores beside it.
    scores_mark = (
        owner.fingerprint
        if owner.trade_rules is None
        else owner.scores_fingerprint or f"of:{owner.fingerprint}"
    )
    mark = run_fingerprint(book, scores_mark, rules)
    previous = session.log.find_fingerprint(mark)
    if previous is not None:
        if not previous.evaluated:
            previous, _ = evaluate_run(session, previous.run_id)
        return TrainOutcome(
            ok=True,
            reused=True,
            record=previous,
            message=(
                f"These scores were already traded by exactly these rules as "
                f"{previous.run_id}; no budget used. Change a setting to try something new."
            ),
        )
    blocked = session.budget.training_blocked_reason()
    if blocked:
        return TrainOutcome(ok=False, message=blocked)

    source_dir = cfg.runs_dir / owner.run_id
    dev_scores = source_dir / DEV_PREDICTIONS
    if not dev_scores.is_file() or dev_scores.is_symlink():
        raise RequestError(f"the stored dev scores of {owner.run_id} are missing")
    # The comparison the new run is read against: the same scores, standard rules.
    if not owner.evaluated:
        evaluate_run(session, owner.run_id)

    new_id, out_dir = _claim_run_dir(session)
    session.budget.use_run()
    shutil.copyfile(dev_scores, out_dir / DEV_PREDICTIONS)
    for name in (VALIDATION_PREDICTIONS, *_COPIED_FILES):
        path = source_dir / name
        # No validation scores there (its fit for validation failed) means none
        # here, and the run cannot be shortlisted, like the run it comes from.
        if path.is_file() and not path.is_symlink():
            shutil.copyfile(path, out_dir / name)
    # What the harness recorded when the scores were made still describes them.
    train = copy.deepcopy(owner.train)
    if is_blend(owner):
        # All but one thing: a blend may take a place on the shortlist when it
        # was ahead of its best member on the last dev period. That was found
        # with both traded by the standard rules, and is found again here
        # with both traded by the new ones.
        train["blend"] = check_under_rules(session, owner, rules)
        try:
            (out_dir / BLEND_FILE).write_text(
                json.dumps(train["blend"], indent=2, default=str), encoding="utf-8"
            )
        except OSError:
            pass  # the log has it; the file is a copy for the human
    session.log.append(
        "run",
        run_id=new_id,
        status="trained",
        strategy_file=owner.strategy_file,
        fingerprint=mark,
        data_tag=data_tag,
        model=owner.model,
        params=copy.deepcopy(owner.params),
        target=owner.target,
        horizon=owner.horizon,
        smooth_halflife=owner.smooth_halflife,
        hypothesis=hypothesis[:1000],
        baseline=False,
        error=None,
        train=train,
        trade_rules=rules,
        based_on=owner.run_id,
        scores_fingerprint=scores_mark,
    )
    record, _ = evaluate_run(session, new_id)
    return TrainOutcome(
        ok=True,
        record=record,
        message=f"Made {new_id}: the scores of {owner.run_id}, traded by other rules.",
    )


# --- how a run was traded, and how it did against the market ---------------------------
def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _metrics(record: RunRecord, split: str) -> dict[str, Any]:
    valid = record.valid if split == "dev" else record.validation_valid
    found = record.metrics if split == "dev" else record.validation
    return found if valid and isinstance(found, dict) else {}


def cost_per_year(record: RunRecord, split: str = "dev") -> float | None:
    """What trading took from the yearly return: growth before costs less growth after."""
    metrics = _metrics(record, split)
    before, after = _number(metrics.get("cagr_gross")), _number(metrics.get("cagr"))
    return None if before is None or after is None else before - after


def book_summary(record: RunRecord, split: str = "dev") -> dict[str, float] | None:
    """The referee's summary of the book a result was made with, or None if it gave none."""
    found = _metrics(record, split).get("book")
    if not isinstance(found, dict):
        return None
    summary = {key: _number(value) for key, value in found.items()}
    return summary if summary.get("long_names") is not None else None


def against_market(
    session: Session, record: RunRecord, baseline: RunRecord | None, split: str = "dev"
) -> dict[str, float] | None:
    """A buy-only run next to the market on ``split``, from the two series of daily returns.

    ``beta`` is how much the run moved when the market moved by one: above 1,
    it swings more than the market and so gains more in a rising one without
    any skill in picking. ``alpha`` is the yearly return that is left once
    that is taken out (the mean daily return less beta times the market's,
    times 252). ``active_risk`` is the yearly standard deviation of the
    difference between the two. None when the baseline is not the market, or
    when the daily returns of either are not stored.
    """
    if baseline is None or record.baseline or not is_market(baseline):
        return None
    ours = stored_returns(session, record, split)
    market = stored_returns(session, baseline, split)
    if ours is None or market is None:
        return None
    both = ours.to_frame("run").join(market.rename("market"), how="inner").dropna()
    if len(both) < 20:
        return None
    variance = float(both["market"].var(ddof=1))
    if not variance > 0:
        return None
    beta = float(both["run"].cov(both["market"])) / variance
    alpha = float(both["run"].mean() - beta * both["market"].mean()) * TRADING_DAYS_PER_YEAR
    spread = both["run"] - both["market"]
    return {
        "beta": beta,
        "alpha": alpha,
        "active_risk": float(spread.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)),
        "correlation": float(both["run"].corr(both["market"])),
    }


def _pct(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:+.1f}%" if signed else f"{value * 100:.1f}%"


def book_lines(
    session: Session, record: RunRecord, baseline: RunRecord | None, split: str = "dev"
) -> list[str]:
    """How a result was traded and, in a buy-only session, how it did against the market.

    Text for the researcher (``split="dev"``) and for the report. Empty for a
    result from the referee's own long-short book, which has no summary.
    """
    lines: list[str] = []
    book = session.config.book
    summary = book_summary(record, split)
    if summary is not None:
        held = f"{_names(summary['long_names'])} held on an average day"
        if summary.get("short_names"):
            held = (
                f"{_names(summary['long_names'])} long and {summary['short_names']:.0f} short "
                "on an average day"
            )
        cost = cost_per_year(record, split)
        costs = "" if cost is None else f"; trading cost about {_pct(cost)} a year"
        invested = f"{_pct(summary.get('gross'))} of the capital invested on average"
        lowest = summary.get("lowest_gross")
        if lowest is not None and lowest < 0.95 * (summary.get("gross") or 0):
            invested += f" ({_pct(lowest)} on the day with the least)"
        tilt = summary.get("largest_tilt")
        if summary.get("short_names") and tilt is not None and tilt > 0.02:
            invested += (
                f", at the most {_pct(tilt)} more on one side than on the other (a bet on the "
                "market's direction that the rules leave in: prices drifting between two "
                "looks at the ranking, or a band that leaves positions off their targets)"
            )
        lines.append(
            f"Trade rules: {rules_text(book, record.trade_rules)}. {held}, {invested}, largest "
            f"single position {_pct(summary.get('largest_position'))}{costs}."
        )
    relation = against_market(session, record, baseline, split)
    if relation is not None and baseline is not None:
        ours, theirs = _metrics(record, split), _metrics(baseline, split)
        lines.append(
            f"Against the market ({baseline.run_id}, every stock in equal amounts): "
            f"{_pct(_number(ours.get('cagr')))} a year against "
            f"{_pct(_number(theirs.get('cagr')))}, worst fall "
            f"{_pct(_number(ours.get('max_drawdown')))} against "
            f"{_pct(_number(theirs.get('max_drawdown')))}. Beta {relation['beta']:.2f}: with the "
            f"market's swings taken out, {_pct(relation['alpha'], signed=True)} a year is left "
            "(alpha). A book that only swings more than the market (beta above 1) earns more "
            "in rising years without picking anything well; the Sharpe ratio and alpha do not "
            "reward that."
        )
    return lines


def same_scores_lines(session: Session, record: RunRecord) -> list[str]:
    """For a run made by the tool: the run its scores come from, and the tries on them."""
    runs = on_data(session.log.runs(), session.data_tag())
    owner = _scores_owner(runs, record)
    family = variants(runs, record)
    if record.based_on is None and len(family) < 2:
        return []
    metric = session.config.rank_by
    lines = []
    if record.based_on is not None and owner.run_id != record.run_id and owner.valid:
        lines.append(
            f"Same scores under {owner.run_id}'s rules "
            f"({describe_rules(rules_of(session.config.book, owner.trade_rules))}): {metric} "
            f"{_fmt(owner.metric(metric))}, turnover {_fmt(owner.metric('turnover'), 1)}x a "
            f"year. Under these rules: {metric} {_fmt(record.metric(metric))}, turnover "
            f"{_fmt(record.metric('turnover'), 1)}x. The difference is the rules alone."
        )
    if len(family) > 1:
        lines.append(
            f"{len(family)} sets of trade rules have now been scored on these scores "
            f"({', '.join(r.run_id for r in family)}). Each is a try: the best of them is "
            "flattered by luck in the same way as the best of several models."
        )
    return lines


def _names(count: float | None) -> str:
    """ "1 name", "23 names": an average number of names, rounded."""
    whole = round(count or 0)
    return f"{whole} name{'' if whole == 1 else 's'}"


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


# --- the human's report -----------------------------------------------------------------
def report_section(
    session: Session, order: list[RunRecord], baseline: RunRecord | None
) -> list[str]:
    """ "How the scores are traded": the book, the bar, and the money view of the shortlist."""
    cfg = session.config
    book = cfg.book
    runs = on_data(session.log.runs(), session.data_tag())
    lines = ["## How the scores are traded", ""]
    if is_long_only(book):
        lines += [
            "This is a buy-only session: a strategy buys the best of its ranking and never "
            "sells short. Unless a run has rules of its own, the book is: "
            f"{describe_rules(starting_rules(book))}.",
            "",
            f"The bar is {baseline_label(book=book)}, put back to equal once a month and "
            "paying the same trading costs. It is what the money would have made with no "
            "picking at all. It is not the S&P 500: that index puts most of its money in the "
            "largest companies, and in years when those lead, it does better than this bar. "
            "Sharpe ratios here are of the whole book, market moves included, so read a run "
            "by its lead over the market, not by its own number.",
            "",
        ]
    else:
        lines += [
            "This is a long-short session: unless a run has rules of its own, every scored "
            "stock is held, weighted by rank, the upper half bought and the lower half sold "
            f"short, and the book is rebuilt every day. The bar is {baseline_label(book=book)}.",
            "",
        ]

    shown = [r for r in order if r.validated and not r.baseline] or [
        r for r in order if not r.baseline
    ][:3]
    with_summary = [r for r in shown if book_summary(r, "dev") is not None]
    if with_summary:
        market = is_market(baseline)
        head = "| Run | Window | Names held | Invested | Turnover a year | Trading cost a year |"
        rule = "|---|---|---|---|---|---|"
        if market:
            head += " Return a year | Market | Beta | Left without the market's swings |"
            head += " Worst fall | Market's |"
            rule += "---|---|---|---|---|---|"
        lines += [head, rule]
        for record in with_summary:
            for split in ("dev", "validation"):
                summary = book_summary(record, split)
                if summary is None:
                    continue
                metrics = _metrics(record, split)
                names = f"{summary['long_names']:.0f}"
                if summary.get("short_names"):
                    names += f" long, {summary['short_names']:.0f} short"
                row = (
                    f"| {record.run_id} | {split} | {names} | {_pct(summary.get('gross'))} | "
                    f"{_fmt(_number(metrics.get('turnover')), 1)}x | "
                    f"{_pct(cost_per_year(record, split))} |"
                )
                if market:
                    relation = against_market(session, record, baseline, split) or {}
                    theirs = _metrics(baseline, split) if baseline is not None else {}
                    row += (
                        f" {_pct(_number(metrics.get('cagr')))} | "
                        f"{_pct(_number(theirs.get('cagr')))} | "
                        f"{_fmt(relation.get('beta'))} | "
                        f"{_pct(relation.get('alpha'), signed=True)} a year | "
                        f"{_pct(_number(metrics.get('max_drawdown')))} | "
                        f"{_pct(_number(theirs.get('max_drawdown')))} |"
                    )
                lines.append(row)
        lines.append("")
        if market:
            lines += [
                "Beta is how much a book moved when the market moved by one. Above 1 it swings "
                "more than the market, and in rising years that alone earns more, with no "
                "skill in picking. The column after it is the yearly return left once those "
                "swings are taken out (alpha). Returns are after trading costs.",
                "",
            ]

    own_rules = [r for r in shown if r.trade_rules is not None]
    for record in own_rules:
        family = variants(runs, record)
        origin = (
            f" It trades the stored scores of {record.based_on}."
            if record.based_on and record.based_on != record.run_id
            else ""
        )
        tries = (
            f" {len(family)} sets of rules were tried on those scores "
            f"({', '.join(r.run_id for r in family)}), and each counts as a try."
            if len(family) > 1
            else ""
        )
        lines.append(f"- {record.run_id}: {describe_rules(record.trade_rules)}.{origin}{tries}")
    if own_rules:
        lines.append("")
    made = [r for r in runs.values() if r.based_on is not None and r.status == "trained"]
    if made:
        lines += [
            f"{len(made)} of the configurations in this report are scores of another run "
            "traded by other rules. Nothing was trained for them; they are ranked and counted "
            "as tries like every other configuration.",
            "",
        ]
    return lines


__all__ = [
    "SETTINGS",
    "against_market",
    "apply_rules",
    "book_lines",
    "book_summary",
    "cost_per_year",
    "report_section",
    "rules_asked_for",
    "same_scores_lines",
    "schema",
    "variants",
]

"""A blend: several trained runs combined into one, as a run of its own.

The researcher names a pool of runs it has trained and says how to combine
them (``agent.blendmath.Recipe``): all of them or the best few, with equal,
fitted or stated weights, on which scale, with how much smoothing. The
harness does the rest, and nothing here runs strategy code or fits a model:
a blend is arithmetic on scores that are already stored.

What the harness holds to, whatever the recipe:

* **A blend is a try.** It costs a training run, gets a run id, is scored on
  dev by the referee like any run, and is counted wherever tries are counted.
* **Choices are made on the past.** Which members are kept and what weight
  each gets is decided again before every dev period, from the periods
  before it, and for validation from all of dev (``blendmath.compositions``).
* **A recipe has to beat the plain mean.** The plain mean of the same pool
  (every member, the same weight) is scored beside it. If the recipe is not
  ahead of the plain mean on the last dev period, whose choices were made
  without that period, the run is the plain mean: its extra freedom did not
  earn its place.
* **A blend has to beat its best member.** The member that did best on the
  earlier dev periods is the yardstick. A blend that is not ahead of it on
  the last dev period is kept in the log, marked as not confirmed, and takes
  no place on the shortlist: the member can stand for itself.
* **Validation stays out of sight.** The blend's validation scores are made
  here from its members' stored validation scores, with members and weights
  chosen on dev alone, and are kept for the shortlist. If a member has none,
  the blend has none, and the researcher is not told which, because whether
  a member's validation fit worked is information from validation.

What this cannot do: the researcher picked the pool after seeing every
member's result on every dev period, the last one included. The last period
is a fair check of what the harness chose, not of what the researcher chose.
A pool can be made to pass: a member that did well early and badly late
lowers both bars. It has to carry real weight to stand in the pool (stated
weights have a floor, ``blendmath.MIN_SHARE_OF_EQUAL``), so it costs the
blend performance, and the auditor is shown every member's record; but the
check is a test, not a proof. Two more things to know. A recipe that falls
back had two results on the last period and kept the better, which flatters
it a little there. And all of this is covered the usual way: every blend is
counted as a try, and validation is scored once.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .blendmath import (
    WEIGHT_DECIMALS,
    Period,
    Recipe,
    blend_scores,
    compositions,
    equal_weights,
)
from .book import is_market, rules_of, rules_text, starting_rules
from .config import BLEND_MODEL
from .paired import fresh_returns_path, returns_path, stored_returns
from .periods import breakdown
from .research_log import RunRecord, fingerprint, latest_baseline, on_data
from .runner import DEV_PREDICTIONS, VALIDATION_PREDICTIONS, smooth_scores
from .session import Session
from .training import (
    UNFITTED_HORIZON,
    UNFITTED_TARGET,
    RequestError,
    TrainOutcome,
    _claim_run_dir,
    evaluate_run,
    load_predictions,
)

# What is written in a blend's run directory next to its scores: the recipe
# and who was in it when, for the human.
BLEND_FILE = "blend.json"
# The key of a period's weights as they were used, unrounded, in a blend's record.
EXACT_WEIGHTS = "weights_exact"
MIN_PERIODS = 2


def is_blend(record: RunRecord | None) -> bool:
    return record is not None and record.blend is not None


def blend_info(record: RunRecord | None) -> dict[str, Any]:
    """What the harness recorded about a blend when it made it; empty for any other run."""
    return (record.blend if record is not None else None) or {}


def confirmed(record: RunRecord) -> bool:
    """Whether a run may take a place on the shortlist as far as this module is concerned.

    Any run that is not a blend, and a blend that was ahead of its best
    member on the last dev period.
    """
    return not is_blend(record) or blend_info(record).get("confirmed") is True


def member_label(members: list[str] | tuple[str, ...]) -> str:
    """What stands where other runs have the name of their strategy file."""
    return "+".join(members)


def _settings_for_identity(recipe: Recipe, members: dict[str, RunRecord]) -> dict[str, Any]:
    """The recipe with each member named by what it is, not by its run id, in a fixed order."""
    explicit = recipe.explicit_weights
    pool = sorted(
        (members[name].fingerprint or name, None if explicit is None else explicit[name])
        for name in recipe.members
    )
    settings = recipe.settings()
    settings["members"] = [mark for mark, _ in pool]
    if explicit is not None:
        settings["weights"] = [weight for _, weight in pool]
    return settings


def _plain_twin(session: Session, recipe: Recipe) -> RunRecord | None:
    """An earlier blend of this pool that was replaced by the plain mean asked for now.

    Its scores are the ones this request would make, so it answers the request.
    """
    for record in on_data(session.log.runs(), session.data_tag()).values():
        info = blend_info(record)
        asked = info.get("asked_for") or {}
        if (
            record.status == "trained"
            and info.get("fell_back")
            and sorted(info.get("members") or []) == sorted(recipe.members)
            and asked.get("normalise") == recipe.normalise
            and float(record.smooth_halflife) == recipe.smooth_halflife
        ):
            return record
    return None


def _periods(session: Session) -> list[Period]:
    return [(pd.Timestamp(p.start), pd.Timestamp(p.end)) for p in session.dev_periods()]


def _members(session: Session, recipe: Recipe) -> dict[str, RunRecord]:
    """The pool's runs, each scored on dev. Raises RequestError when one cannot be a member."""
    runs = on_data(session.log.runs(), session.data_tag())
    found: dict[str, RunRecord] = {}
    for name in recipe.members:
        record = runs.get(name)
        if record is None:
            known = ", ".join(list(runs)[-10:]) or "none yet"
            raise RequestError(
                f"unknown run_id {name!r} (runs on this data, most recent last: {known})"
            )
        if record.status != "trained":
            raise RequestError(f"{name} failed in training, so it cannot be a member")
        if is_market(record):
            raise RequestError(
                f"{name} is the market baseline: it gives every stock the same score, so it "
                "has no ranking to add to a blend"
            )
        if record.based_on is not None:
            # Made by the trade_rules tool: the scores are another run's.
            raise RequestError(
                f"{name} trades the stored scores of {record.based_on} by other rules. A "
                f"blend averages scores, and those are {record.based_on}'s: name that run. "
                "The blend is traded by the session's standard rules"
            )
        book = session.config.book
        if record.trade_rules and rules_of(book, record.trade_rules) != starting_rules(book):
            # A run trained with rules of its own and no run to point back to
            # (a rerun of a configuration that had some). Its dev result is of
            # another book than the one the blend is traded by, and the pick
            # of members, the fitted weights and the bar the blend has to
            # clear (its best member) are all read from the members' results.
            raise RequestError(
                f"{name} is scored with trade rules of its own "
                f"({rules_text(book, record.trade_rules)}). A blend averages scores and is "
                "traded by the session's standard rules, and its members are chosen, weighted "
                "and compared by their own dev results: a member under other rules would be "
                "measured as another book than the blend. Train the same configuration again "
                "with train_model, which scores it under the standard rules, and name that "
                "run; the rules can be applied to the blend afterwards with trade_rules"
            )
        if is_blend(record):
            raise RequestError(
                f"{name} is a blend itself. Name the runs it is made of: a blend of blends "
                "would have its members chosen twice over"
            )
        if not record.evaluated:
            record, _ = evaluate_run(session, name)  # free, and dev only
        if not record.valid:
            raise RequestError(
                f"{name} was flagged as invalid by the referee, so it cannot be a member"
            )
        found[name] = record
    return found


def _member_returns(session: Session, members: dict[str, RunRecord]) -> pd.DataFrame:
    """Daily dev returns after costs of every member, one column each.

    In a buy-only session, each member's return over the market baseline's.
    """
    columns = {}
    for name, record in members.items():
        returns = stored_returns(session, record, "dev")
        if returns is None:
            evaluate_run(session, name)  # restores the file of a run scored before they were kept
            returns = stored_returns(session, record, "dev")
        if returns is None:
            raise RequestError(f"the daily dev returns of {name} are not on file")
        columns[name] = returns
    frame = pd.DataFrame(columns)
    market = _market_returns(session)
    if market is not None:
        # Buy-only books all carry the market, so their returns move together
        # whatever they hold. What tells members apart, and what a choice
        # among them should rest on, is the return over the market's.
        frame = frame.sub(market.reindex(frame.index), axis=0)
    return frame


def _market_returns(session: Session) -> pd.Series | None:
    """Daily dev returns of the market baseline of a buy-only session, else None."""
    baseline = latest_baseline(on_data(session.log.runs(), session.data_tag()))
    if baseline is None or not is_market(baseline):
        return None
    returns = stored_returns(session, baseline, "dev")
    if returns is None:
        evaluate_run(session, baseline.run_id)
        returns = stored_returns(session, baseline, "dev")
    return returns


def _stored(scores: pd.Series) -> pd.DataFrame:
    frame = scores.rename("score").reset_index()
    return frame.sort_values(["date", "ticker"], ignore_index=True)[["date", "ticker", "score"]]


def _write_scores(scores: pd.Series, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    _stored(scores).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _last_value(metrics: dict[str, Any] | None, last: Period, metric: str) -> float | None:
    """A result's figure for the last dev period, or None when it has none."""
    if not metrics or metrics.get("valid") is False:
        return None
    for part in metrics.get("periods") or []:
        if isinstance(part, dict) and pd.Timestamp(part.get("start")) >= last[0]:
            value = part.get(metric)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value) if math.isfinite(value) else None
            return None
    return None


def _best_member(
    members: dict[str, RunRecord], last: Period, metric: str
) -> tuple[str, float, float | None] | None:
    """The member that did best before the last period: (run id, that figure, its last period).

    "Best" is the mean of the metric over the dev periods before the last
    one, as the referee reported them for the member's own run.
    """
    best: tuple[str, float, float | None] | None = None
    for name, record in members.items():
        parts = breakdown(record, "dev")
        early = [
            part.get(metric)
            for part in parts
            if pd.Timestamp(part["start"]) < last[0]
            and isinstance(part.get(metric), (int, float))
            and math.isfinite(part[metric])
        ]
        if not early:
            continue
        mean = float(sum(early) / len(early))
        if best is None or mean > best[1]:
            best = (name, mean, _last_value(record.metrics, last, metric))
    return best


def _early_mean(metrics: dict[str, Any] | None, last: Period, metric: str) -> float | None:
    """Mean of a result's figure over the dev periods before the last one."""
    if not metrics or metrics.get("valid") is False:
        return None
    early = [
        part.get(metric)
        for part in metrics.get("periods") or []
        if isinstance(part, dict)
        and part.get("start")
        and pd.Timestamp(part["start"]) < last[0]
        and isinstance(part.get(metric), (int, float))
        and not isinstance(part.get(metric), bool)
        and math.isfinite(part[metric])
    ]
    return float(sum(early) / len(early)) if early else None


def check_under_rules(session: Session, blend: RunRecord, rules: dict[str, Any]) -> dict[str, Any]:
    """A blend's record for a run that trades its scores by other trade rules.

    Whether a blend may take a place on the shortlist rests on a comparison
    of two books: the blend's and its best member's, on the last dev period.
    Other rules make other books, so the comparison is made again (and the
    run is confirmed only if the blend was confirmed too), with every
    member's stored scores traded by the same ``rules``: the member that did
    best under them before the last period, against the blend's scores under
    them on the last period. Never raises: a comparison that cannot be made
    is a blend that is not confirmed.

    What the recipe chose, and how it stood against the plain mean, belongs
    to the scores and is kept as it was recorded.

    Scoring the members under the rules is a look at dev that makes no run:
    the researcher is shown the outcome of this check and none of the
    members' figures beyond the best one's.
    """
    info = copy.deepcopy(blend_info(blend))
    metric = session.config.rank_by
    best: tuple[str, float, float | None] | None = None
    problem = None
    run_last = None
    try:
        last = _periods(session)[-1]

        def under_rules(run_id: str) -> dict[str, Any]:
            scores = load_predictions(session, run_id, "dev")
            return session.backend.evaluate(scores, "dev", start=session.dev_start(), rules=rules)

        run_last = _last_value(under_rules(blend.run_id), last, metric)
        for name in info.get("members") or []:
            result = under_rules(str(name))
            mean = _early_mean(result, last, metric)
            if mean is not None and (best is None or mean > best[1]):
                best = (str(name), mean, _last_value(result, last, metric))
    except Exception as exc:
        # A member that cannot be scored could have been the best one.
        problem = f"{type(exc).__name__}: {exc}"[:300]
        best = None
    info.update(
        {
            "metric": metric,
            "checked_under": dict(rules),
            "check_problem": problem,
            "blend_last": run_last,
            "best_member": None if best is None else best[0],
            "best_member_early": None if best is None else round(best[1], 4),
            "best_member_last": None if best is None else best[2],
            # The blend's own answer, under the standard rules, as it was recorded.
            "confirmed_as_made": info.get("confirmed") is True,
            # Both have to hold. A blend that was not ahead of its best member
            # when it was made stays off the shortlist whatever rules are
            # tried on it afterwards: otherwise the check could be taken again
            # and again, once per set of rules, until it passes.
            "confirmed": bool(
                info.get("confirmed") is True
                and best is not None
                and best[2] is not None
                and run_last is not None
                and run_last > best[2]
            ),
        }
    )
    return info


@dataclass
class _Scored:
    scores: pd.Series
    metrics: dict[str, Any]
    returns_file: Path


def _score(session: Session, scores: pd.Series, returns_file: Path) -> _Scored:
    returns_file.parent.mkdir(parents=True, exist_ok=True)
    returns_file.unlink(missing_ok=True)
    # A blend has no trade rules of its own: the session's standard book.
    metrics = session.backend.evaluate(
        scores,
        "dev",
        returns_path=returns_file,
        start=session.dev_start(),
        rules=session.rules_for(None),
    )
    return _Scored(scores, metrics, returns_file)


def _rounded(weights: dict[str, float]) -> dict[str, float]:
    return {name: round(float(weight), WEIGHT_DECIMALS) for name, weight in weights.items()}


def _validation_scores(
    session: Session, recipe: Recipe, weights: dict[str, float]
) -> tuple[pd.Series | None, dict[str, Any]]:
    """The blend's validation scores from its members', or None and the reason.

    Members and weights were chosen on dev; nothing here looks at an outcome.
    The return value's second part is for the log and the human's report.
    """
    splits = session.splits
    window = (pd.Timestamp(splits.validation_start), pd.Timestamp(splits.validation_end))
    used = [name for name in recipe.members if weights.get(name, 0) > 0]
    stored: dict[str, pd.Series] = {}
    for name in used:
        try:
            stored[name] = load_predictions(session, name, "validation")
        except Exception as exc:
            return None, {
                "ok": False,
                "error": f"member {name} has no validation scores ({type(exc).__name__})",
            }
    try:
        scores = blend_scores(stored, [(window, weights)], recipe.normalise)
        scores = smooth_scores(scores, recipe.smooth_halflife).rename("score")
    except Exception as exc:
        # Whatever it is, it must not change what the researcher is told.
        return None, {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:1000]}
    if scores.notna().sum() == 0:
        return None, {"ok": False, "error": "the members have no validation scores in common"}
    return scores, {
        "ok": True,
        "n_pred_rows": int(scores.notna().sum()),
        "pred_days": int(scores.dropna().index.get_level_values("date").nunique()),
    }


def make_blend(session: Session, recipe: Recipe, hypothesis: str = "") -> TrainOutcome:
    """Make one blend, score it on dev and record it. Blocking; call from a worker thread.

    Raises RequestError for a recipe that cannot be made; nothing ran then
    and no budget was used.
    """
    cfg = session.config
    periods = _periods(session)
    if len(periods) < MIN_PERIODS:
        raise RequestError(
            "a blend needs at least two dev periods, one to choose on and one to check the "
            f"choice on, and this session has {len(periods)} (its prices begin too late for "
            "the earlier ones)"
        )
    members = _members(session, recipe)
    data_tag = session.data_tag()
    mark = fingerprint(
        "",
        BLEND_MODEL,
        _settings_for_identity(recipe, members),
        UNFITTED_TARGET,
        UNFITTED_HORIZON,
        recipe.smooth_halflife,
        data_tag,
    )
    previous = session.log.find_fingerprint(mark)
    if previous is not None:
        return TrainOutcome(
            ok=True,
            reused=True,
            record=previous,
            message=(
                f"This exact blend was already made as {previous.run_id}; no budget used. "
                "Change the members or the settings to try something new."
            ),
        )
    twin = _plain_twin(session, recipe) if recipe.plain else None
    if twin is not None:
        return TrainOutcome(
            ok=True,
            reused=True,
            record=twin,
            message=(
                f"The plain mean of this pool is already on record as {twin.run_id}: the "
                "recipe asked for there was not ahead of it and was replaced by it. No budget "
                "used."
            ),
        )
    blocked = session.budget.training_blocked_reason()
    if blocked:
        return TrainOutcome(ok=False, message=blocked)

    returns = _member_returns(session, members)
    dev_scores = {name: load_predictions(session, name, "dev") for name in members}
    metric = cfg.rank_by
    last = periods[-1]

    run_id, out_dir = _claim_run_dir(session)
    session.budget.use_run()
    started = time.monotonic()
    error: str | None = None
    info: dict[str, Any] = {}
    train_info: dict[str, Any] = {}
    final: _Scored | None = None
    spare = returns_path(cfg, run_id, "dev").with_name(f"{run_id}_dev_plain.parquet")
    try:
        per_period, for_validation = compositions(returns, periods, recipe)
        plain = recipe.as_plain()
        plain_weights = equal_weights(plain)
        # A recipe whose choices came out as the plain mean everywhere is the plain mean.
        is_plain = recipe.plain or all(
            _rounded(weights) == _rounded(plain_weights)
            for weights in [*per_period, for_validation]
        )
        if is_plain:
            # Recorded as the plain mean, so scored as exactly that: a weight
            # that differs in the fifth decimal still reorders tied ranks.
            per_period = [dict(plain_weights) for _ in periods]
            for_validation = dict(plain_weights)

        def dev_blend(weights_by_period: list[dict[str, float]]) -> pd.Series:
            mixed = blend_scores(
                dev_scores, list(zip(periods, weights_by_period, strict=True)), recipe.normalise
            )
            return smooth_scores(mixed, recipe.smooth_halflife).rename("score")

        final = _score(session, dev_blend(per_period), fresh_returns_path(cfg, run_id, "dev"))
        fell_back = False
        recipe_last = plain_last = None
        if not is_plain:
            reference = _score(session, dev_blend([plain_weights] * len(periods)), spare)
            recipe_last = _last_value(final.metrics, last, metric)
            plain_last = _last_value(reference.metrics, last, metric)
            # The recipe keeps its own choices only if they were ahead of the
            # plain mean on the last period. A result the referee flagged
            # stands as it is: it is not ranked anyway.
            if final.metrics.get("valid") is not False and (
                recipe_last is None or (plain_last is not None and recipe_last <= plain_last)
            ):
                fell_back = True
                os.replace(reference.returns_file, final.returns_file)
                final = _Scored(reference.scores, reference.metrics, final.returns_file)
                per_period = [dict(plain_weights) for _ in periods]
                for_validation = dict(plain_weights)
        spare.unlink(missing_ok=True)

        blend_last = _last_value(final.metrics, last, metric)
        best = _best_member(members, last, metric)
        is_confirmed = bool(
            best is not None
            and best[2] is not None
            and blend_last is not None
            and blend_last > best[2]
        )

        _write_scores(final.scores, out_dir / DEV_PREDICTIONS)
        validation, validation_fit = _validation_scores(session, recipe, for_validation)
        if validation is not None:
            try:
                _write_scores(validation, out_dir / VALIDATION_PREDICTIONS)
            except Exception as exc:
                (out_dir / VALIDATION_PREDICTIONS).unlink(missing_ok=True)
                validation_fit = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:1000]}

        scored = final.scores.dropna()
        info = {
            "members": list(recipe.members),
            "asked_for": recipe.settings(),
            "plain": bool(is_plain),
            "fixed": recipe.fixed,
            "fell_back": fell_back,
            "metric": metric,
            "periods": [
                {
                    "start": p.start,
                    "end": p.end,
                    "weights": _rounded(weights),
                    # In full, so that the blend can be made again to the digit
                    # (agent/ablation.py). "weights" is what is shown.
                    EXACT_WEIGHTS: {name: float(weight) for name, weight in weights.items()},
                }
                for p, weights in zip(session.dev_periods(), per_period, strict=True)
            ],
            "validation_weights": _rounded(for_validation),
            "last_period": {
                "start": session.dev_periods()[-1].start,
                "end": session.dev_periods()[-1].end,
            },
            "recipe_last": recipe_last,
            "plain_last": plain_last,
            "blend_last": blend_last,
            "best_member": None if best is None else best[0],
            "best_member_early": None if best is None else round(best[1], 4),
            "best_member_last": None if best is None else best[2],
            "confirmed": is_confirmed,
        }
        train_info = {
            "blend": info,
            "features": [],
            "n_pred_rows": len(scored),
            "pred_days": int(scored.index.get_level_values("date").nunique()),
            "validation_fit": validation_fit,
        }
        (out_dir / BLEND_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
    except Exception as exc:
        # The run is claimed and paid for by now. Whatever went wrong, it is
        # logged as a failed run, so that no try goes missing from the count.
        error = f"{type(exc).__name__}: {exc}"[:3000]
        final = None
        spare.unlink(missing_ok=True)
    train_info["duration_s"] = round(time.monotonic() - started, 1)

    ok = error is None and final is not None
    session.log.append(
        "run",
        run_id=run_id,
        status="trained" if ok else "failed",
        strategy_file=member_label(recipe.members),
        fingerprint=mark,
        data_tag=data_tag,
        model=BLEND_MODEL,
        params=recipe.settings(),
        target=UNFITTED_TARGET,
        horizon=UNFITTED_HORIZON,
        smooth_halflife=recipe.smooth_halflife,
        hypothesis=hypothesis[:1000],
        baseline=False,
        error=error,
        train=train_info,
    )
    if not ok or final is None:
        record = session.log.runs()[run_id]
        return TrainOutcome(ok=False, record=record, message=f"Blend {run_id} failed: {error}")
    session.log.append("eval", run_id=run_id, split="dev", metrics=final.metrics)
    record = session.log.runs()[run_id]
    return TrainOutcome(ok=True, record=record, message=f"Made blend {run_id}.")


# --- text ---------------------------------------------------------------------------
def weights_text(weights: dict[str, Any]) -> str:
    """ "r003 50%, r007 50%": the members with a weight, in the order given."""
    kept = [
        f"{name} {float(weight):.0%}"
        for name, weight in weights.items()
        if isinstance(weight, (int, float)) and weight > 0
    ]
    return ", ".join(kept) or "nobody"


def _fmt(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "n/a"
    return f"{value:.2f}"


def asked_for_text(record: RunRecord) -> str:
    """The recipe in a sentence, from the settings the researcher gave."""
    params = record.params or {}
    members = params.get("members") or []
    pool = f"pool {', '.join(map(str, members))}"
    if params.get("top_k"):
        pick = (
            f"the best {params['top_k']} by "
            f"{'mean less spread' if params.get('select_by') == 'mean_minus_std' else 'mean'} "
            f"over earlier periods, passing over a member that moves with a kept one "
            f"(correlation above {params.get('max_correlation')})"
        )
    else:
        pick = "all of them"
    weights = params.get("weights", "equal")
    if isinstance(weights, dict):
        how = "weights as stated (" + weights_text(weights) + ")"
    else:
        how = {"equal": "equal weights", "fit": "weights fitted on earlier periods"}.get(
            str(weights), str(weights)
        )
    scale = "daily ranks" if params.get("normalise", "rank") == "rank" else "daily z-scores"
    return (
        f"{pool}; kept: {pick}; {how}; scores as {scale}; smoothing half-life "
        f"{record.smooth_halflife:g}"
    )


def composition_lines(record: RunRecord, with_validation: bool = True) -> list[str]:
    """Who was in the blend in each dev period (and for validation), one line each."""
    info = blend_info(record)
    lines = []
    is_plain = info.get("plain") or info.get("fell_back")
    fixed = info.get("fixed")
    for position, part in enumerate(info.get("periods") or []):
        chosen = "nothing earlier to choose on" if position == 0 else "chosen on earlier periods"
        if is_plain:
            chosen = "the plain mean"
        elif fixed:
            chosen = "as stated in the recipe"
        lines.append(
            f"- {part.get('start')} to {part.get('end')}: "
            f"{weights_text(part.get('weights') or {})} ({chosen})"
        )
    if with_validation and info.get("validation_weights"):
        chosen = "chosen on all of dev"
        if is_plain:
            chosen = "the plain mean"
        elif fixed:
            chosen = "as stated in the recipe"
        lines.append(f"- validation: {weights_text(info['validation_weights'])} ({chosen})")
    return lines


def check_lines(record: RunRecord) -> list[str]:
    """The two checks on the last dev period, in words. Dev figures only."""
    info = blend_info(record)
    if not info:
        return []
    metric = info.get("metric", "sharpe")
    last = info.get("last_period") or {}
    where = f"the last dev period ({last.get('start')} to {last.get('end')})"
    lines = []
    other_rules = isinstance(info.get("checked_under"), dict)
    if other_rules:
        lines.append(
            f"This run trades the scores of the blend {record.based_on} by other trade rules. "
            "The comparison with the plain mean below is the one made when the blend was made, "
            "under the standard rules. The comparison with the best member was made again "
            "with every member's scores traded by this run's rules."
        )
    if info.get("fell_back"):
        lines.append(
            f"Against the plain mean: on {where} the recipe's own choices gave {metric} "
            f"{_fmt(info.get('recipe_last'))} and the plain mean of the pool "
            f"{_fmt(info.get('plain_last'))}. The choices did not earn their place, so this "
            "run IS the plain mean: every member, the same weight, throughout."
        )
    elif info.get("plain") and (info.get("asked_for") or {}).get("weights") != "equal":
        lines.append(
            "Against the plain mean: nothing to compare. On these members' earlier results "
            "the recipe came out as the plain mean in every period (weights are only fitted "
            "away from equal when members did well before)."
        )
    elif info.get("plain") and (info.get("asked_for") or {}).get("top_k"):
        lines.append(
            "Against the plain mean: nothing to compare. The recipe's choices came out as "
            "the plain mean in every period."
        )
    elif not info.get("plain"):
        lines.append(
            f"Against the plain mean: on {where} the recipe's own choices gave {metric} "
            f"{_fmt(info.get('recipe_last'))}, ahead of the plain mean of the pool at "
            f"{_fmt(info.get('plain_last'))}. They were made without that period, and are kept."
        )
    best = info.get("best_member")
    if info.get("check_problem"):
        lines.append(
            f"Against its best member: NOT CONFIRMED, the comparison could not be made "
            f"({info['check_problem']}), so the run takes no place on the shortlist."
        )
    elif other_rules and not info.get("confirmed_as_made", True):
        lines.append(
            f"Against its best member: NOT CONFIRMED. The blend {record.based_on} was not "
            "ahead of its best member when it was made, and other trade rules do not give "
            f"that check a second go. Under this run's rules {best or 'no member'} made "
            f"{_fmt(info.get('best_member_last'))} on {where} and this run "
            f"{_fmt(info.get('blend_last'))}. The member can be traded by these rules itself."
        )
    elif best is None:
        lines.append("Against its best member: no member has a result on the earlier periods.")
    elif info.get("confirmed"):
        lines.append(
            f"Against its best member: {best} did best on the earlier periods (mean {metric} "
            f"{_fmt(info.get('best_member_early'))}). On {where} it made "
            f"{_fmt(info.get('best_member_last'))} and the blend {_fmt(info.get('blend_last'))}. "
            "Confirmed: the blend may take a place on the shortlist."
        )
    else:
        lines.append(
            f"Against its best member: {best} did best on the earlier periods (mean {metric} "
            f"{_fmt(info.get('best_member_early'))}). On {where} it made "
            f"{_fmt(info.get('best_member_last'))} and the blend {_fmt(info.get('blend_last'))}. "
            f"NOT CONFIRMED: the blend was not ahead of {best} there, so it takes no place on "
            f"the shortlist. {best} can stand for itself."
        )
    return lines

"""The arithmetic of a blend: several trained runs' scores combined into one.

Nothing in this file reads a file, loads prices or calls the referee. It
takes scores and daily returns that already exist and returns numbers, so it
can be tested on its own. ``agent.blend`` is the harness around it.

A blend is described by a recipe. The researcher writes the recipe; the
choices inside it that depend on results (which members to keep, what weight
each gets) are made here, and always from earlier periods than the one they
are applied to:

* for the first dev period there is nothing earlier to choose on, so every
  member of the pool gets the same weight;
* for each later dev period, members and weights are chosen from the dev
  periods before it;
* for validation, they are chosen from all of dev.

A recipe that leaves nothing to choose (every member kept, with equal weights
or with the weights the researcher stated) is the same in every period.

That is the same rule the models themselves follow (fitted again before each
period, on the past only), one level up. It makes the last dev period a fair
check of a recipe's choices: they were made without it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

MIN_MEMBERS = 2
MAX_MEMBERS = 12
NORMALISE_CHOICES = ("rank", "zscore")
# How the kept members are weighted: all the same, or fitted on earlier
# periods. A recipe can also name a weight per member.
WEIGHT_CHOICES = ("equal", "fit")
# What ranks the pool when only the best ``top_k`` are kept: the mean of a
# member's Sharpe ratios over the earlier periods, or that mean less their
# standard deviation, which prefers a member that did evenly.
SELECT_CHOICES = ("mean", "mean_minus_std")
DEFAULT_MAX_CORRELATION = 0.9
# A z-score beyond this is cut back to it, so that one member's outlier does
# not decide a ticker's place in the blend.
ZSCORE_CLIP = 4.0
# Fitted weights are pulled this far towards equal weights. Weights fitted on
# a few years of returns are mostly noise; the pull keeps every kept member in.
FIT_SHRINK = 0.5
# Fewer days than this with a return for every kept member: no fit, equal weights.
MIN_FIT_DAYS = 60
# Weights are told apart to this many decimals as shares of the total, when
# the researcher states them and when the harness compares what it chose
# with the plain mean. A member's stated share may not be below this part of
# an equal one.
WEIGHT_DECIMALS = 4
MIN_SHARE_OF_EQUAL = 0.5
# A row of the referee's daily returns is dated by its prediction and earned
# two trading days later. The last rows before a period are therefore not
# known yet when the period's first scores are made, and are left out.
RETURN_LAG_DAYS = 2
TRADING_DAYS = 252

Period = tuple[pd.Timestamp, pd.Timestamp]


class RecipeError(ValueError):
    """The recipe is malformed. The message is shown to the LLM."""


@dataclass(frozen=True)
class Recipe:
    """What the researcher asked for. Everything in it is its choice."""

    members: tuple[str, ...]  # the pool: run ids, in the order given
    top_k: int | None = None  # keep only the best k of the pool; None keeps all
    select_by: str = "mean"
    max_correlation: float = DEFAULT_MAX_CORRELATION
    # "equal", "fit", or a weight per member of the pool
    weights: str | tuple[tuple[str, float], ...] = "equal"
    normalise: str = "rank"
    smooth_halflife: float = 0.0

    @property
    def explicit_weights(self) -> dict[str, float] | None:
        return None if isinstance(self.weights, str) else dict(self.weights)

    @property
    def plain(self) -> bool:
        """The plain mean: every member of the pool, the same weight, in every period."""
        return self.top_k is None and self.weights == "equal"

    @property
    def fixed(self) -> bool:
        """Nothing in it depends on results: the same members and weights in every period."""
        return self.top_k is None and self.weights != "fit"

    def as_plain(self) -> Recipe:
        """The plain mean of the same pool, normalised and smoothed the same way."""
        return Recipe(
            members=self.members, normalise=self.normalise, smooth_halflife=self.smooth_halflife
        )

    def settings(self) -> dict[str, Any]:
        """The recipe as plain values, for the log. The smoothing is logged beside it."""
        weights: Any = self.weights if isinstance(self.weights, str) else dict(self.weights)
        out: dict[str, Any] = {
            "members": list(self.members),
            "weights": weights,
            "normalise": self.normalise,
        }
        if self.top_k is not None:
            out.update(
                top_k=self.top_k, select_by=self.select_by, max_correlation=self.max_correlation
            )
        return out


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:  # a whole number too large for a float
        return False


def parse_recipe(args: dict[str, Any], max_smooth_halflife: float) -> Recipe:
    """Check a request and return the recipe, or raise RecipeError with a message for the LLM."""
    members = args.get("members")
    if not isinstance(members, list) or not all(isinstance(m, str) and m.strip() for m in members):
        raise RecipeError("members must be a list of run ids, for example ['r003', 'r007']")
    members = [m.strip() for m in members]
    if len(set(members)) != len(members):
        raise RecipeError("members names the same run twice")
    if not MIN_MEMBERS <= len(members) <= MAX_MEMBERS:
        raise RecipeError(f"a blend takes {MIN_MEMBERS} to {MAX_MEMBERS} members")

    top_k = args.get("top_k")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise RecipeError("top_k must be a whole number")
        if not 1 <= top_k <= len(members):
            raise RecipeError(f"top_k must be between 1 and the number of members ({len(members)})")
        if top_k == len(members):
            top_k = None  # keeping all of them is not a selection

    select_by = args.get("select_by", "mean")
    if select_by not in SELECT_CHOICES:
        raise RecipeError(f"select_by must be one of {', '.join(SELECT_CHOICES)}")
    max_correlation = args.get("max_correlation", DEFAULT_MAX_CORRELATION)
    if not _is_number(max_correlation) or not 0 < max_correlation <= 1:
        raise RecipeError("max_correlation must be a number above 0 and at most 1")

    weights = args.get("weights", "equal")
    if isinstance(weights, dict):
        if top_k is not None:
            raise RecipeError(
                "a weight per member and top_k do not go together: name the members you want "
                "and give them weights, or let the harness pick with top_k"
            )
        if set(weights) != set(members):
            raise RecipeError("weights must give one number for each member, and for no other run")
        if not all(_is_number(value) and value > 0 for value in weights.values()):
            raise RecipeError(
                "every weight must be a number above zero. A run you do not want in the "
                "blend is left out of members"
            )
        total = float(sum(float(value) for value in weights.values()))
        if not math.isfinite(total):
            raise RecipeError("the weights are too large to add up")
        # Stored as shares that sum to one, so 1:3 and 2:6 are one recipe.
        shares = {
            member: round(float(weights[member]) / total, WEIGHT_DECIMALS) for member in members
        }
        floor = MIN_SHARE_OF_EQUAL / len(members)
        if min(shares.values()) < floor:
            # A member with next to no weight would still stand in the pool
            # that the blend is measured against (the plain mean, the best
            # member) without being in the blend.
            raise RecipeError(
                f"every member needs at least half of an equal share, here {floor:.1%} of the "
                "total. A run with less than that is not part of the blend: leave it out of "
                "members"
            )
        if len(set(shares.values())) == 1:
            weights = "equal"
        else:
            weights = tuple((member, shares[member]) for member in members)
    elif weights not in WEIGHT_CHOICES:
        raise RecipeError(
            f"weights must be one of {', '.join(WEIGHT_CHOICES)}, or an object giving a number "
            "for each member"
        )

    normalise = args.get("normalise", "rank")
    if normalise not in NORMALISE_CHOICES:
        raise RecipeError(f"normalise must be one of {', '.join(NORMALISE_CHOICES)}")
    smooth = args.get("smooth_halflife", 0.0)
    if not _is_number(smooth) or not 0 <= smooth <= max_smooth_halflife:
        raise RecipeError(f"smooth_halflife must be between 0 and {max_smooth_halflife:g}")
    return Recipe(
        members=tuple(members),
        top_k=top_k,
        select_by=select_by,
        max_correlation=float(max_correlation),
        weights=weights,
        normalise=normalise,
        smooth_halflife=float(smooth),
    )


# --- scores ---------------------------------------------------------------------
def normalise_scores(scores: pd.Series, how: str) -> pd.Series:
    """One run's scores put on a common scale, day by day.

    ``rank``: the ticker's place among that day's scores, from -0.5 to 0.5.
    ``zscore``: standard deviations from that day's mean, cut at ``ZSCORE_CLIP``.
    Each day is treated on its own, so no day's value depends on another day.
    A missing score stays missing.
    """
    if how not in NORMALISE_CHOICES:
        raise ValueError(f"normalise must be one of {NORMALISE_CHOICES}")
    by_day = scores.groupby(level="date")
    if how == "rank":
        count = by_day.transform("count")
        return ((by_day.rank() - 0.5) / count.where(count > 0) - 0.5).rename(scores.name)
    std = by_day.transform("std")
    z = (scores - by_day.transform("mean")) / std.where(std > 0)
    return z.clip(-ZSCORE_CLIP, ZSCORE_CLIP).rename(scores.name)


def combine(members: dict[str, pd.Series], weights: dict[str, float]) -> pd.Series:
    """Weighted average of normalised scores.

    A member that has no score for a ticker on a day has no view on it, and
    counts as the middle of that day's scale (0 for ranks and for z-scores).
    Averaging over only the members that do have a score would leave such a
    ticker with one member's view at full strength while every other ticker's
    is averaged down, and push it to the ends of the ranking. A ticker that no
    member scores gets no score.
    """
    used = [name for name, weight in weights.items() if weight > 0 and name in members]
    if not used:
        raise ValueError("no member with a weight above zero")
    table = pd.concat({name: members[name] for name in used}, axis=1)
    share = pd.Series({name: float(weights[name]) for name in used})
    share = share / share.sum()
    total = (table.fillna(0.0) * share).sum(axis=1)
    return total.where(table.notna().any(axis=1)).rename("score").sort_index()


# --- choosing from the past -------------------------------------------------------
def sharpe(returns: pd.Series) -> float:
    """Annualised Sharpe ratio of daily returns; nan when it cannot be computed."""
    values = returns.dropna().to_numpy(dtype="float64")
    if len(values) < 2:
        return math.nan
    std = float(np.std(values, ddof=1))
    return float(np.mean(values)) / std * math.sqrt(TRADING_DAYS) if std > 1e-12 else math.nan


def in_period(frame: pd.DataFrame | pd.Series, period: Period) -> Any:
    """The rows dated inside ``period`` (both ends included)."""
    return frame[(frame.index >= period[0]) & (frame.index <= period[1])]


def known_before(returns: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """The daily returns that are known when scores for the day ``start`` are made."""
    earlier = returns[returns.index < start]
    return earlier.iloc[: max(0, len(earlier) - RETURN_LAG_DAYS)]


def period_sharpes(returns: pd.DataFrame, periods: list[Period]) -> pd.DataFrame:
    """Sharpe ratio of each member (column) in each period (row)."""
    rows = [
        {name: sharpe(in_period(returns[name], period)) for name in returns} for period in periods
    ]
    return pd.DataFrame(rows, columns=list(returns.columns))


def _merit(returns: pd.DataFrame, periods: list[Period], select_by: str) -> pd.Series:
    """What the pool is ranked by: higher is better, nan when a member has no figure."""
    table = period_sharpes(returns, periods)
    mean = table.mean(axis=0, skipna=False)
    if select_by == "mean":
        return mean
    return mean - table.std(axis=0, ddof=0, skipna=False)


def select_members(returns: pd.DataFrame, periods: list[Period], recipe: Recipe) -> list[str]:
    """The best ``top_k`` of the pool on earlier periods, leaving out near-copies.

    Best first. A member whose daily returns move with those of one already
    kept (correlation above ``max_correlation``) is passed over: two copies of
    one bet are not an ensemble. Fewer than ``top_k`` may come back.
    """
    pool = [name for name in recipe.members if name in returns.columns]
    if recipe.top_k is None:
        return pool
    merit = _merit(returns[pool], periods, recipe.select_by)
    # A stable sort: members that tie keep the order the researcher gave.
    order = sorted(pool, key=lambda name: -merit[name] if math.isfinite(merit[name]) else math.inf)
    order = [name for name in order if math.isfinite(merit[name])]
    kept: list[str] = []
    for name in order:
        if len(kept) >= recipe.top_k:
            break
        alike = (returns[name].corr(returns[other]) for other in kept)
        if any(math.isfinite(value) and value > recipe.max_correlation for value in alike):
            continue
        kept.append(name)
    return kept


def fit_weights(returns: pd.DataFrame) -> dict[str, float]:
    """Weights fitted to the members' own past daily returns, none negative, summing to one.

    The weights that would have given the highest Sharpe ratio over these
    days to a mix of the members' books, found as a least-squares problem
    (regress a constant on the returns; Britten-Jones, 1999) with the weights
    kept from going negative, then pulled ``FIT_SHRINK`` of the way to equal
    weights. Equal weights when there is too little to fit on, or when no
    member made money.
    """
    names = list(returns.columns)
    equal = {name: 1.0 / len(names) for name in names}
    table = returns.dropna()
    if len(names) < 2 or len(table) < MIN_FIT_DAYS:
        return equal
    from scipy.optimize import nnls

    matrix = table.to_numpy(dtype="float64")
    scale = matrix.std(axis=0, ddof=1)
    if not np.all(np.isfinite(scale)) or np.any(scale <= 1e-12):
        return equal
    # Solved on returns scaled to unit variance, which is better conditioned;
    # the weights are then put back on the scale of the returns.
    solution, _ = nnls(matrix / scale, np.ones(len(matrix)))
    solution = solution / scale
    total = float(solution.sum())
    if not math.isfinite(total) or total <= 0:
        return equal
    fitted = solution / total
    return {
        name: float((1 - FIT_SHRINK) * fitted[i] + FIT_SHRINK * equal[name])
        for i, name in enumerate(names)
    }


def choose(returns: pd.DataFrame, periods: list[Period], recipe: Recipe) -> dict[str, float]:
    """Members and weights for the time after ``returns``, chosen from ``returns`` alone.

    ``returns`` holds the daily returns of every pool member over ``periods``,
    all of it earlier than the time the result is used for. The result gives
    every member of the pool a weight, zero for the ones left out, and the
    weights sum to one.
    """
    pool = list(recipe.members)
    kept = select_members(returns, periods, recipe) or pool
    explicit = recipe.explicit_weights
    if explicit is not None:
        weights = {name: explicit[name] for name in kept}
    elif recipe.weights == "fit":
        weights = fit_weights(returns[kept])
    else:
        weights = {name: 1.0 for name in kept}
    total = float(sum(weights.values()))
    if not math.isfinite(total) or total <= 0:
        weights, total = {name: 1.0 for name in kept}, float(len(kept))
    return {name: weights.get(name, 0.0) / total for name in pool}


def equal_weights(recipe: Recipe) -> dict[str, float]:
    return {name: 1.0 / len(recipe.members) for name in recipe.members}


def compositions(
    returns: pd.DataFrame, periods: list[Period], recipe: Recipe
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Who is in the blend, and with what weight: per dev period, and for validation.

    ``returns``: the daily dev returns of every pool member, one column each.
    ``periods``: the dev periods, in order. See the top of this file for the
    rule. A recipe with nothing to choose is the same throughout.
    """
    if recipe.fixed:
        same = recipe.explicit_weights or equal_weights(recipe)
        return [dict(same) for _ in periods], dict(same)
    per_period = [equal_weights(recipe)]  # nothing earlier than the first period
    for i in range(1, len(periods)):
        past = known_before(returns, periods[i][0])
        per_period.append(choose(past, periods[:i], recipe))
    dev = in_period(returns, (periods[0][0], periods[-1][1]))
    return per_period, choose(dev, list(periods), recipe)


def blend_scores(
    members: dict[str, pd.Series],
    weights_by_period: list[tuple[Period, dict[str, float]]],
    normalise: str,
) -> pd.Series:
    """The blend's scores before smoothing: each period combined with its own weights.

    ``members``: each run's stored scores, indexed by (date, ticker).
    """
    normalised = {name: normalise_scores(scores, normalise) for name, scores in members.items()}
    parts = []
    for period, weights in weights_by_period:
        cut = {}
        for name, scores in normalised.items():
            dates = scores.index.get_level_values("date")
            cut[name] = scores[(dates >= period[0]) & (dates <= period[1])]
        parts.append(combine(cut, weights))
    return pd.concat(parts).sort_index().rename("score")

"""Trade rules: how a day's scores become the positions that are held.

``referee.engine`` scores a book of positions. Without rules it builds the
book it always has: every scored ticker, weighted by rank, long the upper half
and short the lower, rebuilt in full every day. The rules here replace that
step. They answer three questions:

* **Which stocks.** Only the best ``hold`` share of the day's ranking is
  bought (and, in a long-short book, the worst ``hold`` share is sold short).
* **How much of each.** ``weighting`` spreads the money across the chosen
  names, ``risk`` can give calmer stocks more of it, ``max_weight`` caps a
  single name.
* **When to trade.** A change in the ranking is not always worth its cost.
  ``keep`` lets a name that is already held stay until it has fallen clearly
  out of favour, ``band`` leaves a position alone while it is close to its
  target, and ``rebalance_every`` looks at the ranking only every few days.

``side`` says what kind of book it is: ``"long_only"`` buys and never sells
short, with all of the capital in the chosen names; ``"long_short"`` puts half
of the capital on each side, so the book as a whole does not move with the
market.

Everything is a function of the scores, of prices up to the day of the score
(for ``risk``), and of the book that is already held. Nothing looks ahead, and
nothing is fitted.

Timeline, as in the engine: scores dated ``t`` are known at the close of
``t``, the trade happens at the close of ``t+1``. The book held before that
trade is yesterday's book after one more day of price moves, which is known
at the close of ``t+1`` as well.
"""

from __future__ import annotations

import math
import numbers
from typing import Any

import numpy as np
import pandas as pd

SIDES = ("long_short", "long_only")
WEIGHTINGS = ("equal", "rank", "score")
RISKS = ("none", "inverse_vol")
# Capital on the long side and on the short side, as shares of the whole.
# Neither book uses leverage: the absolute weights sum to at most 1.
SIDE_BUDGETS = {"long_short": (0.5, 0.5), "long_only": (1.0, 0.0)}
# The largest share of the ranking one side may hold.
MAX_HOLD = {"long_short": 0.5, "long_only": 1.0}
# The smallest ``max_weight`` that is taken. A book whose every position is
# at the cap is invested to the cap times the number of names it holds, so a
# cap below this could only fill a buy-only book of more than 10,000 names:
# more stocks than any list here has. Anything smaller is a slip of the pen
# (0.0001 for 1%), and would give a book that is all but empty, whose returns
# are too small for a Sharpe ratio to be computed from.
MIN_MAX_WEIGHT = 1e-4
MAX_REBALANCE_EVERY = 63  # trading days, about a quarter
MAX_BAND = 1.0  # one whole average position
# ``risk="inverse_vol"``: a stock's volatility is the standard deviation of
# its daily returns over this many trading days, up to the day of the score.
VOL_WINDOW = 63
VOL_MIN_DAYS = 21
# No stock counts as less than half or more than twice as volatile as the
# median of the names it is held with, so that one quiet or one wild stock
# cannot take over the book.
VOL_CLIP = (0.5, 2.0)
# ``weighting="score"``: scores further than this many standard deviations
# from the day's mean count as if they were this far.
SCORE_CLIP = 3.0

RULE_KEYS = (
    "side", "hold", "keep", "weighting", "risk", "max_weight", "rebalance_every", "band",
)  # fmt: skip

# What a key means, in one line each, for error messages and tool descriptions.
RULE_HELP = {
    "side": "long_only (buy, never sell short) or long_short (half the capital on each side)",
    "hold": "share of the day's ranking that is bought, from the top (and sold short from the "
    "bottom in a long-short book)",
    "keep": "a name that is already held stays until it is outside this share of the ranking; "
    "at least hold",
    "weighting": "equal (the same amount in each name), rank (more in the names ranked "
    "higher) or score (more in the names whose score stands out further)",
    "risk": "none, or inverse_vol (calmer stocks get more, by their volatility over the last "
    f"{VOL_WINDOW} days)",
    "max_weight": "the most of the capital one name may take, or none; a book holds at most "
    "this times its number of names, and the rest stays in cash",
    "rebalance_every": "trading days between two looks at the ranking; 1 is every day",
    "band": "a position is left alone while it is within this many average positions of its "
    "target; 0 trades every difference",
}


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def check_rules(rules: Any, to_trade: bool = False) -> dict[str, Any]:
    """Validate trade rules and return them complete, every key filled in.

    Keys left out take the plainest value: a long-short book, half of the
    ranking on each side, ``keep`` equal to ``hold``, weights by rank, no
    risk scaling, no cap, a trade every day and no band. With every key left
    out that is the engine's own book. Raises ValueError with a message that
    says what to change.

    ``to_trade`` is for rules that are being asked for, or that a book is
    about to be built with: a ``max_weight`` below ``MIN_MAX_WEIGHT`` is then
    refused too. Without it the rules are only read (to describe a run, to
    compare it with another), and a run that was made with such a cap before
    it was refused can still be read.
    """
    if not isinstance(rules, dict):
        raise ValueError("trade rules must be an object")
    unknown = sorted(set(map(str, rules)) - set(RULE_KEYS))
    if unknown:
        raise ValueError(f"unknown trade rule {unknown}; the rules are: {', '.join(RULE_KEYS)}")
    given = {key: value for key, value in rules.items() if value is not None}

    side = given.get("side", "long_short")
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    most = MAX_HOLD[side]
    hold = _number(given.get("hold", 0.5), "hold")
    if not 0 < hold <= most:
        raise ValueError(
            f"hold must be above 0 and at most {most:g} in a {side} book (a share of the "
            f"day's ranking), got {hold:g}"
        )
    keep = _number(given.get("keep", hold), "keep")
    if not hold <= keep <= most:
        raise ValueError(
            f"keep must be between hold ({hold:g}) and {most:g}: a name that is held stays "
            f"until it is outside that share of the ranking. Got {keep:g}"
        )
    weighting = given.get("weighting", "rank")
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}, got {weighting!r}")
    risk = given.get("risk", "none")
    if risk not in RISKS:
        raise ValueError(f"risk must be one of {RISKS}, got {risk!r}")
    max_weight = given.get("max_weight")
    if max_weight is not None:
        max_weight = _number(max_weight, "max_weight")
        if not 0 < max_weight <= 1:
            raise ValueError(
                "max_weight must be above 0 and at most 1 (a share of the capital), "
                f"got {max_weight:g}"
            )
        if to_trade and max_weight < MIN_MAX_WEIGHT:
            raise ValueError(
                f"max_weight must be at least {MIN_MAX_WEIGHT:g} (a share of the capital: "
                f"0.05 is 5% in one name), got {max_weight:g}. A book holds no more than the "
                "cap times its number of names, so a cap this small leaves nearly all of the "
                "capital in cash whatever is held"
            )
        if max_weight >= max(SIDE_BUDGETS[side]):
            max_weight = None  # as much as a whole side: no cap at all
    every = _number(given.get("rebalance_every", 1), "rebalance_every")
    if every != int(every):
        raise ValueError("rebalance_every must be a whole number of trading days")
    every = int(every)  # 5.0, as JSON sometimes writes a whole number
    if not 1 <= every <= MAX_REBALANCE_EVERY:
        raise ValueError(f"rebalance_every must be between 1 and {MAX_REBALANCE_EVERY}")
    band = _number(given.get("band", 0.0), "band")
    if not 0 <= band <= MAX_BAND:
        raise ValueError(f"band must be between 0 and {MAX_BAND:g}, got {band:g}")
    return {
        "side": side,
        "hold": hold,
        "keep": keep,
        "weighting": weighting,
        "risk": risk,
        "max_weight": max_weight,
        "rebalance_every": every,
        "band": band,
    }


def _share(value: float) -> str:
    return f"{value * 100:.3g}%"


def describe_rules(rules: dict[str, Any]) -> str:
    """Trade rules as one sentence in plain words."""
    r = check_rules(rules)
    long_only = r["side"] == "long_only"
    if r["hold"] >= MAX_HOLD[r["side"]]:
        which = "every scored stock" if long_only else "the upper half long, the lower half short"
    elif long_only:
        which = f"the top {_share(r['hold'])} of the ranking"
    else:
        which = f"the top {_share(r['hold'])} long and the bottom {_share(r['hold'])} short"
    parts = [("buy-only: holds " if long_only else "long-short: holds ") + which]
    if r["keep"] > r["hold"]:
        edge = "top" if long_only else "outer"
        parts.append(f"a held name stays until it leaves the {edge} {_share(r['keep'])}")
    parts.append(
        {
            "equal": "the same amount in each name",
            "rank": "more in the names ranked higher",
            "score": "more in the names whose score stands out further",
        }[r["weighting"]]
    )
    if r["risk"] == "inverse_vol":
        parts.append("calmer stocks get more")
    if r["max_weight"] is not None:
        parts.append(f"at most {_share(r['max_weight'])} of the capital in one name")
    parts.append(
        "looks at the ranking every day"
        if r["rebalance_every"] == 1
        else f"looks at the ranking every {r['rebalance_every']} trading days"
    )
    if r["band"] > 0:
        parts.append(
            f"leaves a position alone while it is within {r['band']:g} average positions of "
            "its target"
        )
    return "; ".join(parts)


def trailing_volatility(marks: pd.DataFrame) -> pd.DataFrame:
    """Standard deviation of each ticker's daily returns over the last ``VOL_WINDOW`` days.

    ``marks`` is a date x ticker table of prices without gaps inside a
    ticker's life. The value on day t uses closes up to and including t. A
    ticker with fewer than ``VOL_MIN_DAYS`` returns in the window has none.
    """
    returns = marks / marks.shift(1) - 1.0
    return returns.rolling(VOL_WINDOW, min_periods=VOL_MIN_DAYS).std()


def _fit_budget(raw: np.ndarray, budget: float, cap: float | None) -> np.ndarray:
    """Scale non-negative ``raw`` to sum to ``budget`` with no entry above ``cap``.

    What a capped name cannot take is spread over the others in proportion.
    If every name is at the cap the sum stays below the budget, and the rest
    of the capital is not invested.
    """
    total = raw.sum()
    if not total > 0:
        return np.zeros_like(raw)
    weights = raw / total * budget
    if cap is None:
        return weights
    fixed = np.zeros(len(raw), dtype=bool)
    for _ in range(len(raw)):
        over = (weights > cap * (1 + 1e-12)) & ~fixed
        if not over.any():
            break
        fixed |= over
        rest = budget - cap * fixed.sum()
        free_total = raw[~fixed].sum()
        weights = np.where(fixed, cap, 0.0)
        if rest > 0 and free_total > 0:
            weights = np.where(fixed, cap, raw / free_total * rest)
    return weights


def _best(good: np.ndarray, among: np.ndarray, count: int) -> np.ndarray:
    """The ``count`` best of ``among`` by ``good``, and every name level with the last of them.

    Names with the same score are taken together: which of two equal names
    comes first in the table must not decide which one is held.
    """
    chosen = np.zeros(len(good), dtype=bool)
    available = int(among.sum())
    if count <= 0 or available == 0:
        return chosen
    order = np.argsort(-np.where(among, good, -np.inf), kind="stable")
    edge = good[order[min(count, available) - 1]]
    return among & (good >= edge)


def _one_side(
    good: np.ndarray,
    held: np.ndarray,
    value: np.ndarray | None,
    floor: float,
    vol: np.ndarray | None,
    budget: float,
    rules: dict[str, Any],
) -> np.ndarray:
    """Target weights (non-negative) of one side of the book for one day.

    ``good`` is each ticker's place in the day's ranking as a number between
    0 and 1, higher meaning more wanted on this side, NaN for no score.
    ``held`` marks the tickers already held on this side. ``value`` and
    ``floor`` are for ``weighting="score"``: the clipped scores, oriented
    like ``good``, and their level at the edge of ``keep``.

    Which names: the side has ``hold`` times the number of scored names as
    its places, at least one. The names that would fill them on their own,
    with every name level with the last of them, are the wanted ones. A name
    that is held stays while it is inside the wider ``keep`` share, and the
    places left go to the best of the wanted names that are not held yet.
    """
    out = np.zeros(len(good))
    scored = ~np.isnan(good)
    n_scored = int(scored.sum())
    if budget <= 0 or n_scored == 0:
        return out
    hold, keep = rules["hold"], rules["keep"]
    # In a long-short book a name can only be on the side of the middle it is on.
    eligible = scored & (good > 1.0 - MAX_HOLD[rules["side"]])
    # hold * n, rounded to the nearer whole number (a half goes down), at least one.
    n_slots = max(1, math.ceil(hold * n_scored - 0.5 - 1e-9))
    wanted = _best(good, eligible, n_slots)
    places = int(wanted.sum())  # more than n_slots only when equal scores share the edge
    stay = held & eligible & (good > 1.0 - keep)
    if stay.sum() > places:
        # More held names qualify than there are places: the best of them,
        # equal scores together here too.
        stay = _best(good, stay, places)
    members = stay | _best(good, wanted & ~stay, places - int(stay.sum()))
    if not members.any():
        return out

    if rules["weighting"] == "equal":
        raw = np.ones(len(good))
    elif rules["weighting"] == "rank":
        # Distance from the edge of the wider share. Where equal scores have
        # brought in names from beyond it, from just below the lowest of them.
        lowest = float(good[members].min())
        edge = 1.0 - keep
        raw = good - (edge if lowest > edge else lowest - 0.5 / n_scored)
    else:
        # Distance of the score from its level at the edge of the wider share.
        # Where a member stands at that level or below it (equal scores at
        # the edge, or every stock held), from one step below the lowest
        # member, a step being the members' range divided by their number.
        lowest, highest = float(value[members].min()), float(value[members].max())
        if lowest <= floor:
            floor = lowest - (highest - lowest) / int(members.sum())
        raw = value - floor
    raw = np.where(members, np.nan_to_num(np.maximum(raw, 0.0)), 0.0)
    if not raw.sum() > 0:  # nothing tells the members apart
        raw = members.astype("float64")
    if vol is not None:
        own = np.where(members & np.isfinite(vol) & (vol > 0), vol, np.nan)
        if np.isfinite(own).any():
            middle = np.nanmedian(own)
            own = np.clip(np.where(np.isnan(own), middle, own), *(c * middle for c in VOL_CLIP))
            raw = np.where(members, raw / own, 0.0)
    return _fit_budget(raw, budget, rules["max_weight"])


def build_book(
    scores: pd.DataFrame,
    outcome: pd.DataFrame,
    rules: dict[str, Any],
    volatility: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The weights held for each day's scores under ``rules``, and a summary of the book.

    ``scores`` is a date x ticker table, NaN meaning no opinion; only its
    ordering within a day matters, and for ``weighting="score"`` its spacing.
    ``outcome`` has the same shape: the return each position earns (0 where
    there is none), which is what moves the book between two trades.
    ``volatility`` is needed for ``risk="inverse_vol"`` only.

    Rules that hold on every day, whatever the settings:

    * No score, no position. A ticker without a score that day is sold, also
      between two looks at the ranking. What it frees waits in cash until the
      next look.
    * No leverage. The absolute weights never sum to more than 1: a book that
      has grown above that is cut back in proportion.
    * A long-short book has both sides or nothing, and at a look the two
      sides are given the same amount (with a band, the same to within one
      band of an average position on each side).
    * An empty book does not wait for its turn: the ranking is looked at on
      the first day that has scores again.

    ``max_weight`` holds at every look at the ranking. Between two looks a
    position drifts with its price and can stand above it.

    The summary has the average number of names on each side, the average
    invested share (``gross``) and the lowest on a day with a book
    (``lowest_gross``), the average tilt (``net``: long minus short), the
    furthest a long-short book stood from having as much short as long
    (``largest_tilt``), and the largest single position on any day.
    """
    rules = check_rules(rules, to_trade=True)
    long_budget, short_budget = SIDE_BUDGETS[rules["side"]]
    every, band, cap = rules["rebalance_every"], rules["band"], rules["max_weight"]
    two_sided = short_budget > 0
    by_score = rules["weighting"] == "score"
    if rules["risk"] == "inverse_vol" and volatility is None:
        raise ValueError('risk="inverse_vol" needs the table of volatilities')

    values = scores.to_numpy(dtype="float64")
    moves = np.nan_to_num(outcome.to_numpy(dtype="float64"))
    n_days, n_names = values.shape
    count = (~np.isnan(values)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        place = (scores.rank(axis=1).to_numpy() - 0.5) / count[:, None]
    vols = None
    if rules["risk"] == "inverse_vol":
        vols = volatility.reindex(index=scores.index, columns=scores.columns).to_numpy("float64")
    clipped = long_floor = short_floor = None
    if by_score:
        mean = scores.mean(axis=1)
        spread = scores.std(axis=1, ddof=0).fillna(0.0)
        table = scores.clip(mean - SCORE_CLIP * spread, mean + SCORE_CLIP * spread, axis=0)
        clipped = table.to_numpy(dtype="float64")
        long_floor = table.quantile(1.0 - rules["keep"], axis=1).to_numpy()
        short_floor = table.quantile(rules["keep"], axis=1).to_numpy()

    weights = np.zeros((n_days, n_names))
    book = np.zeros(n_names)
    last_look: int | None = None
    for day in range(n_days):
        if day:
            growth = 1.0 + float((book * moves[day - 1]).sum())
            book = book * (1.0 + moves[day - 1]) / growth if growth > 0 else np.zeros(n_names)
        scored = ~np.isnan(values[day])
        book = np.where(scored, book, 0.0)  # no score, no position
        if two_sided and not ((book > 0).any() and (book < 0).any()):
            book = np.zeros(n_names)  # one side alone is a bet on the market
        look = last_look is None or day - last_look >= every
        if look or (scored.any() and not book.any()):
            last_look = day
            vol = None if vols is None else vols[day]
            target = _one_side(
                place[day],
                book > 0,
                clipped[day] if by_score else None,
                long_floor[day] if by_score else 0.0,
                vol,
                long_budget,
                rules,
            )
            if two_sided:
                short_side = _one_side(
                    1.0 - place[day],
                    book < 0,
                    -clipped[day] if by_score else None,
                    -short_floor[day] if by_score else 0.0,
                    vol,
                    short_budget,
                    rules,
                )
                bought, sold = float(target.sum()), float(short_side.sum())
                if bought > 0 and sold > 0:
                    # As much short as long: a cap can stop one side short of its share.
                    even = min(bought, sold)
                    target = target * (even / bought) - short_side * (even / sold)
                else:
                    target = np.zeros(n_names)
            if band > 0 and target.any():
                book = _within_band(book, target, band, cap)
            else:
                book = target
            for sign, budget in ((1.0, long_budget), (-1.0, short_budget)):
                side = sign * book > 0
                total = float(np.abs(book[side]).sum())
                if total > budget * (1 + 1e-12):
                    book = np.where(side, book * (budget / total) if budget > 0 else 0.0, book)
        else:
            invested = float(np.abs(book).sum())
            if invested > 1.0 + 1e-12:
                book = book / invested  # no leverage
        weights[day] = book

    held_long = (weights > 0).sum(axis=1)
    held_short = (weights < 0).sum(axis=1)
    gross = np.abs(weights).sum(axis=1)
    net = weights.sum(axis=1)
    summary = {
        "long_names": float(held_long.mean()) if n_days else 0.0,
        "short_names": float(held_short.mean()) if n_days else 0.0,
        "gross": float(gross.mean()) if n_days else 0.0,
        "lowest_gross": float(gross[gross > 0].min()) if (gross > 0).any() else 0.0,
        "net": float(net.mean()) if n_days else 0.0,
        "largest_tilt": float(np.abs(net).max()) if two_sided and n_days else 0.0,
        "largest_position": float(np.abs(weights).max()) if weights.size else 0.0,
    }
    return pd.DataFrame(weights, index=scores.index, columns=scores.columns), summary


def _within_band(
    book: np.ndarray, target: np.ndarray, band: float, cap: float | None
) -> np.ndarray:
    """The book after a look with a no-trade band: trade only what is far from its target.

    A position is left alone while it is on the right side, within ``band``
    average positions of its target, and not above the cap. Every other name
    is traded: bought, sold, or brought back. The names that are traded do
    not go to their own targets exactly but share what the names left alone
    leave of their side, so that the side as a whole is as invested as the
    targets say. Without that, positions left alone below their targets
    would add up to idle cash, and in a long-short book to a tilt.

    A side is never left more than ``band`` average positions short of what
    the targets say. Where it would be (nothing on it needs trading, but a
    name sold between two looks has left cash; or the cap keeps the traded
    names from taking up what is left), the whole side is put on its targets.
    """
    typical = np.abs(target).sum() / np.count_nonzero(target)
    near = (
        (target != 0)
        & (np.sign(book) == np.sign(target))
        & (np.abs(target - book) <= band * typical)
    )
    if cap is not None:
        near &= np.abs(book) <= cap * (1 + 1e-12)
    new = np.where(near, book, target)
    for sign in (1.0, -1.0):
        side = sign * target > 0
        moved, left = side & ~near, side & near
        if not left.any():
            continue
        wanted = float(np.abs(target[side]).sum())
        rest = wanted - float(np.abs(book[left]).sum())
        if not moved.any():
            if abs(rest) > band * typical:
                new[left] = target[left]
            continue
        if rest > 0:
            new[moved] = sign * _fit_budget(np.abs(target[moved]), rest, cap)
        total = float(np.abs(new[side]).sum())
        if total > wanted * (1 + 1e-12):
            new[side] *= wanted / total
        elif wanted - total > band * typical:
            # The cap kept the traded names from taking up all that was left.
            new[side] = target[side]
    return new

"""Trade rules (referee/portfolio.py), checked on tables small enough to work out by hand.

Reminder of the timeline: a score dated day i is traded at the close of day
i+1 and earns the close-to-close return of day i+2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from referee.engine import long_short_weights, score_with_daily_returns
from referee.evaluate import evaluate, read_log
from referee.portfolio import (
    MIN_MAX_WEIGHT,
    RULE_HELP,
    RULE_KEYS,
    VOL_CLIP,
    _within_band,
    build_book,
    check_rules,
    describe_rules,
    trailing_volatility,
)

LONG_ONLY = {"side": "long_only", "weighting": "equal"}


def table(columns: dict, start="2021-03-01") -> pd.DataFrame:
    """A small date x ticker table on consecutive business days."""
    n = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=pd.bdate_range(start, periods=n), dtype="float64")


def flat(scores: pd.DataFrame) -> pd.DataFrame:
    """Prices that never move: the book only changes when the rules trade it."""
    return pd.DataFrame(0.0, index=scores.index, columns=scores.columns)


def book(scores, rules, outcome=None, volatility=None) -> pd.DataFrame:
    weights, _ = build_book(scores, flat(scores) if outcome is None else outcome, rules, volatility)
    return weights


def random_scores(n_days=60, n_names=12, seed=0, missing=0.1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n_days, n_names))
    values[rng.random(values.shape) < missing] = np.nan
    names = [f"T{i:02d}" for i in range(n_names)]
    return pd.DataFrame(values, index=pd.bdate_range("2021-03-01", periods=n_days), columns=names)


def random_moves(scores: pd.DataFrame, seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(0, 0.02, size=scores.shape), index=scores.index, columns=scores.columns
    )


# --- the rules themselves ----------------------------------------------------------
def test_rules_left_out_are_the_plainest_book():
    assert check_rules({}) == {
        "side": "long_short",
        "hold": 0.5,
        "keep": 0.5,
        "weighting": "rank",
        "risk": "none",
        "max_weight": None,
        "rebalance_every": 1,
        "band": 0.0,
    }
    assert set(check_rules({})) == set(RULE_KEYS) == set(RULE_HELP)
    # keep follows hold when it is not given, and None counts as not given.
    assert check_rules({"side": "long_only", "hold": 0.2, "keep": None})["keep"] == 0.2
    # Checking twice changes nothing.
    full = check_rules({"side": "long_only", "hold": 0.1, "keep": 0.3, "band": 0.5})
    assert check_rules(full) == full


@pytest.mark.parametrize(
    ("rules", "message"),
    [
        ([], "must be an object"),
        ({"leverage": 2}, "unknown trade rule"),
        ({"side": "short_only"}, "side must be one of"),
        ({"hold": 0}, "hold must be above 0"),
        ({"hold": 0.6}, "at most 0.5 in a long_short book"),
        ({"side": "long_only", "hold": 1.5}, "at most 1 in a long_only book"),
        ({"hold": "many"}, "hold must be a number"),
        ({"hold": True}, "hold must be a number"),
        ({"hold": float("nan")}, "finite"),
        ({"hold": 0.3, "keep": 0.2}, "keep must be between hold"),
        ({"hold": 0.3, "keep": 0.7}, "keep must be between hold"),
        ({"weighting": "cap"}, "weighting must be one of"),
        ({"risk": "low"}, "risk must be one of"),
        ({"max_weight": 0}, "max_weight must be above 0"),
        ({"max_weight": 1.5}, "max_weight must be above 0"),
        ({"rebalance_every": 0}, "between 1 and"),
        ({"rebalance_every": 2.5}, "whole number"),
        ({"rebalance_every": True}, "rebalance_every must be a number"),
        ({"rebalance_every": 500}, "between 1 and"),
        ({"band": -0.1}, "band must be between"),
        ({"band": 9}, "band must be between"),
    ],
)
def test_bad_rules_are_refused_with_a_reason(rules, message):
    with pytest.raises(ValueError, match=message):
        check_rules(rules)


def test_the_smallest_cap_that_is_taken_still_gives_a_book_with_a_result():
    """A cap of 1e-12 used to be accepted, and gave a book 3e-12 invested with no Sharpe ratio."""
    assert MIN_MAX_WEIGHT == 1e-4
    rules = {"side": "long_only", "hold": 0.2, "weighting": "equal"}
    least = check_rules({**rules, "max_weight": MIN_MAX_WEIGHT}, to_trade=True)
    assert least["max_weight"] == MIN_MAX_WEIGHT
    # Refused where rules are asked for and where a book is built.
    for cap in (1e-12, 0.00009):
        with pytest.raises(ValueError, match=r"max_weight must be at least 0\.0001"):
            check_rules({**rules, "max_weight": cap}, to_trade=True)
    # A run that was made with such a cap before can still be read and described.
    assert check_rules({**rules, "max_weight": 1e-12})["max_weight"] == 1e-12
    assert "of the capital in one name" in describe_rules({**rules, "max_weight": 1e-12})
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2021-01-04", periods=60)
    scores = pd.DataFrame(rng.normal(size=(60, 10)), index=days, columns=list("ABCDEFGHIJ"))
    moves = pd.DataFrame(rng.normal(0, 0.01, size=(60, 10)), index=days, columns=scores.columns)
    weights, summary = build_book(scores, moves, {**rules, "max_weight": MIN_MAX_WEIGHT})
    # Two names at the cap each: the invested share is what the result is told with.
    assert summary["gross"] == pytest.approx(2 * MIN_MAX_WEIGHT)
    assert weights.abs().max().max() <= MIN_MAX_WEIGHT * (1 + 1e-9)
    with pytest.raises(ValueError, match="leaves nearly all of the capital in cash"):
        build_book(scores, moves, {**rules, "max_weight": 1e-12})


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 2.5, "weekly", True])
def test_a_rebalance_interval_that_is_no_whole_number_is_refused_in_words(value):
    with pytest.raises(ValueError, match="rebalance_every"):
        check_rules({"rebalance_every": value})


def test_rules_in_words():
    text = describe_rules(
        {
            "side": "long_only",
            "hold": 0.2,
            "keep": 0.4,
            "weighting": "equal",
            "risk": "inverse_vol",
            "max_weight": 0.05,
            "rebalance_every": 5,
            "band": 0.25,
        }
    )
    assert text.startswith("buy-only: holds the top 20% of the ranking")
    for part in (
        "stays until it leaves the top 40%",
        "the same amount in each name",
        "calmer stocks get more",
        "at most 5% of the capital in one name",
        "every 5 trading days",
        "within 0.25 average positions",
    ):
        assert part in text
    assert describe_rules({}).startswith(
        "long-short: holds the upper half long, the lower half short"
    )
    assert "every scored stock" in describe_rules({"side": "long_only", "hold": 1.0})
    assert "top 10% long and the bottom 10% short" in describe_rules({"hold": 0.1})


# --- the plainest rules are the engine's own book ------------------------------------
def test_default_rules_rebuild_the_rank_weighted_book():
    scores = random_scores(seed=3)
    scores.iloc[5] = np.nan  # a day without scores
    scores.iloc[6] = 1.0  # a day on which nothing is ranked above anything
    scores.iloc[7, :6] = 2.0  # ties
    expected = long_short_weights(scores)
    weights, summary = build_book(scores, random_moves(scores), {})
    pd.testing.assert_frame_equal(weights, expected, check_exact=False, atol=1e-12)
    assert summary["gross"] == pytest.approx(expected.abs().sum(axis=1).mean())
    assert summary["net"] == pytest.approx(0.0, abs=1e-12)


def test_default_rules_give_the_same_result_as_no_rules():
    rng = np.random.default_rng(5)
    scores = random_scores(n_days=80, seed=4, missing=0.05)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, size=scores.shape), axis=0))
    close = pd.DataFrame(close, index=scores.index, columns=scores.columns)
    plain, plain_daily = score_with_daily_returns(scores, close, scores.index[0])
    ruled, ruled_daily = score_with_daily_returns(scores, close, scores.index[0], rules={})
    pd.testing.assert_frame_equal(plain_daily, ruled_daily, check_exact=False, atol=1e-12)
    for key in ("sharpe", "cagr", "turnover", "ic", "max_drawdown"):
        assert ruled[key] == pytest.approx(plain[key])
    assert "rules" not in plain and "book" not in plain
    assert ruled["rules"] == check_rules({})
    assert ruled["book"]["long_names"] > 0


# --- which stocks -------------------------------------------------------------------
def test_buy_only_holds_the_top_of_the_ranking_in_equal_amounts():
    scores = table({"A": [5, 1], "B": [4, 2], "C": [3, 3], "D": [2, 4], "E": [1, 5]})
    weights, summary = build_book(scores, flat(scores), {**LONG_ONLY, "hold": 0.4})
    # Five names, 40% of them: the best two, half of the capital each.
    assert weights.iloc[0].to_dict() == {"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0, "E": 0.0}
    assert weights.iloc[1].to_dict() == {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.5, "E": 0.5}
    assert summary == {
        "long_names": 2.0,
        "short_names": 0.0,
        "gross": 1.0,
        "lowest_gross": 1.0,
        "net": 1.0,
        "largest_tilt": 0.0,
        "largest_position": 0.5,
    }


def test_long_short_holds_both_ends():
    scores = table(
        {name: [value] for name, value in zip("ABCDEFGHIJ", range(10, 0, -1), strict=True)}
    )
    weights = book(scores, {"hold": 0.2, "weighting": "equal"})
    row = weights.iloc[0]
    assert row[["A", "B"]].tolist() == [0.25, 0.25]
    assert row[["I", "J"]].tolist() == [-0.25, -0.25]
    assert (row[list("CDEFGH")] == 0).all()


def test_a_held_name_stays_until_it_leaves_the_wider_share():
    #         day 0  day 1  day 2
    # A       1st    3rd    5th      bought, kept while in the top 3 of 5, then sold
    # B       2nd    1st    1st
    # C       3rd    2nd    2nd      not bought on day 1: A still has the place
    scores = table({"A": [5, 3, 1], "B": [4, 5, 5], "C": [3, 4, 4], "D": [2, 2, 3], "E": [1, 1, 2]})
    rules = {**LONG_ONLY, "hold": 0.4}
    without = book(scores, rules)
    assert (without.iloc[1][["B", "C"]] == 0.5).all()  # no buffer: A is replaced at once

    buffered = book(scores, {**rules, "keep": 0.6})
    assert (buffered.iloc[0][["A", "B"]] == 0.5).all()
    assert (buffered.iloc[1][["A", "B"]] == 0.5).all() and buffered.iloc[1]["C"] == 0
    assert (buffered.iloc[2][["B", "C"]] == 0.5).all() and buffered.iloc[2]["A"] == 0


def test_the_book_never_holds_more_names_than_hold_allows():
    scores = random_scores(n_days=120, n_names=20, seed=8, missing=0.0)
    weights = book(scores, {**LONG_ONLY, "hold": 0.25, "keep": 0.8})
    assert ((weights > 0).sum(axis=1) == 5).all()


def test_a_short_stays_until_it_leaves_the_wider_share_too():
    names = list("ABCDEFGHIJ")
    order = [  # best first, one line per day
        "ABCDEFGHIJ",  # I and J are sold short
        "ABCDEFGIHJ",  # I is now third from the bottom: inside the wider 30%, it stays
        "ABCDEFIGHJ",  # fourth from the bottom: bought back, H is sold short instead
    ]
    scores = table({n: [float(10 - day.index(n)) for day in order] for n in names})
    weights = book(scores, {"hold": 0.2, "keep": 0.3, "weighting": "equal"})
    shorts = [sorted(weights.columns[row < 0]) for row in weights.to_numpy()]
    assert shorts == [["I", "J"], ["I", "J"], ["H", "J"]]
    assert (weights.clip(upper=0).sum(axis=1) == -0.5).all()
    plain = book(scores, {"hold": 0.2, "weighting": "equal"})
    assert sorted(plain.columns[plain.iloc[1] < 0]) == ["H", "J"]  # no buffer: replaced at once


def test_held_names_give_up_places_when_the_list_shrinks():
    # Four names and half of them held: A and B. Then two of the others lose
    # their scores, and half of two names is one place. Both A and B are
    # inside the wider share, and the better of them keeps the place.
    scores = table({"A": [4, 1], "B": [3, 2], "C": [2, np.nan], "D": [1, np.nan]})
    weights = book(scores, {**LONG_ONLY, "hold": 0.5, "keep": 1.0})
    assert weights.iloc[0].tolist() == [0.5, 0.5, 0.0, 0.0]
    assert weights.iloc[1].tolist() == [0.0, 1.0, 0.0, 0.0]


def test_equal_scores_among_held_names_are_kept_or_dropped_together():
    # A and D are held. Then C loses its score: three names, half of them is
    # one place, and A and D, with the same score, both qualify to stay. They
    # stay together, whichever of them comes first in the table.
    scores = table({"A": [2, 0], "B": [1, 1], "C": [1, np.nan], "D": [2, 0]})
    rules = {**LONG_ONLY, "hold": 0.5, "keep": 1.0}
    weights = book(scores, rules)
    assert weights.iloc[0].to_dict() == {"A": 0.5, "B": 0.0, "C": 0.0, "D": 0.5}
    assert weights.iloc[1].to_dict() == {"A": 0.5, "B": 0.0, "C": 0.0, "D": 0.5}
    turned = book(scores[list("DCBA")], rules)
    assert turned.iloc[1].to_dict() == weights.iloc[1].to_dict()


@pytest.mark.parametrize("rules", [
    {"side": "long_only", "hold": 0.2, "keep": 0.4, "weighting": "equal"},
    {"side": "long_only", "hold": 0.3, "keep": 0.6, "weighting": "score", "band": 0.5},
    {"hold": 0.2, "keep": 0.4, "weighting": "rank", "rebalance_every": 3},
    {"hold": 0.3, "weighting": "equal", "max_weight": 0.1, "band": 0.4},
])  # fmt: skip
def test_the_order_of_the_columns_never_decides_the_book(rules):
    rng = np.random.default_rng(71)
    for _ in range(12):
        values = rng.integers(0, 5, size=(40, 14)).astype("float64")
        values[rng.random(values.shape) < 0.15] = np.nan
        names = [f"T{i:02d}" for i in range(14)]
        scores = pd.DataFrame(values, index=pd.bdate_range("2021-03-01", periods=40), columns=names)
        moves = random_moves(scores, seed=int(rng.integers(1_000_000)))
        shuffled = list(rng.permutation(names))
        straight = book(scores, rules, outcome=moves)
        turned = book(scores[shuffled], rules, outcome=moves[shuffled])
        pd.testing.assert_frame_equal(straight, turned[names], atol=1e-12)


def test_no_score_means_no_position():
    scores = table({"A": [3, np.nan, 3], "B": [2, 2, 2], "C": [1, 1, 1]})
    weights = book(scores, {**LONG_ONLY, "hold": 0.34, "rebalance_every": 21})
    assert weights["A"].tolist() == [1.0, 0.0, 0.0]  # sold, and not bought back until due
    scores.iloc[1] = np.nan  # a day with no scores at all is a day in cash
    assert (book(scores, {**LONG_ONLY, "hold": 0.34}).iloc[1] == 0).all()


def test_equal_scores_rank_nobody_above_anybody():
    scores = table({"A": [1.0], "B": [1.0], "C": [1.0], "D": [1.0]})
    # Nobody is above the middle, so a long-short book has no sides.
    assert (book(scores, {"hold": 0.5}) == 0).all().all()
    # A buy-only book holds equal scores together: with all of them equal, everything.
    assert (book(scores, {**LONG_ONLY, "hold": 0.5}) == 0.25).all().all()
    assert (book(scores, {**LONG_ONLY, "hold": 1.0}) == 0.25).all().all()


def test_names_with_the_same_score_are_held_together():
    # Four names share the best score and there are two places: all four are
    # held, with half as much each. Which comes first in the table plays no part.
    scores = table({name: [5.0] for name in "ABCD"} | {name: [1.0] for name in "EFGH"})
    weights = book(scores, {**LONG_ONLY, "hold": 0.25})
    assert weights.iloc[0].to_dict() == dict.fromkeys("ABCD", 0.25) | dict.fromkeys("EFGH", 0.0)
    shuffled = book(scores[list("HGFEDCBA")], {**LONG_ONLY, "hold": 0.25})
    assert shuffled.iloc[0].to_dict() == weights.iloc[0].to_dict()
    # A score of 0 or 1 with half the names at 1: the ones are bought, not nothing.
    flags = table({name: [1.0, 1.0] for name in "ABCDE"} | {name: [0.0, 0.0] for name in "FGHIJ"})
    for rules in ({**LONG_ONLY, "hold": 0.2}, {**LONG_ONLY, "hold": 0.2, "keep": 0.4}):
        held = book(flags, rules)
        assert (held[list("ABCDE")] == 0.2).all().all() and (held[list("FGHIJ")] == 0).all().all()
    # With rank weights a tie at the edge still gets something, less than the names above it.
    mixed = table({"A": [9.0], "B": [5.0], "C": [5.0], "D": [5.0], "E": [5.0], "F": [1.0]})
    row = book(mixed, {**LONG_ONLY, "hold": 0.34, "weighting": "rank"}).iloc[0]
    assert row["A"] > row["B"] == row["C"] == row["D"] == row["E"] > 0 == row["F"]
    assert row.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("levels", [2, 3, 10])
def test_default_rules_rebuild_the_rank_weighted_book_with_ties(levels):
    rng = np.random.default_rng(levels)
    values = rng.integers(0, levels, size=(300, 11)).astype("float64")
    values[rng.random(values.shape) < 0.1] = np.nan
    scores = pd.DataFrame(values, index=pd.bdate_range("2021-03-01", periods=300))
    scores.columns = [f"T{i:02d}" for i in range(11)]
    # Prices move, so yesterday's book is never today's target by accident.
    weights = book(scores, {}, outcome=random_moves(scores, seed=levels))
    pd.testing.assert_frame_equal(weights, long_short_weights(scores), atol=1e-12)
    one = table({"A": [1.0], "B": [2.0], "C": [2.0], "D": [2.0], "E": [2.0]})
    assert book(one, {}).iloc[0].tolist() == pytest.approx([-0.5, 0.125, 0.125, 0.125, 0.125])


def test_there_is_always_a_best_name_to_hold():
    scores = table({"A": [4.0], "B": [3.0], "C": [2.0], "D": [1.0]})
    # A tenth of four names is less than half a name: the best one is held.
    assert book(scores, {**LONG_ONLY, "hold": 0.1}).iloc[0].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert book(scores, {"hold": 0.1}).iloc[0].tolist() == [0.5, 0.0, 0.0, -0.5]
    alone = table({"A": [4.0], "B": [np.nan]})
    assert book(alone, {**LONG_ONLY, "hold": 0.5}).iloc[0].tolist() == [1.0, 0.0]


@pytest.mark.parametrize(
    "n_names, hold, expected",
    [(5, 0.3, 1), (5, 0.31, 2), (10, 0.25, 2), (10, 0.35, 3), (50, 0.07, 3), (8, 0.05, 1)],
)
def test_places_are_hold_times_names_to_the_nearer_whole_number(n_names, hold, expected):
    scores = table({f"T{i:02d}": [float(i), float(n_names - i)] for i in range(n_names)})
    weights = book(scores, {**LONG_ONLY, "hold": hold, "keep": min(1.0, hold * 2)})
    # The same count on the first day and after the ranking has turned over.
    assert (weights > 0).sum(axis=1).tolist() == [expected, expected]


def test_a_long_short_book_needs_both_sides():
    scores = table({"A": [2.0], "B": [1.0]})
    weights = book(scores, {"hold": 0.5, "weighting": "equal"})
    assert weights.iloc[0].to_dict() == {"A": 0.5, "B": -0.5}
    one = table({"A": [2.0], "B": [np.nan]})
    assert (book(one, {"hold": 0.5}) == 0).all().all()


# --- how much of each ----------------------------------------------------------------
def test_rank_weighting_by_hand():
    scores = table({"A": [9], "B": [8], "C": [7], "D": [6], "E": [5], "F": [4], "G": [3], "H": [2]})
    weights = book(scores, {"side": "long_only", "hold": 0.5, "weighting": "rank"})
    # Eight names, places (rank - 0.5) / 8. The top half lies 3.5, 2.5, 1.5 and
    # 0.5 eighths above the edge at 0.5: weights in proportion 7 : 5 : 3 : 1.
    assert weights.iloc[0][list("ABCD")].tolist() == pytest.approx([7 / 16, 5 / 16, 3 / 16, 1 / 16])
    assert weights.iloc[0][list("EFGH")].abs().sum() == 0


def test_score_weighting_by_hand():
    scores = table({"A": [10.0], "B": [4.0], "C": [2.0], "D": [0.0]})
    weights = book(scores, {"side": "long_only", "hold": 0.5, "weighting": "score"})
    # The edge of the upper half is the median, 3. A stands 7 above it, B 1.
    assert weights.iloc[0].tolist() == pytest.approx([7 / 8, 1 / 8, 0, 0])
    both = book(scores, {"hold": 0.5, "weighting": "score"})
    # Half of the capital on each side. Short side: C is 1 below the median, D 3 below.
    assert both.iloc[0].tolist() == pytest.approx([7 / 16, 1 / 16, -1 / 8, -3 / 8])


def test_rank_and_score_weights_are_measured_from_the_edge_of_keep():
    scores = table({name: [float(9 - i)] for i, name in enumerate("ABCDEFGH")})
    # Eight names, a quarter held: A and B at places 7.5/8 and 6.5/8. The edge
    # of the wider share (half) is at 4/8: weights in proportion 3.5 : 2.5.
    rules = {"side": "long_only", "hold": 0.25, "keep": 0.5}
    ranked = book(scores, {**rules, "weighting": "rank"}).iloc[0]
    assert ranked[["A", "B"]].tolist() == pytest.approx([7 / 12, 5 / 12])
    # By score: the level a half of the names lie above is 5.5. A (9) is 3.5 above, B 2.5.
    by_score = book(scores, {**rules, "weighting": "score"}).iloc[0]
    assert by_score[["A", "B"]].tolist() == pytest.approx([7 / 12, 5 / 12])


def test_score_weighting_on_the_short_side_by_hand():
    scores = table({name: [float(8 - i)] for i, name in enumerate("ABCDEFGH")})
    weights = book(scores, {"hold": 0.25, "weighting": "score"}).iloc[0]
    # Scores 8 to 1. A quarter of the names lie above 6.25: A is 1.75 above, B
    # 0.75. A quarter lie below 2.75: H is 1.75 below, G 0.75.
    assert weights[["A", "B"]].tolist() == pytest.approx([0.35, 0.15])
    assert weights[["G", "H"]].tolist() == pytest.approx([-0.15, -0.35])
    assert weights[list("CDEF")].abs().sum() == 0


def test_one_wild_score_does_not_take_the_whole_book():
    values = {f"T{i:02d}": [float(i)] for i in range(19)} | {"WILD": [1000.0]}
    scores = table(values)
    weights = book(scores, {"side": "long_only", "hold": 0.2, "weighting": "score"}).iloc[0]
    # Scores count up to three standard deviations from the day's mean, no further.
    row = scores.iloc[0]
    top = row.mean() + 3 * row.std(ddof=0)
    assert top < 1000
    clipped = row.clip(upper=top)
    above = (clipped - clipped.quantile(0.8)).clip(lower=0)
    expected = above / above.sum()
    assert weights.to_numpy() == pytest.approx(expected.to_numpy())
    assert 0.9 < weights["WILD"] < 1.0 and (weights[["T16", "T17", "T18"]] > 0).all()


def test_every_name_held_gets_something_under_score_weights():
    # Four names share the score at the edge of the top third. By rank or by
    # score, each of them gets a share, smaller than the name above them.
    tied = table({"A": [9.0], "B": [5.0], "C": [5.0], "D": [5.0], "E": [5.0], "F": [1.0]})
    for weighting in ("rank", "score"):
        row = book(tied, {"side": "long_only", "hold": 0.34, "weighting": weighting}).iloc[0]
        assert row.tolist() == pytest.approx([0.6, 0.1, 0.1, 0.1, 0.1, 0.0])
    # Holding everything holds everything: the lowest score is one step
    # (the range of 3 over 4 names) above where the distances are taken from.
    every = table({"A": [4.0], "B": [3.0], "C": [2.0], "D": [1.0]})
    row = book(every, {"side": "long_only", "hold": 1.0, "weighting": "score"}).iloc[0]
    assert row.tolist() == pytest.approx([3.75 / 9, 2.75 / 9, 1.75 / 9, 0.75 / 9])
    both = book(every, {"hold": 0.5, "weighting": "score"}).iloc[0]
    assert (both != 0).all() and both.abs().sum() == pytest.approx(1.0)


def test_score_weighting_falls_back_to_equal_when_scores_do_not_differ():
    scores = table({"A": [2.0], "B": [2.0], "C": [2.0], "D": [1.0]})
    weights = book(scores, {"side": "long_only", "hold": 0.75, "weighting": "score"})
    assert weights.iloc[0].tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0])


def test_max_weight_caps_a_name_and_hands_the_rest_on():
    scores = table({"A": [10.0], "B": [4.0], "C": [3.5], "D": [3.0], "E": [0.0], "F": [-1.0]})
    rules = {"side": "long_only", "hold": 0.5, "weighting": "score"}
    free = book(scores, rules).iloc[0]
    assert free["A"] > 0.8
    capped = book(scores, {**rules, "max_weight": 0.5}).iloc[0]
    assert capped["A"] == pytest.approx(0.5)
    assert capped.sum() == pytest.approx(1.0)
    # The others share what A could not take, in the proportion they had.
    assert capped["B"] / capped["C"] == pytest.approx(free["B"] / free["C"])
    # A cap too tight for the number of names leaves capital uninvested.
    tight = book(scores, {**rules, "max_weight": 0.2}).iloc[0]
    assert tight[["A", "B", "C"]].tolist() == pytest.approx([0.2, 0.2, 0.2])
    assert tight.sum() == pytest.approx(0.6)


def test_inverse_vol_gives_the_calmer_stock_more():
    scores = table({"A": [3.0], "B": [2.0], "C": [1.0], "D": [0.0]})
    vol = table({"A": [0.03], "B": [0.01], "C": [0.02], "D": [0.02]})
    rules = {**LONG_ONLY, "hold": 0.5, "risk": "inverse_vol"}
    weights = book(scores, rules, volatility=vol)
    # 1/0.03 against 1/0.01: a quarter and three quarters.
    assert weights.iloc[0].tolist() == pytest.approx([0.25, 0.75, 0, 0])
    # A name without a volatility yet is treated as the median of the names held.
    unknown = table({"A": [np.nan], "B": [0.01], "C": [0.02], "D": [0.02]})
    assert book(scores, rules, volatility=unknown).iloc[0].tolist() == pytest.approx(
        [0.5, 0.5, 0, 0]
    )
    # A very quiet stock counts as half the median at the least.
    quiet = table({"A": [0.02], "B": [0.0001], "C": [0.02], "D": [0.02]})
    middle = (0.02 + 0.0001) / 2
    expected_b = (1 / (VOL_CLIP[0] * middle)) / (1 / (VOL_CLIP[0] * middle) + 1 / 0.02)
    assert book(scores, rules, volatility=quiet).iloc[0]["B"] == pytest.approx(expected_b)
    with pytest.raises(ValueError, match="needs the table of volatilities"):
        book(scores, rules)


def test_trailing_volatility_uses_the_past_only():
    rng = np.random.default_rng(2)
    marks = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.02, size=(120, 3)), axis=0)),
        index=pd.bdate_range("2021-01-01", periods=120),
        columns=list("ABC"),
    )
    full = trailing_volatility(marks)
    assert full.iloc[:21].isna().all().all()  # 21 returns are needed first
    assert full.iloc[21:].notna().all().all()
    pd.testing.assert_frame_equal(trailing_volatility(marks.iloc[:80]), full.iloc[:80])
    returns = marks["A"].pct_change()
    assert full["A"].iloc[100] == pytest.approx(returns.iloc[38:101].std())


# --- when to trade --------------------------------------------------------------------
def test_between_two_looks_at_the_ranking_nothing_is_traded():
    scores = random_scores(n_days=30, n_names=10, seed=11, missing=0.0)
    rng = np.random.default_rng(12)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, size=(32, 10)), axis=0))
    close = pd.DataFrame(
        close, index=pd.bdate_range("2021-03-01", periods=32), columns=scores.columns
    )
    rules = {**LONG_ONLY, "hold": 0.3, "rebalance_every": 5}
    result, daily = score_with_daily_returns(scores, close, scores.index[0], rules=rules)
    traded = daily["traded"].to_numpy()
    on_days = np.arange(len(traded)) % 5 == 0
    assert traded[0] == pytest.approx(1.0)  # the entry from cash
    assert (traded[on_days] > 1e-6).all()
    assert np.abs(traded[~on_days]).max() < 1e-12
    daily_rules = {**rules, "rebalance_every": 1}
    every_day, _ = score_with_daily_returns(scores, close, scores.index[0], rules=daily_rules)
    assert result["turnover"] < every_day["turnover"]


def test_the_book_drifts_with_prices_between_trades():
    scores = table({"A": [2, 2, 2], "B": [1.5, 1.5, 1.5], "C": [1, 1, 1], "D": [0, 0, 0]})
    moves = table({"A": [0.10, 0.0, 0.0], "B": [0.0, 0.0, 0.0], "C": [0, 0, 0], "D": [0, 0, 0]})
    weights = book(scores, {**LONG_ONLY, "hold": 0.5, "rebalance_every": 21}, outcome=moves)
    assert weights.iloc[0][["A", "B"]].tolist() == [0.5, 0.5]
    # A rose 10%: 0.55 of a book now worth 1.05.
    assert weights.iloc[1][["A", "B"]].tolist() == pytest.approx([0.55 / 1.05, 0.5 / 1.05])
    assert weights.iloc[2][["A", "B"]].tolist() == pytest.approx([0.55 / 1.05, 0.5 / 1.05])
    # Traded every day, it is put back to half and half.
    daily = book(scores, {**LONG_ONLY, "hold": 0.5}, outcome=moves)
    assert daily.iloc[1][["A", "B"]].tolist() == [0.5, 0.5]


def test_drift_with_cash_and_with_shorts_by_hand():
    scores = table({"A": [4, 4], "B": [3, 3], "C": [2, 2], "D": [1, 1]})
    moves = table({"A": [0.5, 0.0], "B": [0.0, 0.0], "C": [0.2, 0.0], "D": [0.0, 0.0]})
    slow = {"weighting": "equal", "hold": 0.5, "rebalance_every": 21}
    # Buy-only with a cap that leaves 40% in cash: A and B at 0.3. A rises by
    # half, the capital grows to 1.15, cash included.
    capped = book(scores, {**slow, "side": "long_only", "max_weight": 0.3}, outcome=moves)
    assert capped.iloc[0].tolist() == pytest.approx([0.3, 0.3, 0.0, 0.0])
    assert capped.iloc[1].tolist() == pytest.approx([0.45 / 1.15, 0.3 / 1.15, 0.0, 0.0])
    # Long-short: A long gains 0.125, C short loses 0.05: capital 1.075.
    # Positions 0.375, 0.25, -0.3, -0.25 add up to 1.175 of 1.075: more than
    # the capital, so all are cut in proportion (no leverage).
    both = book(scores, slow, outcome=moves)
    assert both.iloc[0].tolist() == pytest.approx([0.25, 0.25, -0.25, -0.25])
    assert both.iloc[1].tolist() == pytest.approx([x / 1.175 for x in (0.375, 0.25, -0.3, -0.25)])
    assert both.iloc[1].abs().sum() == pytest.approx(1.0)


def test_a_long_short_book_is_as_much_short_as_long_at_a_look():
    # Two places a side and a cap of 0.2. The longs A and B can take 0.4
    # between them. Three names share the lowest score and are sold together:
    # they could take the whole half, and get 0.4 too.
    scores = table({"A": [9.0], "B": [8.0], "C": [5.0], "D": [1.0], "E": [1.0], "F": [1.0]})
    weights, summary = build_book(
        scores, flat(scores), {"hold": 0.34, "weighting": "equal", "max_weight": 0.2}
    )
    assert weights.iloc[0].tolist() == pytest.approx([0.2, 0.2, 0.0, -0.4 / 3, -0.4 / 3, -0.4 / 3])
    assert summary["largest_tilt"] == pytest.approx(0.0, abs=1e-12)
    assert summary["net"] == pytest.approx(0.0, abs=1e-12)


def test_band_does_not_let_a_side_grow_past_its_targets():
    # Targets of 0.2 for three names: the cap leaves the rest in cash. Two are
    # held at 0.25 (too far from 0.2 to be left with a tight band, close enough
    # with a wide one) and the third is new.
    held = np.array([0.25, 0.25, 0.0, 0.0])
    target = np.array([0.2, 0.2, 0.2, 0.0])
    assert _within_band(held, target, 0.1, None).tolist() == pytest.approx([0.2, 0.2, 0.2, 0.0])
    # Left alone, the two hold 0.5 of the 0.6 the side should have: the new
    # name gets the 0.1 that is left of it.
    assert _within_band(held, target, 1.0, None).tolist() == pytest.approx([0.25, 0.25, 0.1, 0.0])
    # Held at 0.32 each they are above what the whole side should have: the
    # new name is bought at its target and the side is scaled back to 0.6.
    more = np.array([0.32, 0.32, 0.0, 0.0])
    after = _within_band(more, target, 1.0, None)
    assert after.sum() == pytest.approx(0.6)
    assert after.tolist() == pytest.approx(
        [0.32 * 0.6 / 0.84, 0.32 * 0.6 / 0.84, 0.2 * 0.6 / 0.84, 0]
    )


def test_a_long_short_book_that_loses_a_side_is_closed_and_built_again():
    slow = {"weighting": "equal", "hold": 0.5, "rebalance_every": 21}
    # Both shorts lose their scores between two looks. Longs alone would be a
    # bet on the market: the book is closed, and built again from what is
    # scored: A against B.
    scores = table({"A": [4, 4], "B": [3, 3], "C": [2, np.nan], "D": [1, np.nan]})
    weights = book(scores, slow)
    assert weights.iloc[0].tolist() == [0.25, 0.25, -0.25, -0.25]
    assert weights.iloc[1].tolist() == [0.5, -0.5, 0.0, 0.0]
    # Where the two that are left cannot be told apart, nothing is held.
    level = table({"A": [4, 3], "B": [3, 3], "C": [2, np.nan], "D": [1, np.nan]})
    assert book(level, slow).iloc[1].abs().sum() == 0


def test_band_leaves_small_differences_alone():
    scores = table({"A": [2, 2, 2], "B": [1.5, 1.5, 1.5], "C": [1, 1, 3], "D": [0, 0, 0]})
    moves = table({"A": [0.10, 0.50, 0.0], "B": [0.0, 0.0, 0.0], "C": [0, 0, 0], "D": [0, 0, 0]})
    rules = {**LONG_ONLY, "hold": 0.5, "band": 0.2}
    weights = book(scores, rules, outcome=moves)
    # Day 1: A drifted to 0.524, B to 0.476. Both are within 0.2 positions
    # (0.2 x 0.5 = 0.1) of the target 0.5: nothing is traded.
    assert weights.iloc[1][["A", "B"]].tolist() == pytest.approx([0.55 / 1.05, 0.5 / 1.05])
    # Day 2: C has taken B's place. B is sold whatever the band says, C is
    # bought in full. A has drifted to 0.611 of a book it now dominates, more
    # than 0.1 from its target, so it is cut back to 0.5.
    assert weights.iloc[2].tolist() == pytest.approx([0.5, 0.0, 0.5, 0.0])


def test_band_keeps_the_book_invested():
    scores = table({"A": [3, 3], "B": [2, 1], "C": [1, 2], "D": [0, 0]})
    moves = table({"A": [0.2, 0.0], "B": [0.0, 0.0], "C": [0.0, 0.0], "D": [0.0, 0.0]})
    weights, summary = build_book(scores, moves, {**LONG_ONLY, "hold": 0.5, "band": 0.5})
    # A has drifted to 0.6 / 1.1 and is left there. C takes B's place and gets
    # what A leaves, not its own target of a half: nothing is left in cash.
    assert weights.iloc[1].tolist() == pytest.approx([0.6 / 1.1, 0.0, 0.5 / 1.1, 0.0])
    assert summary["lowest_gross"] == pytest.approx(1.0)


def test_band_leaves_no_more_than_a_band_of_cash_or_tilt():
    scores = random_scores(n_days=200, n_names=30, seed=51)
    moves = random_moves(scores, seed=52)
    for side in ("long_only", "long_short"):
        for weighting in ("equal", "rank"):
            rules = {"side": side, "hold": 0.3, "weighting": weighting, "band": 0.6}
            weights, summary = build_book(scores, moves, rules)
            full = 1.0  # all of the capital: the whole of it long, or half on each side
            names = (weights != 0).sum(axis=1).min()
            slack = 2 * 0.6 * full / names  # a band of an average position, on each side
            assert summary["lowest_gross"] >= full - slack
            assert summary["gross"] > 0.99
            if side == "long_short":
                longs = weights.clip(lower=0).sum(axis=1)
                shorts = -weights.clip(upper=0).sum(axis=1)
                assert (longs - shorts).abs().max() == pytest.approx(summary["largest_tilt"])
                assert 0 < summary["largest_tilt"] <= slack  # off balance, by a band at most


def test_band_with_a_cap_does_not_let_cash_pile_up():
    # Ten names at the cap of a tenth each. One of them rises 5% a day: it is
    # cut back to the cap at every look, and what is cut has to go somewhere,
    # although every other name is within the band of its target.
    scores = table({f"T{i}": [float(10 - i)] * 30 for i in range(10)})
    moves = flat(scores)
    moves["T0"] = 0.05
    rules = {**LONG_ONLY, "hold": 1.0, "max_weight": 0.1, "band": 0.5}
    weights, summary = build_book(scores, moves, rules)
    assert weights.max().max() <= 0.1 + 1e-9
    # Never more than a band of an average position (0.5 x 0.1) in cash.
    assert summary["lowest_gross"] >= 1.0 - 0.05 - 1e-9
    assert weights.iloc[-1].sum() >= 0.95
    # And the same with random books, for both kinds, with a cap just above an equal share.
    drifting = random_scores(n_days=250, n_names=40, seed=81, missing=0.0).ewm(halflife=5).mean()
    moved = random_moves(drifting, seed=82)
    for side, cap, share in (("long_only", 0.13, 0.125), ("long_short", 0.065, 0.0625)):
        rules = {"side": side, "hold": 0.2, "weighting": "equal", "max_weight": cap, "band": 0.5}
        weights, summary = build_book(drifting, moved, rules)
        assert weights.abs().max().max() <= cap + 1e-9
        sides = 2 if side == "long_short" else 1
        slack = 0.5 * share  # a band of an average position, for each side
        assert summary["lowest_gross"] >= 1.0 - sides * slack - 1e-9, side
        assert summary["largest_tilt"] <= 2 * slack + 1e-9, side
        assert summary["gross"] > 0.98, side


def test_band_puts_idle_cash_back_to_work():
    # Ten names, all held, a tenth each. J loses its score between two looks
    # and is sold. At the next look nine names are to be held at a ninth each,
    # and every one of them is within the band of that already. The side as a
    # whole is a tenth short, though, more than half an average position.
    scores = table({n: [float(20 - i)] * 3 for i, n in enumerate("ABCDEFGHIJ")})
    scores.loc[scores.index[1:], "J"] = np.nan
    rules = {**LONG_ONLY, "hold": 1.0, "rebalance_every": 2, "band": 0.5}
    weights = book(scores, rules)
    assert weights.iloc[0].sum() == pytest.approx(1.0)
    assert weights.iloc[1].sum() == pytest.approx(0.9)  # between two looks: in cash
    assert weights.iloc[2].tolist() == pytest.approx([1 / 9] * 9 + [0.0])
    # A band of a whole position allows that much cash: nothing is traded.
    wide = book(scores, {**rules, "band": 1.0})
    assert wide.iloc[2].tolist() == pytest.approx([0.1] * 9 + [0.0])


def test_band_never_leaves_a_position_on_the_wrong_side():
    names = list("ABCDEF")
    scores = table({n: [float(6 - i), float(6 - "ABDCEF".index(n))] for i, n in enumerate(names)})
    weights = book(scores, {"hold": 0.5, "weighting": "rank", "band": 1.0})
    # C and D sit next to the middle with small positions, +1/18 and -1/18,
    # and swap places. The difference is well inside the band, and still both
    # are traded: a long that should be a short is not "close enough".
    assert weights.iloc[0][["C", "D"]].tolist() == pytest.approx([1 / 18, -1 / 18])
    assert weights.iloc[1][["C", "D"]].tolist() == pytest.approx([-1 / 18, 1 / 18])
    assert weights.iloc[1][["A", "B", "E", "F"]].tolist() == pytest.approx(
        weights.iloc[0][["A", "B", "E", "F"]].tolist()
    )


def test_band_does_not_shelter_a_position_above_the_cap():
    scores = table({"A": [3, 3], "B": [2, 2], "C": [1, 1], "D": [0, 0]})
    moves = table({"A": [0.3, 0.0], "B": [0.0, 0.0], "C": [0.0, 0.0], "D": [0.0, 0.0]})
    rules = {**LONG_ONLY, "hold": 0.75, "max_weight": 0.4, "band": 1.0}
    weights = book(scores, rules, outcome=moves)
    assert weights.iloc[0][["A", "B", "C"]].tolist() == pytest.approx([1 / 3] * 3)
    drifted = (1 / 3) * 1.3 / 1.1
    assert drifted < 0.4  # A grew to 0.394: under the cap and inside the band, left alone
    assert weights.iloc[1]["A"] == pytest.approx(drifted)
    big = table({"A": [0.6, 0.0], "B": [0.0, 0.0], "C": [0.0, 0.0], "D": [0.0, 0.0]})
    capped = book(scores, rules, outcome=big).iloc[1]
    # Now A grew to 0.444, above the cap: cut to it, although inside the band.
    # B and C, at 0.278 each, are close enough to their targets to be left.
    assert capped.tolist() == pytest.approx([0.4, 0.5 / 1.8, 0.5 / 1.8, 0.0])


def test_band_lowers_turnover():
    scores = random_scores(n_days=250, n_names=30, seed=21, missing=0.0)
    scores = scores.ewm(halflife=10).mean()
    rng = np.random.default_rng(22)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, size=(252, 30)), axis=0))
    close = pd.DataFrame(
        close, index=pd.bdate_range("2021-03-01", periods=252), columns=scores.columns
    )
    rules = {"side": "long_only", "hold": 0.5, "weighting": "rank"}
    tight, _ = score_with_daily_returns(scores, close, scores.index[0], rules=rules)
    loose, _ = score_with_daily_returns(
        scores, close, scores.index[0], rules={**rules, "band": 0.5}
    )
    buffered, _ = score_with_daily_returns(
        scores, close, scores.index[0], rules={**rules, "hold": 0.3, "keep": 0.5}
    )
    assert loose["turnover"] < 0.85 * tight["turnover"]
    plain, _ = score_with_daily_returns(
        scores, close, scores.index[0], rules={**rules, "hold": 0.3}
    )
    assert buffered["turnover"] < plain["turnover"]


# --- what holds whatever the rules ------------------------------------------------------
ALL_KINDS = [
    {},
    {"hold": 0.2, "keep": 0.4, "weighting": "equal"},
    {"hold": 0.3, "weighting": "score", "band": 0.5, "rebalance_every": 3},
    {"hold": 0.25, "risk": "inverse_vol", "max_weight": 0.1, "rebalance_every": 7},
    {"hold": 0.2, "keep": 0.35, "weighting": "score", "max_weight": 0.12},
    {"hold": 0.2, "weighting": "equal", "max_weight": 0.08, "band": 0.6},
    {"side": "long_only", "hold": 0.2, "weighting": "rank", "max_weight": 0.25},
    {"side": "long_only", "hold": 0.3, "keep": 0.5, "max_weight": 0.2, "band": 1.0},
    {"side": "long_only", "hold": 0.2, "keep": 0.4, "weighting": "equal"},
    {"side": "long_only", "hold": 1.0, "weighting": "equal", "rebalance_every": 21},
    {"side": "long_only", "hold": 0.3, "weighting": "rank", "band": 1.0},
    {"side": "long_only", "hold": 0.5, "weighting": "score", "risk": "inverse_vol",
     "max_weight": 0.15, "rebalance_every": 4, "band": 0.3},
]  # fmt: skip


@pytest.mark.parametrize("rules", ALL_KINDS)
def test_no_leverage_and_the_right_sides(rules):
    scores = random_scores(n_days=150, n_names=25, seed=31)
    moves = random_moves(scores, seed=32) * 3  # violent prices, to push the book around
    vol = moves.abs().rolling(10, min_periods=3).mean()
    weights, summary = build_book(scores, moves, rules, vol)
    gross = weights.abs().sum(axis=1)
    assert gross.max() <= 1 + 1e-9
    assert (weights.where(scores.isna(), 0.0) == 0).all().all()  # no score, no position
    if rules.get("side") == "long_only":
        assert (weights >= 0).all().all()
        assert summary["short_names"] == 0
        assert summary["largest_tilt"] == 0
    else:
        longs = weights.clip(lower=0).sum(axis=1)
        shorts = -weights.clip(upper=0).sum(axis=1)
        # Both sides or nothing, on every day.
        assert ((longs > 0) == (shorts > 0)).all()
        assert summary["largest_tilt"] == pytest.approx((longs - shorts).abs().max())
        if rules.get("rebalance_every", 1) == 1:
            # At a look neither side has more than its half.
            assert longs.max() <= 0.5 + 1e-9 and shorts.max() <= 0.5 + 1e-9
        if rules.get("rebalance_every", 1) == 1 and not rules.get("band"):
            assert (longs - shorts).abs().max() < 1e-9  # as much short as long
    if rules.get("max_weight") and rules.get("rebalance_every", 1) == 1:
        # The cap holds at every look, with a band or without.
        assert weights.abs().max().max() <= rules["max_weight"] + 1e-9
    assert summary["lowest_gross"] == pytest.approx(gross[gross > 0].min())


@pytest.mark.parametrize("rules", ALL_KINDS)
def test_the_book_of_a_day_does_not_depend_on_later_days(rules):
    scores = random_scores(n_days=90, n_names=15, seed=41)
    moves = random_moves(scores, seed=42)
    vol = moves.abs().rolling(10, min_periods=3).mean()
    full, _ = build_book(scores, moves, rules, vol)
    cut = 50
    # Other scores from day `cut` on, and other price moves from the one that
    # is not yet known when day `cut - 1` is traded.
    later_scores, later_moves = scores.copy(), moves.copy()
    later_scores.iloc[cut:] = random_scores(n_days=90, n_names=15, seed=43).iloc[cut:].to_numpy()
    later_moves.iloc[cut - 1 :] = random_moves(scores, seed=44).iloc[cut - 1 :].to_numpy()
    again, _ = build_book(later_scores, later_moves, rules, vol)
    pd.testing.assert_frame_equal(full.iloc[:cut], again.iloc[:cut])
    # (And the change was a real one: later the two books differ.)
    assert (full.iloc[cut:] - again.iloc[cut:]).abs().sum(axis=1).max() > 0.05


# --- through the engine ---------------------------------------------------------------
def test_buy_only_book_through_the_engine_by_hand():
    close = table(
        {
            "A": [100, 100, 110, 121, 121, 121],
            "B": [100, 100, 100, 90, 90, 90],
            "C": [100, 100, 100, 100, 100, 100],
            "D": [100, 100, 100, 100, 100, 100],
        }
    )
    scores = table({"A": [4] * 6, "B": [3] * 6, "C": [2] * 6, "D": [1] * 6})
    rules = {**LONG_ONLY, "hold": 0.5, "rebalance_every": 21}
    result, daily = score_with_daily_returns(
        scores, close, close.index[0], cost_bps=10, rules=rules
    )
    # Day 0 buys A and B, half each, at the close of day 1 and earns day 2:
    # A +10%, B 0%: +5%. Cost of entering: 1.0 traded at 10 bps.
    # Day 1 holds 0.55 A and 0.50 B of 1.05 and earns day 3: A +10%, B -10%.
    day1 = (0.55 * 0.10 - 0.50 * 0.10) / 1.05
    assert daily["gross"].tolist() == pytest.approx([0.05, day1, 0.0, 0.0])
    assert daily["traded"].tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert daily["net"].iloc[0] == pytest.approx(0.05 - 0.001)
    assert result["book"]["long_names"] == 2
    assert result["book"]["gross"] == pytest.approx(1.0)
    assert result["rules"]["rebalance_every"] == 21
    assert result["mode"] == "long_short"  # scores, not weights, were handed in


def test_a_ticker_that_leaves_the_tradable_list_is_sold():
    scores = table({"A": [3] * 6, "B": [2] * 6, "C": [1] * 6})
    close = table({"A": [100] * 6, "B": [100] * 6, "C": [100] * 6})
    allowed = pd.DataFrame(True, index=close.index, columns=close.columns)
    allowed.loc[allowed.index[2] :, "A"] = False
    rules = {**LONG_ONLY, "hold": 0.67, "rebalance_every": 21}
    result, daily = score_with_daily_returns(
        scores, close, close.index[0], tradable=allowed, rules=rules
    )
    # A and B bought on day 0. A is sold on day 2 when it leaves the list, and
    # C is not bought in its place until the ranking is looked at again.
    assert daily["traded"].tolist() == pytest.approx([1.0, 0.0, 0.5, 0.0])
    assert any("outside the tradable universe" in w for w in result["warnings"])
    assert result["book"]["lowest_gross"] == pytest.approx(0.5)


def test_an_empty_book_does_not_wait_for_its_turn():
    slow = {**LONG_ONLY, "hold": 0.34, "rebalance_every": 21}
    # The only holding loses its score on day 2: the next best is bought at once.
    scores = table({"A": [3, 3, np.nan, np.nan, 3], "B": [2] * 5, "C": [1] * 5})
    weights = book(scores, slow)
    assert weights["A"].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert weights["B"].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]
    # Scores that begin late, or a day without any on the day of a look.
    late = table({"A": [np.nan, 3, 3, 3], "B": [np.nan, 2, 2, 2], "C": [np.nan, 1, 1, 1]})
    assert book(late, slow)["A"].tolist() == [0.0, 1.0, 1.0, 1.0]
    gap = table({"A": [3, np.nan, 3, 3], "B": [2, np.nan, 2, 2], "C": [1, np.nan, 1, 1]})
    assert book(gap, slow)["A"].tolist() == [1.0, 0.0, 1.0, 1.0]


def test_the_next_look_is_counted_from_the_last_one():
    # Looks every three days. The book is empty on day 1 and is built again
    # then, so the next look is on day 4, not on day 3. C is the best name
    # from day 2 on and has to wait for that look.
    scores = table({"A": [3, np.nan, 0, 0, 0, 0], "B": [2, 2, 2, 2, 2, 2], "C": [1, 1, 5, 5, 5, 5]})
    weights = book(scores, {**LONG_ONLY, "hold": 0.34, "rebalance_every": 3})
    assert weights["A"].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert weights["B"].tolist() == [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    assert weights["C"].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]


def test_a_missing_price_move_counts_as_none():
    scores = table({"A": [2, 2, 2], "B": [1, 1, 1], "C": [0, 0, 0]})
    moves = table({"A": [np.nan, 0.1, 0.0], "B": [0.0, np.nan, 0.0], "C": [0.0, 0.0, 0.0]})
    weights = book(scores, {**LONG_ONLY, "hold": 0.67, "rebalance_every": 21}, outcome=moves)
    assert weights.iloc[1].tolist() == [0.5, 0.5, 0.0]
    assert weights.iloc[2].tolist() == pytest.approx([0.55 / 1.05, 0.5 / 1.05, 0.0])


def test_inverse_vol_is_handed_the_volatility_up_to_the_day_of_the_score(monkeypatch):
    import referee.engine as engine

    rng = np.random.default_rng(61)
    days = pd.bdate_range("2021-03-01", periods=140)
    names = [f"T{i}" for i in range(8)]
    sizes = rng.uniform(0.005, 0.04, size=8)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 1, size=(140, 8)) * sizes, axis=0)),
        index=days,
        columns=names,
    )
    scores = pd.DataFrame(rng.normal(size=(140, 8)), index=days, columns=names)
    rules = {**LONG_ONLY, "hold": 0.5, "risk": "inverse_vol"}
    seen = {}
    real = engine.build_book

    def spy(scores, outcome, rules, volatility=None):
        seen["volatility"] = volatility
        return real(scores, outcome, rules, volatility)

    monkeypatch.setattr(engine, "build_book", spy)
    start = days[80]
    score_with_daily_returns(scores, close, start, rules=rules)
    handed = seen["volatility"]
    assert handed.index[0] == start and handed.notna().all().all()
    returns = close.pct_change()
    for day in (handed.index[0], handed.index[17], handed.index[-1]):
        # Worked out again from the closes up to that day, and no later one.
        own = returns.loc[:day].tail(63).std()
        assert handed.loc[day].to_numpy() == pytest.approx(own.to_numpy())
    # Other prices after a day leave what was handed over up to that day as it was.
    later = close.copy()
    cut = handed.index[30]
    later.loc[later.index > cut] *= rng.uniform(0.5, 1.5, size=later.loc[later.index > cut].shape)
    score_with_daily_returns(scores, later, start, rules=rules)
    pd.testing.assert_frame_equal(seen["volatility"].loc[:cut], handed.loc[:cut])
    assert not seen["volatility"].loc[cut:].iloc[1:].equals(handed.loc[cut:].iloc[1:])


def test_each_trade_of_a_ruled_book_pays_the_rate_of_its_stock():
    close = table({"A": [100.0] * 6, "B": [100.0] * 6, "C": [100.0] * 6, "D": [100.0] * 6})
    scores = table({"A": [4, 4, 1, 1, 1, 1], "B": [3] * 6, "C": [2, 2, 4, 4, 4, 4], "D": [0] * 6})
    rates = table({"A": [10.0] * 6, "B": [30.0] * 6, "C": [50.0] * 6, "D": [90.0] * 6})
    result, daily = score_with_daily_returns(
        scores, close, close.index[0], cost_bps=rates, rules={**LONG_ONLY, "hold": 0.5}
    )
    # Day 0 buys half of A (10 bps) and half of B (30 bps): 20 bps of capital.
    # Day 2 sells A (10 bps) and buys C (50 bps), half of the capital each: 30 bps.
    assert daily["traded"].tolist() == pytest.approx([1.0, 0.0, 1.0, 0.0])
    assert (-daily["net"]).tolist() == pytest.approx([0.0020, 0.0, 0.0030, 0.0])
    assert result["cost_model"] == "per_stock" and not result["warnings"]


def test_rules_need_scores_not_weights():
    close = table({"A": [100, 101, 102, 103], "B": [100, 99, 98, 97]})
    weights = table({"A": [0.5] * 4, "B": [0.5] * 4})
    with pytest.raises(ValueError, match="mode 'weights' takes none"):
        score_with_daily_returns(weights, close, close.index[0], mode="weights", rules={})
    with pytest.raises(ValueError, match="unknown trade rule"):
        score_with_daily_returns(weights, close, close.index[0], rules={"shorts": False})


# --- through evaluate -----------------------------------------------------------------
def _momentum(prices: pd.DataFrame) -> pd.Series:
    close = prices["close"].unstack("ticker")
    return (close / close.shift(20) - 1).stack().rename("score")


def test_evaluate_takes_rules_and_logs_them(cache):
    scores = _momentum(cache)
    plain = evaluate(scores, "dev")
    rules = {"side": "long_only", "hold": 0.25, "keep": 0.5, "weighting": "equal"}
    ruled = evaluate(scores, "dev", rules=rules)
    assert "rules" not in plain
    assert ruled["rules"] == check_rules(rules)
    assert ruled["book"]["short_names"] == 0
    assert ruled["book"]["long_names"] == pytest.approx(2, abs=0.2)  # a quarter of 8 tickers
    assert ruled["book"]["net"] == pytest.approx(ruled["book"]["gross"])
    assert ruled["sharpe"] != plain["sharpe"]
    assert [part["start"] for part in ruled["periods"]] == [p["start"] for p in plain["periods"]]
    log = read_log()
    assert len(log) == 2
    assert log["predictions_sha256"].nunique() == 1  # the same scores, twice
    assert pd.isna(log["rules"].iloc[0]) and log["rules"].iloc[1] == check_rules(rules)


def test_holding_everything_is_the_market(cache):
    """Equal scores and hold = 1: every tradable ticker, in equal amounts."""
    index = cache.index
    scores = pd.Series(1.0, index=index, name="score")
    rules = {"side": "long_only", "hold": 1.0, "weighting": "equal"}
    result = evaluate(scores, "dev", rules=rules)
    close = cache["close"].unstack("ticker")
    start, end = result["start"], result["end"]
    # Rebalanced to equal amounts every day, the book earns the plain average
    # of the tickers' returns two days on.
    earned = (close.shift(-2) / close.shift(-1) - 1).loc[start:end].mean(axis=1)
    growth = float((1 + earned).prod())
    assert result["cagr_gross"] == pytest.approx(growth ** (252 / result["n_days"]) - 1)
    assert result["book"]["long_names"] == close.shape[1]
    assert np.isnan(result["ic"])  # nothing is ranked, so there is no IC
    assert result["valid"] is True

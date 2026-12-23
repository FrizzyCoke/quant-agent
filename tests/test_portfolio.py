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
    RULE_HELP,
    RULE_KEYS,
    VOL_CLIP,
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
        ({"rebalance_every": True}, "whole number"),
        ({"rebalance_every": 500}, "between 1 and"),
        ({"band": -0.1}, "band must be between"),
        ({"band": 9}, "band must be between"),
    ],
)
def test_bad_rules_are_refused_with_a_reason(rules, message):
    with pytest.raises(ValueError, match=message):
        check_rules(rules)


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
        "net": 1.0,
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


def test_no_score_means_no_position():
    scores = table({"A": [3, np.nan, 3], "B": [2, 2, 2], "C": [1, 1, 1]})
    weights = book(scores, {**LONG_ONLY, "hold": 0.34, "rebalance_every": 21})
    assert weights["A"].tolist() == [1.0, 0.0, 0.0]  # sold, and not bought back until due
    scores.iloc[1] = np.nan  # a day with no scores at all is a day in cash
    assert (book(scores, {**LONG_ONLY, "hold": 0.34}).iloc[1] == 0).all()


def test_equal_scores_rank_nobody_above_anybody():
    scores = table({"A": [1.0], "B": [1.0], "C": [1.0], "D": [1.0]})
    assert (book(scores, {"hold": 0.5}) == 0).all().all()
    assert (book(scores, {**LONG_ONLY, "hold": 0.5}) == 0).all().all()
    # Holding everything needs no ranking: this is the market.
    assert (book(scores, {**LONG_ONLY, "hold": 1.0}) == 0.25).all().all()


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
    else:
        longs = weights.clip(lower=0).sum(axis=1)
        shorts = -weights.clip(upper=0).sum(axis=1)
        assert longs.max() <= 0.5 + 1e-9 and shorts.max() <= 0.5 + 1e-9
    if rules.get("max_weight") and not rules.get("band") and rules.get("rebalance_every", 1) == 1:
        assert weights.abs().max().max() <= rules["max_weight"] + 1e-9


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
    assert not full.iloc[cut:].equals(again.iloc[cut:])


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
    rules = {**LONG_ONLY, "hold": 0.34, "rebalance_every": 21}
    result, daily = score_with_daily_returns(
        scores, close, close.index[0], tradable=allowed, rules=rules
    )
    # Bought on day 0, sold on day 2 when it left the list, and nothing else
    # is bought until the ranking is looked at again.
    assert daily["traded"].tolist() == pytest.approx([1.0, 0.0, 1.0, 0.0])
    assert any("outside the tradable universe" in w for w in result["warnings"])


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

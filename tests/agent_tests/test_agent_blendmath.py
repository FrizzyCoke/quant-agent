"""The arithmetic of a blend (agent/blendmath.py): no files, no prices, no referee."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from agent.blendmath import (
    FIT_SHRINK,
    RETURN_LAG_DAYS,
    ZSCORE_CLIP,
    Recipe,
    RecipeError,
    blend_scores,
    choose,
    combine,
    compositions,
    fit_weights,
    known_before,
    normalise_scores,
    parse_recipe,
    period_sharpes,
    select_members,
    sharpe,
)

MAX_SMOOTH = 63.0


def recipe(**args) -> Recipe:
    args.setdefault("members", ["a", "b", "c"])
    return parse_recipe(args, MAX_SMOOTH)


def scores(values: dict[str, list[float]], days: int | None = None) -> pd.Series:
    """Scores indexed by (date, ticker): one list of values per ticker, one value per day."""
    n = days or len(next(iter(values.values())))
    dates = pd.bdate_range("2015-01-05", periods=n)
    index = pd.MultiIndex.from_product([dates, sorted(values)], names=["date", "ticker"])
    flat = [values[ticker][i] for i in range(n) for ticker in sorted(values)]
    return pd.Series(flat, index=index, name="score", dtype="float64")


def daily_returns(columns: dict[str, tuple[float, float]], days: int = 600, seed: int = 0):
    """Made-up daily returns: per member (mean, standard deviation), independent of each other."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2011-01-03", periods=days)
    data = {name: rng.normal(mean, std, days) for name, (mean, std) in columns.items()}
    return pd.DataFrame(data, index=dates)


def halves(frame: pd.DataFrame, parts: int = 3) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The dates of ``frame`` cut into equal periods, in order."""
    edges = np.linspace(0, len(frame), parts + 1).astype(int)
    return [(frame.index[lo], frame.index[hi - 1]) for lo, hi in itertools.pairwise(edges)]


# --- the recipe -------------------------------------------------------------------
def test_defaults_are_the_plain_mean():
    plain = recipe()
    assert plain.plain
    assert plain.weights == "equal" and plain.normalise == "rank" and plain.top_k is None
    assert plain.settings() == {"members": ["a", "b", "c"], "weights": "equal", "normalise": "rank"}


@pytest.mark.parametrize(
    "args, message",
    [
        ({"members": "r001"}, "list of run ids"),
        ({"members": ["a"]}, "2 to 12 members"),
        ({"members": [f"r{i}" for i in range(13)]}, "2 to 12 members"),
        ({"members": ["a", "a"]}, "twice"),
        ({"top_k": 0}, "top_k"),
        ({"top_k": 4}, "top_k"),
        ({"top_k": True}, "whole number"),
        ({"select_by": "best"}, "select_by"),
        ({"max_correlation": 0}, "max_correlation"),
        ({"max_correlation": 1.5}, "max_correlation"),
        ({"weights": "learned"}, "weights must be one of"),
        ({"weights": {"a": 1, "b": 1}}, "one number for each member"),
        ({"weights": {"a": 1, "b": 1, "c": 1, "d": 1}}, "one number for each member"),
        ({"weights": {"a": 1, "b": -1, "c": 1}}, "above zero"),
        ({"weights": {"a": 1, "b": 0, "c": 0}}, "above zero"),
        ({"weights": {"a": 1, "b": 1, "c": 0}}, "above zero"),
        ({"weights": {"a": 1, "b": float("nan"), "c": 1}}, "above zero"),
        ({"weights": {"a": 1, "b": float("inf"), "c": 1}}, "above zero"),
        ({"weights": {"a": 10**400, "b": 1, "c": 1}}, "above zero"),
        ({"weights": {"a": 1, "b": 1, "c": True}}, "above zero"),
        ({"weights": {"a": 1e308, "b": 1e308, "c": 1e308}}, "too large"),
        ({"weights": {"a": 10, "b": 10, "c": 1}}, "at least half of an equal share"),
        ({"weights": {"a": 1e9, "b": 1, "c": 1}}, "at least half of an equal share"),
        ({"weights": {"a": 2, "b": 1, "c": 1}, "top_k": 2}, "do not go together"),
        ({"normalise": "minmax"}, "normalise"),
        ({"smooth_halflife": -1}, "smooth_halflife"),
        ({"smooth_halflife": 100}, "smooth_halflife"),
    ],
)
def test_a_malformed_recipe_is_refused_with_a_reason(args, message):
    with pytest.raises(RecipeError, match=message):
        recipe(**args)


def test_weights_are_kept_as_shares_so_the_same_mix_is_one_recipe():
    assert recipe(weights={"a": 1, "b": 2, "c": 1}) == recipe(weights={"a": 3, "b": 6, "c": 3})
    assert recipe(weights={"a": 1, "b": 2, "c": 1}).explicit_weights == {
        "a": 0.25,
        "b": 0.5,
        "c": 0.25,
    }


def test_the_same_weight_for_everyone_is_the_plain_mean():
    assert recipe(weights={"a": 2, "b": 2, "c": 2}) == recipe()
    # A tilt too small to be told apart from equal is equal, and is scored as equal.
    assert recipe(weights={"a": 1, "b": 1.00001, "c": 1}) == recipe()


def test_a_stated_weight_cannot_be_a_token_one():
    """A member with next to no weight would stand in the pool without being in the blend.

    The pool is what a blend is measured against (its plain mean, its best
    member), so a run that is only there to lower those bars has to be kept out.
    """
    two = ["a", "b"]
    assert recipe(members=two, weights={"a": 3, "b": 1}).explicit_weights == {"a": 0.75, "b": 0.25}
    with pytest.raises(RecipeError, match=r"here 25\.0% of the total"):
        recipe(members=two, weights={"a": 4, "b": 1})
    with pytest.raises(RecipeError, match=r"here 16\.7% of the total"):
        recipe(weights={"a": 1, "b": 1, "c": 0.3})


def test_keeping_every_member_is_not_a_selection():
    assert recipe(top_k=3).plain
    assert not recipe(top_k=2).plain
    assert not recipe(weights="fit").plain


def test_the_plain_version_of_a_recipe_keeps_pool_scale_and_smoothing():
    fancy = recipe(top_k=2, weights="fit", normalise="zscore", smooth_halflife=5)
    plain = fancy.as_plain()
    assert plain.plain and plain.members == fancy.members
    assert plain.normalise == "zscore" and plain.smooth_halflife == 5


# --- putting scores on one scale ----------------------------------------------------
def test_ranks_run_from_minus_a_half_to_a_half_within_each_day():
    raw = scores({"A": [1.0, 50.0], "B": [2.0, -3.0], "C": [10.0, 0.0], "D": [4.0, 7.0]})
    ranked = normalise_scores(raw, "rank")
    day1 = ranked.xs(raw.index.get_level_values("date")[0], level="date")
    assert day1.to_dict() == pytest.approx({"A": -0.375, "B": -0.125, "D": 0.125, "C": 0.375})
    assert ranked.groupby(level="date").mean().abs().max() < 1e-12


def test_a_missing_score_stays_missing_and_the_rest_are_ranked_among_themselves():
    raw = scores({"A": [1.0], "B": [np.nan], "C": [3.0]})
    ranked = normalise_scores(raw, "rank")
    assert np.isnan(ranked.xs("B", level="ticker").iloc[0])
    assert ranked.dropna().tolist() == pytest.approx([-0.25, 0.25])


def test_zscores_are_cut_at_the_limit_and_a_flat_day_gives_no_score():
    values = {f"T{i:02d}": [0.0, 1.0] for i in range(40)}
    values["T00"] = [1000.0, 1.0]  # an outlier on day one; day two is flat
    z = normalise_scores(scores(values), "zscore")
    first, second = (z.xs(day, level="date") for day in z.index.get_level_values("date").unique())
    assert first.max() == pytest.approx(ZSCORE_CLIP)
    assert second.isna().all()


def test_normalising_a_day_does_not_depend_on_other_days():
    raw = scores({"A": [1.0, 2.0, 9.0], "B": [3.0, 1.0, 4.0], "C": [2.0, 5.0, 1.0]})
    first_two = raw[raw.index.get_level_values("date") <= raw.index.get_level_values("date")[3]]
    for how in ("rank", "zscore"):
        whole = normalise_scores(raw, how)
        part = normalise_scores(first_two, how)
        pd.testing.assert_series_equal(whole.reindex(part.index), part)


# --- combining ----------------------------------------------------------------------
def test_combine_is_the_weighted_average():
    a = scores({"A": [0.5], "B": [-0.5]})
    b = scores({"A": [-0.5], "B": [0.5]})
    mixed = combine({"a": a, "b": b}, {"a": 0.75, "b": 0.25})
    assert mixed.xs("A", level="ticker").iloc[0] == pytest.approx(0.25)
    assert mixed.xs("B", level="ticker").iloc[0] == pytest.approx(-0.25)


def test_a_member_without_a_score_for_a_ticker_has_no_view_on_it():
    a = scores({"A": [0.4], "B": [np.nan], "C": [np.nan]})
    b = scores({"A": [0.0], "B": [0.2], "C": [np.nan]})
    mixed = combine({"a": a, "b": b}, {"a": 0.5, "b": 0.5})
    assert mixed.xs("A", level="ticker").iloc[0] == pytest.approx(0.2)
    # Only b scores B. a counts as the middle of the scale, so B is not left
    # with b's view at full strength next to tickers whose views were averaged.
    assert mixed.xs("B", level="ticker").iloc[0] == pytest.approx(0.1)
    assert np.isnan(mixed.xs("C", level="ticker").iloc[0])  # nobody has one


def test_tickers_that_few_members_score_are_not_pushed_to_the_ends():
    rng = np.random.default_rng(3)
    names = [f"T{i:03d}" for i in range(200)]
    day = pd.Timestamp("2015-01-05")
    index = pd.MultiIndex.from_product([[day], names], names=["date", "ticker"])
    members = {}
    for m in range(4):
        values = pd.Series(rng.normal(size=len(names)), index=index)
        if m > 0:
            values.iloc[:20] = np.nan  # the first twenty tickers: only member 0 scores them
        members[f"m{m}"] = normalise_scores(values, "rank")
    mixed = combine(members, dict.fromkeys(members, 0.25))
    order = mixed.abs().sort_values(ascending=False)
    extreme = [ticker for _, ticker in order.index[:20]]
    assert not set(extreme) & set(names[:20])


def test_a_member_with_no_weight_is_left_out_of_the_average():
    a = scores({"A": [0.4], "B": [-0.4]})
    b = scores({"A": [-0.1], "B": [0.1]})
    only_a = combine({"a": a, "b": b}, {"a": 1.0, "b": 0.0})
    pd.testing.assert_series_equal(only_a, a.rename("score"))
    with pytest.raises(ValueError):
        combine({"a": a, "b": b}, {"a": 0.0, "b": 0.0})


# --- choosing from the past -----------------------------------------------------------
def test_sharpe_of_daily_returns():
    returns = pd.Series([0.01, -0.01, 0.02, 0.0])
    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(252)
    assert sharpe(returns) == pytest.approx(expected)
    assert np.isnan(sharpe(pd.Series([0.01])))
    assert np.isnan(sharpe(pd.Series([0.01, 0.01, 0.01])))


def test_only_returns_already_earned_before_a_day_are_known():
    frame = daily_returns({"a": (0.001, 0.01)}, days=20)
    start = frame.index[10]
    known = known_before(frame, start)
    assert len(known) == 10 - RETURN_LAG_DAYS
    assert known.index.max() == frame.index[10 - RETURN_LAG_DAYS - 1]
    assert known_before(frame, frame.index[1]).empty


def test_the_best_members_on_earlier_periods_are_kept_best_first():
    frame = daily_returns({"a": (0.0, 0.01), "b": (0.002, 0.01), "c": (0.001, 0.01)}, seed=1)
    periods = halves(frame)
    table = period_sharpes(frame, periods)
    assert table.shape == (3, 3)
    order = table.mean().sort_values(ascending=False).index.tolist()
    assert order == ["b", "c", "a"]
    assert select_members(frame, periods, recipe(top_k=2)) == ["b", "c"]
    assert select_members(frame, periods, recipe(top_k=1)) == ["b"]
    assert select_members(frame, periods, recipe()) == ["a", "b", "c"]  # no selection: the pool


def test_a_near_copy_of_a_kept_member_is_passed_over():
    frame = daily_returns({"a": (0.002, 0.01), "c": (0.0005, 0.01)}, seed=2)
    noise = np.random.default_rng(3).normal(0, 0.0005, len(frame))
    frame["b"] = frame["a"] - 0.0002 + noise  # a's bet again, slightly worse
    frame = frame[["a", "b", "c"]]
    periods = halves(frame)
    assert frame["a"].corr(frame["b"]) > 0.95
    assert select_members(frame, periods, recipe(top_k=2)) == ["a", "c"]
    # With the limit lifted, the copy is taken as the second best.
    assert select_members(frame, periods, recipe(top_k=2, max_correlation=1)) == ["a", "b"]


def test_selecting_on_evenness_prefers_the_steady_member():
    frame = daily_returns({"steady": (0.0010, 0.01), "lumpy": (0.0, 0.01)}, days=600, seed=4)
    periods = halves(frame, 2)
    first = (frame.index >= periods[0][0]) & (frame.index <= periods[0][1])
    frame.loc[first, "lumpy"] += 0.006  # all of its return in one period
    table = period_sharpes(frame, periods)
    assert table["lumpy"].mean() > table["steady"].mean()
    members = ["steady", "lumpy"]
    assert select_members(frame, periods, recipe(members=members, top_k=1)) == ["lumpy"]
    assert select_members(
        frame, periods, recipe(members=members, top_k=1, select_by="mean_minus_std")
    ) == ["steady"]


def test_a_member_without_a_figure_is_never_selected():
    frame = daily_returns({"a": (0.001, 0.01), "b": (0.002, 0.01)})
    frame["c"] = 0.0  # no variation: no Sharpe ratio
    assert select_members(frame, halves(frame), recipe(top_k=3 - 1)) == ["b", "a"]


def test_fitted_weights_favour_the_better_member_and_none_is_negative():
    frame = daily_returns({"good": (0.002, 0.01), "poor": (0.0002, 0.01), "bad": (-0.002, 0.01)})
    weights = fit_weights(frame)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["good"] > weights["poor"] > 0
    # A member that lost money gets nothing from the fit and keeps only the pull to equal.
    assert weights["bad"] == pytest.approx(FIT_SHRINK / 3)


def test_fitted_weights_fall_back_to_equal_when_there_is_nothing_to_fit_on():
    equal = {"a": 0.5, "b": 0.5}
    assert fit_weights(daily_returns({"a": (0.001, 0.01), "b": (0.002, 0.01)}, days=30)) == equal
    assert fit_weights(daily_returns({"a": (-0.01, 0.001), "b": (-0.01, 0.001)})) == equal
    flat = daily_returns({"a": (0.001, 0.01), "b": (0.002, 0.01)})
    flat["b"] = 0.0
    assert fit_weights(flat) == equal


def test_fitted_weights_do_not_depend_on_the_scale_of_the_returns():
    frame = daily_returns({"a": (0.002, 0.01), "b": (0.001, 0.02), "c": (0.001, 0.005)}, seed=5)
    one, ten = fit_weights(frame), fit_weights(frame * 10)
    assert one == pytest.approx(ten)


def test_choose_gives_every_pool_member_a_weight_summing_to_one():
    frame = daily_returns({"a": (0.0, 0.01), "b": (0.002, 0.01), "c": (0.001, 0.01)}, seed=1)
    periods = halves(frame)
    assert choose(frame, periods, recipe()) == pytest.approx({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3})
    top = choose(frame, periods, recipe(top_k=2))
    assert top == pytest.approx({"a": 0.0, "b": 0.5, "c": 0.5})
    fitted = choose(frame, periods, recipe(top_k=2, weights="fit"))
    assert fitted["a"] == 0 and fitted["b"] > fitted["c"] > 0
    assert sum(fitted.values()) == pytest.approx(1.0)
    given = choose(frame, periods, recipe(weights={"a": 1, "b": 1, "c": 2}))
    assert given == pytest.approx({"a": 0.25, "b": 0.25, "c": 0.5})


def test_with_nothing_to_rank_by_the_whole_pool_is_kept():
    frame = daily_returns({"a": (0.001, 0.01), "b": (0.002, 0.01), "c": (0.0, 0.01)}).iloc[:1]
    weights = choose(frame, halves(frame, 1), recipe(top_k=1))
    assert weights == pytest.approx({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3})


# --- one composition per period ---------------------------------------------------------
def test_a_plain_recipe_is_the_same_in_every_period():
    frame = daily_returns({"a": (0.0, 0.01), "b": (0.002, 0.01), "c": (0.001, 0.01)})
    per_period, for_validation = compositions(frame, halves(frame), recipe())
    equal = {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}
    assert all(weights == pytest.approx(equal) for weights in [*per_period, for_validation])


def test_stated_weights_are_used_as_stated_in_every_period():
    """Nothing is chosen from results, so the first period is no exception."""
    frame = daily_returns({"a": (0.001, 0.01), "b": (-0.001, 0.01)}, days=600, seed=4)
    stated = recipe(members=["a", "b"], weights={"a": 3, "b": 1})
    assert stated.fixed and not stated.plain
    per_period, for_validation = compositions(frame, halves(frame, 3), stated)
    assert per_period == [{"a": 0.75, "b": 0.25}] * 3 and for_validation == {"a": 0.75, "b": 0.25}
    assert not recipe(members=["a", "b"], weights="fit").fixed
    assert not recipe(members=["a", "b", "c"], top_k=2).fixed


def test_each_period_is_chosen_from_the_periods_before_it():
    """A member that only starts to do well in a period cannot be chosen for that period."""
    frame = daily_returns({"early": (0.0, 0.01), "late": (0.0, 0.01)}, days=600, seed=6)
    periods = halves(frame, 3)
    in_first = frame.index <= periods[0][1]
    frame.loc[in_first, "early"] += 0.004  # best in period 1 only
    frame.loc[~in_first, "late"] += 0.008  # clearly best in periods 2 and 3
    members = ["early", "late"]
    per_period, for_validation = compositions(frame, periods, recipe(members=members, top_k=1))
    assert per_period[0] == {"early": 0.5, "late": 0.5}  # nothing earlier to choose on
    assert per_period[1] == {"early": 1.0, "late": 0.0}  # chosen on period 1
    assert per_period[2] == {"early": 0.0, "late": 1.0}  # chosen on periods 1 and 2
    assert for_validation == {"early": 0.0, "late": 1.0}  # chosen on all of dev


def test_what_happens_in_a_period_does_not_change_its_own_composition():
    frame = daily_returns({"a": (0.001, 0.01), "b": (0.0005, 0.01), "c": (0.0, 0.01)}, seed=7)
    periods = halves(frame, 3)
    fancy = recipe(top_k=2, weights="fit")
    before, _ = compositions(frame, periods, fancy)
    changed = frame.copy()
    last = changed.index >= periods[2][0]
    changed.loc[last, "c"] += 0.05  # c turns out brilliant in the last period
    changed.loc[last, "a"] -= 0.05
    after, for_validation = compositions(changed, periods, fancy)
    assert after == before  # no dev period's composition saw it
    assert for_validation["c"] > 0  # validation, chosen on all of dev, does


def test_the_last_days_before_a_period_are_not_used_to_choose_for_it():
    frame = daily_returns({"a": (0.001, 0.01), "b": (0.0, 0.01)}, days=400, seed=8)
    periods = halves(frame, 2)
    members = ["a", "b"]
    before, _ = compositions(frame, periods, recipe(members=members, top_k=1))
    changed = frame.copy()
    # A huge gain for b dated on the last days before period 2: not earned yet at its start.
    changed.loc[changed.index[200 - RETURN_LAG_DAYS : 200], "b"] += 0.5
    after, _ = compositions(changed, periods, recipe(members=members, top_k=1))
    assert after[1] == before[1] == {"a": 1.0, "b": 0.0}


# --- the blend's scores ---------------------------------------------------------------
def test_blend_scores_use_each_periods_own_weights():
    a = scores({"A": [1.0, 1.0, 1.0, 1.0], "B": [2.0, 2.0, 2.0, 2.0]})  # always prefers B
    b = scores({"A": [5.0, 5.0, 5.0, 5.0], "B": [1.0, 1.0, 1.0, 1.0]})  # always prefers A
    dates = a.index.get_level_values("date").unique()
    by_period = [
        ((dates[0], dates[1]), {"a": 1.0, "b": 0.0}),
        ((dates[2], dates[3]), {"a": 0.0, "b": 1.0}),
    ]
    blended = blend_scores({"a": a, "b": b}, by_period, "rank")
    prefers_b = blended.xs("B", level="ticker") > blended.xs("A", level="ticker")
    assert prefers_b.tolist() == [True, True, False, False]
    assert blended.index.is_monotonic_increasing and not blended.index.has_duplicates


def test_an_equal_blend_of_opposite_views_has_no_view():
    a = scores({"A": [1.0, 2.0], "B": [2.0, 1.0], "C": [3.0, 0.0]})
    dates = a.index.get_level_values("date").unique()
    blended = blend_scores(
        {"a": a, "b": -a}, [((dates[0], dates[-1]), {"a": 0.5, "b": 0.5})], "rank"
    )
    assert blended.abs().max() < 1e-12

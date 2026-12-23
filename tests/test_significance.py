"""The paired tests: is one strategy ahead of another by more than luck?

Three kinds of check: numbers worked out by hand or from a textbook formula,
the same numbers from statsmodels, and simulations in which the truth is known
(two strategies that are equally good must be told apart only as often as the
p-value says).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from referee.engine import performance
from referee.significance import (
    MIN_DAYS,
    _block_days,
    average_lead_test,
    best_lead_test,
    block_length,
    hac_lags,
    lead_needed,
    long_run_variance,
    sharpe_lead_test,
)

YEAR = math.sqrt(252)


def correlated_pair(rng, n, rho, sharpe_a=0.0, sharpe_b=0.0, vol=0.01):
    """Two normal return series with a chosen correlation and true annual Sharpe ratios."""
    a = rng.normal(0.0, vol, n)
    b = rho * a + math.sqrt(1 - rho**2) * rng.normal(0.0, vol, n)
    return a + sharpe_a / YEAR * vol, b + sharpe_b / YEAR * vol


def rough_pair(rng, n, rho):
    """Equally good strategies with the habits of real returns.

    Fat tails (Student t), volatility that comes in clusters (GARCH) and a
    little day-to-day momentum (AR). Both have a true Sharpe ratio of zero.
    """
    extra = 200
    shocks = rng.standard_t(8, size=(n + extra, 2)) / math.sqrt(8 / 6)
    shocks[:, 1] = rho * shocks[:, 0] + math.sqrt(1 - rho**2) * shocks[:, 1]
    variance = 1.0
    returns = np.empty_like(shocks)
    for day in range(n + extra):
        if day:
            variance = 0.05 + 0.10 * returns[day - 1, 0] ** 2 + 0.85 * variance
        returns[day] = math.sqrt(variance) * shocks[day]
    returns = returns[extra:] * 0.01
    for day in range(1, n):
        returns[day] += 0.1 * returns[day - 1]
    return returns[:, 0], returns[:, 1]


# --- the building blocks, by hand ---------------------------------------------
def test_long_run_variance_by_hand():
    values = np.array([1.0, 3.0, 2.0, 6.0])  # mean 3, centred: -2, 0, -1, 3
    # Variance: (4 + 0 + 1 + 9) / 4 = 3.5
    assert long_run_variance(values, lags=0) == pytest.approx(3.5)
    # Lag 1 products: (-2)(0) + (0)(-1) + (-1)(3) = -3, over n = -0.75.
    # With one lag its weight is 1 - 1/2, counted twice: 3.5 + 2 * 0.5 * -0.75.
    assert long_run_variance(values, lags=1) == pytest.approx(2.75)
    # Lag 2 products: (-2)(-1) + (0)(3) = 2, over n = 0.5. Weights 2/3 and 1/3.
    assert long_run_variance(values, lags=2) == pytest.approx(
        3.5 + 2 * (2 / 3) * -0.75 + 2 * (1 / 3) * 0.5
    )
    # More lags than there are days is the same as all of them.
    assert long_run_variance(values, lags=99) == long_run_variance(values, lags=3)


def test_lag_and_block_rules():
    assert [hac_lags(n) for n in (100, 750, 1000, 2500)] == [4, 6, 6, 8]
    assert hac_lags(2) == 1 and hac_lags(1) == 0
    assert [block_length(n) for n in (60, 750, 1000)] == [5, 10, 10]


def test_lead_needed_is_the_usual_normal_quantile():
    assert lead_needed(1.0) == pytest.approx(1.6449, abs=1e-4)
    assert lead_needed(0.3, 0.025) == pytest.approx(0.3 * 1.95996, abs=1e-4)


def test_redrawn_days_come_in_whole_blocks():
    days = _block_days(n_days=23, block=5, n_resamples=40, rng=np.random.default_rng(0))
    assert days.shape == (40, 23) and days.min() >= 0 and days.max() <= 22
    steps = np.diff(days, axis=1) % 23
    # Inside a block every step is to the next day (wrapping at the end);
    # a new block can only start every fifth day.
    for position in range(22):
        if (position + 1) % 5:
            assert (steps[:, position] == 1).all()
    # Every day is drawn about equally often.
    assert np.bincount(days.ravel(), minlength=23).min() > 0


# --- one strategy against a benchmark -------------------------------------------
def test_the_lead_is_the_difference_of_the_referees_sharpe_ratios():
    rng = np.random.default_rng(1)
    index = pd.bdate_range("2020-01-01", periods=800)
    a, b = correlated_pair(rng, 800, 0.6, sharpe_a=1.0, sharpe_b=0.3)
    a, b = pd.Series(a, index=index), pd.Series(b, index=index)

    test = sharpe_lead_test(a, b)

    assert test["n_days"] == 800 and test["lags"] == 6
    assert test["sharpe"] == pytest.approx(performance(a)["sharpe"])
    assert test["benchmark_sharpe"] == pytest.approx(performance(b)["sharpe"])
    assert test["lead"] == pytest.approx(test["sharpe"] - test["benchmark_sharpe"])
    assert test["tstat"] == pytest.approx(test["lead"] / test["se"])
    assert test["correlation"] == pytest.approx(np.corrcoef(a, b)[0, 1])
    # The interval is the lead plus or minus 1.96 standard errors.
    assert test["ci_low"] == pytest.approx(test["lead"] - 1.959964 * test["se"])
    assert test["ci_high"] == pytest.approx(test["lead"] + 1.959964 * test["se"])
    # Arrays give the same answer as Series.
    assert sharpe_lead_test(a.to_numpy(), b.to_numpy()) == test


def test_swapping_the_two_mirrors_the_result():
    rng = np.random.default_rng(2)
    a, b = correlated_pair(rng, 500, 0.4, sharpe_a=0.8)
    one, other = sharpe_lead_test(a, b), sharpe_lead_test(b, a)
    assert other["lead"] == pytest.approx(-one["lead"])
    assert other["se"] == pytest.approx(one["se"])
    assert other["p_value"] == pytest.approx(1 - one["p_value"])
    assert (other["ci_low"], other["ci_high"]) == pytest.approx((-one["ci_high"], -one["ci_low"]))


def test_without_a_benchmark_it_is_the_textbook_standard_error():
    """Against zero, with no allowance for dependence, this is Mertens' (2002) formula.

    Var(Sharpe) = (1 - skew * S + (kurtosis - 1) / 4 * S^2) / n per day, which
    is Lo's (1 + S^2 / 2) / n when returns are normal.
    """
    rng = np.random.default_rng(3)
    returns = rng.standard_t(6, 1500) * 0.01 + 0.0008
    test = sharpe_lead_test(returns, lags=0)

    z = (returns - returns.mean()) / returns.std()
    daily = returns.mean() / returns.std()
    skew, kurtosis = (z**3).mean(), (z**4).mean()
    mertens = math.sqrt((1 - skew * daily + (kurtosis - 1) / 4 * daily**2) / 1500) * YEAR
    assert test["se"] == pytest.approx(mertens)
    assert test["benchmark_sharpe"] is None and test["correlation"] is None
    assert (
        test["lead"]
        == pytest.approx(test["sharpe"])
        == pytest.approx(performance(pd.Series(returns))["sharpe"])
    )

    normal = rng.normal(0.0005, 0.01, 20000)
    lo = math.sqrt((1 + 0.5 * (normal.mean() / normal.std()) ** 2) / 20000) * YEAR
    assert sharpe_lead_test(normal, lags=0)["se"] == pytest.approx(lo, rel=0.01)


def test_standard_error_matches_statsmodels_hac():
    sm = pytest.importorskip("statsmodels.api")
    from referee.significance import _influence

    rng = np.random.default_rng(4)
    a, b = rough_pair(rng, 900, 0.7)
    ours = sharpe_lead_test(a, b)

    # statsmodels' Newey-West standard error of the mean of the same series.
    series = _influence(a) - _influence(b)
    fitted = sm.OLS(series, np.ones(len(series))).fit(
        cov_type="HAC", cov_kwds={"maxlags": ours["lags"], "use_correction": False}
    )
    assert ours["se"] == pytest.approx(fitted.bse[0] * YEAR)


def test_strategies_that_move_together_are_compared_more_precisely():
    """The point of pairing: se of the lead is about sqrt(2 * (1 - correlation)) / sqrt(years)."""
    rng = np.random.default_rng(5)
    n = 4000
    years = n / 252
    for rho in (0.0, 0.5, 0.9):
        a, b = correlated_pair(rng, n, rho)
        test = sharpe_lead_test(a, b)
        assert test["se"] == pytest.approx(math.sqrt(2 * (1 - rho) / years), rel=0.08)
    # Unrelated strategies: the lead is less certain than either Sharpe ratio alone.
    a, b = correlated_pair(rng, n, 0.0)
    assert sharpe_lead_test(a, b)["se"] > 1.3 * sharpe_lead_test(a)["se"]


def test_a_real_lead_is_found_and_a_lucky_one_is_not():
    rng = np.random.default_rng(6)
    n = 1000
    ahead, base = correlated_pair(rng, n, 0.8, sharpe_a=2.0, sharpe_b=0.3)
    found = sharpe_lead_test(ahead, base)
    assert found["p_value"] < 0.01 and found["ci_low"] > 0

    level, base = correlated_pair(rng, n, 0.8, sharpe_a=0.3, sharpe_b=0.3)
    assert sharpe_lead_test(level, base)["p_value"] > 0.05


def test_dependence_between_days_widens_the_standard_error():
    """Returns that trend from day to day make a Sharpe ratio less certain than it looks."""
    rng = np.random.default_rng(7)
    n, sims = 750, 300
    estimates, with_lags, without = [], [], []
    for _ in range(sims):
        shocks = rng.normal(0, 0.01, n)
        returns = np.empty(n)
        returns[0] = shocks[0]
        for day in range(1, n):
            returns[day] = 0.3 * returns[day - 1] + shocks[day]
        estimates.append(sharpe_lead_test(returns)["sharpe"])
        with_lags.append(sharpe_lead_test(returns)["se"])
        without.append(sharpe_lead_test(returns, lags=0)["se"])
    truth = np.std(estimates)  # how much the Sharpe ratio really varies between histories
    assert np.mean(without) < 0.8 * truth  # ignoring the dependence is far too confident
    assert np.mean(with_lags) == pytest.approx(truth, rel=0.12)


@pytest.mark.parametrize("rho", [0.0, 0.7])
def test_equally_good_strategies_are_called_apart_about_one_time_in_twenty(rho):
    """The p-value means what it says, on returns with fat tails and volatility clusters."""
    rng = np.random.default_rng(8)
    sims = 500
    false_alarms = sum(
        sharpe_lead_test(*rough_pair(rng, 750, rho))["p_value"] <= 0.05 for _ in range(sims)
    )
    # 5% of 500 is 25, give or take about 5 (one standard deviation).
    assert 12 <= false_alarms <= 40


def test_what_cannot_be_compared_is_refused():
    rng = np.random.default_rng(9)
    index = pd.bdate_range("2020-01-01", periods=200)
    a = pd.Series(rng.normal(0, 0.01, 200), index=index)
    b = pd.Series(rng.normal(0, 0.01, 200), index=index)

    with pytest.raises(ValueError, match="same days"):
        sharpe_lead_test(a, b.shift(1, freq="B"))
    with pytest.raises(ValueError, match="differ in length"):
        sharpe_lead_test(a.to_numpy(), b.to_numpy()[:-1])
    with pytest.raises(ValueError, match="at least"):
        sharpe_lead_test(a.iloc[: MIN_DAYS - 1], b.iloc[: MIN_DAYS - 1])
    holed = a.copy()
    holed.iloc[5] = np.nan
    with pytest.raises(ValueError, match="missing"):
        sharpe_lead_test(holed, b)
    with pytest.raises(ValueError, match="never change"):
        sharpe_lead_test(a * 0.0, b)  # all in cash
    with pytest.raises(ValueError, match="never change"):
        sharpe_lead_test(a, b * 0.0)
    with pytest.raises(ValueError, match="the same"):
        sharpe_lead_test(a, a.copy())
    with pytest.raises(ValueError, match="one series"):
        sharpe_lead_test(np.zeros((100, 2)), b)


# --- the best of several ------------------------------------------------------------
def test_with_one_candidate_it_agrees_with_the_paired_test():
    """Two different methods (a formula, redrawn histories) answer the same question."""
    rng = np.random.default_rng(10)
    for sharpe in (0.0, 0.7, 1.4):
        a, b = rough_pair(rng, 750, 0.6)
        a = a + sharpe / YEAR * a.std()
        formula = sharpe_lead_test(a, b)
        redrawn = best_lead_test({"a": a}, b)
        assert redrawn["best"] == "a" and redrawn["n_candidates"] == 1
        assert redrawn["best_lead"] == pytest.approx(formula["lead"])
        assert redrawn["best_tstat"] == pytest.approx(formula["tstat"])
        assert redrawn["p_value"] == pytest.approx(formula["p_value"], abs=0.04)
        assert redrawn["n_days"] == 750 and redrawn["block"] == 10


def test_the_best_of_many_lucky_tries_is_not_called_a_finding():
    """Twenty tries with no edge: the best one alone looks promising, the test is not fooled."""
    rng = np.random.default_rng(11)
    n = 750
    base = rng.normal(0, 0.01, n)
    tries = {f"t{i}": 0.5 * base + rng.normal(0, 0.009, n) for i in range(20)}

    # The p-value the best try gets when it is tested as if it were the only one.
    alone = min(sharpe_lead_test(returns, base)["p_value"] for returns in tries.values())
    together = best_lead_test(tries, base)

    assert alone < 0.1 and together["p_value"] > 0.5
    # Twenty unrelated tries would turn p into 1 - (1 - p)^20. These share the
    # benchmark, so their leads rise and fall together a little and the
    # correction is somewhat smaller, but of that order.
    unrelated = 1 - (1 - alone) ** 20
    assert 5 * alone < together["p_value"] < unrelated + 0.03
    assert together["n_candidates"] == 20 and together["skipped"] == []
    best = together["best"]
    assert together["best_tstat"] == pytest.approx(
        max(sharpe_lead_test(returns, base)["tstat"] for returns in tries.values())
    )
    assert together["best_lead"] == pytest.approx(sharpe_lead_test(tries[best], base)["lead"])

    # Every try gets its own answer: how often the best of the twenty would
    # look at least as far ahead as it does. The further ahead, the rarer.
    p_values = together["p_values"]
    assert set(p_values) == set(tries) and p_values[best] == together["p_value"]
    by_tstat = sorted(tries, key=lambda name: sharpe_lead_test(tries[name], base)["tstat"])
    ordered = [p_values[name] for name in by_tstat]
    assert ordered == sorted(ordered, reverse=True) and ordered[0] > 0.99
    assert all(
        p_values[name] >= sharpe_lead_test(tries[name], base)["p_value"] - 0.03 for name in tries
    )


def test_the_best_is_the_strongest_lead_not_the_largest():
    """A small steady lead can be better evidence than a large shaky one."""
    rng = np.random.default_rng(17)
    n = 1000
    base = rng.normal(0, 0.01, n)
    steady = base + rng.normal(0.00012, 0.001, n)  # moves with the benchmark, slightly ahead
    shaky = rng.normal(0.0009, 0.01, n)  # unrelated to it, further ahead on paper
    one, other = sharpe_lead_test(steady, base), sharpe_lead_test(shaky, base)
    assert other["lead"] > one["lead"] and one["tstat"] > other["tstat"]

    found = best_lead_test({"steady": steady, "shaky": shaky}, base)
    assert found["best"] == "steady"
    assert found["best_lead"] == pytest.approx(one["lead"])
    assert found["p_values"]["steady"] < found["p_values"]["shaky"]


def test_copies_of_one_idea_count_as_one():
    rng = np.random.default_rng(12)
    n = 750
    base = rng.normal(0, 0.01, n)
    idea = 0.5 * base + rng.normal(0.0006, 0.009, n)
    single = best_lead_test({"idea": idea}, base)

    copies = {"idea": idea}
    copies.update({f"copy{i}": idea + rng.normal(0, 0.0002, n) for i in range(19)})
    as_copies = best_lead_test(copies, base)

    others = {"idea": idea}
    others.update({f"other{i}": 0.5 * base + rng.normal(0, 0.009, n) for i in range(19)})
    as_search = best_lead_test(others, base)

    # Twenty near-copies cost almost nothing; twenty different ideas cost a lot.
    assert as_copies["p_value"] < single["p_value"] + 0.05
    assert as_search["p_value"] > 2 * as_copies["p_value"]


def test_a_real_edge_survives_the_search():
    rng = np.random.default_rng(13)
    n = 1000
    base = rng.normal(0, 0.01, n)
    tries = {f"t{i}": 0.5 * base + rng.normal(0, 0.009, n) for i in range(9)}
    tries["real"] = 0.8 * base + rng.normal(0.0012, 0.006, n)  # about 2 Sharpe ahead
    found = best_lead_test(tries, base)
    assert found["best"] == "real" and found["p_value"] < 0.02


def test_the_best_of_ten_with_no_edge_is_rarely_called_real():
    rng = np.random.default_rng(14)
    sims, n = 200, 500
    false_alarms = 0
    for seed in range(sims):
        base = rng.normal(0, 0.01, n)
        tries = {f"t{i}": 0.6 * base + rng.normal(0, 0.008, n) for i in range(10)}
        p_value = best_lead_test(tries, base, n_resamples=300, seed=seed)["p_value"]
        false_alarms += p_value <= 0.05
    # 5% of 200 is 10. The single test on the best try would give about 40%.
    assert false_alarms <= 20


def test_the_redrawing_is_repeatable_and_its_options_are_honoured():
    rng = np.random.default_rng(15)
    base = rng.normal(0, 0.01, 300)
    tries = {"a": rng.normal(0.0005, 0.01, 300), "b": rng.normal(0, 0.01, 300)}
    first = best_lead_test(tries, base)
    assert first == best_lead_test(tries, base)  # the seed is fixed
    assert first["n_resamples"] == 2000 and first["block"] == block_length(300) == 7
    other = best_lead_test(tries, base, n_resamples=100, block=20, seed=3)
    assert other["n_resamples"] == 100 and other["block"] == 20
    # The smallest p-value there can be counts the real history as one draw.
    assert 1 / 101 <= other["p_value"] <= 1


def test_candidates_that_are_the_benchmark_are_left_out():
    rng = np.random.default_rng(16)
    index = pd.bdate_range("2020-01-01", periods=300)
    base = pd.Series(rng.normal(0, 0.01, 300), index=index)
    other = pd.Series(rng.normal(0, 0.01, 300), index=index)

    found = best_lead_test({"twin": base.copy(), "other": other}, base)
    assert found["skipped"] == ["twin"] and found["n_candidates"] == 1
    assert found["best"] == "other" and list(found["p_values"]) == ["other"]

    with pytest.raises(ValueError, match="same as the benchmark"):
        best_lead_test({"twin": base.copy()}, base)
    with pytest.raises(ValueError, match="no candidates"):
        best_lead_test({}, base)
    with pytest.raises(ValueError, match="same days"):
        best_lead_test({"late": other.shift(1, freq="B")}, base)


# --- one strategy against the average of several others ----------------------------
def test_against_a_single_other_it_is_the_paired_test():
    rng = np.random.default_rng(20)
    a, b = correlated_pair(rng, 900, 0.8, sharpe_a=1.0)
    one, several = sharpe_lead_test(a, b), average_lead_test(a, [b])
    for key in ("lead", "se", "tstat", "p_value", "ci_low", "ci_high", "sharpe", "n_days"):
        assert several[key] == pytest.approx(one[key], rel=1e-12, abs=1e-12)
    assert several["benchmark_sharpe"] == pytest.approx(one["benchmark_sharpe"])
    assert several["leads"] == pytest.approx([one["lead"]])
    assert several["n_others"] == 1
    assert several["p_two_sided"] == pytest.approx(2 * min(one["p_value"], 1 - one["p_value"]))


def test_the_lead_over_several_is_the_mean_of_the_leads_over_each():
    rng = np.random.default_rng(21)
    a = rng.normal(0.0005, 0.01, 800)
    others = [0.7 * a + rng.normal(0.0, 0.006, 800) for _ in range(4)]
    test = average_lead_test(a, others)
    each = [sharpe_lead_test(a, other)["lead"] for other in others]
    assert test["leads"] == pytest.approx(each)
    assert test["lead"] == pytest.approx(np.mean(each))
    assert test["n_others"] == 4
    # Dated series are paired by their days, as in the test of one against one.
    days = pd.bdate_range("2015-01-01", periods=800)
    dated = average_lead_test(pd.Series(a, days), [pd.Series(o, days) for o in others])
    assert dated["lead"] == pytest.approx(test["lead"])
    with pytest.raises(ValueError, match="same days"):
        average_lead_test(pd.Series(a, days), [pd.Series(others[0], days.shift(1))])


def test_averaging_over_repeats_takes_out_the_luck_of_one_draw():
    """Each repeat is the strategy plus noise of its own: the mean of five is known better."""
    rng = np.random.default_rng(22)
    n = 1000
    a = rng.normal(0.0, 0.01, n)
    others = [a + rng.normal(0.0, 0.004, n) for _ in range(5)]
    one = average_lead_test(a, others[:1])["se"]
    five = average_lead_test(a, others)["se"]
    assert five < 0.6 * one  # about 1 / sqrt(5) of it


@pytest.mark.parametrize("n_others", [1, 3])
def test_equal_strategies_are_called_apart_about_one_time_in_twenty_either_way(n_others):
    """The two-sided p-value means what it says when the repeats are as good as the strategy."""
    rng = np.random.default_rng(23)
    sims = 400
    alarms = 0
    for _ in range(sims):
        base, _ = rough_pair(rng, 750, 0.0)
        a = base + rng.normal(0.0, 0.004, 750)
        others = [base + rng.normal(0.0, 0.004, 750) for _ in range(n_others)]
        alarms += average_lead_test(a, others)["p_two_sided"] <= 0.05
    # 5% of 400 is 20, give or take about 4.4 (one standard deviation).
    assert 8 <= alarms <= 34


def test_a_real_fall_is_found_by_the_average_test():
    rng = np.random.default_rng(24)
    n = 1000
    signal = rng.normal(0.0008, 0.004, n)  # what the strategy has and the others lack
    common = rng.normal(0.0, 0.01, n)
    others = [common + rng.normal(0.0, 0.002, n) for _ in range(3)]
    test = average_lead_test(common + signal, others)
    assert test["lead"] > 0 and test["p_two_sided"] < 0.01
    mirrored = average_lead_test(others[0], [common + signal])
    assert mirrored["lead"] < 0 and mirrored["p_two_sided"] < 0.05 < mirrored["p_value"]


def test_the_average_test_refuses_what_cannot_be_compared():
    rng = np.random.default_rng(25)
    a = rng.normal(0.0, 0.01, 300)
    with pytest.raises(ValueError, match="nothing to compare"):
        average_lead_test(a, [])
    with pytest.raises(ValueError, match="the same"):
        average_lead_test(a, [a, a.copy()])
    with pytest.raises(ValueError, match="differ in length"):
        average_lead_test(a, [a[:-1]])
    with pytest.raises(ValueError, match="at least"):
        average_lead_test(a[: MIN_DAYS - 1], [a[: MIN_DAYS - 1] * 2])
    # One repeat that is the strategy itself is allowed: it counts as a lead of zero.
    b = a + rng.normal(0.0, 0.003, 300)
    mixed = average_lead_test(a, [a.copy(), b])
    assert mixed["leads"][0] == pytest.approx(0.0, abs=1e-12)
    assert mixed["lead"] == pytest.approx(sharpe_lead_test(a, b)["lead"] / 2)

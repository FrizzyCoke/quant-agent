"""The luck yardstick: Sharpe standard error and the best of N tries."""

import math

import numpy as np
import pytest

from agent.noise import expected_best_of, luck_allowance, sharpe_standard_error


@pytest.mark.parametrize(
    ("n_tries", "expected"),
    [(1, 0.0), (2, 0.5642), (5, 1.1630), (10, 1.5388), (20, 1.8675), (50, 2.2491)],
)
def test_expected_best_of_matches_the_known_values(n_tries, expected):
    assert expected_best_of(n_tries) == pytest.approx(expected, abs=5e-4)


def test_expected_best_of_two_is_exact():
    # E[max of two standard normals] = 1 / sqrt(pi).
    assert expected_best_of(2) == pytest.approx(1 / math.sqrt(math.pi), abs=1e-6)
    assert expected_best_of(0) == 0.0


def test_expected_best_of_agrees_with_simulation():
    draws = np.random.default_rng(0).standard_normal((200_000, 20))
    assert expected_best_of(20) == pytest.approx(draws.max(axis=1).mean(), abs=0.01)


def test_standard_error_is_about_one_over_root_years():
    assert sharpe_standard_error(4 * 252) == pytest.approx(0.5)
    assert sharpe_standard_error(252) == pytest.approx(1.0)
    # A real edge barely changes it: the term is the daily Sharpe squared.
    assert sharpe_standard_error(4 * 252, sharpe=2.0) == pytest.approx(0.5, rel=0.01)
    assert sharpe_standard_error(4 * 252, sharpe=2.0) > sharpe_standard_error(4 * 252)


def test_standard_error_agrees_with_simulation():
    rng = np.random.default_rng(1)
    days = 756
    returns = rng.standard_normal((20_000, days)) * 0.01
    sharpes = returns.mean(axis=1) / returns.std(axis=1, ddof=1) * math.sqrt(252)
    assert sharpe_standard_error(days) == pytest.approx(sharpes.std(), rel=0.03)


@pytest.mark.parametrize("n_days", [None, 0, 1])
def test_too_few_days_gives_no_number(n_days):
    assert sharpe_standard_error(n_days or 0) is None
    assert luck_allowance(20, n_days) is None


def test_luck_allowance_for_twenty_tries_on_four_years():
    # 20 tries, 4 years: the best no-edge strategy sits about 0.93 Sharpe above the typical one.
    assert luck_allowance(20, 1008) == pytest.approx(1.8675 * 0.5, abs=1e-3)
    assert luck_allowance(1, 1008) == 0.0

"""The fast comparison of two runs' scores gives what the slow one gave."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agent import similarity
from agent.runner import daily_rank_ic

TICKERS = [f"T{i:02d}" for i in range(30)]


def scores(rng, days=25, tickers=TICKERS, missing=0.0, ties=False, start="2015-01-05"):
    index = pd.MultiIndex.from_product(
        [pd.bdate_range(start, periods=days), tickers], names=["date", "ticker"]
    )
    values = rng.normal(size=len(index))
    if ties:
        values = np.round(values)
    if missing:
        values[rng.random(len(index)) < missing] = np.nan
    series = pd.Series(values, index=index, name="score")
    # A stock list that changes: some rows are not there at all.
    return series[rng.random(len(index)) > 0.1]


def both(a: pd.Series, b: pd.Series):
    fast = similarity.rank_correlation(
        similarity.as_table(a.reset_index()), similarity.as_table(b.reset_index())
    )
    return fast, daily_rank_ic(a, b)


@pytest.mark.parametrize("seed", range(12))
def test_it_matches_the_long_table_arithmetic(seed):
    rng = np.random.default_rng(seed)
    some = list(rng.choice(TICKERS, size=int(rng.integers(3, 30)), replace=False))
    a = scores(rng, missing=0.2 * (seed % 2), ties=seed % 3 == 0)
    b = scores(
        rng,
        days=25 if seed % 2 else 20,
        tickers=TICKERS if seed % 4 == 0 else some,
        missing=0.3 * (seed % 3 == 1),
        ties=seed % 5 == 0,
        start="2015-01-05" if seed % 3 else "2015-01-12",
    )
    (fast, fast_days), (slow, slow_days) = both(a, b)
    assert fast_days == slow_days and fast == pytest.approx(slow, abs=1e-6)


def test_the_same_layout_takes_the_short_way_and_agrees():
    rng = np.random.default_rng(0)
    a = scores(rng)
    b = (a * 0.5 + rng.normal(size=len(a))).rename("score")
    table_a, table_b = similarity.as_table(a.reset_index()), similarity.as_table(b.reset_index())
    assert similarity._same_layout(table_a, table_b)
    (fast, days), (slow, slow_days) = both(a, b)
    assert days == slow_days == 25 and fast == pytest.approx(slow, abs=1e-6)
    assert both(a, a)[0][0] == pytest.approx(1.0, abs=1e-6)
    assert both(a, -a)[0][0] == pytest.approx(-1.0, abs=1e-6)


def test_days_without_spread_and_runs_with_nothing_in_common():
    rng = np.random.default_rng(1)
    a = scores(rng)
    flat = pd.Series(1.0, index=a.index, name="score")
    assert both(a, flat) == ((None, 0), (None, 0))
    assert both(a, a * np.nan) == ((None, 0), (None, 0))
    elsewhere = scores(rng, start="2016-01-04")
    assert both(a, elsewhere) == ((None, 0), (None, 0))
    # One day of the two has spread in both: that day alone is counted.
    half = a.copy()
    half[half.index.get_level_values("date") > half.index.get_level_values("date")[0]] = 3.0
    (fast, days), (slow, slow_days) = both(a, half)
    assert days == slow_days == 1 and fast == pytest.approx(slow, abs=1e-6)


def test_a_file_is_read_once_and_again_when_it_changes(tmp_path):
    rng = np.random.default_rng(2)
    a, b = scores(rng), scores(rng)
    path_a, path_b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    a.reset_index().to_parquet(path_a, index=False)
    b.reset_index().to_parquet(path_b, index=False)
    first = similarity.between_files(path_a, path_b)
    assert first[0] == pytest.approx(daily_rank_ic(a, b)[0], abs=1e-6)
    assert similarity.read(path_a) is similarity.read(path_a)
    (-a).reset_index().to_parquet(path_a, index=False)
    assert similarity.between_files(path_a, path_b)[0] == pytest.approx(-first[0], abs=1e-6)
    with pytest.raises(FileNotFoundError):
        similarity.read(tmp_path / "none.parquet")


def test_a_file_that_is_not_predictions_is_refused():
    frame = pd.DataFrame({"date": ["2015-01-05"] * 2, "ticker": ["A", "A"], "score": [1.0, 2.0]})
    with pytest.raises(ValueError, match="twice"):
        similarity.as_table(frame)
    with pytest.raises(ValueError, match="columns"):
        similarity.as_table(frame.rename(columns={"score": "prediction"}))

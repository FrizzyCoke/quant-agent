"""Days without a bar inside a stock's life (a trading halt), by hand and against an account.

Reminder of the timeline: a prediction dated day i is traded at the close of
day i+1 and marked at the close of day i+2. On a day without a bar nothing
trades: the order is filled at the next real close and the position is marked
there. So whoever holds a stock going into a hole earns the whole move across
it, and whoever asks for it during the hole earns none of it.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from referee.engine import (
    MAX_HALT_DAYS,
    fill_prices,
    long_short_weights,
    score_predictions,
    score_with_daily_returns,
)

NAN = float("nan")
BUY_ONLY = {"side": "long_only", "weighting": "equal"}
# The books the engine can build from scores, and weights handed in as they are.
BOOKS = {
    "weights": None,
    "long-short": None,
    "top quarter": {**BUY_ONLY, "hold": 0.25},
    "top half, every 3 days": {**BUY_ONLY, "hold": 0.5, "rebalance_every": 3},
    "every name, every 5 days": {**BUY_ONLY, "hold": 1.0, "rebalance_every": 5},
}


def table(columns: dict, start="2021-03-01") -> pd.DataFrame:
    """A small date x ticker table on consecutive business days."""
    n = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=pd.bdate_range(start, periods=n), dtype="float64")


def growth(daily: pd.DataFrame) -> float:
    return float((1.0 + daily["gross"]).prod())


# --- the price an order is filled at ---------------------------------------------------
def test_fill_prices_by_hand():
    close = table(
        {
            "A": [NAN, 10, NAN, NAN, 13, 14, NAN],  # listed late, a hole, an open end
            "B": [20, 21, 22, 23, 24, 25, 26],
            "C": [NAN] * 7,
        }
    )
    fills = fill_prices(close)
    # A day in the hole is filled at the close the stock comes back at. After
    # the last bar there is nothing to wait for: the last price stands in.
    # Before the first bar there is no price at all.
    assert fills["A"].tolist()[1:] == [10, 13, 13, 13, 14, 14]
    assert math.isnan(fills["A"].iloc[0])
    assert fills["B"].tolist() == close["B"].tolist()
    assert fills["C"].isna().all()
    # What is cut off the end of the table cannot be seen: the hole stays open.
    assert fill_prices(close.iloc[:4])["A"].tolist()[1:] == [10, 10, 10]


# --- going into a hole with a position ---------------------------------------------------
@pytest.mark.parametrize("bars", [1, 2, 3])
def test_a_holder_going_into_a_hole_gets_the_whole_move(bars):
    # The price is 90 when it comes back, however long it was away.
    close = table({"A": [100, 100, *[NAN] * bars, 90, 90, 90, 90]})
    weights = table({"A": [1.0] * len(close)})

    result, daily = score_with_daily_returns(
        weights, close, close.index[0], mode="weights", cost_bps=0
    )

    # Day 0: in at close 1 (100). Day 2 has no bar, so the position is marked
    # at the price the stock comes back at: -10%, all of it on this day.
    # Day 1: asked for at close 2, which is in the hole: filled at 90, earns 0.
    # The days of the hole have no price on the signal day: in cash.
    assert daily["gross"].iloc[0] == pytest.approx(-0.1)
    assert daily["gross"].iloc[1:].abs().max() == 0.0
    assert growth(daily) == pytest.approx(0.9)
    assert result["max_drawdown"] == pytest.approx(-0.1)
    assert any("2 ticker-days had no price bar" in w for w in result["warnings"])


@pytest.mark.parametrize("bars", [1, 2, 3])
@pytest.mark.parametrize(
    "rules, expected",
    [
        # The standard book: 8 names by rank, the best one holds 3.5 / 16 of the capital.
        (None, -0.5 * 3.5 / 16),
        # Only the best name is bought.
        ({**BUY_ONLY, "hold": 0.125}, -0.5),
        # Every name in equal amounts, left alone for a month.
        ({**BUY_ONLY, "hold": 1.0, "rebalance_every": 21}, -0.5 / 8),
    ],
)
def test_every_book_loses_what_its_halted_stock_lost(bars, rules, expected):
    names = list("ABCDEFGH")
    close = pd.DataFrame(100.0, index=pd.bdate_range("2021-03-01", periods=14), columns=names)
    days = close.index
    close.loc[days[5] : days[5 + bars - 1], "A"] = NAN
    close.loc[days[5 + bars] :, "A"] = 50.0  # half of it is gone when it trades again
    scores = pd.DataFrame({name: -float(i) for i, name in enumerate(names)}, index=days)

    _, daily = score_with_daily_returns(scores, close, days[0], cost_bps=0, rules=rules)

    assert growth(daily) - 1.0 == pytest.approx(expected)
    # Booked in one piece, by the scores dated day 3: held from close 4, the
    # last bar before the hole, and marked on day 5, the first day without one.
    assert daily["gross"].iloc[3] == pytest.approx(expected)


# --- asking for a position during a hole -------------------------------------------------
def test_a_position_asked_for_during_a_hole_is_opened_at_the_price_the_stock_comes_back_at():
    close = table({"A": [100, 100, NAN, 150, 150, 165, 165]})
    weights = table({"A": [0, 1, 1, 1, 1, 1, 1]})

    result, daily = score_with_daily_returns(
        weights, close, close.index[0], mode="weights", cost_bps=0
    )

    # Day 1 asks for A at close 2, which has no bar. Nobody could buy at 100
    # that day: the order is filled at 150 on day 3, and the +50% is not earned.
    # Day 2 has no price on the signal day, so the position is closed again.
    # Day 3 buys at close 4 (150) and is marked at close 5 (165): +10%.
    assert daily["gross"].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.1, 0.0])
    assert daily["traded"].tolist() == pytest.approx([0.0, 1.0, 1.0, 1.0, 0.0])
    assert growth(daily) == pytest.approx(1.1)
    assert result["max_drawdown"] == 0.0


# --- holes that do not close -------------------------------------------------------------
def test_a_hole_that_runs_to_the_end_of_the_prices_is_marked_at_the_last_price():
    close = table({"A": [100, 100, 110, NAN, NAN, NAN], "B": [10.0] * 6})
    weights = table({"A": [1.0] * 6, "B": [0.0] * 6})

    _, daily = score_with_daily_returns(weights, close, close.index[0], mode="weights", cost_bps=0)

    # Day 0 earns close 1 to close 2: +10%. After that there is no later price
    # to wait for, so A stays at 110, as a stock that has stopped trading does.
    assert daily["gross"].tolist() == pytest.approx([0.1, 0.0, 0.0, 0.0])


def test_a_stock_that_comes_back_after_a_quarter_is_not_the_position_that_was_held():
    for hole, back in ((MAX_HALT_DAYS, True), (MAX_HALT_DAYS + 1, False)):
        close = table({"A": [10.0] * 5 + [np.nan] * hole + [30.0] * 5, "B": [5.0] * (hole + 10)})
        filled = fill_prices(close)
        assert (filled["A"].iloc[5 : 5 + hole] == (30.0 if back else 10.0)).all(), hole
        # On days with a bar it is that day's price, whatever lies between.
        assert (filled["A"].iloc[:5] == 10.0).all() and (filled["A"].iloc[5 + hole :] == 30.0).all()
        assert (filled["B"] == 5.0).all()


def test_a_hole_still_open_when_the_window_ends_is_treated_like_the_end_of_the_prices():
    close = table({"A": [100, 100, 100, NAN, NAN, 50, 50, 50]})
    weights = table({"A": [1.0] * 8})
    days = close.index

    def score(prices, end):
        return score_with_daily_returns(weights, prices, days[0], end, mode="weights", cost_bps=0)

    # Scored up to day 1, the last position is marked on day 3. The stock comes
    # back on day 5, which is after the window: its price there must not show.
    result, daily = score(close, days[1])
    assert daily["gross"].tolist() == [0.0, 0.0]
    for after in ([500, 500, 500], [NAN, NAN, 1], [NAN, NAN, NAN]):
        other = close.copy()
        other.iloc[5:, 0] = after
        again, again_daily = score(other, days[1])
        pd.testing.assert_frame_equal(again_daily, daily, check_exact=True)
        np.testing.assert_equal(again, result)

    # Scored up to day 3, the position dated day 1 is marked on day 3 at the
    # price of day 5, the day the last position of that window is marked on.
    _, longer = score(close, days[3])
    assert longer["gross"].tolist() == pytest.approx([0.0, -0.5, 0.0, 0.0])


# --- a random panel with holes of every kind ---------------------------------------------
def panel(seed: int, n_days: int = 60, n_names: int = 8):
    """Prices with holes, scores without ties, and weights that use no leverage."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-03-01", periods=n_days)
    names = [f"T{i}" for i in range(n_names)]
    close = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, size=(n_days, n_names)), axis=0))
    close[30:33, 0] = NAN  # three bars, and the stock is a third lower after them
    close[33:, 0] *= 0.67
    close[31, 2] = NAN  # one bar in another stock, while the first hole is open
    close[36:38, 3] = NAN
    close[38:, 3] *= 1.4
    close[41:47, 5] = NAN  # open on day 42, where a window ending on day 40 is marked last
    close[47:, 5] *= 0.5
    close[:28, 6] = NAN  # listed late
    close[50:, 7] = NAN  # stops trading
    scores = rng.normal(size=(n_days, n_names))
    weights = rng.uniform(-0.3, 1.0, size=(n_days, n_names))
    weights /= np.abs(weights).sum(axis=1, keepdims=True)
    return tuple(pd.DataFrame(v, index=days, columns=names) for v in (close, scores, weights))


def run(book: str, close, scores, weights, start, end=None, cost_bps=0.0):
    if book == "weights":
        return score_with_daily_returns(
            weights, close, start, end, mode="weights", cost_bps=cost_bps
        )
    return score_with_daily_returns(scores, close, start, end, cost_bps=cost_bps, rules=BOOKS[book])


@pytest.mark.parametrize("book", [*BOOKS, "calm stocks get more"])
def test_no_price_after_the_last_mark_day_changes_a_result(book):
    close, scores, weights = panel(seed=3)
    days = close.index
    start, end = days[25], days[40]  # the last scored date is day 40, marked on day 42
    rules = {**BOOKS, "calm stocks get more": {**BUY_ONLY, "hold": 0.5, "risk": "inverse_vol"}}
    periods = [(days[25], days[32]), (days[33], days[40])]

    def score(prices):
        return score_with_daily_returns(
            weights if book == "weights" else scores,
            prices,
            start,
            end,
            mode="weights" if book == "weights" else "long_short",
            cost_bps=10,
            rules=rules[book],
            periods=periods,
        )

    result, daily = score(close)

    rng = np.random.default_rng(9)
    later = close.copy()
    rows = later.index > days[42]
    later.loc[rows] *= rng.uniform(0.2, 3.0, size=later.loc[rows].shape)
    later.loc[days[43] : days[48], "T5"] = 77.0  # the open hole closes at once
    later.loc[days[43] : days[45], "T1"] = NAN  # and another one opens
    again, again_daily = score(later)
    pd.testing.assert_frame_equal(again_daily, daily, check_exact=True)
    np.testing.assert_equal(again, result)
    # So does cutting the prices off right there.
    cut, cut_daily = score(close.loc[: days[42]])
    pd.testing.assert_frame_equal(cut_daily, daily, check_exact=True)
    np.testing.assert_equal(cut, result)

    # The check can tell: the close of day 42 itself is used.
    moved = close.copy()
    moved.loc[days[42]] *= rng.uniform(0.5, 1.5, size=close.shape[1])
    assert not score(moved)[1]["gross"].equals(daily["gross"])


def test_prices_without_holes_are_scored_as_they_always_were():
    close, scores, weights = panel(seed=4)
    # Fill the holes inside a stock's life; it may still start late and stop early.
    listed = close.ffill().notna() & close.bfill().notna()
    close = close.interpolate().where(listed)
    days = close.index

    # The fill price is then the last known price, to the last bit, on every day.
    last_known = close.ffill()
    pd.testing.assert_frame_equal(fill_prices(close), last_known, check_exact=True)

    # And a book earns what it earned under the rule that marked a position
    # at the last known price, worked out here from that rule alone.
    held = (last_known.shift(-2) / last_known.shift(-1) - 1.0).fillna(0.0)
    rows = slice(days[25], days[-3])
    result, daily = run("weights", close, scores, weights, days[25])
    expected = (weights.where(close.notna(), 0.0) * held).sum(axis=1).loc[rows]
    assert daily["gross"].tolist() == expected.tolist()
    _, daily = run("long-short", close, scores, weights, days[25])
    expected = (long_short_weights(scores.where(close.notna())) * held).sum(axis=1).loc[rows]
    assert daily["gross"].tolist() == expected.tolist()
    # A stock that has stopped trading is still reported, as it was, and once.
    assert sum("no price bar" in w for w in result["warnings"]) == 1


# --- against an account that holds shares and cash ---------------------------------------
def real(price: float) -> bool:
    return price == price and price > 0


def account(prices: list[list[float]], policy, first: int, last: int):
    """A brokerage account in plain loops: (daily returns, dollars traded, final worth).

    An order for the close of day d in a stock with no bar on d waits, and is
    filled at the stock's first real close after d. A later order for the same
    stock replaces one that is still waiting. Orders are sized with the
    account valued at the prices they will be filled at. Nothing after the
    day the last scored date is marked on is looked at: where no real close
    is left up to that day, the last known price stands in.

    The final worth is counted from the shares really held and the cash
    really paid, each stock at its last traded price.
    """
    n_days, n = len(prices), len(prices[0])
    scored = [t for t in range(first, last + 1) if t + 2 < n_days]
    horizon = scored[-1] + 2

    def last_price(day: int, i: int) -> float:
        return next((prices[k][i] for k in range(day, -1, -1) if real(prices[k][i])), NAN)

    def fill(day: int, i: int) -> float:
        ahead = (prices[k][i] for k in range(day, horizon + 1) if real(prices[k][i]))
        return next(ahead, last_price(day, i))

    def worth(day: int, price) -> float:
        return cash + sum(shares[i] * price(day, i) for i in range(n) if shares[i] != 0.0)

    cash, shares = 1.0, [0.0] * n  # what the account really holds
    ordered = [0.0] * n  # the shares it holds once every waiting order is filled
    returns, traded = [], []
    for k, t in enumerate(scored):
        day = t + 1  # the day of the trade
        value = worth(day, fill)
        book = [ordered[i] * fill(day, i) / value if ordered[i] else 0.0 for i in range(n)]
        target = policy(k, t, book, [real(prices[t][i]) for i in range(n)])
        traded.append(sum(abs(target[i] - book[i]) for i in range(n)))
        for i in range(n):
            ordered[i] = target[i] * value / fill(day, i) if target[i] else 0.0
            if real(prices[day][i]) and ordered[i] != shares[i]:
                cash -= (ordered[i] - shares[i]) * prices[day][i]
                shares[i] = ordered[i]
        returns.append(worth(day + 1, fill) / value - 1.0)
    return returns, traded, worth(horizon, last_price)


def weights_as_given(weights):
    def policy(k, t, book, has_price):
        return [weights[t][i] if has_price[i] else 0.0 for i in range(len(book))]

    return policy


def worst_first(scores_t, has_price) -> list[int]:
    return sorted((i for i in range(len(scores_t)) if has_price[i]), key=lambda i: scores_t[i])


def by_rank(scores):
    def policy(k, t, book, has_price):
        names = worst_first(scores[t], has_price)
        out = [0.0] * len(book)
        middle = (len(names) + 1) / 2
        total = sum(abs(place + 1 - middle) for place in range(len(names)))
        for place, i in enumerate(names):
            out[i] = (place + 1 - middle) / total
        return out

    return policy


def buy_the_top(scores, hold: float, every: int = 1):
    """Buy-only, the top ``hold`` share in equal amounts, a look every ``every`` days.

    Between two looks the shares are left alone, except that a stock without
    a score is sold and its money waits in cash.
    """
    looked = []

    def policy(k, t, book, has_price):
        names = worst_first(scores[t], has_price)
        book = [book[i] if i in names else 0.0 for i in range(len(book))]
        if looked and k - looked[-1] < every and any(book):
            return book
        looked.append(k)
        # hold * n places, to the nearer whole number, a half going down.
        places = max(1, math.ceil(hold * len(names) - 0.5 - 1e-9))
        top = names[-places:]
        return [1.0 / len(top) if i in top else 0.0 for i in range(len(book))]

    return policy


@pytest.mark.parametrize("last", [None, 40])
@pytest.mark.parametrize("book", list(BOOKS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_book_matches_an_account_whose_orders_wait_for_the_next_bar(seed, book, last):
    close, scores, weights = panel(seed)
    days = close.index
    policy = {
        "weights": weights_as_given(weights.to_numpy().tolist()),
        "long-short": by_rank(scores.to_numpy().tolist()),
        "top quarter": buy_the_top(scores.to_numpy().tolist(), 0.25),
        "top half, every 3 days": buy_the_top(scores.to_numpy().tolist(), 0.5, every=3),
        "every name, every 5 days": buy_the_top(scores.to_numpy().tolist(), 1.0, every=5),
    }[book]
    first = 25
    returns, traded, final = account(
        close.to_numpy().tolist(), policy, first, len(days) - 1 if last is None else last
    )

    _, daily = run(book, close, scores, weights, days[first], None if last is None else days[last])

    # Day by day the engine books what the account is worth at the prices its
    # orders are filled at, and trades what the account trades.
    assert daily["gross"].tolist() == pytest.approx(returns, abs=1e-12)
    assert daily["traded"].tolist() == pytest.approx(traded, abs=1e-12)
    # Over the whole window that is what the shares and the cash come to.
    assert growth(daily) == pytest.approx(final, abs=1e-12)


def test_the_old_rule_would_not_match_the_account():
    """The account check has teeth: marking at the last known price fails it."""
    close, _, weights = panel(seed=0)
    days = close.index
    _, _, final = account(
        close.to_numpy().tolist(), weights_as_given(weights.to_numpy().tolist()), 25, len(days) - 1
    )
    last_known = close.ffill()
    held = (last_known.shift(-2) / last_known.shift(-1) - 1.0).fillna(0.0)
    old = (weights.where(close.notna(), 0.0) * held).sum(axis=1).loc[days[25] : days[-3]]
    assert abs(float((1.0 + old).prod()) - final) > 1e-3
    result = score_predictions(weights, close, days[25], mode="weights", cost_bps=0)
    assert (1.0 + result["cagr_gross"]) ** (result["n_days"] / 252) == pytest.approx(final)

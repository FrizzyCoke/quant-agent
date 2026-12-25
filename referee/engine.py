"""The scoring rules, as pure functions of (predictions, close prices).

Nothing here reads files or knows about splits; ``referee.evaluate`` does that
and then calls ``score_predictions``. Keeping the arithmetic separate makes it
possible to check it by hand on tiny price tables (see tests/test_engine.py).

Timeline for a prediction dated ``t`` (with ``EXECUTION_LAG = 1``):

    close of t      last information the prediction may use
    close of t+1    the trade happens here
    close of t+2    the position is marked here

So a prediction dated ``t`` earns the close-to-close return of day ``t+2``.
The one-day wait is deliberate. Trading at the very close a signal was computed
from is not possible in practice, and it lets one-day reversal noise in closing
prices look like profit.

A day without a bar inside a stock's life (a trading halt) is a day on which
nothing can be bought or sold. An order for such a day is filled at the next
real close, and the position is marked there too (see ``fill_prices``).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from referee.portfolio import build_book, check_rules, trailing_volatility

# --- locked settings ---------------------------------------------------------
EXECUTION_LAG = 1  # trading days between the signal's close and the trade's close
TRADING_DAYS_PER_YEAR = 252
DEFAULT_COST_BPS = 10.0  # cost per dollar traded, in basis points (1 bp = 0.01%)
# How a result says its costs were charged: one rate for every trade, or a
# rate for each stock and day (see referee/costs.py).
FLAT_COSTS, PER_STOCK_COSTS = "flat", "per_stock"
MODES = ("long_short", "weights")
MAX_GROSS = 1.0  # no leverage: sum of |weights| may not exceed this
MIN_IC_NAMES = 5  # a day needs this many scored tickers to get an IC
# Columns of the daily returns: before costs, after costs, and the dollars
# traded per dollar of capital that day.
DAILY_COLUMNS = ("gross", "net", "traded")

# Look-ahead tripwires. A real daily cross-sectional rank IC is around 0.02 to
# 0.05 and a real multi-year Sharpe above 4 before costs is unheard of on a
# universe like this, while a leak overshoots both by a wide margin. The t-stat
# condition keeps short or tiny samples from tripping the wire by luck.
IC_LIMIT = 0.10
SHARPE_LIMIT = 4.0
SIGNIFICANCE_TSTAT = 3.0


# --- input handling ----------------------------------------------------------
def _as_dates(values) -> pd.DatetimeIndex:
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(values))
    except (ValueError, TypeError) as error:
        raise ValueError(f"prediction dates could not be parsed: {error}") from error
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    if dates.isna().any():
        raise ValueError("prediction dates contain missing values")
    return dates.normalize().as_unit("ns")


def _as_floats(values: pd.Series) -> np.ndarray:
    try:
        return values.to_numpy(dtype="float64", na_value=np.nan)
    except (ValueError, TypeError) as error:
        raise ValueError(f"predictions must be numeric: {error}") from error


def to_wide(predictions) -> pd.DataFrame:
    """Turn predictions into a float table: one row per date, one column per ticker.

    Accepted shapes:

    - a Series, or a DataFrame with exactly one column, indexed by
      (date, ticker). If the index levels are not named ``date`` and
      ``ticker``, the first level is taken as the date.
    - a wide DataFrame: dates as the index, tickers as the columns.

    NaN means "no opinion" and is allowed. Infinite values, non-numeric values
    and duplicate entries are rejected.
    """
    if isinstance(predictions, pd.DataFrame) and not isinstance(predictions.index, pd.MultiIndex):
        dates = _as_dates(predictions.index)
        if dates.has_duplicates or predictions.columns.has_duplicates:
            raise ValueError("predictions contain duplicate dates or duplicate tickers")
        wide = pd.DataFrame(
            {ticker: _as_floats(column) for ticker, column in predictions.items()}, index=dates
        )
    else:
        if isinstance(predictions, pd.DataFrame):
            if predictions.shape[1] != 1:
                raise ValueError(
                    "a (date, ticker)-indexed DataFrame must have exactly one column, "
                    f"got {predictions.shape[1]}"
                )
            predictions = predictions.iloc[:, 0]
        if not isinstance(predictions, pd.Series):
            raise TypeError(
                "predictions must be a pandas Series or DataFrame, "
                f"got {type(predictions).__name__}"
            )
        index = predictions.index
        if not isinstance(index, pd.MultiIndex) or index.nlevels != 2:
            raise ValueError("predictions must be indexed by (date, ticker)")
        names = list(index.names)
        date_level, ticker_level = (
            (names.index("date"), names.index("ticker"))
            if set(names) == {"date", "ticker"}
            else (0, 1)
        )
        long_index = pd.MultiIndex.from_arrays(
            [_as_dates(index.get_level_values(date_level)), index.get_level_values(ticker_level)],
            names=["date", "ticker"],
        )
        if long_index.has_duplicates:
            raise ValueError("predictions contain more than one value for the same (date, ticker)")
        wide = pd.Series(_as_floats(predictions), index=long_index).unstack("ticker")

    if np.isinf(wide.to_numpy()).any():
        raise ValueError("predictions contain infinite values")
    wide.index.name, wide.columns.name = "date", "ticker"
    return wide.sort_index()


# --- building blocks ---------------------------------------------------------
def long_short_weights(scores: pd.DataFrame) -> pd.DataFrame:
    """Rank-weighted, dollar-neutral weights from scores, one row per day.

    Each day the scored tickers are ranked, the ranks are centred on zero and
    scaled so the absolute weights sum to 1 (0.5 long, 0.5 short). Using ranks
    means only the ordering of the scores matters, not their scale or outliers.
    Tickers without a score get weight 0. A day on which every score is equal
    (or fewer than two tickers are scored) is flat.
    """
    ranks = scores.rank(axis=1)
    centred = ranks.sub(ranks.mean(axis=1), axis=0)
    gross = centred.abs().sum(axis=1)
    return centred.div(gross.where(gross > 0), axis=0).fillna(0.0)


def daily_rank_ic(scores: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """The rank IC of each day that has one, indexed by date.

    The rank IC of a day is the Spearman correlation, across tickers, between
    that day's scores and the returns they are paired with. Days with fewer
    than ``MIN_IC_NAMES`` paired tickers, or with all-equal scores or returns,
    have no IC and are left out.
    """
    both = scores.notna() & returns.notna()
    a = scores.where(both).rank(axis=1)
    b = returns.where(both).rank(axis=1)
    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    covariance = (a * b).sum(axis=1)
    scale = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return (covariance / scale.where(scale > 0)).where(both.sum(axis=1) >= MIN_IC_NAMES).dropna()


def _ic_summary(daily: pd.Series) -> tuple[float, float, int]:
    """Mean of the daily rank ICs, its t-statistic, and the number of days."""
    n = len(daily)
    if n == 0:
        return math.nan, math.nan, 0
    mean = float(daily.mean())
    if n < 2:
        return mean, math.nan, n
    std = float(daily.std(ddof=1))
    if std > 1e-12:
        tstat = mean / (std / math.sqrt(n))
    else:  # the same IC every single day
        tstat = math.copysign(math.inf, mean) if mean != 0 else math.nan
    return mean, tstat, n


def rank_ic(scores: pd.DataFrame, returns: pd.DataFrame) -> tuple[float, float, int]:
    """Mean daily rank IC, its t-statistic, and the number of days it is based on.

    See ``daily_rank_ic`` for what the rank IC of a day is and which days
    have none.
    """
    return _ic_summary(daily_rank_ic(scores, returns))


def performance(returns: pd.Series) -> dict:
    """Sharpe, CAGR, max drawdown and volatility of a series of daily returns.

    - Sharpe: mean / standard deviation of daily returns, times sqrt(252).
      The risk-free rate is taken as zero.
    - CAGR: the compounded growth, annualised with 252 trading days per year.
    - Max drawdown: the worst peak-to-trough fall of the compounded equity
      curve, which starts at 1. Reported as a negative number (-0.25 = -25%).
    """
    values = returns.to_numpy(dtype="float64")
    n = len(values)
    growth = 1.0 + values
    if (growth <= 0).any():  # lost everything at some point
        cagr, max_drawdown = -1.0, -1.0
    else:
        curve = np.concatenate([[1.0], np.cumprod(growth)])
        cagr = float(curve[-1] ** (TRADING_DAYS_PER_YEAR / n) - 1.0)
        max_drawdown = float((curve / np.maximum.accumulate(curve) - 1.0).min())
    std = float(np.std(values, ddof=1)) if n > 1 else math.nan
    annualise = math.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = float(np.mean(values)) / std * annualise if std > 1e-12 else math.nan
    return {
        "sharpe": sharpe,
        "cagr": cagr,
        "max_drawdown": max_drawdown,
        "annual_vol": std * annualise,
    }


def _implausible_ic(ic: float, tstat: float) -> bool:
    return abs(ic) > IC_LIMIT and abs(tstat) > SIGNIFICANCE_TSTAT


# --- results by period ---------------------------------------------------------
# What is reported for each period of a window, next to the result of the whole.
PERIOD_KEYS = (
    "start", "end", "n_days", "sharpe", "sharpe_gross", "ic", "cagr", "max_drawdown", "turnover",
)  # fmt: skip


def period_results(daily: pd.DataFrame, daily_ic: pd.Series, periods) -> list[dict]:
    """The same backtest, cut into periods: one dict of ``PERIOD_KEYS`` per period.

    ``daily`` is the table of daily returns of the whole window and
    ``daily_ic`` the rank IC of each of its days; ``periods`` are inclusive
    (start, end) pairs, ``end=None`` meaning "to the last day". A row belongs
    to the period its prediction is dated in. Nothing is scored again: the
    book is one book, carried from one period into the next, so a period's
    costs are the trades made in it and none is charged for entering at its
    start. A period with fewer than two scored days is left out.

    The Sharpe ratio of the whole is not the average of the periods': a
    strategy that earns in one period and loses in another has a mean near
    zero over the whole and a large spread.
    """
    out = []
    for start, end in periods:
        inside = daily.index >= pd.Timestamp(start)
        if end is not None:
            inside &= daily.index <= pd.Timestamp(end)
        part = daily[inside]
        if len(part) < 2:
            continue
        net, gross = performance(part["net"]), performance(part["gross"])
        ic, _, _ = _ic_summary(daily_ic[daily_ic.index.isin(part.index)])
        out.append(
            {
                "start": part.index[0].date().isoformat(),
                "end": part.index[-1].date().isoformat(),
                "n_days": len(part),
                "sharpe": net["sharpe"],
                "sharpe_gross": gross["sharpe"],
                "ic": ic,
                "cagr": net["cagr"],
                "max_drawdown": net["max_drawdown"],
                "turnover": float(part["traded"].mean() * TRADING_DAYS_PER_YEAR),
            }
        )
    return out


# --- prices on days without a bar ------------------------------------------------
# The longest run of missing bars, in trading days, that counts as a halt the
# stock came back from: about a quarter. A longer one is a stock that left the
# exchange (and came back years later, or a ticker used again by another
# company). Nobody's order waited for that, and the whole move of those years
# would otherwise be booked as one day's return.
MAX_HALT_DAYS = 63


def fill_prices(close: pd.DataFrame) -> pd.DataFrame:
    """The price an order for the close of each day is filled at, date x ticker.

    ``close`` holds real closes, NaN where a ticker has no bar, and ends on
    the last day whose close may be used. On a day with a bar the fill is
    that day's close. On a day without one the stock does not trade, so the
    order waits and is filled at the next real close, as an order placed
    during a trading halt is. Positions are marked at the same prices, with
    two consequences:

    - Whoever holds the stock going into the hole gets out at the price it
      comes back at. The whole move across the hole is theirs, booked on the
      first day without a bar.
    - A position asked for during the hole is opened at the price the stock
      comes back at. It earns nothing until then and nothing of the move
      across the hole, which nobody could have traded.

    Where ``close`` has no later real price (the stock has stopped trading,
    or the hole is still open on the last day) the last known price stands
    in, so the position earns zero from then on. The same goes for a hole of
    more than ``MAX_HALT_DAYS`` days. Before a ticker's first price there is
    none.
    """
    last_known = close.ffill()
    has_bar = close.notna().to_numpy()
    if has_bar.all():
        return last_known
    # For every cell the row of the last bar at or before it and of the next
    # one at or after it. Their distance is the length of the hole.
    n_days = len(close)
    row = np.arange(n_days, dtype=np.int32)[:, None]
    before = np.maximum.accumulate(np.where(has_bar, row, -1), axis=0)
    after = np.minimum.accumulate(np.where(has_bar, row, n_days)[::-1], axis=0)[::-1]
    came_back = (before >= 0) & (after < n_days) & (after - before - 1 <= MAX_HALT_DAYS)
    return close.bfill().where(came_back, last_known)


# --- the scoring function ------------------------------------------------------
def score_predictions(
    predictions: pd.DataFrame,
    close: pd.DataFrame,
    start,
    end=None,
    *,
    mode: str = "long_short",
    cost_bps: float | pd.DataFrame = DEFAULT_COST_BPS,
    tradable: pd.DataFrame | None = None,
    periods=None,
    rules: dict | None = None,
) -> dict:
    """Score wide predictions against a wide table of close prices: the metrics only.

    See ``score_with_daily_returns``, which this calls, for the rules.
    """
    result, _ = score_with_daily_returns(
        predictions,
        close,
        start,
        end,
        mode=mode,
        cost_bps=cost_bps,
        tradable=tradable,
        periods=periods,
        rules=rules,
    )
    return result


def score_with_daily_returns(
    predictions: pd.DataFrame,
    close: pd.DataFrame,
    start,
    end=None,
    *,
    mode: str = "long_short",
    cost_bps: float | pd.DataFrame = DEFAULT_COST_BPS,
    tradable: pd.DataFrame | None = None,
    periods=None,
    rules: dict | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Score wide predictions against a wide table of close prices.

    ``predictions`` and ``close`` are both date x ticker tables. Predictions
    dated in [start, end] (inclusive; ``end=None`` means "to the end of the
    prices") are scored; everything else in ``predictions`` is ignored.

    How the portfolio is built from the predictions depends on ``mode``:

    - ``"long_short"``: predictions are scores (higher = more attractive) and
      become a dollar-neutral rank-weighted portfolio, see ``long_short_weights``.
      With ``rules`` the scores become the book those trade rules describe
      instead (``referee.portfolio``): only part of the ranking, bought only
      or bought and sold short, traded less often. The result then has a key
      ``book`` with the average number of names held and how much of the
      capital was invested, and a key ``rules`` with the rules in full.
    - ``"weights"``: predictions are portfolio weights, used as given. Negative
      weights are shorts. The absolute weights may sum to at most 1 per day.

    ``tradable`` is for a stock list that changes over time: a date x ticker
    table that is True where the ticker may be held on a prediction of that
    date. A prediction for a ticker that is not tradable on its date is
    ignored, as if it had not been made, so the ticker gets no weight and a
    position in it is closed. ``None`` means every ticker is tradable on
    every day it has a price. A stock that stops trading while it is held is
    marked at its last price from then on.

    A ticker needs a price on the day of its prediction to be held. On a day
    without a bar inside its life it cannot be traded: the order is filled
    at the next real close and the position is marked there (see
    ``fill_prices``). No price after the day the last scored prediction is
    marked on is used, so a result never depends on what happened after its
    window; a hole that is still open on that day is treated like the end of
    the prices.

    ``periods``, a list of inclusive (start, end) pairs, adds the key
    ``periods`` to the result: the result of each period on its own, cut out
    of the one backtest (see ``period_results``).

    The portfolio is rebalanced to its target every day, unless ``rules`` say
    otherwise. A day in the window with no predictions is a day in cash. Costs
    are ``cost_bps`` per dollar traded, where the traded amount is the distance
    between the target weights and the weights the previous day's portfolio
    drifted to.

    ``cost_bps`` is one rate for every trade, or a date x ticker table with a
    rate for each stock and day (``referee.costs.cost_table`` makes one). With
    a table, the trade in a ticker for a prediction dated t pays the rate of
    (t, ticker); a trade the table has no rate for pays the highest rate in
    the table, and a warning says how many did. The result's ``cost_bps`` is
    then the average rate paid over the window (dollars of cost per dollar
    traded), and ``cost_model`` says which of the two it was.

    Returns the dict of metrics and the daily returns they were computed
    from: one row per scored day with the columns ``DAILY_COLUMNS``. A row is
    indexed by the date of the prediction; the return in it is earned
    ``EXECUTION_LAG + 1`` trading days later. Two strategies scored on the
    same prices and window get the same rows, which is what lets
    ``referee.significance`` compare them day by day.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if rules is not None:
        if mode != "long_short":
            raise ValueError("trade rules turn scores into weights; mode 'weights' takes none")
        rules = check_rules(rules)
    per_stock = isinstance(cost_bps, pd.DataFrame)
    if per_stock:
        if not cost_bps.index.is_unique or not cost_bps.columns.is_unique:
            raise ValueError("the cost_bps table has duplicate dates or tickers")
        rates = cost_bps.to_numpy(dtype="float64", na_value=np.nan)
        if cost_bps.empty or not np.isfinite(rates).any():
            raise ValueError("the cost_bps table holds no rate")
        if (np.isinf(rates) | (rates < 0)).any():
            raise ValueError("the cost_bps table must hold non-negative numbers")
    else:
        cost_bps = float(cost_bps)
        if not (math.isfinite(cost_bps) and cost_bps >= 0):
            raise ValueError(f"cost_bps must be a non-negative number, got {cost_bps}")
    if not close.index.is_unique or not close.columns.is_unique:
        raise ValueError("close prices have duplicate dates or tickers")

    unknown = sorted(set(predictions.columns) - set(close.columns))
    if unknown:
        raise ValueError(f"predictions contain tickers that are not in the price data: {unknown}")

    close = close.sort_index()
    close.index = pd.DatetimeIndex(close.index).as_unit("ns")
    calendar = close.index
    warnings: list[str] = []

    # A price that is zero, negative or infinite is a data error; treat it as missing.
    usable = np.isfinite(close) & (close > 0)
    n_bad = int((close.notna() & ~usable).to_numpy().sum())
    if n_bad:
        warnings.append(
            f"{n_bad} non-positive or infinite prices in the data were treated as missing"
        )
        close = close.where(usable)
    # The last known price of each day: what was known at its close. The
    # volatility of the trade rules and the look-ahead tripwire below use it.
    marks = close.ffill()
    start = pd.Timestamp(start)
    end = calendar[-1] if end is None else pd.Timestamp(end)

    has_outcome = np.arange(len(calendar)) + EXECUTION_LAG + 1 < len(calendar)
    in_window = (calendar >= start) & (calendar <= end)
    dates = calendar[in_window & has_outcome]
    if len(dates) < 2:
        raise ValueError(
            f"fewer than 2 scoreable trading days between {start.date()} and {end.date()}"
        )

    # A prediction dated t opens at the close of t+lag and is marked one day
    # later. On a day without a bar the order is filled at the next real
    # close, so the move across a hole is earned by whoever held the stock
    # going in, and nothing is bought or sold at a price nobody could trade
    # at. The search for that next close stops at the mark day of the last
    # scored date: whoever reads the result must not learn from it what
    # happened after the window.
    last_used = int(np.flatnonzero(in_window & has_outcome)[-1]) + EXECUTION_LAG + 1
    fills = fill_prices(close.iloc[: last_used + 1])
    holding_return = fills.shift(-(EXECUTION_LAG + 1)) / fills.shift(-EXECUTION_LAG) - 1.0

    inside = predictions.index[(predictions.index >= start) & (predictions.index <= end)]
    off_calendar = inside.difference(calendar)
    if len(off_calendar):
        warnings.append(
            f"{len(off_calendar)} prediction dates are not trading days and were ignored "
            f"(first: {off_calendar[0].date()})"
        )

    # Scores only count for tickers that have a price on the signal day.
    scores = predictions.reindex(index=dates, columns=close.columns)
    scores = scores.where(close.loc[dates].notna())
    if tradable is not None:
        allowed = tradable.reindex(index=dates, columns=close.columns, fill_value=False)
        allowed = allowed.fillna(False).astype(bool)
        n_outside = int((scores.notna() & ~allowed).to_numpy().sum())
        if n_outside:
            warnings.append(
                f"{n_outside} predictions were for tickers outside the tradable universe on "
                "their date and were ignored"
            )
        scores = scores.where(allowed)
    has_prediction = scores.notna().any(axis=1)
    if not has_prediction.any():
        raise ValueError(
            f"no usable predictions between {dates[0].date()} and {dates[-1].date()}; "
            "check the dates and tickers of your predictions"
        )
    coverage = float(has_prediction.mean())
    if coverage < 1.0:
        warnings.append(
            f"{int((~has_prediction).sum())} of {len(dates)} trading days in the window have "
            "no predictions; the portfolio is in cash on those days"
        )

    # What each position earns, and where the day of its trade or of its mark
    # had no bar, so that a price of another day stood in.
    bar_missing = (
        close.shift(-EXECUTION_LAG).isna() | close.shift(-(EXECUTION_LAG + 1)).isna()
    ).loc[dates]
    outcome = holding_return.loc[dates].fillna(0.0)

    # Target weights.
    book = None
    if mode == "long_short" and rules is None:
        weights = long_short_weights(scores)
    elif mode == "long_short":
        # The rules may weigh by how much a stock has moved lately: its
        # volatility up to the close its score is dated on.
        volatility = (
            trailing_volatility(marks).loc[dates] if rules["risk"] == "inverse_vol" else None
        )
        weights, book = build_book(scores, outcome, rules, volatility)
    else:
        weights = scores.fillna(0.0)
        gross = weights.abs().sum(axis=1)
        too_big = gross > MAX_GROSS + 1e-6
        if too_big.any():
            worst = gross.idxmax()
            raise ValueError(
                f"absolute weights sum to more than {MAX_GROSS:g} on {int(too_big.sum())} days "
                f"(largest: {gross.max():.4f} on {worst.date()}); leverage is not allowed"
            )

    # Daily returns before costs.
    n_stale = int(((weights != 0) & bar_missing).to_numpy().sum())
    if n_stale:
        warnings.append(
            f"{n_stale} ticker-days had no price bar on the day of the trade or of the mark; "
            "they were priced at the next real close, or at the last known price where the "
            f"scored window has none within {MAX_HALT_DAYS} days without a bar"
        )
    gross_return = (weights * outcome).sum(axis=1)

    # Costs. After a day's returns the weights have drifted; the trade is the
    # move from the drifted weights to the next target. The first day's trade
    # is the entry from cash.
    growth = 1.0 + gross_return
    drifted = (weights * (1.0 + outcome)).div(growth.where(growth > 0), axis=0).fillna(0.0)
    before_trade = drifted.shift(1, fill_value=0.0)
    trades = (weights - before_trade).abs()
    traded = trades.sum(axis=1)
    if per_stock:
        rate = cost_bps.set_axis(pd.DatetimeIndex(cost_bps.index).as_unit("ns"), axis=0)
        rate = rate.reindex(index=dates, columns=close.columns).astype("float64")
        # (Above rounding error: a position that is only held can differ in the last digit.)
        unpriced = int(((trades > 1e-12) & rate.isna()).to_numpy().sum())
        if unpriced:
            warnings.append(
                f"{unpriced} trades had no rate in the cost table and paid its highest rate"
            )
        rate = rate.fillna(float(np.nanmax(rates)))
        cost = (trades * rate).sum(axis=1) / 1e4
        total_traded = float(traded.sum())
        # The average rate paid: what a flat rate would have had to be to cost the same.
        cost_paid_bps = float(cost.sum()) / total_traded * 1e4 if total_traded > 0 else math.nan
    else:
        cost = traded * (cost_bps / 1e4)
        cost_paid_bps = cost_bps
    net_return = gross_return - cost

    net = performance(net_return)
    gross_perf = performance(gross_return)
    daily_ic = daily_rank_ic(scores, holding_return.loc[dates])
    ic, ic_tstat, _ = _ic_summary(daily_ic)

    # Look-ahead tripwires.
    flags: list[str] = []
    if _implausible_ic(ic, ic_tstat):
        flags.append(
            f"IC of {ic:.3f} against the return the positions earn is implausibly high "
            f"(limit {IC_LIMIT}); the predictions almost certainly use future prices"
        )
    for k in range(1, EXECUTION_LAG + 1):
        # Returns of the days between the signal and the trade: not earned, but
        # also not knowable at the close of t.
        between = (marks.shift(-k) / marks.shift(-(k - 1)) - 1.0).loc[dates]
        between_ic, between_tstat, _ = rank_ic(scores, between)
        if _implausible_ic(between_ic, between_tstat):
            flags.append(
                f"predictions dated t have an IC of {between_ic:.3f} with the return of day "
                f"t+{k}, which is not known at the close of t; the predictions almost "
                "certainly use future prices"
            )
    years = len(dates) / TRADING_DAYS_PER_YEAR
    sharpe_gross = gross_perf["sharpe"]
    if sharpe_gross > SHARPE_LIMIT and sharpe_gross * math.sqrt(years) > SIGNIFICANCE_TSTAT:
        flags.append(
            f"Sharpe of {sharpe_gross:.1f} before costs is implausibly high "
            f"(limit {SHARPE_LIMIT:g}); check the predictions for look-ahead"
        )
    if (1.0 + net_return <= 0).any():
        flags.append("the portfolio lost all of its capital during the window")

    daily = pd.DataFrame({"gross": gross_return, "net": net_return, "traded": traded})[
        list(DAILY_COLUMNS)
    ]
    daily.index.name = "date"
    result = {
        "mode": mode,
        "start": dates[0].date().isoformat(),
        "end": dates[-1].date().isoformat(),
        "n_days": len(dates),
        "valid": not flags,
        "flags": flags,
        "warnings": warnings,
        "ic": ic,
        "ic_tstat": ic_tstat,
        "sharpe": net["sharpe"],
        "cagr": net["cagr"],
        "max_drawdown": net["max_drawdown"],
        "annual_vol": net["annual_vol"],
        "turnover": float(traded.mean() * TRADING_DAYS_PER_YEAR),
        "sharpe_gross": sharpe_gross,
        "cagr_gross": gross_perf["cagr"],
        "coverage": coverage,
        "cost_bps": cost_paid_bps,
        "cost_model": PER_STOCK_COSTS if per_stock else FLAT_COSTS,
    }
    if rules is not None:
        result["rules"] = rules
        result["book"] = book
    if periods is not None:
        result["periods"] = period_results(daily, daily_ic, periods)
    return result, daily

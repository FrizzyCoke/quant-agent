"""The Sharadar build, on small files written in Sharadar's documented layout.

Nothing here contacts Sharadar. The files have the columns documented at
https://sharadar.com/docs (stocks, tickers, actions) and a cast of tickers
chosen to exercise each rule: stocks that fail, are taken over, list late or
grow into the list, and securities that must be left out.
"""

from __future__ import annotations

import http.client
import io
import urllib.error
import urllib.parse
import zipfile

import numpy as np
import pandas as pd
import pytest

from data import sharadar, store
from data.checks import check_prices, format_report
from data.loader import load_prices, tradable
from data.seal import TEST_START, UNSEAL_ENV_VAR

SIZE, WATCHLIST = 4, 8
START = "2021-01-01"
DAYS = pd.bdate_range("2019-01-01", "2024-06-28")
COMMON = "Domestic Common Stock"

# ticker -> (category, usual dollar volume, first day, last day)
CAST = {
    "BUST": (COMMON, 9e9, None, "2022-03-15"),  # goes bankrupt
    "KICK": (COMMON, 8e9, None, "2022-09-20"),  # delisted by the exchange
    "SOLD": (COMMON, 7e9, None, "2021-11-10"),  # taken over
    "BIG0": (COMMON, 6e9, None, None),
    "BIG1": (COMMON, 5e9, None, None),
    "BIG2": (COMMON, 4e9, None, None),
    "BIG3": ("Domestic Common Stock Primary Class", 3e9, None, None),
    "BIG4": (COMMON, 2e9, None, None),
    "MID0": (COMMON, 5e8, None, None),
    "NA": (COMMON, 4e8, None, None),  # a real ticker that pandas reads as "missing"
    "SML0": (COMMON, 1e6, None, None),
    "SML1": (COMMON, 5e5, None, None),
    "LATE": (COMMON, 2e10, "2022-01-03", None),  # lists in 2022, heavily traded at once
    "GROW": (COMMON, None, None, None),  # grows from tiny to the most traded
    "FUND": ("ETF", 9e10, None, None),
    "BIGB": ("Domestic Common Stock Secondary Class", 9e10, None, None),
    "ADRX": ("ADR Common Stock", 9e10, None, None),
}
ACTIONS = [
    ("2022-03-15", "bankruptcyliquidation", "BUST"),
    ("2022-09-01", "regulatorydelisting", "KICK"),  # announced before the last trade
    ("2021-11-10", "acquisitionby", "SOLD"),
    ("2020-05-01", "dividend", "BIG0"),
    ("2019-06-03", "regulatorydelisting", "BIG1"),  # long ago: BIG1 is still trading
]


def make_stocks(days: pd.DatetimeIndex = DAYS) -> pd.DataFrame:
    """Daily rows in the layout of Sharadar's stocks table."""
    rng = np.random.default_rng(3)
    pieces = []
    for ticker, (_, volume, first, last) in CAST.items():
        steps = rng.normal(0.0003, 0.012, len(DAYS))
        close = 40.0 * np.exp(np.cumsum(steps))
        if volume is None:  # GROW: dollar volume climbs steadily through the whole sample
            dollars = np.exp(np.linspace(np.log(1e5), np.log(1e12), len(DAYS)))
        else:
            dollars = volume * (1 + 0.05 * np.sin(np.arange(len(DAYS)) / 9.0))
        # A dividend-paying stock: its fully adjusted close is below its close in the past.
        payout = np.linspace(0.8, 1.0, len(DAYS)) if ticker == "BIG0" else np.ones(len(DAYS))
        frame = pd.DataFrame(
            {
                "ticker": ticker,
                "date": DAYS.strftime("%Y-%m-%d"),
                "open": close * 0.99,
                "high": close * 1.02,
                "low": close * 0.97,
                "close": close,
                "volume": dollars / close,
                "closeadj": close * payout,
                "closeunadj": close * 2,
                "lastupdated": "2024-07-01",
            }
        )
        keep = np.ones(len(DAYS), dtype=bool)
        if first:
            keep &= pd.Timestamp(first) <= DAYS
        if last:
            keep &= pd.Timestamp(last) >= DAYS
        pieces.append(frame[keep & DAYS.isin(days)])
    stocks = pd.concat(pieces, ignore_index=True)
    # Things a real file has and the build must cope with.
    stray = stocks[(stocks.ticker == "BIG0") & (stocks.date == "2021-07-02")].assign(
        date="2021-07-04"  # a Sunday: not a session
    )
    stocks = pd.concat([stocks, stray], ignore_index=True)
    hole = (stocks.ticker == "BIG2") & (stocks.date == "2021-03-01")
    stocks.loc[hole, "open"] = np.nan  # no open that day
    broken = (stocks.ticker == "BIG4") & (stocks.date == "2021-03-02")
    stocks.loc[broken, "closeadj"] = np.nan  # no usable price that day
    return stocks.sample(frac=1.0, random_state=0)  # the file's order must not matter


def write_raw(directory, days: pd.DatetimeIndex = DAYS, zipped: bool = True):
    """Write the three tables the build reads into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    tickers = pd.DataFrame(
        [
            {"table": table, "permaticker": 100 + i, "ticker": name, "category": category}
            for i, (name, (category, *_)) in enumerate(CAST.items())
            for table in ("stocks", "fundamentals")
        ]
    )
    actions = pd.DataFrame(ACTIONS, columns=["date", "action", "ticker"]).assign(
        name="x", value=1.0, contraticker="", contraname=""
    )
    actions = actions[pd.to_datetime(actions["date"]) <= days[-1]]
    tables = {"stocks": make_stocks(days), "tickers": tickers, "actions": actions}
    for name, table in tables.items():
        text = table.to_csv(index=False)
        if zipped:
            with zipfile.ZipFile(directory / f"{name}.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr(f"{name}.csv", text)
        else:
            (directory / f"{name}.csv").write_text(text)
    return directory


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    return write_raw(tmp_path_factory.mktemp("raw"))


@pytest.fixture(scope="module")
def built(raw):
    return sharadar.build(raw, start=START, size=SIZE, watchlist=WATCHLIST)


def rows_of(prices: pd.DataFrame, ticker: str) -> pd.DataFrame:
    return prices.xs(ticker, level="ticker")


# --- the ranking ---------------------------------------------------------------------------
def volume_table(columns: dict, days=None) -> pd.DataFrame:
    days = pd.bdate_range("2020-01-01", "2020-12-31") if days is None else days
    return pd.DataFrame(columns, index=days, dtype="float64")


def test_month_ends_leave_out_the_unfinished_last_month():
    days = pd.bdate_range("2020-01-01", "2020-03-17")
    ends = sharadar.month_end_positions(days)
    assert list(days[ends].strftime("%Y-%m-%d")) == ["2020-01-31", "2020-02-28"]
    # A sample that stops on a month's last trading day still cannot know that it is the last.
    assert len(sharadar.month_end_positions(pd.bdate_range("2020-01-01", "2020-02-28"))) == 1


def test_the_most_traded_are_tradable_from_the_day_after_the_ranking():
    table = volume_table({"A": 5.0, "B": 4.0, "C": 3.0, "D": 2.0, "E": 1.0})
    member, in_view = sharadar.point_in_time_universe(
        table, size=2, watchlist=3, window=60, min_days=20
    )
    # Nothing is known before the first ranking, at the end of January.
    assert not member.loc[:"2020-01-31"].to_numpy().any()
    assert not in_view.loc[:"2020-01-31"].to_numpy().any()
    after = member.loc["2020-02-03":]
    assert after[["A", "B"]].to_numpy().all() and not after[["C", "D", "E"]].to_numpy().any()
    assert in_view.loc["2020-02-03":, ["A", "B", "C"]].to_numpy().all()
    assert not in_view[["D", "E"]].to_numpy().any()
    assert (member.sum(axis=1).loc["2020-02-03":] == 2).all()


def test_a_ticker_stays_in_view_after_it_drops_off_and_is_not_seen_before_it_ranks():
    days = pd.bdate_range("2020-01-01", "2020-12-31")
    early = (days < "2020-07-01").astype(float)
    table = volume_table(
        {
            "FADE": 1.0 + 9.0 * early,  # the most traded, then the least
            "RISE": 10.0 - 9.0 * early,  # the reverse
            "MID": 5.0,
            "LOW": 2.0,
        },
        days,
    )
    member, in_view = sharadar.point_in_time_universe(
        table, size=1, watchlist=1, window=40, min_days=10
    )
    assert member.loc["2020-03-02", "FADE"] and not member.loc["2020-03-02", "RISE"]
    assert member.loc["2020-12-01", "RISE"] and not member.loc["2020-12-01", "FADE"]
    # Once seen, FADE stays in view: that needs nothing from the future.
    assert in_view.loc["2020-12-01", "FADE"]
    # RISE comes into view only once its own past volume ranks it, not before.
    assert not in_view.loc["2020-06-30", "RISE"]
    first_seen = in_view.index[in_view["RISE"].to_numpy()][0]
    assert first_seen > pd.Timestamp("2020-07-31") and first_seen.day <= 3


def test_a_stock_needs_enough_history_and_a_recent_price_to_be_ranked():
    days = pd.bdate_range("2020-01-01", "2020-12-31")
    new = np.where(days >= "2020-06-01", 100.0, np.nan)  # lists in June, heavily traded
    gone = np.where(days <= "2020-08-14", 50.0, np.nan)  # stops trading in mid August
    table = volume_table({"NEW": new, "GONE": gone, "OLD": 1.0}, days)
    member, _ = sharadar.point_in_time_universe(
        table, size=1, watchlist=1, window=250, min_days=60, alive_days=5
    )
    # NEW has 60 days of volume by late August, so it is ranked from the end of August.
    assert member.loc["2020-08-03", "GONE"] and not member.loc["2020-08-03", "NEW"]
    assert member.loc["2020-09-01", "NEW"]
    # GONE has no price in the last days of August, so it is not ranked then.
    assert not member.loc["2020-09-01":, "GONE"].any()


def test_a_ranking_never_depends_on_later_data():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2019-01-01", "2021-12-31")
    table = pd.DataFrame(
        np.exp(rng.normal(0, 1, (len(days), 30)).cumsum(axis=0) * 0.05),
        index=days,
        columns=[f"T{i:02d}" for i in range(30)],
    )
    table = table.mask(rng.random(table.shape) < 0.02)
    full = sharadar.point_in_time_universe(table, 5, 10, window=120, min_days=60)
    for cut in ("2020-03-13", "2020-06-30", "2021-02-01"):
        part = sharadar.point_in_time_universe(table.loc[:cut], 5, 10, window=120, min_days=60)
        for whole, cut_off in zip(full, part, strict=True):
            pd.testing.assert_frame_equal(whole.loc[:cut], cut_off)


def test_size_and_watchlist_are_checked():
    table = volume_table({"A": 1.0})
    with pytest.raises(ValueError, match="size"):
        sharadar.point_in_time_universe(table, size=3, watchlist=2)
    with pytest.raises(ValueError, match="size"):
        sharadar.point_in_time_universe(table, size=0, watchlist=2)


# --- how much a stock is traded, as known on each day ----------------------------------------
def test_the_known_dollar_volume_is_the_median_behind_the_last_ranking():
    days = pd.bdate_range("2020-01-01", "2020-06-30")
    climbing = np.arange(1.0, len(days) + 1)
    table = volume_table({"UP": climbing, "FLAT": 7.0}, days)
    known = sharadar.ranked_dollar_volume(table, window=40, min_days=10)
    assert known.index.equals(days) and list(known.columns) == ["UP", "FLAT"]
    # Nothing is known before the first ranking takes effect.
    assert known.loc[:"2020-01-31"].isna().to_numpy().all()
    assert (known["FLAT"].loc["2020-02-03":] == 7.0).all()
    # All of April has the median of the 40 days that end on the last day of March.
    march_end = days.get_loc("2020-03-31")
    expected = np.median(climbing[march_end - 39 : march_end + 1])
    assert (known.loc["2020-04-01":"2020-04-30", "UP"] == expected).all()
    assert known.loc["2020-05-01", "UP"] > expected


def test_a_stock_that_is_not_ranked_has_no_known_volume():
    days = pd.bdate_range("2020-01-01", "2020-12-31")
    new = np.where(days >= "2020-06-01", 100.0, np.nan)
    gone = np.where(days <= "2020-08-14", 50.0, np.nan)
    table = volume_table({"NEW": new, "GONE": gone, "OLD": 1.0}, days)
    known = sharadar.ranked_dollar_volume(table, window=250, min_days=60, alive_days=5)
    assert np.isnan(known.loc["2020-08-03", "NEW"]) and known.loc["2020-09-01", "NEW"] == 100.0
    assert known.loc["2020-08-03", "GONE"] == 50.0 and np.isnan(known.loc["2020-09-01", "GONE"])


def test_the_known_dollar_volume_never_depends_on_later_data():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2019-01-01", "2021-12-31")
    table = pd.DataFrame(
        np.exp(rng.normal(0, 1, (len(days), 30)).cumsum(axis=0) * 0.05),
        index=days,
        columns=[f"T{i:02d}" for i in range(30)],
    )
    table = table.mask(rng.random(table.shape) < 0.02)
    full = sharadar.ranked_dollar_volume(table, window=120, min_days=60)
    for cut in ("2020-03-13", "2020-06-30", "2021-02-01"):
        part = sharadar.ranked_dollar_volume(table.loc[:cut], window=120, min_days=60)
        pd.testing.assert_frame_equal(full.loc[:cut], part)


def test_the_panel_says_how_much_each_stock_is_traded(built):
    prices, summary = built
    volume = prices[store.DOLLAR_VOLUME_COLUMN]
    # The cast's usual dollar volumes, within the 5% they swing by.
    for ticker in ("BIG0", "BIG4", "MID0", "NA"):
        usual = CAST[ticker][1]
        assert (rows_of(prices, ticker)[store.DOLLAR_VOLUME_COLUMN] / usual - 1).abs().max() < 0.06
    # The same all month, a new number the first day of the next.
    grow = rows_of(prices, "GROW")[store.DOLLAR_VOLUME_COLUMN]
    assert grow.loc["2023-03-01":"2023-03-31"].nunique() == 1
    assert grow.loc["2023-04-03"] > grow.loc["2023-03-31"]
    # GROW's dollars on the day are far above what was known of it: the column
    # is the median of the year before, not the day's own trading.
    day = "2023-03-15"
    raw_dollars = float(
        np.exp(np.interp(DAYS.get_loc(day), [0, len(DAYS) - 1], np.log([1e5, 1e12])))
    )
    assert grow.loc[day] < 0.5 * raw_dollars
    # Known for every row here, and on every tradable row of any build.
    assert volume.notna().all() and (volume > 0).all()
    # The four on the list are the four most traded of the day.
    one_day = prices.xs(pd.Timestamp("2021-06-01"), level="date")
    listed = one_day[one_day[store.UNIVERSE_COLUMN]]
    assert (
        listed[store.DOLLAR_VOLUME_COLUMN].min()
        > one_day[~one_day[store.UNIVERSE_COLUMN]][store.DOLLAR_VOLUME_COLUMN].max()
    )
    # The summary gives the least traded and the middle stock of the list.
    assert 1e9 < summary["dollar_volume_least_traded"] < summary["dollar_volume_middle"] < 1e11
    assert "for the least traded stock on the list" in sharadar.format_summary(summary)


# --- the build -----------------------------------------------------------------------------
def test_the_panel_has_the_cache_columns_and_only_common_stocks(built):
    prices, summary = built
    extra = [store.UNIVERSE_COLUMN, store.DOLLAR_VOLUME_COLUMN]
    assert list(prices.columns) == [*store.COLUMNS, *extra]
    assert prices[store.UNIVERSE_COLUMN].dtype == bool
    assert prices[store.DOLLAR_VOLUME_COLUMN].dtype == "float64"
    assert list(prices.index.names) == store.INDEX_NAMES and prices.index.is_unique
    tickers = set(prices.index.unique("ticker"))
    # Funds, second share classes and foreign listings are never ranked, however heavily traded.
    assert not tickers & {"FUND", "BIGB", "ADRX"}
    # Too thinly traded to have ever been on the watchlist.
    assert not tickers & {"SML0", "SML1"}
    assert {"BUST", "KICK", "SOLD", "BIG0", "BIG3", "LATE", "GROW"} <= tickers
    assert prices.index.get_level_values("date").min() == pd.Timestamp("2021-01-01")
    assert summary["universe_size"] == SIZE and summary["watchlist_size"] == WATCHLIST


def test_the_tradable_list_has_the_asked_size_every_day(built):
    prices, summary = built
    per_day = prices[store.UNIVERSE_COLUMN].groupby(level="date").sum()
    assert per_day.max() == SIZE
    # A stock that stops trading leaves a gap until the next monthly ranking, no more.
    assert per_day.min() >= SIZE - 1 and (per_day == SIZE).mean() > 0.95
    assert summary["tradable_per_day_min"] == per_day.min()


def test_the_list_is_the_one_of_the_time_not_todays(built):
    prices, _ = built
    listed = tradable(prices)
    # In early 2021 the most traded names include three that are gone by 2023.
    assert set(listed.columns[listed.loc["2021-02-01"]]) == {"BUST", "KICK", "SOLD", "BIG0"}
    late = set(listed.columns[listed.loc["2023-12-01"]])
    assert not late & {"BUST", "KICK", "SOLD"} and {"LATE", "GROW"} <= late


def test_a_ticker_named_na_is_read_as_a_ticker(built):
    prices, _ = built
    # "NA" ranks tenth at first and moves up as others stop trading; it must
    # not be dropped by the CSV reader as a missing value on the way.
    assert "NA" in prices.index.unique("ticker")


def test_prices_are_adjusted_for_dividends_and_volume_the_opposite_way(built, raw):
    prices, _ = built
    source = make_stocks().set_index(["ticker", "date"]).loc["BIG0"]
    day = "2021-06-01"
    row, src = rows_of(prices, "BIG0").loc[day], source.loc[day]
    factor = src["closeadj"] / src["close"]
    assert factor < 0.95
    assert row["close"] == pytest.approx(src["closeadj"])
    for name in ("open", "high", "low"):
        assert row[name] == pytest.approx(src[name] * factor)
    assert row["volume"] == pytest.approx(src["volume"] / factor)


def test_close_times_volume_is_the_dollars_traded_whatever_was_paid_out_later(built, raw):
    """No trace of later dividends in close x volume: it is what Sharadar's file says was traded.

    Were volume adjusted for splits only, close x volume of a stock that went
    on to pay dividends would fall short by all of them, and dividing by
    ``dollar_volume``, which is in true dollars, would show a strategy on any
    day how much the stock was going to pay out.
    """
    prices, _ = built
    source = make_stocks().assign(date=lambda t: pd.to_datetime(t["date"]))
    source = source[source["date"].dt.dayofweek < 5].set_index(["date", "ticker"])
    true_dollars = (source["close"] * source["volume"]).reindex(prices.index)
    real = prices["volume"] > 0  # every bar but the two that book a failure
    ours = (prices["close"] * prices["volume"])[real]
    assert real.sum() == len(prices) - 2
    np.testing.assert_allclose(ours, true_dollars[real], rtol=1e-9)
    # BIG0 pays dividends: its adjusted close is well below its close in the
    # past. Today's trading against the usual says nothing of that.
    busy = ours / prices.loc[real, store.DOLLAR_VOLUME_COLUMN]
    day = pd.Timestamp("2021-06-01")
    payer, other = busy.loc[(day, "BIG0")], busy.loc[(day, "BIG1")]
    paid_later = source.loc[(day, "BIG0"), "closeadj"] / source.loc[(day, "BIG0"), "close"]
    assert paid_later < 0.95 and abs(payer / other - 1) < 0.02


def test_volume_holds_through_splits_payouts_and_days_without_trading(tmp_path):
    """A stock that split and paid out, days nothing traded, and a volume the file left empty."""
    folder = write_raw(tmp_path / "raw", zipped=False)
    stocks = pd.read_csv(folder / "stocks.csv", keep_default_na=False, na_values=[""])
    day = pd.to_datetime(stocks["date"])
    rank = day.rank(method="dense").to_numpy()
    mixed = (stocks["ticker"] == "BIG1").to_numpy()
    # BIG1 pays out all along and splits two for one in mid 2021. Sharadar's
    # close and volume are restated for the split already, so only the price
    # as it was quoted shows it; closeadj carries the payouts.
    stocks.loc[mixed, "closeadj"] *= 0.7 + 0.3 * rank[mixed] / rank.max()
    stocks.loc[mixed & (day < "2021-07-01"), "closeunadj"] *= 2
    idle = mixed & day.isin(pd.to_datetime(["2021-02-10", "2021-02-11"]))
    stocks.loc[idle, "volume"] = 0.0
    empty = (stocks["ticker"] == "BIG2") & (day == "2021-02-10")
    stocks.loc[empty, "volume"] = np.nan
    stocks.to_csv(folder / "stocks.csv", index=False)

    prices, _ = sharadar.build(folder, start=START, size=SIZE, watchlist=WATCHLIST)
    source = stocks[day.dt.dayofweek < 5].assign(date=day).set_index(["date", "ticker"])
    true_dollars = (source["close"] * source["volume"].fillna(0.0)).reindex(prices.index)
    real = true_dollars.notna()  # every bar but the two that book a failure
    assert real.sum() == len(prices) - 2
    volume = prices["volume"]
    assert np.isfinite(volume).all() and (volume >= 0).all()
    np.testing.assert_allclose((prices["close"] * volume)[real], true_dollars[real], rtol=1e-9)
    for when in ("2021-02-10", "2021-02-11"):
        assert volume.loc[(pd.Timestamp(when), "BIG1")] == 0.0
    assert volume.loc[(pd.Timestamp("2021-02-10"), "BIG2")] == 0.0
    # The payouts are in the prices, so the test is not empty.
    first = rows_of(prices, "BIG1").index[0]
    assert prices.loc[(first, "BIG1"), "close"] < 0.9 * source.loc[(first, "BIG1"), "close"]


def test_the_volume_of_earlier_versions_can_still_be_built(raw, built):
    prices, summary = built
    old, old_summary = sharadar.build(
        raw, start=START, size=SIZE, watchlist=WATCHLIST, dividend_adjusted_volume=False
    )
    source = make_stocks().set_index(["ticker", "date"]).loc["BIG0"]
    assert rows_of(old, "BIG0").loc["2021-06-01", "volume"] == pytest.approx(
        source.loc["2021-06-01", "volume"]
    )
    # Nothing else differs, and each cache says which it is.
    pd.testing.assert_frame_equal(old.drop(columns="volume"), prices.drop(columns="volume"))
    assert summary["volume"] == sharadar.VOLUME_BASIS
    assert old_summary["volume"] == sharadar.SPLIT_VOLUME_BASIS


def test_the_summary_of_traded_dollars_leaves_out_the_sealed_period(built):
    prices, summary = built
    dates = prices.index.get_level_values("date")
    listed = prices[store.UNIVERSE_COLUMN].to_numpy()

    def middle(rows) -> float:
        per_day = prices.loc[rows, store.DOLLAR_VOLUME_COLUMN].groupby(level="date").median()
        return float(per_day.median())

    assert summary["dollar_volume_middle"] == pytest.approx(middle(listed & (dates < TEST_START)))
    # The fixture is such that the sealed months would move the number.
    assert middle(listed) != pytest.approx(middle(listed & (dates < TEST_START)), rel=1e-3)


def test_the_default_list_is_1500_stocks_with_500_more_in_view(raw, capsys):
    assert sharadar.DEFAULT_SIZE == 1500 and sharadar.WATCHLIST_EXTRA == 500
    _, summary = sharadar.build(raw, start=START)
    assert summary["universe_size"] == 1500 and summary["watchlist_size"] == 2000
    _, summary = sharadar.build(raw, start=START, size=3)
    assert summary["universe_size"] == 3 and summary["watchlist_size"] == 503


def test_rows_the_file_gets_wrong_are_repaired_or_dropped_and_counted(built):
    prices, summary = built
    repairs = summary["repairs"]
    # The bar dated on a Sunday is not a session.
    assert pd.Timestamp("2021-07-04") not in prices.index.get_level_values("date")
    assert repairs["rows_off_calendar"] == 1
    # A missing open is filled with the close; a row without a price is dropped.
    filled = rows_of(prices, "BIG2").loc["2021-03-01"]
    assert filled["open"] == filled["close"] and repairs["open_high_low_filled"] == 1
    assert pd.Timestamp("2021-03-02") not in rows_of(prices, "BIG4").index
    assert repairs["rows_without_price"] == 1 and repairs["duplicate_rows"] == 0


def test_a_stock_is_not_in_view_before_its_own_past_puts_it_there(built):
    prices, _ = built
    grow = rows_of(prices, "GROW")
    # GROW traded from 2019, but it is in the table only from the day after it
    # first ranked among the eight most traded, and tradable later still.
    first_row = grow.index[0]
    first_listed = grow.index[grow[store.UNIVERSE_COLUMN].to_numpy()][0]
    assert pd.Timestamp("2021-06-01") < first_row < first_listed
    assert first_row.day <= 3  # the first trading day of a month
    # From then on it has every session: once in view, always in view.
    assert len(grow) == (DAYS >= first_row).sum()

    late = rows_of(prices, "LATE")
    # Listed in January 2022; ranked once it has half a year of volume.
    assert late.index[0] == pd.Timestamp("2022-07-01")
    assert late[store.UNIVERSE_COLUMN].all()


def test_failures_end_with_a_bar_that_books_the_loss(built):
    prices, summary = built
    bust = rows_of(prices, "BUST")
    assert list(bust.index[-2:].strftime("%Y-%m-%d")) == ["2022-03-15", "2022-03-16"]
    last, final = bust.iloc[-2], bust.iloc[-1]
    assert final["close"] == pytest.approx(last["close"] * sharadar.TOTAL_LOSS_FACTOR)
    assert final["open"] == final["high"] == final["low"] == final["close"]
    assert final["volume"] == 0 and not final[store.UNIVERSE_COLUMN]
    assert last[store.UNIVERSE_COLUMN]  # tradable up to its last real bar
    # What was known of its trading on the last real bar stays with the stock.
    assert final[store.DOLLAR_VOLUME_COLUMN] == last[store.DOLLAR_VOLUME_COLUMN] > 0

    kick = rows_of(prices, "KICK")
    assert kick.index[-1] == pd.Timestamp("2022-09-21")
    assert kick["close"].iloc[-1] == pytest.approx(kick["close"].iloc[-2] * 0.70)

    # A takeover ends at the last price: holders were paid about that.
    sold = rows_of(prices, "SOLD")
    assert sold.index[-1] == pd.Timestamp("2021-11-10")
    # An old delisting notice does not touch a stock that is still trading.
    assert rows_of(prices, "BIG1").index[-1] == DAYS[-1]
    assert summary["final_losses_before_test"] == {
        "bankruptcyliquidation": ["BUST"],
        "regulatorydelisting": ["KICK"],
    }


def test_an_action_long_after_the_last_bar_is_not_the_end_of_the_stock(
    built, tmp_path, monkeypatch
):
    """A ticker's later record, even one of the sealed period, rewrites no return of the past."""
    later = [
        *ACTIONS,
        ("2024-03-01", "bankruptcyliquidation", "KICK"),  # delisted in 2022, at -30%
        ("2024-03-01", "bankruptcyliquidation", "SOLD"),  # taken over in 2021, at its last price
    ]
    monkeypatch.setitem(globals(), "ACTIONS", later)
    prices, summary = sharadar.build(
        write_raw(tmp_path), start=START, size=SIZE, watchlist=WATCHLIST
    )
    pd.testing.assert_frame_equal(prices, built[0])
    assert summary["final_losses_before_test"] == built[1]["final_losses_before_test"]


@pytest.mark.parametrize("days_after", [-32, -31, 0, 9, 31, 32])
def test_a_delisting_counts_within_a_month_of_the_last_bar_on_either_side(days_after):
    days = pd.bdate_range("2022-01-03", "2022-12-30")
    last_bar = pd.Timestamp("2022-06-15")
    index = pd.MultiIndex.from_tuples(
        [(day, "LIVE") for day in days] + [(day, "GONE") for day in days[days <= last_bar]],
        names=store.INDEX_NAMES,
    )
    prices = pd.DataFrame(
        {name: 10.0 for name in ("open", "high", "low", "close", "volume")}, index=index
    ).sort_index()
    prices[store.UNIVERSE_COLUMN] = True
    actions = pd.DataFrame(
        {
            "date": [last_bar + pd.Timedelta(days=days_after)],
            "action": ["regulatorydelisting"],
            "ticker": ["GONE"],
        }
    )
    assert sharadar.DELISTING_MATCH_DAYS == 31
    with_bars, losses = sharadar.add_delisting_bars(prices, actions, days)
    if abs(days_after) <= 31:
        assert list(losses["ticker"]) == ["GONE"]
        final = rows_of(with_bars, "GONE").iloc[-1]
        assert final.name == pd.Timestamp("2022-06-16") and final["close"] == pytest.approx(7.0)
    else:
        assert losses.empty
        pd.testing.assert_frame_equal(with_bars, prices)


def test_the_past_of_the_panel_does_not_change_when_the_files_end_earlier(built, tmp_path):
    """The whole build is point in time: later rows in the files change nothing earlier."""
    full, _ = built
    for cut in ("2022-03-15", "2022-06-30", "2023-02-10"):
        days = DAYS[DAYS <= cut]
        part, _ = sharadar.build(
            write_raw(tmp_path / cut, days), start=START, size=SIZE, watchlist=WATCHLIST
        )
        expected = full[full.index.get_level_values("date") <= cut]
        pd.testing.assert_frame_equal(part, expected)


def test_plain_csv_files_work_too(tmp_path, built):
    prices, _ = sharadar.build(
        write_raw(tmp_path, zipped=False), start=START, size=SIZE, watchlist=WATCHLIST
    )
    pd.testing.assert_frame_equal(prices, built[0])


# --- files that are not as expected --------------------------------------------------------
def test_missing_files_and_columns_are_explained(tmp_path, raw):
    with pytest.raises(sharadar.SharadarError, match=r"no stocks\.csv\.zip.*--skip-download"):
        sharadar.build(tmp_path, start=START, size=SIZE)

    for name in ("tickers", "actions"):
        (tmp_path / f"{name}.csv.zip").write_bytes((raw / f"{name}.csv.zip").read_bytes())
    make_stocks().drop(columns="closeadj").to_csv(tmp_path / "stocks.csv", index=False)
    with pytest.raises(sharadar.SharadarError, match=r"no \['closeadj'\] column"):
        sharadar.build(tmp_path, start=START, size=SIZE, watchlist=WATCHLIST)


def test_a_file_without_enough_history_is_explained(tmp_path):
    # A 5-year or 10-year plan's file starts too late for a build from 2007.
    write_raw(tmp_path)
    with pytest.raises(sharadar.SharadarError, match="full history"):
        sharadar.build(tmp_path, start="2030-01-01", size=SIZE)


def test_no_common_stocks_is_explained(tmp_path, raw):
    with pytest.raises(sharadar.SharadarError, match="no ticker in the categories"):
        sharadar.eligible_tickers(raw / "tickers.csv.zip", categories=("Unit",))


# --- the key and the download --------------------------------------------------------------
KEY = "sk-secret-123"


class FakeResponse(io.BytesIO):
    headers: dict = {}  # noqa: RUF012

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def zip_bytes(name: str, text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, text)
    return buffer.getvalue()


def test_the_key_comes_from_the_environment_or_the_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    monkeypatch.delenv(sharadar.KEY_ENV_VAR, raising=False)
    assert sharadar.read_key(env) is None  # no file

    env.write_text("# keys\nANTHROPIC_API_KEY=sk-ant-x\nSHARADAR_API_KEY=your-key-here\n")
    assert sharadar.read_key(env) is None  # the stand-in from .env.example is not a key

    env.write_text('ANTHROPIC_API_KEY=sk-ant-x\nSHARADAR_API_KEY="abc123"  # mine\n')
    assert sharadar.read_key(env) == "abc123"

    # A file saved by a Windows editor (byte order mark) or by PowerShell's ">" (UTF-16).
    for encoding in ("utf-8-sig", "utf-16"):
        env.write_bytes("SHARADAR_API_KEY=abc123\r\n".encode(encoding))
        assert sharadar.read_key(env) == "abc123", encoding

    monkeypatch.setenv(sharadar.KEY_ENV_VAR, " from-env ")
    assert sharadar.read_key(env) == "from-env"


def test_a_download_asks_for_the_whole_table_and_is_renamed_when_complete(tmp_path):
    asked = []

    def opener(request, timeout):
        asked.append(request.full_url)
        return FakeResponse(zip_bytes("actions.csv", "date,action,ticker\n"))

    target = sharadar.download_table("actions", KEY, tmp_path, opener=opener)
    assert target == tmp_path / "actions.csv.zip" and zipfile.is_zipfile(target)
    assert asked == [f"https://api.sharadar.com/v1.0/data/actions?api_key={KEY}&years=full"]
    assert [path.name for path in tmp_path.iterdir()] == ["actions.csv.zip"]

    # A table that is served as plain CSV is kept as CSV, and replaces the zip.
    target = sharadar.download_table(
        "actions", KEY, tmp_path, opener=lambda request, timeout: FakeResponse(b"date,ticker\n")
    )
    assert target == tmp_path / "actions.csv"
    assert [path.name for path in tmp_path.iterdir()] == ["actions.csv"]


def query_of(request) -> dict:
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(request.full_url).query))


def serve_tickers(table: pd.DataFrame, asked: list):
    """A stand-in for Sharadar's query interface over ``table``."""

    def opener(request, timeout):
        query = query_of(request)
        asked.append(query)
        rows = table[table["table"] == query["table"]].sort_values("permaticker")
        page = rows.iloc[int(query["skip"]) : int(query["skip"]) + int(query["limit"])]
        return FakeResponse(page.to_csv(index=False).encode())

    return opener


TICKER_ROWS = pd.DataFrame(
    {
        "table": ["stocks", "fundamentals", "stocks", "stocks", "stocks", "stocks"],
        "permaticker": ["105", "105", "101", "103", "102", "104"],
        "ticker": ["EEE", "EEE", "AAA", "NA", "BBB", "DDD"],
        "name": ['SMITH, JONES & "CO"', "x", "x", "x", "x", "x"],
        "category": [COMMON, COMMON, COMMON, COMMON, "", "ETF"],
    }
)


def test_the_ticker_list_is_read_page_by_page_in_a_fixed_order(tmp_path, monkeypatch):
    monkeypatch.setattr(sharadar, "PAGE_ROWS", 2)
    (tmp_path / "tickers.csv.zip").write_bytes(zip_bytes("tickers.csv", "table,ticker\n"))
    asked = []
    target = sharadar.download_tickers(KEY, tmp_path, opener=serve_tickers(TICKER_ROWS, asked))

    # Only the newly written file is left, so the build cannot pick up the old one.
    assert target == tmp_path / "tickers.csv"
    assert [path.name for path in tmp_path.iterdir()] == ["tickers.csv"]
    # Five rows in pages of two: the third page is short, which ends the download.
    assert [query["skip"] for query in asked] == ["0", "2", "4"]
    assert all(
        query["api_key"] == KEY
        and query["table"] == "stocks"
        and query["sort"] == "permaticker.asc"
        and query["format"] == "csv"
        and query["limit"] == "2"
        for query in asked
    )
    # The file holds every row once, cell for cell: a ticker named NA, an
    # empty cell and a name with commas and quotes all survive.
    written = pd.read_csv(target, dtype=str, keep_default_na=False)
    expected = TICKER_ROWS[TICKER_ROWS["table"] == "stocks"].sort_values("permaticker")
    pd.testing.assert_frame_equal(written, expected.reset_index(drop=True))
    assert sharadar.eligible_tickers(target) == ["AAA", "EEE", "NA"]


def test_a_ticker_list_that_is_not_a_table_is_refused(tmp_path):
    for body in (b"", f'{{"error":"Unauthorized for {KEY}"}}'.encode(), b"<html>Sign in</html>"):
        with pytest.raises(sharadar.SharadarError, match="not a CSV table") as caught:
            sharadar.download_tickers(
                KEY, tmp_path, opener=lambda request, timeout, body=body: FakeResponse(body)
            )
        assert KEY not in str(caught.value)
    with pytest.raises(sharadar.SharadarError, match="came back empty"):
        sharadar.download_tickers(
            KEY, tmp_path, opener=lambda request, timeout: FakeResponse(b"table,ticker\n")
        )

    def refuse(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 500, "Server Error", {}, io.BytesIO(b"oops"))

    with pytest.raises(
        sharadar.SharadarError, match=r"refused the 'tickers' download \(HTTP 500\)"
    ):
        sharadar.download_tickers(KEY, tmp_path, opener=refuse)
    assert list(tmp_path.iterdir()) == []


def test_a_ticker_list_that_never_ends_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(sharadar, "PAGE_ROWS", 1)
    monkeypatch.setattr(sharadar, "_MAX_PAGES", 3)
    with pytest.raises(sharadar.SharadarError, match="did not end after 3 rows"):
        sharadar.download_tickers(
            KEY, tmp_path, opener=lambda request, timeout: FakeResponse(b"table,ticker\nstocks,A\n")
        )
    assert list(tmp_path.iterdir()) == []


def test_a_refused_download_says_why_without_showing_the_key(tmp_path):
    def refuse(request, timeout):
        body = io.BytesIO(f"Exceeds free tier for {KEY}".encode())
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, body)

    with pytest.raises(sharadar.SharadarError) as caught:
        sharadar.download_table("stocks", KEY, tmp_path, opener=refuse)
    message = str(caught.value)
    assert "HTTP 403" in message and "Exceeds free tier" in message
    assert "Prices or Bundle" in message
    assert KEY not in message and "api.sharadar.com" not in message
    # Nothing of the original error, whose address holds the key, travels with it.
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert list(tmp_path.iterdir()) == []


def test_a_cut_off_or_wrong_download_leaves_no_file_behind(tmp_path):
    def drop(request, timeout):
        raise urllib.error.URLError(f"connection reset talking to host with {KEY}")

    with pytest.raises(sharadar.SharadarError, match="download failed") as caught:
        sharadar.download_table("stocks", KEY, tmp_path, opener=drop)
    assert KEY not in str(caught.value)

    def junk(request, timeout):
        return FakeResponse(b"<html>Sign in</html>")

    with pytest.raises(sharadar.SharadarError, match="neither a zip file nor a CSV"):
        sharadar.download_table("stocks", KEY, tmp_path, opener=junk)
    assert list(tmp_path.iterdir()) == []


def test_a_download_that_stops_early_says_so_and_keeps_the_older_file(tmp_path):
    """A connection closed halfway reads like the end of the file, without any error."""
    older = zip_bytes("stocks.csv", "ticker,date\nAAA,2020-01-02\n")
    (tmp_path / "stocks.csv.zip").write_bytes(older)
    whole = zip_bytes("stocks.csv", "ticker,date\n" + "AAA,2024-01-02\n" * 500)

    def half(request, timeout):
        response = FakeResponse(whole[: len(whole) // 2])
        response.headers = {"Content-Length": str(len(whole))}
        return response

    with pytest.raises(sharadar.SharadarError, match="download was cut off after") as caught:
        sharadar.download_table("stocks", KEY, tmp_path, opener=half)
    assert "run the same command again" in str(caught.value) and KEY not in str(caught.value)

    # A server that gives no size: the half of a zip file is still not taken for a table.
    def half_without_a_size(request, timeout):
        return FakeResponse(whole[: len(whole) // 2])

    with pytest.raises(sharadar.SharadarError, match="cut off; run the same command again"):
        sharadar.download_table("stocks", KEY, tmp_path, opener=half_without_a_size)

    # And one that sends in pieces, where Python itself notices the missing rest.
    class Broken(FakeResponse):
        def read(self, size=-1):
            raise http.client.IncompleteRead(b"ticker,da", 1000)

    for download in (
        lambda: sharadar.download_table(
            "stocks", KEY, tmp_path, opener=lambda r, timeout: Broken()
        ),
        lambda: sharadar.download_tickers(KEY, tmp_path, opener=lambda r, timeout: Broken()),
    ):
        with pytest.raises(sharadar.SharadarError, match="cut off; run the same command again"):
            download()
    # Nothing unfinished is left, and the file from before is the one the build reads.
    assert [path.name for path in tmp_path.iterdir()] == ["stocks.csv.zip"]
    assert (tmp_path / "stocks.csv.zip").read_bytes() == older

    # The size is only checked against: a complete download passes with it.
    def complete(request, timeout):
        response = FakeResponse(whole)
        response.headers = {"Content-Length": str(len(whole))}
        return response

    target = sharadar.download_table("stocks", KEY, tmp_path, opener=complete)
    assert target.read_bytes() == whole


# --- the command ---------------------------------------------------------------------------
@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    directory = tmp_path / "cache"
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)
    monkeypatch.delenv(sharadar.KEY_ENV_VAR, raising=False)
    return directory


def run(raw, *extra) -> int:
    args = ["--skip-download", "--raw-dir", str(raw), "--start", START]
    return sharadar.main([*args, "--size", str(SIZE), "--watchlist", str(WATCHLIST), *extra])


def test_the_command_writes_a_cache_the_loader_reads(raw, cache_dir, capsys):
    assert run(raw) == 0
    out = capsys.readouterr().out
    assert "checks: OK" in out and f"saved to {cache_dir}" in out
    assert "final loss of -100% booked for 1 stocks (bankruptcyliquidation): BUST" in out
    assert "final loss of -30% booked for 1 stocks (regulatorydelisting): KICK" in out

    prices = load_prices()
    assert store.UNIVERSE_COLUMN in prices.columns
    assert prices.index.get_level_values("date").max() < TEST_START
    assert tradable(prices).sum(axis=1).max() == SIZE

    meta = store.read_meta()
    assert meta["source"].startswith("Sharadar") and meta["kind"] == "point_in_time"
    assert meta["universe_size"] == SIZE and "4 US common stocks" in meta["universe_note"]
    assert meta["checks_ok"] is True and meta["delisting_returns"]["regulatorydelisting"] == -0.3
    # Nothing in the file names a ticker or tells of the sealed period.
    assert "BUST" not in (cache_dir / store.META_FILE).read_text()


def test_the_command_does_not_overwrite_a_cache_from_yahoo(raw, cache_dir, capsys, prices):
    store.save_prices(prices, cache_dir)
    (cache_dir / store.META_FILE).write_text('{"source": "Yahoo Finance via yfinance 0.2"}')
    (cache_dir / store.EVALUATION_LOG).write_text('{"split": "dev"}\n')

    assert run(raw) == 0
    out = capsys.readouterr().out
    moved = [path for path in cache_dir.iterdir() if path.name.startswith("replaced_")]
    assert len(moved) == 1 and str(moved[0]) in out
    assert sorted(path.name for path in moved[0].iterdir()) == sorted(
        [store.PRICES_FILE, store.TEST_PRICES_FILE, store.META_FILE, store.EVALUATION_LOG]
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(moved[0] / store.PRICES_FILE),
        prices[prices.index.get_level_values("date") < TEST_START],
    )
    assert store.read_meta()["source"].startswith("Sharadar")

    # A rebuild replaces its own cache in place.
    assert run(raw) == 0
    assert len([p for p in cache_dir.iterdir() if p.name.startswith("replaced_")]) == 1


def test_the_command_downloads_the_three_tables_and_builds_from_them(
    raw, cache_dir, capsys, monkeypatch, tmp_path
):
    """The whole command against a stand-in for Sharadar: the key never shows up."""
    tickers = pd.read_csv(raw / "tickers.csv.zip", dtype=str, keep_default_na=False)
    asked = []

    def opener(request, timeout):
        table = urllib.parse.urlsplit(request.full_url).path.rsplit("/", 1)[-1]
        if table == "tickers":
            return serve_tickers(tickers, asked)(request, timeout)
        asked.append({"whole": table, **query_of(request)})
        return FakeResponse((raw / f"{table}.csv.zip").read_bytes())

    monkeypatch.setattr(sharadar.urllib.request, "urlopen", opener)
    monkeypatch.setenv(sharadar.KEY_ENV_VAR, KEY)
    fetched = tmp_path / "fetched"
    args = ["--raw-dir", str(fetched), "--start", START]
    assert sharadar.main([*args, "--size", str(SIZE), "--watchlist", str(WATCHLIST)]) == 0

    # The ticker list first, then the small whole table, then the large one.
    assert [query.get("whole", "tickers") for query in asked] == ["tickers", "actions", "stocks"]
    assert asked[1] == {"whole": "actions", "api_key": KEY, "years": "full"}
    assert sorted(path.name for path in fetched.iterdir()) == [
        "actions.csv.zip",
        "stocks.csv.zip",
        "tickers.csv",
    ]
    printed = capsys.readouterr()
    assert "checks: OK" in printed.out and KEY not in printed.out + printed.err
    assert KEY not in (cache_dir / store.META_FILE).read_text()
    # The same cache as a build from the files themselves.
    expected, _ = sharadar.build(raw, start=START, size=SIZE, watchlist=WATCHLIST)
    open_part = expected[expected.index.get_level_values("date") < TEST_START]
    pd.testing.assert_frame_equal(load_prices(), store.validate_frame(open_part))


def test_a_refused_download_stops_the_command_before_anything_is_built(
    cache_dir, capsys, monkeypatch, tmp_path
):
    def refuse(request, timeout):
        body = io.BytesIO(b'{"error":"Unauthorized"}')
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, body)

    monkeypatch.setattr(sharadar.urllib.request, "urlopen", refuse)
    monkeypatch.setenv(sharadar.KEY_ENV_VAR, KEY)
    assert sharadar.main(["--raw-dir", str(tmp_path / "fetched")]) == 2
    printed = capsys.readouterr()
    assert "HTTP 401" in printed.err and "Check the key" in printed.err
    assert KEY not in printed.out + printed.err and not cache_dir.exists()


def test_without_a_key_the_command_says_where_to_put_one(raw, cache_dir, capsys, monkeypatch):
    monkeypatch.chdir(cache_dir.parent)  # no .env here
    code = sharadar.main(["--raw-dir", str(raw)])
    assert code == 2 and not cache_dir.exists()
    assert "SHARADAR_API_KEY" in capsys.readouterr().err


def test_bad_sizes_are_refused(raw, cache_dir):
    with pytest.raises(SystemExit):
        run(raw, "--watchlist", "2")


# --- the checks on such a cache ------------------------------------------------------------
def test_tickers_that_come_and_go_are_not_reported_as_problems(built):
    prices, _ = built
    report = check_prices(prices)
    assert report["ok"], format_report(report)
    # They are still listed, as counts.
    assert report["late_start"] and report["early_end"] and report["jumps"]
    assert set(report["not_counted"]) == {"late_start", "early_end", "gaps", "jumps"}
    text = format_report(report)
    assert "tickers ending early: 3 (expected with a changing stock list)" in text
    assert "BUST" not in text

    # The same table as a fixed list would be full of holes.
    assert not check_prices(prices.drop(columns=store.UNIVERSE_COLUMN))["ok"]


def test_real_problems_are_still_problems_on_a_changing_list(built):
    prices, _ = built
    broken = prices.copy()
    broken.iloc[5, broken.columns.get_loc("low")] = broken.iloc[5]["high"] * 2
    assert not check_prices(broken)["ok"]
    # A day on which most of the market is missing.
    dates = prices.index.get_level_values("date")
    day = dates.unique()[100]
    thin = prices[(dates != day) | (prices.index.get_level_values("ticker") == "BIG0")]
    report = check_prices(thin)
    assert report["thin_dates"] == [day.date().isoformat()] and not report["ok"]


def test_a_printed_command_quotes_a_folder_with_a_space_in_its_name(tmp_path):
    spaced, plain = tmp_path / "Jo Doe" / "raw", tmp_path / "raw"
    meta = {"start": sharadar.DEFAULT_START, "universe_size": 1500, "watchlist_size": 500}
    assert f'--raw-dir "{spaced}"`' in sharadar.rebuild_command(meta, raw=spaced)
    assert f"--raw-dir {plain}`" in sharadar.rebuild_command(meta, raw=plain)
    assert "--raw-dir" not in sharadar.rebuild_command(meta, raw=sharadar.raw_dir())
    assert "--raw-dir" not in sharadar.rebuild_command(meta)

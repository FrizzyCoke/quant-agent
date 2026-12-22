"""The data layer: reshaping downloads, the cache, the loader and the checks."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from conftest import TICKERS, make_prices
from data import download, store
from data.checks import check_prices, format_report
from data.checks import main as checks_main
from data.loader import load_prices
from data.seal import TEST_START
from data.universe import ASSET_GROUPS, ETFS, STOCKS, UNIVERSE, in_group, is_etf


# --- reshaping what yfinance returns ------------------------------------------------
def _yfinance_like(group_by: str) -> pd.DataFrame:
    """A frame shaped like yf.download(["AAA", "BBB", "DEAD"], ...) output."""
    dates = pd.DatetimeIndex(["2023-12-28", "2023-12-29", "2024-01-02"], name="Date")
    fields = ["Open", "High", "Low", "Close", "Volume"]
    columns = pd.MultiIndex.from_product(
        [["AAA", "BBB", "DEAD"], fields], names=["Ticker", "Price"]
    )
    values = np.arange(len(dates) * len(columns), dtype=float).reshape(len(dates), -1) + 1
    raw = pd.DataFrame(values, index=dates, columns=columns)
    raw["DEAD"] = np.nan  # a ticker whose download failed
    raw.loc["2023-12-28", "BBB"] = np.nan  # BBB did not trade that day
    return raw if group_by == "ticker" else raw.swaplevel(axis=1).sort_index(axis=1)


@pytest.mark.parametrize("group_by", ["ticker", "column"])
def test_to_long_reshapes_either_column_order(group_by):
    long = download.to_long(_yfinance_like(group_by))

    assert list(long.index.names) == ["date", "ticker"]
    assert list(long.columns) == ["open", "high", "low", "close", "volume"]
    assert long.index.is_monotonic_increasing
    # 3 days of AAA, 2 days of BBB, nothing for DEAD.
    assert len(long) == 5
    assert set(long.index.get_level_values("ticker")) == {"AAA", "BBB"}
    # First row of the fake frame: AAA Open..Volume = 1..5.
    first = long.loc[(pd.Timestamp("2023-12-28"), "AAA")]
    assert list(first) == [1.0, 2.0, 3.0, 4.0, 5.0]
    store.validate_frame(long)


def test_to_long_strips_timezones():
    raw = _yfinance_like("ticker")
    raw.index = raw.index.tz_localize("America/New_York")
    long = download.to_long(raw)
    dates = long.index.get_level_values("date")
    assert dates.tz is None
    assert dates.max() == pd.Timestamp("2024-01-02")


def test_to_long_rejects_unexpected_shapes():
    with pytest.raises(ValueError, match="two column levels"):
        download.to_long(pd.DataFrame({"Close": [1.0]}))
    raw = _yfinance_like("ticker").drop(columns=[("AAA", "Volume")])
    with pytest.raises(ValueError, match="Volume"):
        download.to_long(raw)


def test_unfinished_day_is_dropped():
    prices = make_prices("2024-03-04", "2024-03-08")  # Monday to Friday
    midday_friday = pd.Timestamp("2024-03-08 12:30", tz="America/New_York")
    kept = download.drop_unfinished_day(prices, now=midday_friday)
    assert kept.index.get_level_values("date").max() == pd.Timestamp("2024-03-07")
    # Late evening in UTC is still the same day in New York.
    late_utc = pd.Timestamp("2024-03-09 02:00", tz="UTC").tz_convert("America/New_York")
    kept = download.drop_unfinished_day(prices, now=late_utc)
    assert kept.index.get_level_values("date").max() == pd.Timestamp("2024-03-07")


def test_download_retries_missing_tickers_once(monkeypatch):
    prices = make_prices("2023-01-02", "2023-03-31")
    calls = []

    def fake_fetch(tickers, start):
        calls.append(list(tickers))
        wanted = [t for t in tickers if not (t == "CCC" and len(calls) == 1)]  # CCC fails once
        return prices[prices.index.get_level_values("ticker").isin(wanted)]

    monkeypatch.setattr(download, "fetch", fake_fetch)
    result = download.download(TICKERS, "2023-01-02")

    assert calls == [TICKERS, ["CCC"]]
    pd.testing.assert_frame_equal(result, prices)


def test_download_fails_loudly_when_a_ticker_stays_missing(monkeypatch):
    prices = make_prices("2023-01-02", "2023-03-31")
    without_ccc = prices[prices.index.get_level_values("ticker") != "CCC"]
    monkeypatch.setattr(
        download,
        "fetch",
        lambda tickers, start: without_ccc.iloc[:0] if tickers == ["CCC"] else without_ccc,
    )
    with pytest.raises(RuntimeError, match="CCC"):
        download.download(TICKERS, "2023-01-02")


def test_download_main_writes_cache_and_meta(monkeypatch, tmp_path, capsys):
    prices = make_prices(tickers=UNIVERSE)
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path))
    monkeypatch.setattr(download, "fetch", lambda tickers, start: prices)

    assert download.main([]) == 0

    assert "checks: OK" in capsys.readouterr().out
    meta = json.loads((tmp_path / store.META_FILE).read_text())
    assert meta["tickers"] == UNIVERSE and meta["checks_ok"] is True
    assert meta["last_date"] == "2024-06-28"
    assert load_prices().index.get_level_values("ticker").nunique() == 50


# --- the cache ---------------------------------------------------------------------
def test_save_splits_the_cache_at_the_test_start(cache, tmp_path):
    open_part = pd.read_parquet(tmp_path / store.PRICES_FILE)
    sealed_part = pd.read_parquet(tmp_path / store.TEST_PRICES_FILE)
    assert open_part.index.get_level_values("date").max() < TEST_START
    assert sealed_part.index.get_level_values("date").min() >= TEST_START
    assert len(open_part) + len(sealed_part) == len(cache)
    assert not list(tmp_path.glob("*.tmp"))


def test_save_rejects_malformed_frames(tmp_path, prices):
    with pytest.raises(ValueError, match="index"):
        store.save_prices(prices.reset_index(), tmp_path)
    with pytest.raises(ValueError, match="missing columns"):
        store.save_prices(prices.drop(columns="volume"), tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        store.save_prices(pd.concat([prices, prices.iloc[:1]]), tmp_path)


# --- the loader ----------------------------------------------------------------------
def test_load_prices_shape_and_filters(cache):
    prices = load_prices()
    assert list(prices.index.names) == ["date", "ticker"]
    assert list(prices.columns) == ["open", "high", "low", "close", "volume"]
    assert prices.index.is_monotonic_increasing
    assert pd.api.types.is_datetime64_any_dtype(prices.index.get_level_values("date"))
    pd.testing.assert_frame_equal(prices, cache[cache.index.get_level_values("date") < TEST_START])

    subset = load_prices(["SPY", "AAA"], start="2021-01-04", end="2021-01-08")
    assert sorted(subset.index.get_level_values("ticker").unique()) == ["AAA", "SPY"]
    dates = subset.index.get_level_values("date")
    assert dates.min() == pd.Timestamp("2021-01-04") and dates.max() == pd.Timestamp("2021-01-08")
    assert len(subset) == 2 * 5

    assert len(load_prices("SPY", start="2021-01-04", end="2021-01-04")) == 1


def test_load_prices_errors(cache, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="NOPE"):
        load_prices(["SPY", "NOPE"])
    with pytest.raises(ValueError, match="after end"):
        load_prices(start="2022-01-01", end="2021-01-01")

    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path / "empty"))
    with pytest.raises(FileNotFoundError, match=r"python -m data\.download"):
        load_prices()


# --- the checks ------------------------------------------------------------------------
def test_clean_data_passes(prices):
    report = check_prices(prices, expected_tickers=TICKERS)
    assert report["ok"] is True
    assert report["summary"]["tickers"] == len(TICKERS)
    assert report["summary"]["first_date"] == "2018-01-01"
    assert "checks: OK" in format_report(report)


def test_missing_session_is_reported_as_a_gap(prices):
    broken = prices.drop(index=(pd.Timestamp("2021-06-15"), "BBB"))
    report = check_prices(broken)
    assert report["ok"] is False
    assert report["gaps"] == {"BBB": ["2021-06-15"]}


def test_unadjusted_split_is_reported(prices):
    broken = prices.copy()
    dates = broken.index.get_level_values("date")
    tickers = broken.index.get_level_values("ticker")
    # CCC "splits" 2-for-1 on 2021-06-15 and the history before it was not adjusted.
    after = (tickers == "CCC") & (dates >= "2021-06-15")
    broken.loc[after, ["open", "high", "low", "close"]] /= 2

    report = check_prices(broken)

    assert report["ok"] is False
    assert len(report["jumps"]) == 1
    jump = report["jumps"][0]
    assert (jump["ticker"], jump["date"]) == ("CCC", "2021-06-15")
    assert jump["looks_like"] == "2-for-1 split"
    assert 0.45 < jump["close_ratio"] < 0.55
    assert "possible unadjusted splits" in format_report(report)


def test_reverse_split_is_reported_even_right_after_a_gap(prices):
    broken = prices.copy()
    dates = broken.index.get_level_values("date")
    tickers = broken.index.get_level_values("ticker")
    after = (tickers == "DDD") & (dates >= "2021-06-15")
    broken.loc[after, ["open", "high", "low", "close"]] *= 8
    broken = broken.drop(index=(pd.Timestamp("2021-06-15"), "DDD"))  # the split day is missing

    report = check_prices(broken)

    assert report["gaps"] == {"DDD": ["2021-06-15"]}
    assert [(j["ticker"], j["date"]) for j in report["jumps"]] == [("DDD", "2021-06-16")]
    assert report["jumps"][0]["looks_like"] == "1-for-8 reverse split"


def test_bad_values_are_reported(prices):
    broken = prices.copy()
    broken.loc[(pd.Timestamp("2020-03-02"), "AAA"), "close"] = -1.0
    broken.loc[(pd.Timestamp("2020-03-03"), "BBB"), "high"] = (
        0.5 * broken.loc[(pd.Timestamp("2020-03-03"), "BBB"), "low"]
    )
    broken.loc[(pd.Timestamp("2020-03-04"), "CCC"), "volume"] = np.nan
    report = check_prices(broken)
    assert report["ok"] is False
    assert {(b["date"], b["ticker"]) for b in report["bad_values"]} == {
        ("2020-03-02", "AAA"),
        ("2020-03-03", "BBB"),
        ("2020-03-04", "CCC"),
    }


def test_coverage_problems_are_reported(prices):
    dates = prices.index.get_level_values("date")
    tickers = prices.index.get_level_values("ticker")
    broken = prices[
        ~((tickers == "EEE") & (dates < "2019-01-01"))  # EEE starts a year late
        & ~((tickers == "FFF") & (dates > "2024-03-01"))  # FFF stops early
        & ~((dates >= "2022-08-01") & (dates <= "2022-08-12"))  # two weeks missing for everyone
        & (tickers != "GGG")  # GGG is absent
    ]
    # A stray bar on a Saturday for a single ticker.
    stray = prices.loc[[(pd.Timestamp("2021-01-04"), "AAA")]].rename(
        index={pd.Timestamp("2021-01-04"): pd.Timestamp("2021-01-09")}, level="date"
    )
    broken = pd.concat([broken, stray, broken.iloc[:2]])  # and two duplicated rows

    report = check_prices(broken, expected_tickers=TICKERS)

    assert report["ok"] is False
    assert report["missing_tickers"] == ["GGG"]
    assert report["late_start"] == {"EEE": "2019-01-01"}
    assert report["early_end"] == {"FFF": "2024-03-01"}
    assert report["thin_dates"] == ["2021-01-09"]
    assert report["duplicates"] == 2
    assert report["calendar_gaps"] == [
        {"from": "2022-07-29", "to": "2022-08-15", "calendar_days": 17}
    ]
    assert report["gaps"] == {}  # the calendar hole is not blamed on each ticker
    text = format_report(report)
    assert "PROBLEMS FOUND" in text and "GGG" in text


def test_checks_cli_runs_on_the_open_cache(cache, capsys):
    # The synthetic cache shares only SPY with the 50-ticker universe, so it "fails".
    assert checks_main([]) == 1
    out = capsys.readouterr().out
    assert "missing tickers: 49" in out
    assert "2023-12-29" in out  # it only looked at the open period

    assert checks_main(["--include-test"]) == 2  # sealed: refused with a message
    assert "sealed test period" in capsys.readouterr().err


def test_download_does_not_print_details_of_the_sealed_period(monkeypatch, tmp_path, capsys):
    prices = make_prices(tickers=UNIVERSE)
    dates = prices.index.get_level_values("date")
    tickers = prices.index.get_level_values("ticker")
    # Something dramatic happens to AAPL inside the test period.
    spike = (tickers == "AAPL") & (dates >= "2024-03-12")
    prices.loc[spike, ["open", "high", "low", "close"]] *= 3
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path))
    monkeypatch.setattr(download, "fetch", lambda tickers, start: prices)

    assert download.main([]) == 1  # the problem is still signalled ...

    out = capsys.readouterr().out
    assert "sealed test period has data problems" in out
    assert "2024-03-12" not in out and "AAPL" not in out  # ... but not described
    assert json.loads((tmp_path / store.META_FILE).read_text())["checks_ok"] is False


# --- stocks and ETFs -----------------------------------------------------------------
def test_every_ticker_is_a_stock_or_an_etf():
    assert ASSET_GROUPS == ("stocks", "etfs")
    assert all(is_etf(ticker) for ticker in ETFS)
    assert not any(is_etf(ticker) for ticker in STOCKS)
    for ticker in UNIVERSE:
        assert in_group(ticker, "stocks") != in_group(ticker, "etfs")
    assert [t for t in UNIVERSE if in_group(t, "etfs")] == sorted(ETFS)
    # The funds that must never be ranked against stocks.
    assert all(in_group(ticker, "etfs") for ticker in ("TLT", "IEF", "GLD", "SPY"))
    # A ticker the list does not know (simulated data, say) counts as a stock.
    assert in_group("S07", "stocks") and not in_group("S07", "etfs")
    with pytest.raises(ValueError, match="asset group"):
        in_group("AAPL", "bonds")

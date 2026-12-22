"""Download daily adjusted OHLCV from Yahoo Finance into the parquet cache.

Run:  python -m data.download

Every run downloads the full history again. Adjusted prices change each time a
dividend is paid (the whole history is rescaled), so appending new days to an
old file would mix two adjustment bases.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from data import store
from data.checks import check_prices, format_report
from data.seal import TEST_START
from data.universe import DATA_START, UNIVERSE

_FIELDS = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
_EXCHANGE_TZ = "America/New_York"


def to_long(raw: pd.DataFrame) -> pd.DataFrame:
    """Reshape yfinance's wide table (columns = ticker x field) into the cache's long table.

    Accepts either column order, (ticker, field) or (field, ticker). Rows where
    a ticker has no close (it did not trade, or its download failed) are dropped.
    """
    if not isinstance(raw.columns, pd.MultiIndex) or raw.columns.nlevels != 2:
        raise ValueError("expected two column levels (ticker and field) from yfinance")
    if set(_FIELDS) & set(raw.columns.get_level_values(0)):
        raw = raw.swaplevel(axis=1)  # now (ticker, field)

    index = pd.DatetimeIndex(raw.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    raw = raw.set_axis(index.normalize(), axis=0)

    frames = {}
    for ticker in raw.columns.get_level_values(0).unique():
        frame = raw[ticker]
        missing = [field for field in _FIELDS if field not in frame.columns]
        if missing:
            raise ValueError(f"{ticker}: yfinance result has no {missing} column")
        frames[ticker] = frame[list(_FIELDS)].rename(columns=_FIELDS)
    long = pd.concat(frames, names=["ticker", "date"]).swaplevel().sort_index()
    long.columns.name = None
    long = long[long["close"].notna()]
    return long.astype("float64")


def drop_unfinished_day(prices: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop bars dated today or later, New York time.

    During the session Yahoo serves a bar for today whose "close" is only the
    latest trade. Keeping it would put a half-finished day into the cache.
    """
    now = pd.Timestamp.now(tz=_EXCHANGE_TZ) if now is None else pd.Timestamp(now)
    today = pd.Timestamp(now.date())
    return prices[prices.index.get_level_values("date") < today]


def fetch(tickers: list[str], start: str = DATA_START) -> pd.DataFrame:
    """Download adjusted daily bars for ``tickers`` from Yahoo Finance."""
    import yfinance as yf  # imported here so the rest of the package works offline

    raw = yf.download(
        list(tickers),
        start=start,
        auto_adjust=True,  # adjust open/high/low/close for splits and dividends
        actions=False,
        group_by="ticker",
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data (network problem or rate limit?)")
    return to_long(raw)


def download(tickers: list[str] | None = None, start: str = DATA_START) -> pd.DataFrame:
    """Fetch all tickers (default: the universe), retrying once the ones that came back empty."""
    tickers = list(UNIVERSE) if tickers is None else list(tickers)
    prices = fetch(tickers, start)
    missing = sorted(set(tickers) - set(prices.index.get_level_values("ticker")))
    if missing:
        print(f"retrying {len(missing)} tickers that came back empty: {missing}")
        prices = pd.concat([prices, fetch(missing, start)]).sort_index()
    still_missing = sorted(set(tickers) - set(prices.index.get_level_values("ticker")))
    if still_missing:
        raise RuntimeError(
            f"no data for {still_missing}. Nothing was saved; try again in a few minutes."
        )
    return drop_unfinished_day(prices)


def _write_meta(prices: pd.DataFrame, report: dict, directory: Path) -> None:
    import yfinance as yf

    dates = prices.index.get_level_values("date")
    meta = {
        "downloaded_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "source": f"Yahoo Finance via yfinance {yf.__version__}, auto_adjust=True",
        "first_date": dates.min().date().isoformat(),
        "last_date": dates.max().date().isoformat(),
        "tickers": sorted(prices.index.get_level_values("ticker").unique()),
        "rows": len(prices),
        "checks_ok": bool(report["ok"]),
    }
    (directory / store.META_FILE).write_text(json.dumps(meta, indent=2) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Download the price universe into the cache.")
    parser.add_argument("--start", default=DATA_START, help=f"first date (default {DATA_START})")
    args = parser.parse_args(argv)

    directory = store.data_dir()
    print(f"downloading {len(UNIVERSE)} tickers from {args.start} ...")
    prices = download(UNIVERSE, args.start)
    report = check_prices(prices, expected_tickers=UNIVERSE)
    # A cache built from another source (data/sharadar.py) is not overwritten:
    # it is moved aside with its logs, so nothing is lost by running this.
    moved = store.set_aside(directory, "Yahoo", when_unknown=False)
    if moved is not None:
        print(f"the cache that was there came from another source and was moved to {moved}")
    store.save_prices(prices, directory)
    _write_meta(prices, report, directory)

    # Print details for the open period only, so that running the download
    # does not show anyone what happened in the sealed test period.
    open_period = prices[prices.index.get_level_values("date") < TEST_START]
    open_report = check_prices(open_period, expected_tickers=UNIVERSE)
    print(format_report(open_report))
    print(f"saved to {directory}")
    if open_report["ok"] and not report["ok"]:
        print(
            "The sealed test period has data problems. They are not shown here; "
            "the owner can list them with `python -m data.checks --include-test`."
        )
    if not report["ok"]:
        print("The cache was written, but the problems need a look before you trust it.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

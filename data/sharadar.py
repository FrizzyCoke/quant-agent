"""Build the price cache from Sharadar: a larger stock list without survivorship bias.

Run:  python -m data.sharadar                  download the files, then build the cache
      python -m data.sharadar --skip-download  build from files already in data/raw/sharadar
      python -m data.sharadar --add-fundamentals
                                               add company financials to the cache that is
                                               there, without changing its prices
      python -m data.sharadar --fundamentals   download and build prices and financials
      python -m data.sharadar --add-events     add company events and insider trades to the
                                               cache that is there, likewise
      python -m data.sharadar --events         download and build prices and company events

The Yahoo cache (data/download.py) holds 40 companies that are large today. A
list picked that way has survivorship bias: every company on it is known, with
hindsight, to have done well enough to still be large. Sharadar's price table
(https://sharadar.com/docs/stocks) keeps the companies that shrank, were taken
over or went bankrupt, so the list can be rebuilt the way it would have looked
on each day.

What this builds
----------------
* **A tradable list that changes over time.** On the last trading day of each
  month, every US common stock is ranked by its median daily dollar volume
  (close x volume) over the year before. The top ``--size`` (default 1,500)
  are the tradable universe for the following month. Only data up to the
  ranking day is used, so the list for a month is known before the month
  begins. The largest 500 or so are the companies everyone follows; the next
  thousand are smaller, followed by fewer people, and cost more to trade.
* **A watchlist, for history.** A stock that enters the list needs earlier
  prices for its features. Showing all of its earlier prices would leak: a row
  would be in the table because of what the stock did later. So a ticker comes
  into view the day after it first ranks in the top ``--watchlist`` (default
  500 more than the size), stays in view until it stops trading, and is
  tradable only while it is in the top ``--size``. Everything in the table on
  a given day is there because of data from before that day.
* **How much each stock is traded.** The number each ranking used is kept in
  the column ``dollar_volume``: the median dollars traded per day over the
  year before the last month end. It is the same all month and known before
  the month begins. The referee's trading costs depend on it
  (referee/costs.py): a trade in a thinly traded stock costs more.
* **Total-return prices.** Open, high, low and close are adjusted for splits,
  cash dividends and spinoffs. Volume is adjusted the opposite way by the same
  factor, so that close x volume is the dollars that changed hands on the day.
  (Adjusting volume for splits only, as earlier versions did, leaves close x
  volume short by every dividend the stock paid afterwards. Set against a
  number in true dollars, such as ``dollar_volume``, that would tell a
  strategy on any day how much the stock was going to pay out.)
* **A final loss for companies that failed.** A stock that stops trading is
  marked at its last price, which is right for a takeover. For a bankruptcy
  the last exchange price overstates what holders got, so one more bar is added
  on the next trading day: -100% after a bankruptcy or liquidation, and -30%
  after a delisting forced by the exchange. The -30% is the average found by
  Shumway (1997, "The Delisting Bias in CRSP Data") for such delistings; it is
  a convention, not an observed price.

The result is written to the usual cache (``data.store``), with two more
columns, ``in_universe`` and ``dollar_volume``. The loader, the referee and
the research agent read it from there.

Company financials
------------------
Sharadar's fundamentals table (https://sharadar.com/docs/fundamentals, in the
Fundamentals and Bundle plans, not in Prices) has what each company reported
every quarter. ``--add-fundamentals`` and ``--fundamentals`` turn it into a
daily table next to the prices, with what was known of each company on each
day (``data.fundamentals`` has the rules and the columns). Only the rows
Sharadar marks "as reported" are read (dimensions ARQ and ART): the numbers
of the original filing, dated by the day it was filed with the SEC. The rows
that include later corrections (MRQ, MRT) are never read.

``--add-fundamentals`` leaves the prices alone. It builds them again in
memory from the files in data/raw/sharadar, checks that they are the prices in
the cache, and writes only the two financials files. So a cache keeps its
identity, and results made on it stay comparable. It needs the price files
the cache was built from: if they were downloaded again since, the prices
differ and the command says so.

Company events and insider trades
---------------------------------
Sharadar's events table (in the Fundamentals and Bundle plans) lists the
reports of material events each company filed, by day and kind, and its
insiders table (Investors and Bundle plans) the trades of directors and
officers in their own company's shares. ``--add-events`` and ``--events`` turn
both, with the industry of each company from the ticker list, into a daily
table next to the prices, the same way as the financials: ``data.events`` has
the rules and the columns, ``data.sharadar_events`` reads the files.
``--add-events`` leaves the prices alone and needs the price files the cache
was built from.

The data is licensed for personal use. It must not be committed or shared
(data/raw and data/cache are in .gitignore), and under Sharadar's terms a
subscriber who paid for less than twelve months deletes both folders within 30
days of cancelling. The API key is read from the ``SHARADAR_API_KEY``
environment variable or from ``.env``; it is sent to api.sharadar.com only and
is never written to disk or printed.
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import io
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from data import fundamentals as financials
from data import store
from data.checks import check_prices, format_report
from data.seal import TEST_START

API_URL = "https://api.sharadar.com/v1.0/data/{table}"
KEY_ENV_VAR = "SHARADAR_API_KEY"
ENV_FILE = Path(".env")
# The name of the price table, as the ``table`` column of the ticker list has it.
PRICE_TABLE = "stocks"
# Tables downloaded whole, after the ticker list. The small one goes first, so
# that a wrong key or plan fails before the large one starts.
WHOLE_TABLES = ("actions", "stocks")
# What each company reported, quarter by quarter. Not in the Prices plan.
FUNDAMENTALS_TABLE = "fundamentals"
# Sharadar's "as reported" views of that table: the numbers of the original
# filing, dated by the filing day. ARQ is one quarter, ART the last four
# quarters together. The other dimensions (MRQ, MRT, MRY) include later
# restatements and are dated by the end of the period, so they are never read.
QUARTER_DIMENSION, TRAILING_DIMENSION = "ARQ", "ART"
# Name of the helper column that carries the close adjusted for splits only
# out of ``build``, for the market value of a company. It is not stored.
SPLIT_CLOSE = "split_close"
# A report's own market value (Sharadar's, on the filing day) and ours may
# differ by this much before the report counts as a mismatch.
MARKETCAP_TOLERANCE = 0.05
# The plans that include each table that is not in the Prices plan, for the
# message when Sharadar refuses a download.
TABLE_PLANS = {
    FUNDAMENTALS_TABLE: "Fundamentals or Bundle",
    "events": "Fundamentals or Bundle",
    "insiders": "Investors or Bundle",
}
PAGE_ROWS = 100_000  # the most rows Sharadar's query interface returns at a time
_MAX_PAGES = 20
SOURCE = "Sharadar"

DEFAULT_START = "2007-01-01"  # three years before the first split, for long lookbacks
DEFAULT_SIZE = 1500
# The watchlist is this many ranks longer than the list. A longer one adds
# rows (the whole panel is in memory in every training run) and hardly any
# history: a stock that climbs onto the list was near it for months before,
# and a newly listed one has no earlier prices whatever the watchlist.
WATCHLIST_EXTRA = 500
# Raw prices are read from this long before ``start``: a year to rank on, and
# a year in which the watchlist fills up.
LEAD_IN = pd.Timedelta(days=730)

# How the cache's ``volume`` is adjusted, as meta.json records it. A cache
# without the entry was written before it existed, on the split-only basis.
VOLUME_BASIS = store.VOLUME_BASIS
SPLIT_VOLUME_BASIS = "adjusted for splits only"

RANK_WINDOW = 252  # trading days of dollar volume behind each ranking
RANK_MIN_DAYS = 126  # a stock needs this many of them to be ranked
ALIVE_DAYS = 5  # and a price within this many days of the ranking day

# Sharadar's ``category`` for ordinary shares of US companies. Secondary share
# classes are left out so that one company is not ranked twice; ADRs and
# Canadian listings are left out because their home market is elsewhere.
CATEGORIES = ("Domestic Common Stock", "Domestic Common Stock Primary Class")

# Return booked on the trading day after a stock's last bar, by the kind of
# delisting in Sharadar's ``actions`` table. Kinds not named here (takeovers,
# mergers, voluntary delistings) end at the last price.
DELISTING_RETURNS = {"bankruptcyliquidation": -1.0, "regulatorydelisting": -0.30}
# A price cannot be zero, so a total loss is stored as this share of the last price.
TOTAL_LOSS_FACTOR = 1e-4
# An action counts as the end of a stock when it is dated within this many days
# of the stock's last bar, before or after. Before: a delisting is announced
# while the stock still trades. After: it is recorded once trading has stopped,
# some days later for one forced by the exchange. The window is closed on both
# sides: the ticker's next action may be years later and about something else
# (a ticker that is used again, a liquidation long after a takeover), and
# without an end such a record, even one dated in the sealed test period, would
# rewrite the last return of a stock that ended long before.
DELISTING_MATCH_DAYS = 31

CHUNK_ROWS = 1_000_000
_PROGRESS_BYTES = 100 * 1024 * 1024


_NO_KEY = (
    f"No Sharadar API key found. Put {KEY_ENV_VAR}=... in .env (see .env.example) or set the "
    f"{KEY_ENV_VAR} environment variable. The key is on your account page at sharadar.com."
)


class SharadarError(RuntimeError):
    """The download or the files are not as expected. The message is safe to show."""


def raw_dir() -> Path:
    """Where the downloaded files are kept: ``data/raw/sharadar`` in the repo."""
    return Path(__file__).resolve().parent / "raw" / "sharadar"


# --- the API key and the download ---------------------------------------------
def read_key(env_file: Path = ENV_FILE) -> str | None:
    """The API key from the environment, else from a ``NAME=value`` line in ``.env``.

    None when there is no key, or only the stand-in from ``.env.example``.
    """
    key = os.environ.get(KEY_ENV_VAR, "").strip()
    if not key:
        try:
            raw = Path(env_file).read_bytes()
            # Windows editors and PowerShell's ">" may write a byte order mark,
            # or UTF-16. Either would otherwise hide the first line, or all of them.
            utf16 = raw.startswith((b"\xff\xfe", b"\xfe\xff"))
            try:
                text = raw.decode("utf-16" if utf16 else "utf-8-sig")
            except UnicodeDecodeError:
                # The machine's own code page (PowerShell's Set-Content, with an accent
                # somewhere in the file). Plain letters are the same bytes in all of them.
                text = raw.decode("latin-1")
            lines = text.splitlines()
        except OSError:
            lines = []
        for line in lines:
            name, _, value = line.strip().partition("=")
            if name.strip().removeprefix("export ").strip() == KEY_ENV_VAR:
                key = value.split(" #")[0].strip().strip("'\"")
    if not key or key.endswith("...") or "your-key" in key.lower():
        return None
    return key


def _scrub(text: str, key: str) -> str:
    return text.replace(key, "<key>") if key else text


def _cut_off(table: str, how_far: str = "") -> SharadarError:
    """What to say when a download ended before the whole answer had arrived."""
    return SharadarError(
        f"the '{table}' download was cut off{how_far}; run the same command again. Nothing of "
        "the unfinished file is kept, and the files already downloaded are."
    )


def _stated_length(response) -> int | None:
    """The number of bytes the server said its answer has, when it said."""
    try:
        return int(response.headers.get("Content-Length"))
    except (AttributeError, TypeError, ValueError):
        return None


@contextlib.contextmanager
def _response(table: str, key: str, query: dict, opener) -> Iterator:
    """Sharadar's answer to one request, open for reading.

    The request holds the key in its address, so nothing of an error is passed
    on except its status and the server's own words. Errors while the answer
    is read are turned into messages here too: they are raised inside the
    ``with`` block of the caller.
    """
    opener = urllib.request.urlopen if opener is None else opener
    address = f"{API_URL.format(table=table)}?{urllib.parse.urlencode({'api_key': key, **query})}"
    request = urllib.request.Request(address, headers={"User-Agent": "quant-agent"})
    try:
        with opener(request, timeout=120) as response:
            yield response
    except urllib.error.HTTPError as error:
        try:
            said = error.read(300).decode("utf-8", "replace").strip()
        except OSError:
            said = ""
        hint = ""
        if error.code in (401, 403):
            plan = TABLE_PLANS.get(table, "Prices or Bundle")
            hint = f" Check the key, and that the plan is {plan} with full history."
        raise SharadarError(
            f"Sharadar refused the '{table}' download (HTTP {error.code}). "
            f"{_scrub(said, key)}{hint}".strip()
        ) from None
    except http.client.HTTPException:
        # The connection closed before the answer was complete. Python reports
        # that as an IncompleteRead, which is not an OSError.
        raise _cut_off(table) from None
    except (urllib.error.URLError, OSError) as error:
        reason = getattr(error, "reason", error)
        raise SharadarError(
            f"the '{table}' download failed: {_scrub(str(reason), key)}. Try again; the "
            "files already downloaded are kept."
        ) from None


def _keep(part: Path, target: Path) -> Path:
    """Give a finished download its name, and remove an older copy in the other form.

    A table is kept as ``<table>.csv.zip`` or ``<table>.csv``. Two copies side
    by side would leave it open which one the build reads.
    """
    os.replace(part, target)
    for name in (f"{part.stem}.csv.zip", f"{part.stem}.csv"):
        if name != target.name:
            (target.parent / name).unlink(missing_ok=True)
    return target


def download_table(table: str, key: str, directory: Path, *, opener=None) -> Path:
    """Download one whole table into ``directory`` and return the file written.

    Sharadar answers a request for a whole table with a redirect to a zipped
    CSV (https://sharadar.com/docs/bulk). It needs the key of a paid plan. The
    file is written under a temporary name and renamed when complete, so a
    download that is cut off never leaves something that looks finished, and
    an older finished file stays as it was.
    """
    directory.mkdir(parents=True, exist_ok=True)
    part = directory / f"{table}.part"
    try:
        written, shown = 0, 0
        with _response(table, key, {"years": "full"}, opener) as response, part.open("wb") as out:
            expected = _stated_length(response)
            while block := response.read(1024 * 1024):
                out.write(block)
                written += len(block)
                if written - shown >= _PROGRESS_BYTES:
                    shown = written
                    print(f"  {table}: {written / 1e6:,.0f} MB", flush=True)
        # A connection that is closed early ends the reading above without an
        # error, like the end of the file. The size the server gave tells them apart.
        if expected is not None and written < expected:
            raise _cut_off(table, f" after {written:,} of {expected:,} bytes")
        if zipfile.is_zipfile(part):
            return _keep(part, directory / f"{table}.csv.zip")
        with part.open("rb") as handle:
            start = handle.read(300)
        if start.startswith(b"PK\x03\x04"):
            # It begins as a zip file and has no end: the same, from a server
            # that gave no size.
            raise _cut_off(table)
        head = start.decode("utf-8", "replace")
        first_line = head.strip().splitlines()[0].lower() if head.strip() else ""
        if "ticker" not in first_line:
            raise SharadarError(
                f"the '{table}' download is neither a zip file nor a CSV table. It starts "
                f"with: {_scrub(head[:200], key)!r}"
            )
        return _keep(part, directory / f"{table}.csv")
    finally:
        part.unlink(missing_ok=True)


def download_tickers(key: str, directory: Path, *, opener=None) -> Path:
    """Download the ticker list of the stock price table and return the file written.

    The list is small, so it is read through Sharadar's query interface
    (https://sharadar.com/docs/getting-started), ``PAGE_ROWS`` rows at a time.
    The rows are asked for in a fixed order: without one, two pages can
    overlap. Sharadar serves this table to any key.
    """
    directory.mkdir(parents=True, exist_ok=True)
    pages = []
    for number in range(_MAX_PAGES):
        query = {
            "table": PRICE_TABLE,
            "sort": "permaticker.asc",
            "format": "csv",
            "limit": PAGE_ROWS,
            "skip": number * PAGE_ROWS,
        }
        with _response("tickers", key, query, opener) as response:
            body = response.read()
        try:
            page = pd.read_csv(io.BytesIO(body), dtype=str, keep_default_na=False)
        except ValueError:  # includes pandas' own parser errors
            page = pd.DataFrame()
        if "ticker" not in {str(name).strip().lower() for name in page.columns}:
            head = body[:200].decode("utf-8", "replace")
            raise SharadarError(
                f"the 'tickers' download is not a CSV table. It starts with: {_scrub(head, key)!r}"
            )
        pages.append(page)
        if len(page) < PAGE_ROWS:
            break
    else:
        raise SharadarError(
            f"the 'tickers' download did not end after {_MAX_PAGES * PAGE_ROWS:,} rows"
        )
    table = pd.concat(pages, ignore_index=True)
    if table.empty:
        raise SharadarError("Sharadar's ticker list came back empty")
    part = directory / "tickers.part"
    try:
        table.to_csv(part, index=False)
        return _keep(part, directory / "tickers.csv")
    finally:
        part.unlink(missing_ok=True)


def has_raw(directory: Path, table: str) -> bool:
    """Whether the downloaded file of a table is there."""
    return any((directory / f"{table}{ending}").is_file() for ending in (".csv.zip", ".csv"))


def find_raw(directory: Path, table: str) -> Path:
    """The downloaded file of a table: ``<table>.csv.zip`` or ``<table>.csv``."""
    for name in (f"{table}.csv.zip", f"{table}.csv"):
        if (directory / name).is_file():
            return directory / name
    raise SharadarError(
        f"no {table}.csv.zip in {directory}. Run without --skip-download, or download the "
        f"'{table}' table from https://sharadar.com/docs/bulk and put the file there."
    )


# --- reading the files ----------------------------------------------------------
@contextlib.contextmanager
def _open_csv(path: Path) -> Iterator:
    """The CSV inside a downloaded file, as a binary stream."""
    if not zipfile.is_zipfile(path):
        with path.open("rb") as handle:
            yield handle
        return
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(names) != 1:
            raise SharadarError(f"{path.name} should hold one CSV file, found {names}")
        with archive.open(names[0]) as handle:
            yield handle


# Columns read as text. Everything else is a number.
_TEXT_COLUMNS = frozenset(
    {
        "ticker",
        "date",
        "action",
        "table",
        "category",
        "dimension",
        "datekey",
        "reportperiod",
        "calendardate",
        # The events and insiders tables, and the industry of a company.
        "eventcodes",
        "ownername",
        "isdirector",
        "isofficer",
        "transactiondate",
        "securityadcode",
        "transactioncode",
        "siccode",
        "sector",
        "famaindustry",
    }
)


def _column_names(path: Path) -> set[str]:
    """The names of a table's columns, lower case."""
    with _open_csv(path) as handle:
        return {str(name).strip().lower() for name in pd.read_csv(handle, nrows=0).columns}


def _chunks(path: Path, wanted: tuple[str, ...], chunk_rows: int = CHUNK_ROWS) -> Iterator:
    """Yield the ``wanted`` columns of a table in pieces, with lower-case names.

    Empty cells become NaN and nothing else does: pandas would otherwise read
    the ticker "NA" as a missing value.
    """
    with _open_csv(path) as handle:
        header = list(pd.read_csv(handle, nrows=0).columns)
    names = {name.strip().lower(): name for name in header}
    missing = [name for name in wanted if name not in names]
    if missing:
        raise SharadarError(
            f"{path.name} has no {missing} column. Its columns are {sorted(names)}, which "
            "are not the ones documented at https://sharadar.com/docs, so it cannot be read."
        )
    with _open_csv(path) as handle:
        reader = pd.read_csv(
            handle,
            usecols=[names[name] for name in wanted],
            dtype={names[name]: str for name in wanted if name in _TEXT_COLUMNS},
            keep_default_na=False,
            na_values=[""],
            chunksize=chunk_rows,
        )
        for chunk in reader:
            chunk.columns = [name.strip().lower() for name in chunk.columns]
            yield chunk


def _numbers(column: pd.Series) -> np.ndarray:
    return pd.to_numeric(column, errors="coerce").to_numpy(dtype="float64")


def _days(column: pd.Series, path: Path) -> np.ndarray:
    try:
        return pd.to_datetime(column, format="%Y-%m-%d").to_numpy(dtype="datetime64[D]")
    except (ValueError, TypeError) as error:
        raise SharadarError(f"{path.name} has dates that are not YYYY-MM-DD: {error}") from None


def eligible_tickers(path: Path, categories: tuple[str, ...] = CATEGORIES) -> list[str]:
    """Tickers of the price table whose ``category`` is one of ``categories``, sorted."""
    frame = pd.concat(list(_chunks(path, ("table", "ticker", "category"))), ignore_index=True)
    # "SEP" is the name of the same table in Sharadar's feed on Nasdaq Data Link.
    in_prices = frame[frame["table"].str.strip().str.lower().isin({PRICE_TABLE, "sep"})]
    if in_prices.empty:
        found = sorted(frame["table"].dropna().unique())[:10]
        raise SharadarError(
            f"{path.name} lists no ticker of the stock price table (its 'table' column "
            f"holds {found})"
        )
    chosen = in_prices[in_prices["category"].isin(categories)]
    if chosen.empty:
        found = sorted(in_prices["category"].dropna().unique())[:20]
        raise SharadarError(
            f"{path.name} has no ticker in the categories {list(categories)}; it has {found}"
        )
    return sorted(chosen["ticker"].dropna().unique())


def daily_dollar_volume(path: Path, tickers: list[str], first: pd.Timestamp) -> pd.DataFrame:
    """Dollar volume (close x volume) per day and ticker from ``first`` on: dates x tickers.

    Close and volume are both adjusted for splits, in opposite directions, so
    their product is the dollars that changed hands on the day. A day without
    a row, or with a price that is missing or not positive, is NaN.
    """
    columns = pd.Index(tickers)
    first_day = np.datetime64(pd.Timestamp(first).date(), "D")
    days, codes, values = [], [], []
    for chunk in _chunks(path, ("ticker", "date", "close", "volume")):
        code = columns.get_indexer(chunk["ticker"])
        chunk, code = chunk[code >= 0], code[code >= 0]
        if chunk.empty:
            continue
        day = _days(chunk["date"], path)
        close, volume = _numbers(chunk["close"]), _numbers(chunk["volume"])
        keep = (day >= first_day) & (close > 0) & (volume >= 0)
        days.append(day[keep])
        codes.append(code[keep].astype("int32"))
        values.append((close[keep] * volume[keep]).astype("float32"))
    if not days or not sum(map(len, days)):
        raise SharadarError(
            f"{path.name} has no usable rows from {pd.Timestamp(first).date()} on for the "
            "chosen tickers. A plan with 5 or 10 years of history does not reach back far "
            "enough: the build needs full history."
        )
    day, code, value = np.concatenate(days), np.concatenate(codes), np.concatenate(values)
    calendar, position = np.unique(day, return_inverse=True)
    wide = np.full((len(calendar), len(columns)), np.nan, dtype="float32")
    wide[position, code] = value
    frame = pd.DataFrame(wide, index=pd.DatetimeIndex(calendar).as_unit("ns"), columns=columns)
    frame.index.name, frame.columns.name = "date", "ticker"
    return frame.loc[:, frame.notna().any(axis=0)]


def trading_days(dollar_volume: pd.DataFrame) -> pd.DatetimeIndex:
    """The days on which the market was open: those with at least half the usual number of rows.

    A handful of bars dated on a holiday must not become a session of their own.
    """
    count = dollar_volume.notna().sum(axis=1)
    return dollar_volume.index[(count >= 0.5 * count.median()).to_numpy()]


# --- the point-in-time universe -----------------------------------------------
def month_end_positions(calendar: pd.DatetimeIndex) -> np.ndarray:
    """Positions of the last trading day of every month that is complete in ``calendar``.

    The last month is left out: whether its final day in the data is the last
    trading day of the month cannot be known from the data.
    """
    months = calendar.to_period("M")
    return np.flatnonzero(months[1:] != months[:-1])


def _rank_month_ends(
    dollar_volume: pd.DataFrame, window: int, min_days: int, alive_days: int
) -> tuple[np.ndarray, np.ndarray]:
    """The month-end rankings: their positions in the calendar, and what each ranks on.

    The second value has one row per ranking and one column per ticker: the
    ticker's median dollar volume over the ``window`` days up to the ranking
    day, NaN for a ticker that is not ranked that month.
    """
    values = dollar_volume.to_numpy(dtype="float32")
    ends = month_end_positions(dollar_volume.index)
    medians = np.full((len(ends), values.shape[1]), np.nan)
    for k, end in enumerate(ends):
        block = values[max(0, end - window + 1) : end + 1]
        present = np.isfinite(block)
        ranked = (present.sum(axis=0) >= min_days) & present[-alive_days:].any(axis=0)
        if ranked.any():
            medians[k, ranked] = np.nanmedian(block[:, ranked], axis=0)
    return ends, medians


def _lists(
    ends: np.ndarray, medians: np.ndarray, n_days: int, size: int, watchlist: int
) -> tuple[np.ndarray, np.ndarray]:
    """``member`` and ``in_view`` of ``point_in_time_universe``, as arrays."""
    n_tickers = medians.shape[1]
    member = np.zeros((n_days, n_tickers), dtype=bool)
    in_view = np.zeros((n_days, n_tickers), dtype=bool)
    seen = np.zeros(n_tickers, dtype=bool)
    for k, end in enumerate(ends):
        ranked = np.isfinite(medians[k])
        if ranked.any():
            median = np.where(ranked, medians[k], -np.inf)
            # Stable sort: equal volumes are ordered by ticker, so a rebuild
            # from the same files gives the same list.
            rank = np.empty(n_tickers, dtype=np.int64)
            rank[np.argsort(-median, kind="stable")] = np.arange(n_tickers)
            seen |= ranked & (rank < watchlist)
            top = ranked & (rank < size)
        else:
            top = np.zeros(n_tickers, dtype=bool)
        until = ends[k + 1] if k + 1 < len(ends) else n_days - 1
        member[end + 1 : until + 1] = top
        in_view[end + 1 : until + 1] = seen
    return member, in_view


def point_in_time_universe(
    dollar_volume: pd.DataFrame,
    size: int,
    watchlist: int,
    *,
    window: int = RANK_WINDOW,
    min_days: int = RANK_MIN_DAYS,
    alive_days: int = ALIVE_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Which tickers are tradable, and which are in view, on each day.

    ``dollar_volume`` is a dates x tickers table on the trading calendar. On
    the last trading day of each month the tickers are ranked by their median
    dollar volume over the last ``window`` days. A ticker is ranked only if it
    has ``min_days`` of them and a price in the last ``alive_days`` (so not
    one that has just stopped trading). From the next trading day until the
    next ranking:

    * ``member`` is True for the top ``size``: the tradable universe.
    * ``in_view`` is True for every ticker that has ranked in the top
      ``watchlist`` at this or any earlier ranking.

    Both are dates x tickers tables of booleans. A row depends only on data
    dated before it. Before the first ranking takes effect both are False.
    """
    if not 1 <= size <= watchlist:
        raise ValueError(f"need 1 <= size <= watchlist, got size={size}, watchlist={watchlist}")
    ends, medians = _rank_month_ends(dollar_volume, window, min_days, alive_days)
    member, in_view = _lists(ends, medians, len(dollar_volume), size, watchlist)

    def frame(table: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(table, index=dollar_volume.index, columns=dollar_volume.columns)

    return frame(member), frame(in_view)


def ranked_dollar_volume(
    dollar_volume: pd.DataFrame,
    *,
    window: int = RANK_WINDOW,
    min_days: int = RANK_MIN_DAYS,
    alive_days: int = ALIVE_DAYS,
) -> pd.DataFrame:
    """How much each ticker is traded, as it was known on each day: dates x tickers.

    The value on a day is the number the last ranking before it used: the
    ticker's median daily dollar volume over the ``window`` days up to the
    last trading day of the month before (see ``point_in_time_universe``). So
    it is the same all month and depends only on data dated before the day.
    NaN where the ticker was not ranked that month, and before the first
    ranking.
    """
    ends, medians = _rank_month_ends(dollar_volume, window, min_days, alive_days)
    return _spread_over_days(ends, medians, dollar_volume.index, dollar_volume.columns)


def _spread_over_days(
    ends: np.ndarray, medians: np.ndarray, calendar: pd.DatetimeIndex, tickers: pd.Index
) -> pd.DataFrame:
    """The rankings' medians as a dates x tickers table: each day has its last ranking's."""
    n_days = len(calendar)
    table = np.full((n_days, len(tickers)), np.nan, dtype="float32")
    for k, end in enumerate(ends):
        until = ends[k + 1] if k + 1 < len(ends) else n_days - 1
        table[end + 1 : until + 1] = medians[k]
    return pd.DataFrame(table, index=calendar, columns=tickers)


# --- the price panel ------------------------------------------------------------
def read_bars(
    path: Path,
    member: pd.DataFrame,
    in_view: pd.DataFrame,
    start: pd.Timestamp,
    *,
    split_close: bool = False,
    known_volume: pd.DataFrame | None = None,
    dividend_adjusted_volume: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Adjusted daily bars of every (day, ticker) that is in view, from ``start`` on.

    Returns the long (date, ticker) table with the cache's columns plus
    ``in_universe``, and counts of the rows that were repaired or dropped.
    With ``split_close`` the table has one more column, ``SPLIT_CLOSE``: the
    close adjusted for splits only, which the financials need and the cache
    does not store. With ``known_volume`` (the table of
    ``ranked_dollar_volume``, on the days of ``in_view`` and with a column for
    every ticker that is ever in view) it has the column ``dollar_volume``.

    Volume is divided by the factor the prices are multiplied by, so that
    close x volume is the dollars traded. ``dividend_adjusted_volume=False``
    gives the volume of earlier versions, adjusted for splits only; it is
    there to rebuild a cache those versions wrote.
    """
    calendar = in_view.index
    kept = in_view.columns[in_view.to_numpy().any(axis=0)]
    in_view_at = in_view[kept].to_numpy()
    member_at = member[kept].to_numpy()
    if known_volume is not None:
        if not known_volume.index.equals(calendar) or kept.difference(known_volume.columns).size:
            raise ValueError("known_volume must cover the days and tickers of the stock list")
        volume_at = known_volume.reindex(columns=kept).to_numpy()
    start_day = np.datetime64(pd.Timestamp(start).date(), "D")
    notes = {"rows_without_price": 0, "rows_off_calendar": 0, "open_high_low_filled": 0}
    pieces = []
    wanted = ("ticker", "date", "open", "high", "low", "close", "volume", "closeadj")
    for chunk in _chunks(path, wanted):
        code = kept.get_indexer(chunk["ticker"])
        chunk, code = chunk[code >= 0], code[code >= 0]
        if chunk.empty:
            continue
        day = _days(chunk["date"], path)
        position = calendar.get_indexer(pd.DatetimeIndex(day).as_unit("ns"))
        on_calendar = position >= 0
        notes["rows_off_calendar"] += int(((day >= start_day) & ~on_calendar).sum())
        keep = on_calendar & (day >= start_day)
        keep[keep] = in_view_at[position[keep], code[keep]]
        if not keep.any():
            continue
        chunk, code, position = chunk[keep], code[keep], position[keep]
        close, adjusted = _numbers(chunk["close"]), _numbers(chunk["closeadj"])
        priced = (close > 0) & (adjusted > 0) & np.isfinite(close) & np.isfinite(adjusted)
        notes["rows_without_price"] += int((~priced).sum())
        # ``closeadj`` is the close adjusted for dividends and spinoffs as well
        # as splits. The same factor turns the rest of the bar into total-return prices.
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = adjusted / close
        bars = {}
        for name in ("open", "high", "low"):
            value = _numbers(chunk[name]) * factor
            unusable = priced & ~((value > 0) & np.isfinite(value))
            notes["open_high_low_filled"] += int(unusable.sum())
            bars[name] = np.where(unusable, adjusted, value)
        bars["close"] = adjusted
        shares = np.nan_to_num(_numbers(chunk["volume"]), nan=0.0).clip(min=0.0)
        if dividend_adjusted_volume:
            # The inverse of the price factor: close x volume stays the day's
            # true dollars, whatever the stock paid out later.
            with np.errstate(divide="ignore", invalid="ignore"):
                shares = np.where(priced, shares / factor, 0.0)
        bars["volume"] = shares
        bars[store.UNIVERSE_COLUMN] = member_at[position, code]
        if known_volume is not None:
            bars[store.DOLLAR_VOLUME_COLUMN] = volume_at[position, code].astype("float64")
        if split_close:
            bars[SPLIT_CLOSE] = close.astype("float32")
        piece = pd.DataFrame(bars)
        piece.insert(0, "ticker", kept[code])
        piece.insert(0, "date", calendar[position])
        pieces.append(piece[priced])
    if not pieces:
        raise SharadarError("no price rows were in view; the stock list came out empty")
    prices = pd.concat(pieces, ignore_index=True)
    before = len(prices)
    prices = prices.drop_duplicates(["date", "ticker"], keep="last")
    notes["duplicate_rows"] = before - len(prices)
    prices = prices.set_index(["date", "ticker"]).sort_index()
    return prices, notes


def read_delistings(path: Path, tickers) -> pd.DataFrame:
    """Rows of the actions table that end a stock with a loss: date, ticker, action."""
    wanted = set(tickers)
    pieces = []
    for chunk in _chunks(path, ("date", "action", "ticker")):
        chunk = chunk[chunk["action"].isin(DELISTING_RETURNS) & chunk["ticker"].isin(wanted)]
        if not chunk.empty:
            chunk = chunk.assign(date=pd.DatetimeIndex(_days(chunk["date"], path)).as_unit("ns"))
            pieces.append(chunk)
    if not pieces:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "action": [], "ticker": []})
    return pd.concat(pieces, ignore_index=True)


def add_delisting_bars(
    prices: pd.DataFrame, delistings: pd.DataFrame, calendar: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give each stock that ended in failure one last bar that books the loss.

    ``delistings`` has the columns date, ticker and action. A stock gets a
    bar when its last price is before the end of the data and an action named
    in ``DELISTING_RETURNS`` is dated within ``DELISTING_MATCH_DAYS`` of that
    last price, before or after it. With several such actions the largest
    loss counts. The bar is dated on the next trading day, is flat (open =
    high = low = close), has no volume and is not tradable.

    Returns the prices with the bars added, and one row per added bar:
    ticker, last_bar, action, delisting_return, bar_date.
    """
    table_columns = ["ticker", "last_bar", "action", "delisting_return", "bar_date"]
    has_volume = store.DOLLAR_VOLUME_COLUMN in prices.columns
    carried = ["close", store.DOLLAR_VOLUME_COLUMN] if has_volume else ["close"]
    last = (
        prices[carried]
        .reset_index()
        .sort_values(["ticker", "date"])
        .groupby("ticker", sort=False)
        .tail(1)
        .rename(columns={"date": "last_bar", "close": "last_close"})
    )
    last = last[last["last_bar"] < calendar[-1]]
    ended = last.merge(delistings, on="ticker")
    window = pd.Timedelta(days=DELISTING_MATCH_DAYS)
    ended = ended[
        (ended["date"] >= ended["last_bar"] - window)
        & (ended["date"] <= ended["last_bar"] + window)
    ].copy()
    if ended.empty:
        return prices, pd.DataFrame(columns=table_columns)
    ended["delisting_return"] = ended["action"].map(DELISTING_RETURNS)
    ended = ended.sort_values(["ticker", "delisting_return", "action"]).groupby("ticker").head(1)
    ended["bar_date"] = calendar[calendar.searchsorted(ended["last_bar"].to_numpy(), side="right")]
    price = ended["last_close"] * np.maximum(1.0 + ended["delisting_return"], TOTAL_LOSS_FACTOR)
    bars = pd.DataFrame(
        {
            "open": price.to_numpy(),
            "high": price.to_numpy(),
            "low": price.to_numpy(),
            "close": price.to_numpy(),
            "volume": 0.0,
            store.UNIVERSE_COLUMN: False,
        },
        index=pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex(ended["bar_date"]), ended["ticker"]], names=store.INDEX_NAMES
        ),
    )
    if has_volume:
        # What was known of the stock on its last real bar. The loss is in
        # the bar's price; closing the position pays the stock's usual rate
        # (referee/costs.py), as it does for a stock that just stops trading.
        bars[store.DOLLAR_VOLUME_COLUMN] = ended[store.DOLLAR_VOLUME_COLUMN].to_numpy()
    # A helper column the prices may carry (``SPLIT_CLOSE``) is missing on these
    # bars. Same types on both sides, so that the missing column decides none.
    bars = bars.reindex(columns=prices.columns).astype(prices.dtypes.to_dict())
    combined = pd.concat([prices, bars]).sort_index()
    return combined, ended[table_columns].reset_index(drop=True)


def build(
    directory: Path,
    *,
    start: str = DEFAULT_START,
    size: int = DEFAULT_SIZE,
    watchlist: int | None = None,
    categories: tuple[str, ...] = CATEGORIES,
    split_close: bool = False,
    dividend_adjusted_volume: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Build the price panel from the downloaded files in ``directory``.

    Returns the long (date, ticker) table, ready for ``store.save_prices``,
    and a summary of how it was made. With ``split_close`` the table carries
    the helper column ``SPLIT_CLOSE`` (see ``read_bars``), to be taken off
    before it is saved. ``dividend_adjusted_volume=False`` builds the volume
    as earlier versions did (see ``read_bars``).
    """
    start_stamp = pd.Timestamp(start)
    watchlist = size + WATCHLIST_EXTRA if watchlist is None else watchlist
    stocks = find_raw(directory, "stocks")
    tickers = eligible_tickers(find_raw(directory, "tickers"), categories)
    print(f"ranking {len(tickers):,} US common stocks by dollar volume ...", flush=True)
    volume = daily_dollar_volume(stocks, tickers, start_stamp - LEAD_IN)
    volume = volume.loc[trading_days(volume)]
    if not 1 <= size <= watchlist:
        raise ValueError(f"need 1 <= size <= watchlist, got size={size}, watchlist={watchlist}")
    # One pass over the month ends gives the two lists and the dollar volume
    # each ranking used, which is stored with the prices.
    calendar, names = volume.index, volume.columns
    ends, medians = _rank_month_ends(volume, RANK_WINDOW, RANK_MIN_DAYS, ALIVE_DAYS)
    del volume
    lists = _lists(ends, medians, len(calendar), size, watchlist)
    member, in_view = (pd.DataFrame(table, index=calendar, columns=names) for table in lists)
    # Only for the tickers that are ever in view: a third of them, or fewer.
    ever = lists[1].any(axis=0)
    known_volume = _spread_over_days(ends, medians[:, ever], calendar, names[ever])
    del medians, lists
    print("reading the prices of the stocks in view ...", flush=True)
    prices, notes = read_bars(
        stocks,
        member,
        in_view,
        start_stamp,
        split_close=split_close,
        known_volume=known_volume,
        dividend_adjusted_volume=dividend_adjusted_volume,
    )
    del known_volume
    delistings = read_delistings(find_raw(directory, "actions"), prices.index.unique("ticker"))
    prices, losses = add_delisting_bars(prices, delistings, calendar)

    dates = prices.index.get_level_values("date")
    tradable_per_day = prices[store.UNIVERSE_COLUMN].groupby(level="date").sum()
    # How much the stocks on the list are traded, before the test period: per
    # day the least and the middle one, then the median of those over the days.
    on_list = prices.loc[
        prices[store.UNIVERSE_COLUMN].to_numpy() & (dates < TEST_START), store.DOLLAR_VOLUME_COLUMN
    ]
    per_day = on_list.groupby(level="date").agg(["min", "median"]).median()
    # Details are given for the open period only, as in data/download.py: a
    # build must not show anyone what happened in the sealed test period.
    open_losses = losses[losses["bar_date"] < TEST_START]
    summary = {
        "start": start_stamp.date().isoformat(),
        "universe_size": size,
        "watchlist_size": watchlist,
        "categories": list(categories),
        "first_date": dates.min().date().isoformat(),
        "last_date": dates.max().date().isoformat(),
        "rows": len(prices),
        "tickers_before_test": int(prices[dates < TEST_START].index.unique("ticker").size),
        "tradable_per_day_median": float(tradable_per_day.median()),
        "tradable_per_day_min": int(tradable_per_day.min()),
        "volume": VOLUME_BASIS if dividend_adjusted_volume else SPLIT_VOLUME_BASIS,
        "dollar_volume_least_traded": _dollars(per_day["min"]),
        "dollar_volume_middle": _dollars(per_day["median"]),
        "delisting_returns": dict(DELISTING_RETURNS),
        "final_losses_before_test": {
            action: sorted(group["ticker"])
            for action, group in open_losses.groupby("action", sort=True)
        },
        "repairs": notes,
    }
    return prices, summary


def _dollars(value) -> float | None:
    """A dollar amount for meta.json: a plain number, or None when there is none."""
    return float(value) if np.isfinite(value) else None


# --- company financials ---------------------------------------------------------
# Money columns Sharadar gives in the reporting currency only. They are
# converted with the rate the same row uses for its own dollar columns.
_REPORTING_CURRENCY = ("gp", "opinc", "ncfo", "capex", "assets")
_REPORT_NUMBERS = (
    "revenue",
    "revenueusd",
    "netinccmnusd",
    "equity",
    "equityusd",
    "debtusd",
    "cashnequsd",
    "sharesbas",
    "sharefactor",
    "marketcap",
    *_REPORTING_CURRENCY,
)


def _dollar_rate(raw: pd.DataFrame) -> np.ndarray:
    """Dollars per unit of the currency each row reports in.

    Taken from the row itself: its sales in dollars over its sales as
    reported, or the same for equity when it has no sales. 1 when neither
    says, which is right for nearly every US company.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        by_sales = raw["revenueusd"].to_numpy() / raw["revenue"].to_numpy()
        by_equity = raw["equityusd"].to_numpy() / raw["equity"].to_numpy()
    rate = np.where(np.isfinite(by_sales) & (by_sales > 0), by_sales, np.nan)
    rate = np.where(np.isnan(rate) & np.isfinite(by_equity) & (by_equity > 0), by_equity, rate)
    return np.where(np.isnan(rate), 1.0, rate)


def read_reports(path: Path, tickers) -> tuple[pd.DataFrame, dict]:
    """The quarterly reports of ``tickers`` as first filed, from the fundamentals table.

    Returns the table ``data.fundamentals.point_in_time`` describes, plus a
    column ``marketcap_filed`` (Sharadar's own market value on the filing
    day, for a cross-check), and counts of what was read.

    Only the "as reported" rows are read. A quarter row (ARQ) gives the
    quarter's own sales and income, the balance sheet and the share count; the
    trailing row (ART) of the same filing gives the sums over the last four
    quarters. In both, Sharadar's ``date`` is the day the report was filed
    with the SEC (``datekey`` in older files), ``reportperiod`` the last day
    of the fiscal quarter and ``calendardate`` the calendar quarter it is
    counted as.
    """
    names = _column_names(path)
    filed = "date" if "date" in names else "datekey"
    wanted = ("ticker", "dimension", filed, "reportperiod", "calendardate", *_REPORT_NUMBERS)
    chosen = set(tickers)
    dimensions = (QUARTER_DIMENSION, TRAILING_DIMENSION)
    pieces = []
    for chunk in _chunks(path, wanted, chunk_rows=200_000):
        chunk = chunk[chunk["dimension"].isin(dimensions) & chunk["ticker"].isin(chosen)]
        if not chunk.empty:
            pieces.append(chunk)
    if not pieces:
        raise SharadarError(
            f"{path.name} has no {QUARTER_DIMENSION} or {TRAILING_DIMENSION} rows for the stocks "
            "in the price cache, so there are no reports to use"
        )
    raw = pd.concat(pieces, ignore_index=True)
    for name in _REPORT_NUMBERS:
        raw[name] = _numbers(raw[name])
    raw = raw.assign(
        filed=pd.DatetimeIndex(_days(raw[filed], path)).as_unit("ns"),
        period=pd.DatetimeIndex(_days(raw["reportperiod"], path)).as_unit("ns"),
        quarter=pd.DatetimeIndex(_days(raw["calendardate"], path)).as_unit("ns"),
    )
    raw = raw.dropna(subset=["filed", "period", "quarter"])
    rate = _dollar_rate(raw)
    for name in _REPORTING_CURRENCY:
        raw[name] = raw[name] * rate
    keys = ["ticker", "filed", "period"]

    quarter = raw[raw["dimension"] == QUARTER_DIMENSION]
    not_dollars = int(
        (np.abs(rate[(raw["dimension"] == QUARTER_DIMENSION).to_numpy()] - 1) > 1e-6).sum()
    )
    shares = quarter["sharesbas"] * quarter["sharefactor"].fillna(1.0)
    reports = pd.DataFrame(
        {
            "ticker": quarter["ticker"],
            "filed": quarter["filed"],
            "period": quarter["period"],
            "quarter": quarter["quarter"],
            "revenue_q": quarter["revenueusd"],
            "netinc_q": quarter["netinccmnusd"],
            "assets": quarter["assets"],
            "equity": quarter["equityusd"],
            "debt": quarter["debtusd"],
            "cash": quarter["cashnequsd"],
            "shares": shares.where(shares > 0),
            "marketcap_filed": quarter["marketcap"],
        }
    )
    trailing = raw[raw["dimension"] == TRAILING_DIMENSION].drop_duplicates(keys, keep="last")
    trailing = trailing[[*keys, "revenueusd", "gp", "opinc", "netinccmnusd", "ncfo", "capex"]]
    trailing = trailing.rename(columns={"revenueusd": "revenue", "netinccmnusd": "netinc"})
    reports = reports.merge(trailing.assign(has_trailing=True), on=keys, how="left")
    notes = {
        "quarter_rows": len(reports),
        "without_trailing_row": int(reports.pop("has_trailing").isna().sum()),
        "not_in_dollars": not_dollars,
    }
    return reports, notes


def marketcap_mismatches(
    prices: pd.DataFrame, reports: pd.DataFrame, split_close: pd.Series
) -> tuple[int, int]:
    """How many reports disagree with Sharadar's own market value on the filing day.

    Sharadar gives each report the company's market value on the day it was
    filed: its share count times that day's split-adjusted close. Share count
    times the close from the price file must give the same number. If it does
    not for many reports, the two files are on different split bases (one was
    downloaded after a split the other does not know of), and the market
    values built from them would be wrong. Returns (compared, mismatched).
    """
    close = split_close.rename("close").reset_index()
    close["ticker"] = close["ticker"].astype(str)
    at_filing = reports[["ticker", "filed", "shares", "marketcap_filed"]].merge(
        close, left_on=["ticker", "filed"], right_on=["ticker", "date"]
    )
    ours = at_filing["shares"] * at_filing["close"].astype("float64")
    theirs = at_filing["marketcap_filed"]
    comparable = (ours > 0) & (theirs > 0)
    off = (ours[comparable] / theirs[comparable] - 1).abs() > MARKETCAP_TOLERANCE
    return int(comparable.sum()), int(off.sum())


def build_fundamentals(
    directory: Path, prices: pd.DataFrame, split_close: pd.Series
) -> tuple[pd.DataFrame, dict]:
    """Build the daily financials for ``prices`` from the fundamentals file in ``directory``.

    ``prices`` is the panel ``build`` returns and ``split_close`` its helper
    column. Returns the table for ``store.save_fundamentals`` and a summary.
    The finished table is put through ``data.fundamentals.check_point_in_time``
    and is not returned if it fails.
    """
    path = find_raw(directory, FUNDAMENTALS_TABLE)
    print("reading the company reports ...", flush=True)
    reports, notes = read_reports(path, prices.index.unique("ticker"))
    # Counted over the open period only, like everything else that is printed.
    compared, mismatched = marketcap_mismatches(
        prices, reports[reports["filed"] < TEST_START], split_close
    )
    print("placing each report on the days it was known ...", flush=True)
    panel, placed = financials.build_panel(prices, reports, split_close)
    check = financials.check_point_in_time(prices, reports, panel, split_close)
    if not check["ok"]:
        raise SharadarError(
            "the financials failed the point-in-time check: rows change when later reports "
            f"are hidden ({check['violations'][:2]}). Nothing was written. This is a bug in "
            "the build, not in your files: please report it."
        )

    dates = prices.index.get_level_values("date")
    before_test = dates < TEST_START
    open_panel = panel[before_test]
    listed = prices.loc[before_test, store.UNIVERSE_COLUMN]
    has_report = open_panel["days_since_report"].notna()
    open_reports = reports[reports["filed"] < TEST_START]
    summary = {
        "source": f"{SOURCE} fundamentals table, as first reported (ARQ and ART rows)",
        "rule": financials.RULE,
        "columns": list(panel.columns),
        "stale_after_days": financials.STALE_AFTER_DAYS,
        # Counts are for the open period only, as for the prices.
        "reports_before_test": len(open_reports),
        "first_filing": open_reports["filed"].min().date().isoformat()
        if len(open_reports)
        else None,
        "tickers_with_reports_before_test": int(
            open_panel.index.get_level_values("ticker")[has_report.to_numpy()].nunique()
        ),
        "tradable_rows_with_a_report": round(float(has_report[listed.to_numpy()].mean()), 4)
        if listed.any()
        else 0.0,
        "coverage_of_tradable_rows": financials.coverage(open_panel, listed),
        "point_in_time_check": (
            f"passed ({check['tickers']} tickers at {len(check['cuts'])} cut dates, "
            f"{check['n_compared']:,} values)"
        ),
        "marketcap_cross_check": {"compared": compared, "mismatched": mismatched},
        "repairs": {**notes, **placed},
    }
    return panel, summary


def format_fundamentals_summary(summary: dict) -> str:
    cross = summary["marketcap_cross_check"]
    lines = [
        f"company financials: {summary['reports_before_test']:,} reports before the test "
        f"period, the first filed {summary['first_filing']}, for "
        f"{summary['tickers_with_reports_before_test']:,} tickers",
        f"tradable rows that have a report: {summary['tradable_rows_with_a_report']:.0%}",
        f"point-in-time check: {summary['point_in_time_check']}",
    ]
    thin = {
        name: share
        for name, share in summary["coverage_of_tradable_rows"].items()
        if share < 0.8 * summary["tradable_rows_with_a_report"]
    }
    if thin:
        lines.append(f"columns that are often empty (share of tradable rows with a value): {thin}")
    if cross["compared"]:
        share = cross["mismatched"] / cross["compared"]
        lines.append(
            f"market value cross-check: {cross['mismatched']:,} of {cross['compared']:,} reports "
            f"differ from Sharadar's own figure by more than {MARKETCAP_TOLERANCE:.0%}"
        )
        if share > 0.02:
            lines.append(
                "  That is more than expected. The price file and the fundamentals file may "
                "have been downloaded on different days with a stock split in between: "
                "download both again together (`python -m data.sharadar --fundamentals`)."
            )
    repairs = {name: count for name, count in summary["repairs"].items() if count}
    lines.append(f"reports read, set aside or used: {repairs}")
    return "\n".join(lines)


def same_prices(built: pd.DataFrame, cached: pd.DataFrame) -> bool:
    """Whether a panel built now is the one in the cache, row for row."""
    built, cached = store.validate_frame(built), store.validate_frame(cached)
    if list(built.columns) != list(cached.columns) or not built.index.equals(cached.index):
        return False
    return all(
        np.allclose(
            built[name].to_numpy(dtype="float64"),
            cached[name].to_numpy(dtype="float64"),
            rtol=1e-9,
            atol=0.0,
            equal_nan=True,
        )
        for name in built.columns
    )


def add_to_meta(directory: Path, summary: dict, key: str = "fundamentals") -> None:
    """Record a table built next to the prices in meta.json, under ``key``."""
    meta = store.read_meta(directory)
    meta[key] = {
        "built_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        **summary,
    }
    (directory / store.META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _download_fundamentals(raw: Path) -> bool:
    """Download the fundamentals table. False, with the reason printed, if there is no key."""
    key = read_key()
    if not key:
        print(_NO_KEY, file=sys.stderr)
        return False
    print(f"downloading the '{FUNDAMENTALS_TABLE}' table from Sharadar ...", flush=True)
    download_table(FUNDAMENTALS_TABLE, key, raw)
    return True


# A table's file written more than this many days before the price file was
# not downloaded with it.
OLDER_FILE_DAYS = 1.0


def _raw_dir_flag(raw: Path | None) -> str:
    """The --raw-dir a printed command needs, or "" for the default folder.

    In quotes when the path has a space in it, as a Windows user folder may.
    """
    if raw is None or raw.resolve() == raw_dir().resolve():
        return ""
    return f' --raw-dir "{raw}"' if " " in str(raw) else f" --raw-dir {raw}"


def older_file_notice(raw: Path, table: str, refresh: str) -> str | None:
    """What to say when the file of ``table`` was downloaded well before the price file.

    A build joins whatever files are in the folder, and a table is downloaded
    only when its flag is given. So after a download of the prices alone, the
    table built next to them is made from the older file, and without this
    nothing would say so. ``refresh`` is the flag that downloads the table
    again. None when the files are of the same download, or one is missing.
    """
    try:
        newer = find_raw(raw, PRICE_TABLE).stat().st_mtime - find_raw(raw, table).stat().st_mtime
    except (SharadarError, OSError):
        return None
    days = newer / 86400
    if days <= OLDER_FILE_DAYS:
        return None
    age = "a day" if round(days) <= 1 else f"{round(days)} days"
    folder = _raw_dir_flag(raw)
    return (
        f"NOTE: the '{table}' file in {raw} was downloaded {age} before the price file, and "
        "not again since. What is built from it has nothing that was filed after that "
        "download, so its latest rows show older reports than the prices next to them. To "
        f"download the table again and build from it: python -m data.sharadar {refresh}{folder}"
    )


def is_sharadar_cache(directory: Path) -> bool:
    """Whether ``directory`` holds a price cache built by this module, with how it was built."""
    meta = store.read_meta(directory)
    settings = [meta.get(name) for name in ("start", "universe_size", "watchlist_size")]
    return (
        str(meta.get("source", "")).startswith(SOURCE)
        and (directory / store.PRICES_FILE).is_file()
        and all(value is not None for value in settings)
    )


def rebuild_command(meta: dict, insist: str = "", raw: Path | None = None) -> str:
    """The command that builds everything again with the stock list the cache has.

    ``meta`` is the cache's meta.json, which records the start, the size and
    the watchlist it was built with: without them the command would build the
    default list, which for a cache made with other values is another set of
    stocks. ``insist`` is the flag of the table that was being added
    (``--fundamentals``, ``--events``), so that the way out builds that table
    too or says why not. ``raw`` is the folder of the downloaded files, when
    it is known.
    """
    flag = f" {insist}" if insist else ""
    # A cache that begins on another day than the default is another dataset.
    start = str(meta.get("start") or DEFAULT_START)[:10]
    since = "" if start == DEFAULT_START else f" --start {start}"
    return (
        f"`python -m data.sharadar --skip-download{flag}{since} --size "
        f"{meta.get('universe_size')} --watchlist {meta.get('watchlist_size')}{_raw_dir_flag(raw)}`"
    )


def unfinished_volume_cache(directory: Path, insist: str = "") -> bool:
    """Whether the cache has `dollar_volume` without the marker that its volume fits its prices.

    Such a cache was built by an unfinished version of this loader: on it,
    ``close * volume / dollar_volume`` shows which stocks paid dividends
    later. Nothing is added to it. Says so, with what to do, when true.
    """
    if not store.has_dollar_volume(directory) or store.volume_matches_prices(directory):
        return False
    meta = store.read_meta(directory)
    print(
        f"The price cache in {directory} has a `dollar_volume` column but does not say "
        "that its volume goes with its prices: it was built by an unfinished version of "
        "this loader and should not be used. Build it again from the files you have: "
        f"{rebuild_command(meta, insist)}.",
        file=sys.stderr,
    )
    return True


def rebuild_cached_prices(
    raw: Path, directory: Path, *, split_close: bool = False, insist: str = ""
) -> pd.DataFrame | None:
    """The whole price panel of the cache in ``directory``, built again from the files in ``raw``.

    A table that goes next to the prices (financials, company events) needs
    one row per price row, the sealed test period included, and the sealed
    file is not read for that. So the panel is built again in memory, the way
    meta.json says the cache was built, and compared with the cache: the open
    period row by row, the sealed period by the row count and the last day
    recorded at the time. The prices on disk are not touched.

    Returns the panel as ``build`` gives it (with the ``SPLIT_CLOSE`` helper
    column when asked). Returns None, with the reason printed, when
    ``directory`` holds no Sharadar cache, or when the files in ``raw`` no
    longer give the prices that are in it. ``insist`` is the flag of the
    table being added, for the command the message proposes.
    """
    if not is_sharadar_cache(directory):
        print(
            f"There is no Sharadar price cache in {directory} to add to. Build the prices "
            "first, or together with what you want to add: `python -m data.sharadar "
            "--fundamentals` or `python -m data.sharadar --events`.",
            file=sys.stderr,
        )
        return None
    if unfinished_volume_cache(directory, insist):
        return None
    meta = store.read_meta(directory)
    prices, rebuilt = build(
        raw,
        start=str(meta["start"]),
        size=int(meta["universe_size"]),
        watchlist=int(meta["watchlist_size"]),
        categories=tuple(meta.get("categories") or CATEGORIES),
        split_close=split_close,
        # A cache built before `dollar_volume` existed has volume on the old
        # basis (split-adjusted only), and is rebuilt the way it was made.
        dividend_adjusted_volume=meta.get("volume") == VOLUME_BASIS,
    )
    cached = store.read_open_prices()
    helper = [SPLIT_CLOSE] if split_close else []
    # A cache written before a column existed (`dollar_volume`, say) is still
    # the same prices, and what is added does not use such a column.
    newer = [name for name in prices.columns if name not in cached.columns and name not in helper]
    compared = prices.drop(columns=[*newer, *helper])
    before_test = prices.index.get_level_values("date") < TEST_START
    # The open period is compared row by row. The sealed period is not read
    # here; the row count and the last day recorded when the cache was built
    # tell whether it is the same too.
    same_shape = all(
        meta.get(name) in (None, rebuilt[name]) for name in ("rows", "first_date", "last_date")
    )
    if not same_shape or not same_prices(compared[before_test], cached):
        print(
            f"The price files in {raw} do not give the prices that are in the cache: they "
            "were downloaded again, or changed, since the cache was built. What is added "
            "must line up with the prices row for row, so nothing was written.\n"
            "To build everything from the files you have now, with the list as it is in the "
            f"cache: {rebuild_command(meta, insist, raw)}. Financials and company events are built "
            "with the prices whenever their files are there. That gives a new dataset: "
            "results made on the old cache are kept, and ranked apart from new ones.",
            file=sys.stderr,
        )
        return None
    return prices.drop(columns=newer)


def add_fundamentals(raw: Path, directory: Path, *, download: bool) -> int:
    """Add the financials to the cache in ``directory`` without changing its prices."""
    if not is_sharadar_cache(directory):
        rebuild_cached_prices(raw, directory)  # says why not
        return 2
    if unfinished_volume_cache(directory, "--fundamentals"):
        return 2
    if download and not _download_fundamentals(raw):
        return 2
    print("building the prices again in memory, to line the financials up with them ...")
    prices = rebuild_cached_prices(raw, directory, split_close=True, insist="--fundamentals")
    if prices is None:
        return 2
    split_close = prices.pop(SPLIT_CLOSE)
    panel, summary = build_fundamentals(raw, prices, split_close)
    store.save_fundamentals(panel, directory)
    add_to_meta(directory, summary)
    print(format_fundamentals_summary(summary))
    # Only with --skip-download: otherwise the file was downloaded just now.
    notice = older_file_notice(raw, FUNDAMENTALS_TABLE, "--add-fundamentals")
    if notice:
        print(notice)
    print(f"saved to {directory}. The prices were not changed.")
    return 0


def universe_note(size: int) -> str:
    """One sentence on the stock list, shown to the researcher and in the report."""
    return (
        f"The tradable list changes over time: each month it is the {size} US common stocks "
        "with the highest dollar volume over the year before, as it would have looked then, "
        "so it includes companies that later shrank, were taken over or went bankrupt"
    )


def _write_meta(summary: dict, checks_ok: bool, directory: Path) -> None:
    meta = {
        "built_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "source": f"{SOURCE} bulk files (sharadar.com), adjusted for splits and dividends",
        "kind": "point_in_time",
        "universe_note": universe_note(summary["universe_size"]),
        "checks_ok": checks_ok,
    }
    meta.update({key: value for key, value in summary.items() if key != "final_losses_before_test"})
    (directory / store.META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def format_summary(summary: dict, max_names: int = 12) -> str:
    lines = [
        f"{summary['tickers_before_test']:,} tickers in view before the test period, "
        f"{summary['first_date']} to {summary['last_date']}, {summary['rows']:,} rows",
        f"tradable stocks per day: median {summary['tradable_per_day_median']:.0f}, "
        f"fewest {summary['tradable_per_day_min']}",
    ]
    least, middle = summary["dollar_volume_least_traded"], summary["dollar_volume_middle"]
    if least is not None and middle is not None:
        lines.append(
            f"dollars traded a day, on a typical day before the test period: ${least:,.0f} for "
            f"the least traded stock on the list, ${middle:,.0f} for the one in the middle"
        )
    for action, names in summary["final_losses_before_test"].items():
        shown = ", ".join(names[:max_names]) + (", ..." if len(names) > max_names else "")
        lines.append(
            f"final loss of {DELISTING_RETURNS[action]:.0%} booked for {len(names)} stocks "
            f"({action}): {shown}"
        )
    repairs = {name: count for name, count in summary["repairs"].items() if count}
    if repairs:
        lines.append(f"rows repaired or dropped: {repairs}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the price cache from Sharadar, with a stock list that changes over time."
    )
    parser.add_argument(
        "--start", default=DEFAULT_START, help=f"first date (default {DEFAULT_START})"
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_SIZE,
        help=f"tradable stocks (default {DEFAULT_SIZE:,}; 500 is the list of earlier versions)",
    )
    parser.add_argument(
        "--watchlist",
        type=int,
        default=None,
        help=f"stocks kept in view for their history (default size + {WATCHLIST_EXTRA})",
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=None, help="where the downloaded files are kept"
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="build from the files already downloaded, without contacting Sharadar",
    )
    parser.add_argument(
        "--fundamentals",
        action="store_true",
        help="also download the fundamentals table (Fundamentals or Bundle plan) and build "
        "the company financials with the prices",
    )
    parser.add_argument(
        "--add-fundamentals",
        action="store_true",
        help="download only the fundamentals table and add the company financials to the "
        "cache that is there. The prices are not downloaded again and do not change",
    )
    parser.add_argument(
        "--events",
        action="store_true",
        help="also download the events and insiders tables (Bundle plan) and build the "
        "company events and insider trades with the prices",
    )
    parser.add_argument(
        "--add-events",
        action="store_true",
        help="download only the events and insiders tables and add the company events to the "
        "cache that is there. The prices are not downloaded again and do not change",
    )
    args = parser.parse_args(argv)
    if args.size < 1 or (args.watchlist is not None and args.watchlist < args.size):
        parser.error("--size must be at least 1 and --watchlist at least --size")
    raw = raw_dir() if args.raw_dir is None else args.raw_dir
    directory = store.data_dir()

    # Imported here: it builds on this module.
    from data import sharadar_events

    if args.add_fundamentals or args.add_events:
        try:
            # Both at once: the tables are downloaded once more for the second, never the prices.
            if args.add_fundamentals:
                code = add_fundamentals(raw, directory, download=not args.skip_download)
                if code or not args.add_events:
                    return code
            return sharadar_events.add_events(raw, directory, download=not args.skip_download)
        except SharadarError as error:
            print(error, file=sys.stderr)
            return 2

    try:
        if not args.skip_download:
            key = read_key()
            if not key:
                print(_NO_KEY, file=sys.stderr)
                return 2
            print("downloading the ticker list from Sharadar ...", flush=True)
            download_tickers(key, raw)
            # The fundamentals, events and insiders tables before the large
            # price table, so that a plan without them fails early.
            extra = (FUNDAMENTALS_TABLE,) if args.fundamentals else ()
            extra += sharadar_events.TABLES if args.events else ()
            for table in (WHOLE_TABLES[0], *extra, *WHOLE_TABLES[1:]):
                print(f"downloading the '{table}' table from Sharadar ...", flush=True)
                download_table(table, key, raw)
        # Financials are built whenever their file is there, asked for or not:
        # prices rebuilt next to financials made for the old ones would not match.
        with_financials = args.fundamentals or has_raw(raw, FUNDAMENTALS_TABLE)
        prices, summary = build(
            raw,
            start=args.start,
            size=args.size,
            watchlist=args.watchlist,
            split_close=with_financials,
        )
        panel, skipped = None, None
        if with_financials:
            split_close = prices.pop(SPLIT_CLOSE)
            try:
                panel, fundamentals_summary = build_fundamentals(raw, prices, split_close)
            except SharadarError as error:
                if args.fundamentals:
                    raise SharadarError(
                        f"{error}\nNothing was written. To build the prices without the "
                        "financials, run the command again without --fundamentals."
                    ) from error
                # Nobody asked for financials in this run: a file that cannot be
                # read must not stand between the user and their prices.
                skipped = error
        # The same for the company events: built whenever their files are there.
        events_panel, events_skipped = None, None
        if args.events or all(has_raw(raw, table) for table in sharadar_events.TABLES):
            try:
                events_panel, events_summary = sharadar_events.build_events(raw, prices)
            except SharadarError as error:
                if args.events:
                    raise SharadarError(
                        f"{error}\nNothing was written. To build the prices without the "
                        "company events, run the command again without --events."
                    ) from error
                events_skipped = error
    except SharadarError as error:
        print(error, file=sys.stderr)
        return 2

    moved = store.set_aside(directory, SOURCE, when_unknown=True)
    if moved is not None:
        print(f"the cache that was there came from another source and was moved to {moved}")
    report = check_prices(prices)
    # Financials belong to one set of prices: the old ones go before the new prices come.
    removed = store.remove_fundamentals(directory)
    removed_events = store.remove_events(directory)
    removed_announcements = store.remove_announcements(directory)
    store.save_prices(prices, directory)
    _write_meta(summary, bool(report["ok"]), directory)

    open_report = check_prices(prices[prices.index.get_level_values("date") < TEST_START])
    print(format_summary(summary))
    print(format_report(open_report))
    if panel is not None:
        store.save_fundamentals(panel, directory)
        add_to_meta(directory, fundamentals_summary)
        print(format_fundamentals_summary(fundamentals_summary))
        # The events and insiders files need no such notice: their build
        # warns from their content whenever they end too early for the last
        # day of the prices (``sharadar_events.format_events_summary``).
        notice = older_file_notice(raw, FUNDAMENTALS_TABLE, "--add-fundamentals")
        if notice:
            print(notice)
    elif skipped is not None:
        print(f"The company financials were NOT built: {skipped}")
        print("The prices are complete without them.")
        if removed:
            print("The financials that were in the cache, built for the old prices, were removed.")
    elif removed:
        print(
            "The company financials that were in the cache were built for the old prices and "
            "were removed. To have them again: `python -m data.sharadar --add-fundamentals`."
        )
    if events_panel is not None:
        store.save_events(events_panel, directory)
        add_to_meta(directory, events_summary, "events")
        print(sharadar_events.format_events_summary(events_summary))
    elif events_skipped is not None:
        print(f"The company events were NOT built: {events_skipped}")
        print("The prices are complete without them.")
        if removed_events:
            print(
                "The company events that were in the cache, built for the old prices, were removed."
            )
    elif removed_events:
        print(
            "The company events that were in the cache were built for the old prices and "
            "were removed. To have them again: `python -m data.sharadar --add-events`."
        )
    if removed_announcements:
        print(
            "The announcement scores that were in the cache were built for the old prices and "
            "were removed. The downloaded texts and their scores are kept: `python -m "
            "data.edgar` fetches what the new prices need, then `python -m data.edgar --build`."
        )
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
    # Run the imported module, not this copy of it: data.sharadar_events
    # imports data.sharadar, and an error it raises must be the SharadarError
    # that ``main`` catches.
    from data.sharadar import main as _main

    sys.exit(_main())

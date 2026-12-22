"""Build the price cache from Sharadar: a larger stock list without survivorship bias.

Run:  python -m data.sharadar                  download the files, then build the cache
      python -m data.sharadar --skip-download  build from files already in data/raw/sharadar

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
  (close x volume) over the year before. The top ``--size`` (default 500) are
  the tradable universe for the following month. Only data up to the ranking
  day is used, so the list for a month is known before the month begins.
* **A watchlist, for history.** A stock that enters the top 500 needs earlier
  prices for its features. Showing all of its earlier prices would leak: a row
  would be in the table because of what the stock did later. So a ticker comes
  into view the day after it first ranks in the top ``--watchlist`` (default
  twice the size), stays in view until it stops trading, and is tradable only
  while it is in the top ``--size``. Everything in the table on a given day is
  there because of data from before that day.
* **Total-return prices.** Open, high, low and close are adjusted for splits,
  cash dividends and spinoffs; volume for splits.
* **A final loss for companies that failed.** A stock that stops trading is
  marked at its last price, which is right for a takeover. For a bankruptcy
  the last exchange price overstates what holders got, so one more bar is added
  on the next trading day: -100% after a bankruptcy or liquidation, and -30%
  after a delisting forced by the exchange. The -30% is the average found by
  Shumway (1997, "The Delisting Bias in CRSP Data") for such delistings; it is
  a convention, not an observed price.

The result is written to the usual cache (``data.store``), with one more
column, ``in_universe``. The loader, the referee and the research agent read
it from there.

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
PAGE_ROWS = 100_000  # the most rows Sharadar's query interface returns at a time
_MAX_PAGES = 20
SOURCE = "Sharadar"

DEFAULT_START = "2007-01-01"  # three years before the first split, for long lookbacks
DEFAULT_SIZE = 500
WATCHLIST_FACTOR = 2
# Raw prices are read from this long before ``start``: a year to rank on, and
# a year in which the watchlist fills up.
LEAD_IN = pd.Timedelta(days=730)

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
# An action counts as the end of a stock when it is dated no earlier than this
# many days before the stock's last bar.
DELISTING_MATCH_DAYS = 31

CHUNK_ROWS = 1_000_000
_PROGRESS_BYTES = 100 * 1024 * 1024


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
            lines = raw.decode("utf-16" if utf16 else "utf-8-sig").splitlines()
        except (OSError, UnicodeDecodeError):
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


@contextlib.contextmanager
def _response(table: str, key: str, query: dict, opener) -> Iterator:
    """Sharadar's answer to one request, open for reading.

    The request holds the key in its address, so nothing of an error is passed
    on except its status and the server's own words.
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
            hint = " Check the key, and that the plan is Prices or Bundle with full history."
        raise SharadarError(
            f"Sharadar refused the '{table}' download (HTTP {error.code}). "
            f"{_scrub(said, key)}{hint}".strip()
        ) from None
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
    download that is cut off never leaves something that looks finished.
    """
    directory.mkdir(parents=True, exist_ok=True)
    part = directory / f"{table}.part"
    try:
        with _response(table, key, {"years": "full"}, opener) as response, part.open("wb") as out:
            written, shown = 0, 0
            while block := response.read(1024 * 1024):
                out.write(block)
                written += len(block)
                if written - shown >= _PROGRESS_BYTES:
                    shown = written
                    print(f"  {table}: {written / 1e6:,.0f} MB", flush=True)
        if zipfile.is_zipfile(part):
            return _keep(part, directory / f"{table}.csv.zip")
        with part.open("rb") as handle:
            head = handle.read(300).decode("utf-8", "replace")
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
_TEXT_COLUMNS = frozenset({"ticker", "date", "action", "table", "category"})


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
    values = dollar_volume.to_numpy(dtype="float32")
    n_days, n_tickers = values.shape
    member = np.zeros((n_days, n_tickers), dtype=bool)
    in_view = np.zeros((n_days, n_tickers), dtype=bool)
    seen = np.zeros(n_tickers, dtype=bool)
    ends = month_end_positions(dollar_volume.index)
    for k, end in enumerate(ends):
        block = values[max(0, end - window + 1) : end + 1]
        present = np.isfinite(block)
        ranked = (present.sum(axis=0) >= min_days) & present[-alive_days:].any(axis=0)
        if ranked.any():
            median = np.full(n_tickers, -np.inf)
            median[ranked] = np.nanmedian(block[:, ranked], axis=0)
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

    def frame(table: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(table, index=dollar_volume.index, columns=dollar_volume.columns)

    return frame(member), frame(in_view)


# --- the price panel ------------------------------------------------------------
def read_bars(
    path: Path, member: pd.DataFrame, in_view: pd.DataFrame, start: pd.Timestamp
) -> tuple[pd.DataFrame, dict]:
    """Adjusted daily bars of every (day, ticker) that is in view, from ``start`` on.

    Returns the long (date, ticker) table with the cache's columns plus
    ``in_universe``, and counts of the rows that were repaired or dropped.
    """
    calendar = in_view.index
    kept = in_view.columns[in_view.to_numpy().any(axis=0)]
    in_view_at = in_view[kept].to_numpy()
    member_at = member[kept].to_numpy()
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
        bars["volume"] = np.nan_to_num(_numbers(chunk["volume"]), nan=0.0).clip(min=0.0)
        bars[store.UNIVERSE_COLUMN] = member_at[position, code]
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
    in ``DELISTING_RETURNS`` is dated within ``DELISTING_MATCH_DAYS`` before
    that last price, or after it. With several such actions the largest loss
    counts. The bar is dated on the next trading day, is flat (open = high =
    low = close), has no volume and is not tradable.

    Returns the prices with the bars added, and one row per added bar:
    ticker, last_bar, action, delisting_return, bar_date.
    """
    table_columns = ["ticker", "last_bar", "action", "delisting_return", "bar_date"]
    last = (
        prices["close"]
        .reset_index()
        .sort_values(["ticker", "date"])
        .groupby("ticker", sort=False)
        .tail(1)
        .rename(columns={"date": "last_bar", "close": "last_close"})
    )
    last = last[last["last_bar"] < calendar[-1]]
    ended = last.merge(delistings, on="ticker")
    ended = ended[
        ended["date"] >= ended["last_bar"] - pd.Timedelta(days=DELISTING_MATCH_DAYS)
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
    combined = pd.concat([prices, bars[prices.columns]]).sort_index()
    return combined, ended[table_columns].reset_index(drop=True)


def build(
    directory: Path,
    *,
    start: str = DEFAULT_START,
    size: int = DEFAULT_SIZE,
    watchlist: int | None = None,
    categories: tuple[str, ...] = CATEGORIES,
) -> tuple[pd.DataFrame, dict]:
    """Build the price panel from the downloaded files in ``directory``.

    Returns the long (date, ticker) table, ready for ``store.save_prices``,
    and a summary of how it was made.
    """
    start_stamp = pd.Timestamp(start)
    watchlist = WATCHLIST_FACTOR * size if watchlist is None else watchlist
    stocks = find_raw(directory, "stocks")
    tickers = eligible_tickers(find_raw(directory, "tickers"), categories)
    print(f"ranking {len(tickers):,} US common stocks by dollar volume ...", flush=True)
    volume = daily_dollar_volume(stocks, tickers, start_stamp - LEAD_IN)
    volume = volume.loc[trading_days(volume)]
    member, in_view = point_in_time_universe(volume, size, watchlist)
    del volume
    print("reading the prices of the stocks in view ...", flush=True)
    prices, notes = read_bars(stocks, member, in_view, start_stamp)
    calendar = member.index
    delistings = read_delistings(find_raw(directory, "actions"), prices.index.unique("ticker"))
    prices, losses = add_delisting_bars(prices, delistings, calendar)

    dates = prices.index.get_level_values("date")
    tradable_per_day = prices[store.UNIVERSE_COLUMN].groupby(level="date").sum()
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
        "delisting_returns": dict(DELISTING_RETURNS),
        "final_losses_before_test": {
            action: sorted(group["ticker"])
            for action, group in open_losses.groupby("action", sort=True)
        },
        "repairs": notes,
    }
    return prices, summary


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
        "--size", type=int, default=DEFAULT_SIZE, help=f"tradable stocks (default {DEFAULT_SIZE})"
    )
    parser.add_argument(
        "--watchlist",
        type=int,
        default=None,
        help=f"stocks kept in view for their history (default {WATCHLIST_FACTOR} x size)",
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=None, help="where the downloaded files are kept"
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="build from the files already downloaded, without contacting Sharadar",
    )
    args = parser.parse_args(argv)
    if args.size < 1 or (args.watchlist is not None and args.watchlist < args.size):
        parser.error("--size must be at least 1 and --watchlist at least --size")
    raw = raw_dir() if args.raw_dir is None else args.raw_dir

    try:
        if not args.skip_download:
            key = read_key()
            if not key:
                print(
                    f"No Sharadar API key found. Put {KEY_ENV_VAR}=... in .env (see "
                    f".env.example) or set the {KEY_ENV_VAR} environment variable. The key is "
                    "on your account page at sharadar.com.",
                    file=sys.stderr,
                )
                return 2
            print("downloading the ticker list from Sharadar ...", flush=True)
            download_tickers(key, raw)
            for table in WHOLE_TABLES:
                print(f"downloading the '{table}' table from Sharadar ...", flush=True)
                download_table(table, key, raw)
        prices, summary = build(raw, start=args.start, size=args.size, watchlist=args.watchlist)
    except SharadarError as error:
        print(error, file=sys.stderr)
        return 2

    directory = store.data_dir()
    moved = store.set_aside(directory, SOURCE, when_unknown=True)
    if moved is not None:
        print(f"the cache that was there came from another source and was moved to {moved}")
    report = check_prices(prices)
    store.save_prices(prices, directory)
    _write_meta(summary, bool(report["ok"]), directory)

    open_report = check_prices(prices[prices.index.get_level_values("date") < TEST_START])
    print(format_summary(summary))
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

"""Company announcements from the SEC: download the press releases, keep them, build the table.

Run:  python -m data.edgar             download the announcements of the stocks in the cache
      python -m data.edgar --status    what has been downloaded and scored so far
      python -m data.edgar --build     build the daily table from the scores

US companies must file a form 8-K with the SEC within days of anything
important: the results of a quarter, a changed forecast, a deal, the loss of a
chief executive. The press release is attached to the form, and the SEC's
EDGAR system serves both to anyone, free, with the day they were filed. This
module collects those press releases for the stocks of the Sharadar price
cache. Turning their text into numbers is a separate step
(``python -m agent.text_scoring``); the rules for both, and for the daily
table, are in ``data.announcements``.

The three steps, in order
-------------------------
1. ``python -m data.edgar`` lists every company's 8-K filings and downloads
   the press releases. Nothing is scored and nothing costs money. It can be
   stopped at any time and run again: what is already there is not fetched
   twice. Everything goes into one file, ``data/raw/edgar/announcements.sqlite``.
2. ``python -m agent.text_scoring`` has a language model read each text and
   answer with five numbers. This is the step that uses your Claude account.
3. ``python -m data.edgar --build`` turns the scores into the daily table next
   to the prices, the same way the company financials are stored. A research
   session uses it with ``--announcements``.

Who the SEC thinks you are
--------------------------
The SEC asks every program that reads EDGAR to say who runs it, in the
``User-Agent`` of each request, as a name and an email address
(https://www.sec.gov/os/accessing-edgar-data). Requests without one are
refused. Put yours in ``.env``::

    SEC_USER_AGENT=Jane Doe jane@example.com

It is sent to sec.gov only. The SEC also allows at most 10 requests a second;
this module stays under that.

Which announcements
-------------------
* Only form 8-K itself, not amendments.
* A **results** announcement is an 8-K with item 2.02. **Other** announcements
  are 8-Ks without that item that carry a press release (an exhibit 99).
  ``--kinds`` chooses; the default is results only, which is about four texts
  per company and year.
* Only for the time a stock is on the tradable list, from ``LEAD_DAYS`` before
  it first joins. The daily table leaves rows of other days blank, so this
  loses nothing (``data.announcements`` explains why that is safe).
* A company is found by the SEC number (CIK) in Sharadar's ticker list. When
  a company was reorganised under a new legal entity, the filings of the old
  one are under another number and are not found: the columns are then blank
  for those years. The build prints how many stocks have announcements in
  each year.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd

from data import announcements as rules
from data import store
from data.seal import TEST_START

SOURCE = "SEC EDGAR form 8-K press releases"
USER_AGENT_ENV_VAR = "SEC_USER_AGENT"
ENV_FILE = Path(".env")
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
OLDER_SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
FILING_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{accession}.txt"
ARCHIVE_FILE = "announcements.sqlite"

# The SEC allows 10 requests a second from one address. Stay under it.
REQUESTS_PER_SECOND = 8.0
TIMEOUT_S = 60
RETRIES = 4
# Stop reading a filing after this much if no press release has turned up.
MAX_FILING_BYTES = 6 * 1024 * 1024
_CHUNK = 64 * 1024

FORM = "8-K"
# Announcements are collected from this many days before a stock first joins
# the tradable list: the life of a results announcement in the daily table,
# plus the reach back to the announcement before it (for the change in tone),
# and a little more. The first tradable row then holds what it would hold if
# every announcement the company ever made had been scored.
LEAD_DAYS = rules.EARNINGS_STALE_DAYS + rules.PREVIOUS_WITHIN_DAYS + 10
# A press release shorter than this is not one (a cover page, a pointer).
MIN_RELEASE_CHARS = 300
# The body of an 8-K is used in place of a missing press release only when it
# is long enough to hold the news itself and not just "see exhibit 99.1".
MIN_BODY_CHARS = 3000
# The most characters of a text that are kept. The scoring step reads less.
STORE_CHARS = 40_000

OK, NO_RELEASE, MISSING = "ok", "no_release", "missing"

_NO_USER_AGENT = (
    f"The SEC asks every program that reads its site to say who runs it. Add a line to .env "
    f"with your own name and email address:\n\n    {USER_AGENT_ENV_VAR}=Your Name "
    "you@example.com\n\nIt is sent to sec.gov only (https://www.sec.gov/os/accessing-edgar-data)."
)


class EdgarError(RuntimeError):
    """The download or the archive is not as expected. The message is safe to show."""


class NotFound(EdgarError):
    """The SEC has no such document."""


class Blocked(EdgarError):
    """The SEC refused the request: no proper User-Agent, or too many requests."""


def raw_dir() -> Path:
    """Where the archive of announcements is kept: ``data/raw/edgar`` in the repo."""
    return Path(__file__).resolve().parent / "raw" / "edgar"


# --- who is asking ------------------------------------------------------------
def read_user_agent(env_file: Path = ENV_FILE) -> str | None:
    """The name and email for the SEC, from the environment or a line in ``.env``.

    None when there is none, or it has no email address in it: the SEC
    refuses requests that do not say whom to contact.
    """
    value = os.environ.get(USER_AGENT_ENV_VAR, "").strip()
    if not value:
        try:
            raw = Path(env_file).read_bytes()
            # Windows editors and PowerShell's ">" may write a byte order mark, or UTF-16.
            utf16 = raw.startswith((b"\xff\xfe", b"\xfe\xff"))
            lines = raw.decode("utf-16" if utf16 else "utf-8-sig").splitlines()
        except (OSError, UnicodeDecodeError):
            lines = []
        for line in lines:
            name, _, rest = line.strip().partition("=")
            if name.strip().removeprefix("export ").strip() == USER_AGENT_ENV_VAR:
                value = rest.split(" #")[0].strip().strip("'\"")
    if "@" not in value or "example.com" in value.lower():
        return None
    return value


# --- talking to the SEC -------------------------------------------------------
class Sec:
    """Requests to sec.gov: identified, paced, and tried again when the network fails.

    ``opener`` is ``urllib.request.urlopen`` or a stand-in with the same call.
    Several threads may share one instance: the pacing is common to them.
    """

    def __init__(
        self,
        user_agent: str,
        *,
        per_second: float = REQUESTS_PER_SECOND,
        opener: Callable | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.user_agent = user_agent
        self._gap = 1.0 / per_second
        self._opener = opener or urllib.request.urlopen
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        self._next = 0.0
        self.requests = 0

    def _pace(self) -> None:
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self._gap
            self.requests += 1
        if start > now:
            self._sleep(start - now)

    def _read(self, url: str, stop: Callable[[bytes], bool] | None, max_bytes: int | None) -> bytes:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip"},
        )
        with self._opener(request, timeout=TIMEOUT_S) as response:
            encoding = str(response.headers.get("Content-Encoding", "")).lower()
            inflate = zlib.decompressobj(16 + zlib.MAX_WBITS) if "gzip" in encoding else None
            body = bytearray()
            while True:
                chunk = response.read(_CHUNK)
                if not chunk:
                    break
                body += inflate.decompress(chunk) if inflate else chunk
                if max_bytes is not None and len(body) >= max_bytes:
                    break
                if stop is not None and stop(bytes(body)):
                    break
            return bytes(body)

    def fetch(
        self,
        url: str,
        *,
        stop: Callable[[bytes], bool] | None = None,
        max_bytes: int | None = None,
    ) -> bytes:
        """The body of ``url``. ``stop`` may end the read early; so does ``max_bytes``."""
        problem: Exception | None = None
        for attempt in range(RETRIES):
            if attempt:
                self._sleep(min(60.0, 2.0 * 3**attempt))
            self._pace()
            try:
                return self._read(url, stop, max_bytes)
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    raise NotFound(f"the SEC has no document at {url}") from None
                if error.code == 403:
                    raise Blocked(
                        "the SEC refused the request (HTTP 403). Either the "
                        f"{USER_AGENT_ENV_VAR} line in .env is not a name and an email "
                        "address, or too many requests were made: wait ten minutes and run "
                        "the command again."
                    ) from None
                problem = error  # 429 and 5xx: wait and try again
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
                problem = error
            except (zlib.error, EOFError) as error:
                problem = error
        raise EdgarError(f"could not read {url} after {RETRIES} tries: {problem}")


# --- reading what the SEC sends -----------------------------------------------
_FILING_COLUMNS = ("accessionNumber", "filingDate", "form")


def parse_submissions(payload: dict) -> tuple[list[dict], list[dict], list[str]]:
    """The 8-K filings in one of EDGAR's "submissions" files.

    Returns ``(filings, older, names)``: the filings as dicts with
    ``accession``, ``filed``, ``accepted``, ``items`` and ``primary_doc``;
    the further files that hold older filings (``name``, ``first``,
    ``last``); and the company's present and former names. A company's main
    file has all three, one of its older files only filings.
    """
    if not isinstance(payload, dict):
        raise EdgarError("the SEC's list of filings is not a JSON object")
    filings = payload.get("filings", payload)
    recent = filings.get("recent", filings) if isinstance(filings, dict) else {}
    if not isinstance(recent, dict) or any(name not in recent for name in _FILING_COLUMNS):
        raise EdgarError(
            f"the SEC's list of filings has no {list(_FILING_COLUMNS)} columns; it has "
            f"{sorted(recent)[:12] if isinstance(recent, dict) else type(recent).__name__}"
        )
    n = len(recent["accessionNumber"])

    def column(name: str) -> list:
        values = recent.get(name)
        return list(values) if isinstance(values, list) and len(values) == n else [""] * n

    rows = []
    for accession, filed, form, accepted, items, primary in zip(
        recent["accessionNumber"],
        recent["filingDate"],
        recent["form"],
        column("acceptanceDateTime"),
        column("items"),
        column("primaryDocument"),
        strict=True,
    ):
        if str(form).strip().upper() != FORM:
            continue
        rows.append(
            {
                "accession": str(accession).strip(),
                "filed": str(filed).strip()[:10],
                "accepted": str(accepted or "").strip(),
                "items": str(items or "").strip(),
                "primary_doc": str(primary or "").strip(),
            }
        )
    older = []
    for entry in (filings.get("files") or []) if isinstance(filings, dict) else []:
        if isinstance(entry, dict) and entry.get("name"):
            older.append(
                {
                    "name": str(entry["name"]),
                    "first": str(entry.get("filingFrom") or ""),
                    "last": str(entry.get("filingTo") or ""),
                }
            )
    names = [str(payload["name"])] if payload.get("name") else []
    for former in payload.get("formerNames") or []:
        if isinstance(former, dict) and former.get("name"):
            names.append(str(former["name"]))
    return rows, older, names


def list_filings(sec: Sec, cik: int, since: str) -> tuple[list[dict], list[str]]:
    """Every 8-K of one company filed on or after ``since``, and the company's names."""
    payload = json.loads(sec.fetch(SUBMISSIONS_URL.format(cik=cik)))
    rows, older, names = parse_submissions(payload)
    for entry in older:
        # A file whose newest filing is before ``since`` has nothing we need.
        if entry["last"] and entry["last"] < since:
            continue
        if not re.fullmatch(r"[A-Za-z0-9._-]+\.json", entry["name"]):
            continue
        more = json.loads(sec.fetch(OLDER_SUBMISSIONS_URL.format(name=entry["name"])))
        rows.extend(parse_submissions(more)[0])
    seen: dict[str, dict] = {}
    for row in rows:
        if row["filed"] >= since and re.fullmatch(r"\d{10}-\d{2}-\d{6}", row["accession"]):
            seen.setdefault(row["accession"], row)
    return sorted(seen.values(), key=lambda row: (row["filed"], row["accession"])), names


_DOCUMENT = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.DOTALL | re.IGNORECASE)
_TAG_LINE = re.compile(r"^<(TYPE|FILENAME|DESCRIPTION)>([^\r\n]*)", re.MULTILINE | re.IGNORECASE)
_TEXT = re.compile(r"<TEXT>(.*?)(?:</TEXT>|\Z)", re.DOTALL | re.IGNORECASE)
_BINARY_ENDINGS = (
    ".pdf",
    ".jpg",
    ".jpeg",
    ".gif",
    ".png",
    ".xls",
    ".xlsx",
    ".zip",
    ".xml",
    ".xsd",
    ".json",
    ".js",
    ".css",
    ".ppt",
    ".pptx",
)


def split_documents(raw: str) -> list[dict]:
    """The complete documents in the text of a filing: ``type``, ``filename``, ``body``.

    A filing as the SEC stores it is one text file: a header, then each
    document (the form, then its exhibits) between ``<DOCUMENT>`` tags, with
    its type on a ``<TYPE>`` line. A document that was cut off is left out.
    """
    found = []
    for match in _DOCUMENT.finditer(raw):
        block = match.group(1)
        head = block[:2000]
        tags = {name.upper(): value.strip() for name, value in _TAG_LINE.findall(head)}
        text = _TEXT.search(block)
        found.append(
            {
                "type": tags.get("TYPE", "").upper(),
                "filename": tags.get("FILENAME", ""),
                "body": text.group(1) if text else "",
            }
        )
    return found


class _Reader(HTMLParser):
    """HTML to plain text: one line per block, table cells apart, nothing hidden kept."""

    _BLOCKS = frozenset(
        "p div br tr li ul ol table h1 h2 h3 h4 h5 h6 hr center blockquote pre title "
        "section article header footer".split()
    )
    _CELLS = frozenset(("td", "th"))
    _SKIPPED = frozenset(("script", "style", "head", "ix:header"))

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0
        self._pre = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self._SKIPPED:
            self._skip += 1
        elif tag in self._BLOCKS:
            self.parts.append("\n")
            self._pre += tag == "pre"
        elif tag in self._CELLS:
            self.parts.append("  ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIPPED:
            self._skip = max(0, self._skip - 1)
        elif tag in self._BLOCKS:
            self.parts.append("\n")
            self._pre = max(0, self._pre - (tag == "pre"))

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        # A line break in the source of a page is a space to its reader, except
        # in text marked as already laid out.
        self.parts.append(data if self._pre else _WHITESPACE.sub(" ", data))


_WHITESPACE = re.compile(r"\s+")
# Not "table": filings from before about 2001 are plain text with <TABLE>, <S>
# and <C> marks in it, and their line breaks are the layout.
_LOOKS_LIKE_HTML = re.compile(r"<\s*(html|body|div|p|font|span|br|tr|td)\b", re.IGNORECASE)
_SGML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9:_-]*(?:\s[^<>]*)?>")


def to_text(body: str) -> str:
    """The readable text of one document of a filing, HTML or plain."""
    if _LOOKS_LIKE_HTML.search(body[:20_000]):
        reader = _Reader()
        try:
            reader.feed(body)
            reader.close()
        except Exception:  # a page the parser gives up on: keep what it read so far
            pass
        text = "".join(reader.parts)
    else:
        text = _SGML_TAG.sub(" ", body)  # old filings: plain text with <PAGE>, <TABLE>, <S>
    return rules.tidy(text.replace("\u00a0", " ").replace("\u200b", ""))


def _readable(document: dict) -> bool:
    name = document["filename"].lower()
    start = document["body"].lstrip()[:200].lower()
    return not (name.endswith(_BINARY_ENDINGS) or start.startswith(("begin 6", "<pdf>", "%pdf")))


def pick_release(documents: list[dict], kind: str) -> tuple[str, str] | None:
    """The press release among a filing's documents: ``(document type, text)``, or None.

    The first exhibit 99 that is text and long enough to be a press release.
    For a results announcement without one, the form's own text if it is
    long enough to hold the results themselves.
    """
    for document in documents:
        if document["type"].startswith("EX-99") and _readable(document):
            text = to_text(document["body"])
            if len(text) >= MIN_RELEASE_CHARS:
                return document["type"], text
    if kind == rules.EARNINGS:
        for document in documents:
            if document["type"] == FORM and _readable(document):
                text = to_text(document["body"])
                if len(text) >= MIN_BODY_CHARS:
                    return document["type"], text
    return None


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def fetch_release(sec: Sec, cik: int, accession: str, kind: str) -> tuple[str, str] | None:
    """Download one filing and return its press release, or None if it has none.

    The read stops as soon as a press release has arrived whole: the charts
    and spreadsheets that follow it in the file are never downloaded.
    """
    url = FILING_URL.format(cik=cik, folder=accession.replace("-", ""), accession=accession)
    seen = {"documents": 0}
    found: dict[str, tuple[str, str] | None] = {"release": None}

    def stop(body: bytes) -> bool:
        complete = body.count(b"</DOCUMENT>") + body.count(b"</document>")
        if complete == seen["documents"]:
            return False
        seen["documents"] = complete
        documents = split_documents(_decode(body))
        exhibits = [doc for doc in documents if doc["type"].startswith("EX-99")]
        found["release"] = pick_release(exhibits, rules.OTHER)
        return found["release"] is not None

    body = sec.fetch(url, stop=stop, max_bytes=MAX_FILING_BYTES)
    if found["release"] is not None:
        return found["release"]
    return pick_release(split_documents(_decode(body)), kind)


# --- which companies, and when ------------------------------------------------
_CIK = re.compile(r"[?&]CIK=0*(\d+)", re.IGNORECASE)


def read_companies(path: Path) -> pd.DataFrame:
    """Ticker, SEC number (``cik``) and name of every stock in Sharadar's ticker list.

    The number is in the list's ``secfilings`` column, a link to the company's
    page on EDGAR. Tickers without one are left out.
    """
    from data import sharadar

    wanted = ("table", "ticker", "name", "secfilings")
    with sharadar._open_csv(path) as handle:
        header = [str(name) for name in pd.read_csv(handle, nrows=0).columns]
    names = {name.strip().lower(): name for name in header}
    missing = [name for name in wanted if name not in names]
    if missing:
        raise EdgarError(
            f"{path.name} has no {missing} column, so the companies cannot be matched to "
            "the SEC's records. Download the ticker list again: `python -m data.sharadar`."
        )
    with sharadar._open_csv(path) as handle:
        frame = pd.read_csv(
            handle, usecols=[names[name] for name in wanted], dtype=str, keep_default_na=False
        )
    frame.columns = [name.strip().lower() for name in frame.columns]
    in_prices = frame["table"].str.strip().str.lower().isin({sharadar.PRICE_TABLE, "sep"})
    frame = frame[in_prices]
    cik = frame["secfilings"].str.extract(_CIK, expand=False)
    frame = frame.assign(cik=pd.to_numeric(cik, errors="coerce")).dropna(subset=["cik"])
    frame["cik"] = frame["cik"].astype("int64")
    frame = frame[frame["cik"] > 0].drop_duplicates("ticker", keep="last")
    return frame[["ticker", "cik", "name"]].reset_index(drop=True)


def scope(prices: pd.DataFrame, lead_days: int = LEAD_DAYS) -> pd.DataFrame:
    """For each ticker, the span of days its announcements are needed for.

    From ``lead_days`` before the first day the ticker may be traded to the
    last such day. A cache with a fixed list counts every row as tradable.
    Columns: ``ticker``, ``first``, ``last`` (dates).
    """
    dates = pd.DatetimeIndex(prices.index.get_level_values("date"))
    tickers = prices.index.get_level_values("ticker").astype(str)
    frame = pd.DataFrame({"ticker": tickers, "date": dates})
    if store.UNIVERSE_COLUMN in prices.columns:
        frame = frame[prices[store.UNIVERSE_COLUMN].to_numpy(dtype=bool)]
    spans = frame.groupby("ticker", sort=True)["date"].agg(first="min", last="max").reset_index()
    spans["first"] = spans["first"] - pd.Timedelta(days=lead_days)
    return spans


# --- the archive --------------------------------------------------------------
_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS companies (
    cik INTEGER PRIMARY KEY, names TEXT NOT NULL, listed_at TEXT NOT NULL,
    listed_since TEXT NOT NULL, n_filings INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS tickers (
    ticker TEXT PRIMARY KEY, cik INTEGER NOT NULL, name TEXT NOT NULL,
    first TEXT NOT NULL, last TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS filings (
    accession TEXT PRIMARY KEY, cik INTEGER NOT NULL, filed TEXT NOT NULL,
    accepted TEXT NOT NULL, items TEXT NOT NULL, kind TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS filings_by_company ON filings (cik, filed);
CREATE TABLE IF NOT EXISTS texts (
    accession TEXT PRIMARY KEY, status TEXT NOT NULL, doc_type TEXT NOT NULL,
    chars INTEGER NOT NULL, narrative_chars INTEGER NOT NULL, body BLOB,
    fetched_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS scores (
    accession TEXT NOT NULL, scorer TEXT NOT NULL, usable INTEGER NOT NULL,
    {", ".join(f"{name} INTEGER NOT NULL" for name in rules.FIELDS)},
    input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, scored_at TEXT NOT NULL,
    PRIMARY KEY (accession, scorer));
"""


def _now() -> str:
    return pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")


def _day(value) -> str:
    return pd.Timestamp(value).date().isoformat()


class Archive:
    """Everything collected about the announcements, in one SQLite file.

    Lists of filings, the texts and the scores are kept apart from the price
    cache on purpose: they cost hours of downloading and a model's time to
    make, and they stay valid when the cache is rebuilt with another stock
    list. Every write is committed before the next piece of work starts, so
    stopping the program loses at most the piece in hand.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(_SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> Archive:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- which stocks ----------------------------------------------------------
    def set_tickers(self, companies: pd.DataFrame, spans: pd.DataFrame) -> int:
        """Record the stocks whose announcements are wanted, and for which days.

        ``companies`` is ``read_companies``' table and ``spans`` is ``scope``'s.
        A ticker missing from either is dropped. Returns how many are left.
        """
        table = spans.merge(companies, on="ticker", how="inner")
        rows = [
            (str(r.ticker), int(r.cik), str(r.name), _day(r.first), _day(r.last))
            for r in table.itertuples(index=False)
        ]
        with self.db:
            self.db.execute("DELETE FROM tickers")
            self.db.executemany("INSERT INTO tickers VALUES (?, ?, ?, ?, ?)", rows)
        return len(rows)

    def tickers(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM tickers ORDER BY ticker", self.db)

    def companies_to_list(self, refresh: bool) -> list[tuple[int, str]]:
        """``(cik, first day needed)`` of the companies whose filings must be listed.

        A company is listed once. It is listed again when an earlier day is
        needed than last time, or when ``refresh`` asks for the newest filings.
        """
        rows = self.db.execute(
            "SELECT t.cik, MIN(t.first), c.listed_since FROM tickers t "
            "LEFT JOIN companies c ON c.cik = t.cik GROUP BY t.cik ORDER BY t.cik"
        ).fetchall()
        return [
            (int(cik), str(first))
            for cik, first, listed_since in rows
            if refresh or listed_since is None or str(first) < str(listed_since)
        ]

    def add_filings(self, cik: int, since: str, filings: list[dict], names: list[str]) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO filings VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        f["accession"],
                        cik,
                        f["filed"],
                        f["accepted"],
                        f["items"],
                        rules.kind_of(f["items"]),
                    )
                    for f in filings
                ],
            )
            self.db.execute(
                "INSERT OR REPLACE INTO companies VALUES (?, ?, ?, ?, ?)",
                (cik, json.dumps(names), _now(), since, len(filings)),
            )

    # -- which filings ---------------------------------------------------------
    _WANTED = (
        "FROM filings f WHERE f.kind IN ({kinds}) AND EXISTS (SELECT 1 FROM tickers t "
        "WHERE t.cik = f.cik AND f.filed >= t.first AND f.filed <= t.last)"
    )

    def _wanted(self, kinds: Iterable[str]) -> tuple[str, list[str]]:
        kinds = [kind for kind in kinds if kind in rules.KINDS]
        if not kinds:
            raise EdgarError(f"kinds must be some of {list(rules.KINDS)}")
        return self._WANTED.format(kinds=", ".join("?" * len(kinds))), kinds

    def filings_without_text(self, kinds: Iterable[str]) -> list[tuple[str, int, str]]:
        """``(accession, cik, kind)`` of the wanted filings not yet downloaded, oldest first."""
        where, args = self._wanted(kinds)
        return self.db.execute(
            f"SELECT f.accession, f.cik, f.kind {where} AND NOT EXISTS "
            "(SELECT 1 FROM texts x WHERE x.accession = f.accession) "
            "ORDER BY f.filed, f.accession",
            args,
        ).fetchall()

    def add_text(self, accession: str, status: str, doc_type: str = "", text: str = "") -> None:
        text = text[:STORE_CHARS]
        narrative = len(rules.drop_number_tables(text)) if text else 0
        body = zlib.compress(text.encode("utf-8"), 6) if text else None
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO texts VALUES (?, ?, ?, ?, ?, ?, ?)",
                (accession, status, doc_type, len(text), narrative, body, _now()),
            )

    def text(self, accession: str) -> str | None:
        row = self.db.execute(
            "SELECT body FROM texts WHERE accession = ? AND status = ?", (accession, OK)
        ).fetchone()
        return None if row is None or row[0] is None else zlib.decompress(row[0]).decode("utf-8")

    def texts_without_score(
        self,
        kinds: Iterable[str],
        scorer: str,
        *,
        since: str | None = None,
        until: str | None = None,
    ) -> pd.DataFrame:
        """The downloaded texts ``scorer`` has not scored yet, the newest first.

        Columns: ``accession``, ``cik``, ``filed``, ``kind``, ``narrative_chars``.
        Newest first, so that a job that is stopped early has covered whole
        recent years and not a slice of every company's past.
        """
        where, args = self._wanted(kinds)
        query = (
            f"SELECT f.accession, f.cik, f.filed, f.kind, x.narrative_chars {where} "
            "AND x.status = ? AND NOT EXISTS (SELECT 1 FROM scores s WHERE "
            "s.accession = f.accession AND s.scorer = ?)"
        )
        query = query.replace(
            "FROM filings f WHERE", "FROM filings f JOIN texts x ON x.accession = f.accession WHERE"
        )
        args = [*args, OK, scorer]
        if since:
            query += " AND f.filed >= ?"
            args.append(_day(since))
        if until:
            query += " AND f.filed <= ?"
            args.append(_day(until))
        return pd.read_sql_query(
            query + " ORDER BY f.filed DESC, f.accession", self.db, params=args
        )

    def names_of(self, cik: int) -> tuple[list[str], list[str]]:
        """Every name and every ticker of a company, for hiding them in its texts."""
        names: list[str] = []
        row = self.db.execute("SELECT names FROM companies WHERE cik = ?", (cik,)).fetchone()
        if row:
            names.extend(str(name) for name in json.loads(row[0]))
        found = self.db.execute("SELECT ticker, name FROM tickers WHERE cik = ?", (cik,)).fetchall()
        names.extend(str(name) for _, name in found)
        return list(dict.fromkeys(names)), [str(ticker) for ticker, _ in found]

    # -- scores ----------------------------------------------------------------
    def add_score(
        self, accession: str, scorer: str, scores: dict, input_tokens: int, output_tokens: int
    ) -> None:
        values = [int(scores[name]) for name in rules.FIELDS]
        marks = ", ".join("?" * (len(values) + 6))
        with self.db:
            self.db.execute(
                f"INSERT OR REPLACE INTO scores VALUES ({marks})",
                (
                    accession,
                    scorer,
                    int(bool(scores.get("usable", True))),
                    *values,
                    int(input_tokens),
                    int(output_tokens),
                    _now(),
                ),
            )

    def scorers(self) -> dict[str, int]:
        """How many texts each scorer has scored."""
        return dict(
            self.db.execute("SELECT scorer, COUNT(*) FROM scores GROUP BY scorer ORDER BY 2 DESC")
        )

    def scored(self, scorer: str) -> pd.DataFrame:
        """The usable scores of one scorer, one row per ticker and filing.

        Columns: ``ticker``, ``filed``, ``kind`` and the fields. A filing of a
        company with two classes of share gives a row for each ticker. Only
        filings inside the span a ticker is wanted for are returned.
        """
        fields = ", ".join(f"s.{name}" for name in rules.FIELDS)
        table = pd.read_sql_query(
            f"SELECT t.ticker, f.filed, f.kind, {fields} FROM scores s "
            "JOIN filings f ON f.accession = s.accession JOIN tickers t ON t.cik = f.cik "
            "WHERE s.scorer = ? AND s.usable = 1 AND f.filed >= t.first AND f.filed <= t.last "
            "ORDER BY t.ticker, f.filed, f.accession",
            self.db,
            params=[scorer],
        )
        table["filed"] = pd.to_datetime(table["filed"])
        return table

    # -- counts ----------------------------------------------------------------
    def counts(self, kinds: Iterable[str], scorer: str | None = None) -> dict:
        """What is wanted, downloaded and scored, in all and per year."""
        where, args = self._wanted(kinds)
        base = f"{where}".replace(
            "FROM filings f WHERE",
            "FROM filings f LEFT JOIN texts x ON x.accession = f.accession LEFT JOIN scores s "
            "ON s.accession = f.accession AND s.scorer = ? WHERE",
        )
        rows = self.db.execute(
            "SELECT substr(f.filed, 1, 4), f.kind, COUNT(*), SUM(x.status IS NOT NULL), "
            "SUM(x.status = 'ok'), SUM(s.accession IS NOT NULL), "
            f"SUM(CASE WHEN x.status = 'ok' THEN x.narrative_chars ELSE 0 END) {base} "
            "GROUP BY 1, 2 ORDER BY 1, 2",
            [scorer or "", *args],
        ).fetchall()
        years = [
            {
                "year": str(year),
                "kind": str(kind),
                "filings": int(n),
                "fetched": int(fetched or 0),
                "texts": int(texts or 0),
                "scored": int(scored or 0),
                "chars": int(chars or 0),
            }
            for year, kind, n, fetched, texts, scored, chars in rows
        ]
        total = {
            name: sum(row[name] for row in years)
            for name in ("filings", "fetched", "texts", "scored", "chars")
        }
        n_tickers = self.db.execute("SELECT COUNT(*) FROM tickers").fetchone()[0]
        n_listed = self.db.execute(
            "SELECT COUNT(DISTINCT t.cik) FROM tickers t JOIN companies c ON c.cik = t.cik"
        ).fetchone()[0]
        n_companies = self.db.execute("SELECT COUNT(DISTINCT cik) FROM tickers").fetchone()[0]
        return {
            "tickers": int(n_tickers),
            "companies": int(n_companies),
            "listed": int(n_listed),
            **total,
            "years": years,
        }


# --- the download -------------------------------------------------------------
def download(
    archive: Archive,
    sec: Sec,
    *,
    kinds: tuple[str, ...] = (rules.EARNINGS,),
    refresh: bool = False,
    limit: int | None = None,
    workers: int = 4,
    say: Callable[[str], None] = print,
) -> dict:
    """List the filings of every wanted company, then download the press releases.

    Both halves skip what the archive already has. ``limit`` caps the number
    of texts fetched in this call. Returns counts of what was done.
    """
    done = {
        "companies_listed": 0,
        "companies_missing": 0,
        "texts": 0,
        "no_release": 0,
        "missing": 0,
        "failed": 0,
    }
    todo = archive.companies_to_list(refresh)
    if todo:
        say(f"listing the filings of {len(todo):,} companies ...")

    def listing(job: tuple[int, str]) -> tuple[int, str, list[dict] | None, list[str]]:
        cik, since = job
        try:
            filings, names = list_filings(sec, cik, since)
        except NotFound:
            return cik, since, None, []
        return cik, since, filings, names

    for number, (cik, since, filings, names) in enumerate(_parallel(listing, todo, workers), 1):
        if filings is None:
            archive.add_filings(cik, since, [], [])
            done["companies_missing"] += 1
        else:
            archive.add_filings(cik, since, filings, names)
            done["companies_listed"] += 1
        if number % 250 == 0:
            say(f"  {number:,} of {len(todo):,} companies listed")

    wanted = archive.filings_without_text(kinds)
    if limit is not None:
        wanted = wanted[: max(0, limit)]
    if wanted:
        say(f"downloading {len(wanted):,} announcements ...")

    def release(job: tuple[str, int, str]) -> tuple[str, str, tuple[str, str] | None]:
        accession, cik, kind = job
        try:
            return accession, OK, fetch_release(sec, cik, accession, kind)
        except NotFound:
            return accession, MISSING, None
        except Blocked:
            raise
        except EdgarError:
            return accession, "failed", None

    for number, (accession, status, found) in enumerate(_parallel(release, wanted, workers), 1):
        if status == "failed":
            done["failed"] += 1  # not recorded: the next run tries it again
        elif status == MISSING:
            archive.add_text(accession, MISSING)
            done["missing"] += 1
        elif found is None:
            archive.add_text(accession, NO_RELEASE)
            done["no_release"] += 1
        else:
            archive.add_text(accession, OK, found[0], found[1])
            done["texts"] += 1
        if number % 500 == 0:
            say(f"  {number:,} of {len(wanted):,} announcements read")
    return done


def _parallel(work: Callable, jobs: list, workers: int):
    """Run ``work`` over ``jobs`` on a few threads and yield results as they finish.

    At most a few jobs per thread are waiting at any time, so that stopping
    the program does not leave thousands of requests in flight.
    """
    if not jobs:
        return
    workers = max(1, int(workers))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: set = set()
        queue = iter(jobs)
        try:
            for job in queue:
                pending.add(pool.submit(work, job))
                if len(pending) >= workers * 2:
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        yield future.result()
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    yield future.result()
        finally:
            for future in pending:
                future.cancel()


# --- the daily table ----------------------------------------------------------
def scorer_name(model: str) -> str:
    """The name scores are stored under: the model, the prompt version and the text length."""
    return f"{model}/v{rules.PROMPT_VERSION}/{rules.MAX_CHARS}"


def build_table(
    archive: Archive, prices: pd.DataFrame, scorer: str, *, partial: bool = False
) -> tuple[pd.DataFrame, dict]:
    """The daily table for ``prices`` from the scores of ``scorer``, and a summary of it.

    A kind of announcement goes into the table when the scorer has scored
    any of it. If texts of such a kind are still waiting to be scored, the
    table would have holes that look like "no announcement", so this refuses
    unless ``partial`` is given. The finished table is put through
    ``data.announcements.check_point_in_time``; a failure raises ``EdgarError``.
    """
    scored = archive.scored(scorer)
    kinds = tuple(kind for kind in rules.KINDS if (scored["kind"] == kind).any())
    if not kinds:
        known = ", ".join(f"{name} ({n:,})" for name, n in archive.scorers().items()) or "none"
        raise EdgarError(
            f"there are no scores by {scorer} in {archive.path}. Scores there: {known}. Score "
            "the announcements first: `python -m agent.text_scoring`."
        )
    counts = archive.counts(kinds, scorer)
    waiting = counts["texts"] - counts["scored"]
    not_fetched = counts["filings"] - counts["fetched"]
    if (waiting or not_fetched) and not partial:
        raise EdgarError(
            f"{not_fetched:,} announcements are not downloaded yet and {waiting:,} are not "
            "scored yet. A table built now would have holes that look like days without "
            "news. Finish the download (`python -m data.edgar`) and the scoring (`python -m "
            "agent.text_scoring`), or build what there is with --partial."
        )
    panel, notes = rules.build_panel(prices, scored, kinds=kinds)
    check = rules.check_point_in_time(prices, scored, panel, kinds=kinds)
    if not check["ok"]:
        first = check["violations"][0]
        raise EdgarError(
            "the daily table of announcement scores failed its own check: rows before "
            f"{first['cut']} change when later announcements are hidden (first at "
            f"{first['first_ticker']} on {first['first_date']}, column "
            f"{first['first_column']}). Nothing was written. This is a bug: please report it."
        )
    # The summary goes into meta.json, which anyone may read: like the other
    # tables' summaries it counts rows of the open period only.
    dates = panel.index.get_level_values("date")
    listed = np.asarray(dates < TEST_START)
    if store.UNIVERSE_COLUMN in prices.columns:
        listed = listed & prices[store.UNIVERSE_COLUMN].to_numpy(dtype=bool)
    lead = panel.columns[0]
    has_value = panel[lead].notna().to_numpy()
    by_year = (
        pd.DataFrame({"year": dates.year, "listed": listed, "value": has_value & listed})[listed]
        .groupby("year")[["listed", "value"]]
        .sum()
    )
    coverage_by_year = {
        str(year): round(float(row.value / row.listed), 3) if row.listed else 0.0
        for year, row in by_year.iterrows()
    }
    filled = panel[listed].notna().mean() if listed.any() else panel.notna().mean() * 0.0
    summary = {
        "source": SOURCE,
        "scorer": scorer,
        "model": scorer.split("/")[0],
        "prompt_version": rules.PROMPT_VERSION,
        "kinds": list(kinds),
        "columns": list(panel.columns),
        "announcements": len(scored),
        "last_filed": scored["filed"].max().date().isoformat(),
        "partial": bool(waiting or not_fetched),
        "not_downloaded": int(not_fetched),
        "not_scored": int(waiting),
        "coverage": {str(name): round(float(share), 4) for name, share in filled.items()},
        "coverage_column": str(lead),
        "coverage_by_year": coverage_by_year,
        "point_in_time_check": {key: check[key] for key in ("cuts", "tickers", "n_compared")},
        **notes,
    }
    return panel, summary


def format_build_summary(summary: dict) -> str:
    lines = [
        f"daily table of announcement scores: {len(summary['columns'])} columns from "
        f"{summary['announcements']:,} scored announcements ({', '.join(summary['kinds'])}), "
        f"the last filed {summary['last_filed']}",
        f"  scored by {summary['model']} with instruction version {summary['prompt_version']}",
        f"  share of tradable rows with a value in {summary['coverage_column']}, by year "
        "(the sealed test period is not counted):",
    ]
    years = list(summary["coverage_by_year"].items())
    for start in range(0, len(years), 6):
        lines.append(
            "    " + "   ".join(f"{y} {share:.0%}" for y, share in years[start : start + 6])
        )
    if summary["partial"]:
        lines.append(
            f"  PARTIAL: {summary['not_downloaded']:,} announcements were not downloaded and "
            f"{summary['not_scored']:,} not scored when this was built."
        )
    check = summary["point_in_time_check"]
    lines.append(
        f"  look-ahead check passed: {check['n_compared']:,} values of {check['tickers']} "
        f"tickers unchanged when later announcements are hidden (cuts at "
        f"{', '.join(check['cuts'])})"
    )
    return "\n".join(lines)


def cached_panel(raw: Path, directory: Path) -> pd.DataFrame | None:
    """The whole price panel of the Sharadar cache, sealed period included.

    Built again in memory from the files in ``raw`` and checked against the
    cache, as ``python -m data.sharadar --add-fundamentals`` does: the sealed
    file itself is not read. None, with the reason printed, when there is no
    such cache or the files no longer give its prices.
    """
    from data import sharadar

    return sharadar.rebuild_cached_prices(raw, directory)


# --- command line -------------------------------------------------------------
def format_status(counts: dict, kinds: tuple[str, ...], scorer: str | None) -> str:
    lines = [
        f"stocks wanted: {counts['tickers']:,} tickers of {counts['companies']:,} companies "
        f"({counts['listed']:,} with their filings listed)",
        f"announcements wanted ({', '.join(kinds)}): {counts['filings']:,}",
        f"  looked at: {counts['fetched']:,}   with a press release: {counts['texts']:,}",
    ]
    if scorer:
        lines.append(f"  scored by {scorer}: {counts['scored']:,}")
    by_year: dict[str, list[int]] = {}
    for row in counts["years"]:
        entry = by_year.setdefault(row["year"], [0, 0, 0])
        entry[0] += row["filings"]
        entry[1] += row["texts"]
        entry[2] += row["scored"]
    if by_year:
        lines.append("  year  wanted  texts  scored")
        lines.extend(
            f"  {year}  {n:6,} {texts:6,} {scored:7,}"
            for year, (n, texts, scored) in by_year.items()
        )
    return "\n".join(lines)


def _parse_kinds(value: str) -> tuple[str, ...]:
    kinds = tuple(dict.fromkeys(part.strip().lower() for part in value.split(",") if part.strip()))
    unknown = [kind for kind in kinds if kind not in rules.KINDS]
    if unknown or not kinds:
        raise argparse.ArgumentTypeError(
            f"choose from {', '.join(rules.KINDS)} (comma separated), got {value!r}"
        )
    return kinds


def main(argv=None) -> int:
    from data import sharadar

    parser = argparse.ArgumentParser(
        prog="python -m data.edgar",
        description="Download company announcements (form 8-K press releases) from the SEC "
        "for the stocks in the Sharadar price cache, and build the daily table of their scores.",
    )
    parser.add_argument(
        "--kinds",
        type=_parse_kinds,
        default=(rules.EARNINGS,),
        metavar="LIST",
        help="which announcements: earnings (quarterly results), other (every other press "
        "release), or both as earnings,other (default: earnings)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="download at most N announcements in this run",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        metavar="N",
        help="downloads at the same time (default: 4; the pace stays under "
        "the SEC's limit whatever this is)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="list every company's filings again, to pick up new ones",
    )
    parser.add_argument(
        "--status", action="store_true", help="print what has been downloaded and scored, and stop"
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="build the daily table from the scores and save it in the cache",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="with --build: build even though some announcements are not downloaded or scored yet",
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="NAME",
        help="with --build or --status: the model whose scores to use (default: the one "
        f"that scored the texts, {DEFAULT_MODEL} when nothing is scored yet)",
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        metavar="DIR",
        help="where Sharadar's downloaded files are (default: data/raw/sharadar)",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        metavar="FILE",
        help=f"the archive file (default: data/raw/edgar/{ARCHIVE_FILE})",
    )
    args = parser.parse_args(argv)

    raw = args.raw or sharadar.raw_dir()
    directory = store.data_dir()
    path = args.archive or raw_dir() / ARCHIVE_FILE
    try:
        with Archive(path) as archive:
            scorer = scorer_name(model_in_use(archive, args.model))
            if args.status:
                kinds = _status_kinds(archive, args.kinds)
                print(format_status(archive.counts(kinds, scorer), kinds, scorer))
                return 0
            panel = cached_panel(raw, directory)
            if panel is None:
                return 2
            if args.build:
                table, summary = build_table(archive, panel, scorer, partial=args.partial)
                store.save_announcements(table, directory)
                sharadar.add_to_meta(directory, summary, "announcements")
                print(format_build_summary(summary))
                print(
                    f"saved to {directory}. The prices were not changed.\n"
                    "Use them in a research session with --announcements."
                )
                return 0
            user_agent = read_user_agent()
            if not user_agent:
                print(_NO_USER_AGENT, file=sys.stderr)
                return 2
            companies = read_companies(sharadar.find_raw(raw, "tickers"))
            n = archive.set_tickers(companies, scope(panel))
            print(f"{n:,} stocks of the cache were matched to an SEC company number")
            done = download(
                archive,
                Sec(user_agent),
                kinds=args.kinds,
                refresh=args.refresh,
                limit=args.limit,
                workers=args.workers,
            )
            counts = archive.counts(args.kinds, scorer)
            print(format_status(counts, args.kinds, scorer))
            if done["failed"]:
                print(
                    f"{done['failed']:,} downloads failed and will be tried again by the "
                    "next run of this command."
                )
            left = counts["filings"] - counts["fetched"]
            if left:
                print(f"{left:,} announcements are still to download: run the command again.")
            else:
                print(
                    "Everything wanted is downloaded. Next: `python -m agent.text_scoring "
                    "--estimate` shows how much scoring them will use."
                )
            return 0
    except KeyboardInterrupt:
        print(
            "\nstopped. What was downloaded is kept: run the command again to go on.",
            file=sys.stderr,
        )
        return 130
    except (EdgarError, sharadar.SharadarError, rules.AnnouncementsError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _status_kinds(archive: Archive, asked: tuple[str, ...]) -> tuple[str, ...]:
    """The kinds to report on: the ones asked for, or all that have texts."""
    if asked != (rules.EARNINGS,):
        return asked
    found = {
        str(kind)
        for (kind,) in archive.db.execute(
            "SELECT DISTINCT f.kind FROM filings f JOIN texts x ON x.accession = f.accession"
        )
    }
    return tuple(kind for kind in rules.KINDS if kind in found) or asked


DEFAULT_MODEL = "claude-haiku-5-5"


def model_in_use(archive: Archive, asked: str | None) -> str:
    """The model whose scores a command works with: the one asked for, or the one in use.

    Without ``--model``, that is the default model, unless the archive holds
    scores of exactly one other model and none of the default: then the job
    was started with that one, and going on with another would score every
    text a second time. With scores of several models and none of the
    default, the choice is not ours to make.
    """
    if asked:
        return asked
    suffix = scorer_name("")
    models = [name[: -len(suffix)] for name in archive.scorers() if name.endswith(suffix)]
    if DEFAULT_MODEL in models or not models:
        return DEFAULT_MODEL
    if len(models) == 1:
        return models[0]
    raise EdgarError(
        f"the archive holds scores by several models ({', '.join(sorted(models))}) and none "
        f"by {DEFAULT_MODEL}. Say which to use with --model."
    )


if __name__ == "__main__":
    from data.edgar import main as _main  # one copy of the module, not a second "__main__"

    sys.exit(_main())

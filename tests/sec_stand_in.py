"""A made-up SEC for the tests: lists of filings and filings in the layout EDGAR serves.

The layout follows the real one: a company's "submissions" file is JSON with
one list per column (checked against the live file of a real company), and a
filing is one text file with a header and each document between ``<DOCUMENT>``
tags, its type on a ``<TYPE>`` line.
"""

from __future__ import annotations

import gzip
import io
import json
import urllib.error

SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
OLDER = "https://data.sec.gov/submissions/{name}"
FILING = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{accession}.txt"


def filing_url(cik: int, accession: str) -> str:
    return FILING.format(cik=cik, folder=accession.replace("-", ""), accession=accession)


def submissions(cik: int, name: str, rows, *, former=(), files=()) -> dict:
    """A company's list of filings. ``rows`` are (accession, filed, form, items)."""
    return {
        "cik": str(cik),
        "name": name,
        "formerNames": [{"name": old, "from": "2001-01-01", "to": "2010-01-01"} for old in former],
        "filings": {"recent": columns(rows), "files": list(files)},
    }


def columns(rows) -> dict:
    """The column-wise layout of the filings in a submissions file."""
    return {
        "accessionNumber": [row[0] for row in rows],
        "filingDate": [row[1] for row in rows],
        "reportDate": [row[1] for row in rows],
        "acceptanceDateTime": [f"{row[1]}T21:30:44.000Z" for row in rows],
        "form": [row[2] for row in rows],
        "items": [row[3] for row in rows],
        "primaryDocument": ["form8k.htm"] * len(rows),
    }


def release_html(company: str, year: int, good: bool = True, symbol: str = "ACME") -> str:
    """A results press release as a company's filing agent writes it: HTML, with a table."""
    word = "exceeded" if good else "fell short of"
    change = "up 12%" if good else "down 9%"
    return f"""<html><head><title>{company} press release</title>
<style>p {{color:red}}</style></head><body>
<p><b>{company.upper()} REPORTS THIRD QUARTER {year} RESULTS</b></p>
<p>SAN JOSE, Calif., October 26, {year} -- {company}, Inc. (NASDAQ: {symbol}) today announced
financial results for its third quarter ended September 30, {year}.</p>
<p>Revenue was $1,204 million, {change} from the third quarter of {year - 1}, and {word} the
guidance the company gave in July. &quot;Demand was {"strong" if good else "weak"},&quot; said
Jane Doe, chief executive officer of {company}.</p>
<p>For the full year {year}, {company} now expects revenue of $4.8&nbsp;billion,
{"up from" if good else "down from"} its earlier forecast of $4.6 billion. More at
www.acme.example.org.</p>
<table><tr><td>(in millions)</td><td>{year}</td><td>{year - 1}</td></tr>
<tr><td>Revenue</td><td>1,204</td><td>1,075</td></tr>
<tr><td>Cost of revenue</td><td>600</td><td>560</td></tr>
<tr><td>Gross profit</td><td>604</td><td>515</td></tr>
<tr><td>Operating expenses</td><td>400</td><td>380</td></tr>
<tr><td>Operating income</td><td>204</td><td>135</td></tr>
<tr><td>Net income</td><td>150</td><td>100</td></tr></table>
<p>About {company}: {company} makes things for customers worldwide.</p>
</body></html>"""


def document(kind: str, filename: str, body: str, *, closed: bool = True) -> str:
    end = "</TEXT>\n</DOCUMENT>\n" if closed else ""
    return (
        f"<DOCUMENT>\n<TYPE>{kind}\n<SEQUENCE>1\n<FILENAME>{filename}\n"
        f"<DESCRIPTION>{kind}\n<TEXT>\n{body}\n{end}"
    )


COVER = (
    "<html><body><p>Item 2.02 Results of Operations and Financial Condition. The company "
    "issued a press release, furnished as Exhibit 99.1.</p></body></html>"
)
# What follows a press release in a real filing: pictures, encoded as text.
PICTURE = "begin 644 logo.jpg\n" + ("M" * 60 + "\n") * 3000 + "end"


def filing_text(accession: str, company: str, year: int, *, exhibit=True, good=True) -> str:
    """One 8-K as the SEC stores it: the form, perhaps a press release, then a picture."""
    parts = [
        f"<SEC-DOCUMENT>{accession}.txt : {year}1026\n<SEC-HEADER>{accession}.hdr.sgml\n"
        f"ACCESSION NUMBER:\t\t{accession}\nCONFORMED SUBMISSION TYPE:\t8-K\n"
        f"\t\tCOMPANY CONFORMED NAME:\t\t\t{company} Inc\n</SEC-HEADER>\n",
        document("8-K", "form8k.htm", COVER),
    ]
    if exhibit:
        parts.append(document("EX-99.1", "ex991.htm", release_html(company, year, good)))
    parts.append(document("GRAPHIC", "logo.jpg", PICTURE))
    parts.append("</SEC-DOCUMENT>\n")
    return "".join(parts)


class FakeResponse(io.BytesIO):
    """What ``urlopen`` returns, counting how much of the body was read."""

    def __init__(self, body: bytes, gz: bool = False) -> None:
        super().__init__(gzip.compress(body) if gz else body)
        self.headers = {"Content-Encoding": "gzip"} if gz else {}
        self.bytes_read = 0

    def read(self, n: int = -1) -> bytes:
        chunk = super().read(n)
        self.bytes_read += len(chunk)
        return chunk


class FakeSec:
    """Stands in for ``urllib.request.urlopen``: serves ``pages`` by address, 404 otherwise.

    A page is text, bytes, a dict (sent as JSON), an exception to raise, or a
    list of those to go through one call at a time.
    """

    def __init__(self, pages: dict, gz: bool = False) -> None:
        self.pages = dict(pages)
        self.gz = gz
        self.calls: list[str] = []
        self.requests: list = []
        self.responses: list[FakeResponse] = []

    def __call__(self, request, timeout=None):
        url = request.full_url
        self.calls.append(url)
        self.requests.append(request)
        page = self.pages.get(url)
        if isinstance(page, list):
            page = page.pop(0) if len(page) > 1 else page[0]
        if page is None:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if isinstance(page, Exception):
            raise page
        if isinstance(page, dict):
            page = json.dumps(page)
        body = page if isinstance(page, bytes) else page.encode("utf-8")
        response = FakeResponse(body, self.gz)
        self.responses.append(response)
        return response


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://www.sec.gov/x", code, "refused", {}, None)

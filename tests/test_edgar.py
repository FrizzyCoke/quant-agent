"""Company announcements from the SEC, on a made-up SEC.

Nothing here contacts sec.gov. ``sec_stand_in`` serves lists of filings and
filings in the layout of the real ones.
"""

from __future__ import annotations

import functools
import gzip
import json
import os
import random
import subprocess
import sys
import threading
import time
import urllib.error
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sec_stand_in import (
    COVER,
    PICTURE,
    FakeSec,
    columns,
    filing_text,
    filing_url,
    http_error,
    release_html,
    submissions,
)
from test_sharadar import CAST, SIZE, START, WATCHLIST, write_raw

from data import announcements as A
from data import edgar, sharadar, store
from data.loader import load_announcements, load_prices
from data.seal import TEST_START, UNSEAL_ENV_VAR, SealedTestError

REPO = Path(__file__).resolve().parents[1]
AGENT = "Test Person test@person.org"
MODEL = "claude-haiku-5-5"
SCORER = edgar.scorer_name(MODEL)
BOTH = (A.EARNINGS, A.OTHER)


def make_sec(pages, **more) -> tuple[edgar.Sec, FakeSec]:
    fake = FakeSec(pages, gz=more.pop("gz", False))
    return edgar.Sec(AGENT, opener=fake, sleep=more.pop("sleep", lambda s: None), **more), fake


# --- who is asking -------------------------------------------------------------------------
def test_the_contact_line_comes_from_the_environment_or_the_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv(edgar.USER_AGENT_ENV_VAR, raising=False)
    env = tmp_path / ".env"
    assert edgar.read_user_agent(env) is None  # no file
    env.write_text("OTHER=1\nSEC_USER_AGENT = 'Jane Roe jane@roe.org'  # mine\n")
    assert edgar.read_user_agent(env) == "Jane Roe jane@roe.org"
    env.write_text("export SEC_USER_AGENT=Jane Roe jane@roe.org\n")
    assert edgar.read_user_agent(env) == "Jane Roe jane@roe.org"
    monkeypatch.setenv(edgar.USER_AGENT_ENV_VAR, " Env Person env@person.org ")
    assert edgar.read_user_agent(env) == "Env Person env@person.org"


def test_env_files_written_by_windows_tools_are_read(tmp_path, monkeypatch):
    monkeypatch.delenv(edgar.USER_AGENT_ENV_VAR, raising=False)
    env = tmp_path / ".env"
    line = "SEC_USER_AGENT=Jane Roe jane@roe.org\r\n"
    env.write_bytes(b"\xef\xbb\xbf" + line.encode())  # a byte order mark
    assert edgar.read_user_agent(env) == "Jane Roe jane@roe.org"
    env.write_bytes(line.encode("utf-16"))  # PowerShell's ">"
    assert edgar.read_user_agent(env) == "Jane Roe jane@roe.org"


@pytest.mark.parametrize("value", ["", "Jane Roe", "Your Name you@example.com"])
def test_a_contact_line_without_a_real_email_does_not_count(tmp_path, monkeypatch, value):
    monkeypatch.setenv(edgar.USER_AGENT_ENV_VAR, value)
    assert edgar.read_user_agent(tmp_path / "none") is None


# --- talking to the SEC --------------------------------------------------------------------
def test_every_request_says_who_asks_and_accepts_compression():
    sec, fake = make_sec({"https://data.sec.gov/a": "hello"})
    assert sec.fetch("https://data.sec.gov/a") == b"hello"
    request = fake.requests[0]
    assert request.get_header("User-agent") == AGENT
    assert request.get_header("Accept-encoding") == "gzip"


def test_compressed_answers_are_unpacked():
    sec, _ = make_sec({"https://data.sec.gov/a": "hello " * 50_000}, gz=True)
    assert sec.fetch("https://data.sec.gov/a") == b"hello " * 50_000


def test_requests_are_spaced_to_stay_under_the_limit():
    now = [100.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    sec, _ = make_sec({"https://data.sec.gov/a": "x"}, sleep=sleep, clock=lambda: now[0])
    for _ in range(5):
        sec.fetch("https://data.sec.gov/a")
    assert sec.requests == 5
    assert slept == pytest.approx([1 / edgar.REQUESTS_PER_SECOND] * 4)
    now[0] += 10  # after a pause the next request goes at once
    sec.fetch("https://data.sec.gov/a")
    assert len(slept) == 4
    assert edgar.REQUESTS_PER_SECOND < 10  # the SEC's limit


def test_a_document_the_sec_does_not_have_is_not_asked_for_twice():
    sec, fake = make_sec({})
    with pytest.raises(edgar.NotFound):
        sec.fetch("https://www.sec.gov/none")
    assert len(fake.calls) == 1


def test_a_refusal_stops_at_once_and_says_what_to_do():
    sec, fake = make_sec({"https://www.sec.gov/x": http_error(403)})
    with pytest.raises(edgar.Blocked, match=r"SEC_USER_AGENT.*ten minutes"):
        sec.fetch("https://www.sec.gov/x")
    assert len(fake.calls) == 1


def test_a_failing_network_is_tried_again_with_longer_waits():
    slept: list[float] = []
    pages = {
        "https://www.sec.gov/x": [
            http_error(503),
            urllib.error.URLError("no route"),
            TimeoutError("slow"),
            "there",
        ]
    }
    sec, fake = make_sec(pages, sleep=slept.append, clock=lambda: 0.0)
    assert sec.fetch("https://www.sec.gov/x") == b"there"
    assert len(fake.calls) == 4
    waits = [seconds for seconds in slept if seconds >= 1]
    assert waits == sorted(waits) and len(waits) == 3


def test_a_network_that_stays_down_is_an_error_with_the_address():
    sec, fake = make_sec({"https://www.sec.gov/x": http_error(500)})
    with pytest.raises(edgar.EdgarError, match=r"could not read https://www.sec.gov/x after"):
        sec.fetch("https://www.sec.gov/x")
    assert len(fake.calls) == edgar.RETRIES


def test_a_damaged_download_is_tried_again():
    fake = FakeSec({})
    good = gzip.compress(b"whole")

    class Broken(FakeSec):
        def __call__(self, request, timeout=None):
            response = super().__call__(request, timeout)
            response.headers = {"Content-Encoding": "gzip"}
            return response

    fake = Broken({"https://www.sec.gov/x": [b"not gzip at all", good]})
    sec = edgar.Sec(AGENT, opener=fake, sleep=lambda s: None)
    assert sec.fetch("https://www.sec.gov/x") == b"whole"


def test_a_read_can_be_ended_early_by_size_or_by_what_has_arrived():
    body = "".join(f"line {i:07d}\n" for i in range(200_000))  # 2.4 MB
    sec, fake = make_sec({"https://www.sec.gov/x": body})
    part = sec.fetch("https://www.sec.gov/x", max_bytes=100_000)
    assert 100_000 <= len(part) < 100_000 + 2 * 64 * 1024
    part = sec.fetch("https://www.sec.gov/x", stop=lambda seen: b"line 0000100" in seen)
    assert fake.responses[-1].bytes_read < len(body) / 10


class WithHeaders(FakeSec):
    """A made-up SEC whose answers carry the given headers."""

    def __init__(self, pages, headers) -> None:
        super().__init__(pages)
        self.headers = headers

    def __call__(self, request, timeout=None):
        response = super().__call__(request, timeout)
        response.headers = dict(self.headers)
        return response


def test_a_compressed_answer_that_is_cut_off_is_asked_for_again():
    body = random.Random(0).randbytes(50_000)  # does not compress: the cut is in the middle
    whole = gzip.compress(body)
    fake = WithHeaders(
        {"https://www.sec.gov/x": [whole[:200], whole]}, {"Content-Encoding": "gzip"}
    )
    sec = edgar.Sec(AGENT, opener=fake, sleep=lambda s: None)
    assert sec.fetch("https://www.sec.gov/x") == body
    assert len(fake.calls) == 2


def test_an_answer_shorter_than_its_stated_length_is_asked_for_again():
    body = b"all of it " * 500
    fake = WithHeaders(
        {"https://www.sec.gov/x": [body[:1000], body]}, {"Content-Length": str(len(body))}
    )
    sec = edgar.Sec(AGENT, opener=fake, sleep=lambda s: None)
    assert sec.fetch("https://www.sec.gov/x") == body
    assert len(fake.calls) == 2
    # Ending the read on purpose is not a cut-off answer.
    assert sec.fetch("https://www.sec.gov/x", max_bytes=10) == body[: 64 * 1024]
    assert len(fake.calls) == 3


def test_where_the_connection_cannot_tell_the_caller_says_whether_the_answer_is_whole():
    sec, fake = make_sec({"https://www.sec.gov/x": ["half", "half and END"]})
    assert sec.fetch("https://www.sec.gov/x", whole=lambda body: body.endswith(b"END"))
    assert len(fake.calls) == 2
    sec, fake = make_sec({"https://www.sec.gov/x": "never whole"})
    with pytest.raises(edgar.EdgarError, match="cut off"):
        sec.fetch("https://www.sec.gov/x", whole=lambda body: False)
    assert len(fake.calls) == edgar.RETRIES


def test_a_connection_that_breaks_while_reading_is_tried_again():
    import http.client

    pages = {"https://www.sec.gov/x": [http.client.IncompleteRead(b"ha"), "there"]}
    sec, _ = make_sec(pages)
    assert sec.fetch("https://www.sec.gov/x") == b"there"


def test_the_waits_between_tries_are_short_and_a_stopped_download_does_not_wait():
    slept: list[float] = []
    sec, fake = make_sec({"https://www.sec.gov/x": http_error(500)}, sleep=slept.append)
    with pytest.raises(edgar.EdgarError):
        sec.fetch("https://www.sec.gov/x")
    assert [seconds for seconds in slept if seconds >= 1] == [2.0, 6.0, 18.0]
    sec.halt()
    with pytest.raises(edgar.Stopped):
        sec.fetch("https://www.sec.gov/x")
    assert len(fake.calls) == edgar.RETRIES  # nothing more was asked
    real = edgar.Sec(AGENT, opener=fake)
    real.halt()
    real._sleep(30)  # returns at once: the real wait ends when the download is stopped


def test_a_contact_line_no_header_can_carry_is_made_plain():
    _, fake = make_sec({"https://www.sec.gov/x": "ok"})
    assert (
        edgar.Sec("Jos\u00e9 N\u00fa\u00f1ez jose@nunez.org").user_agent
        == "Jose Nunez jose@nunez.org"
    )
    odd = edgar.Sec("\u738b\u5c0f\u660e Wang wang@example.org", opener=fake, sleep=lambda s: None)
    assert odd.fetch("https://www.sec.gov/x") == b"ok"
    assert fake.requests[0].get_header("User-agent").strip() == "Wang wang@example.org"


# --- reading the list of filings -----------------------------------------------------------
ROWS = [
    ("0001111111-18-000002", "2018-10-25", "8-K", "2.02,9.01"),
    ("0001111111-18-000003", "2018-11-05", "8-K", "5.02"),
    ("0001111111-18-000004", "2018-11-06", "10-Q", ""),
    ("0001111111-18-000005", "2018-12-03", "8-K/A", "2.02"),
    ("0001111111-17-000001", "2017-10-26", "8-K", "2.02,9.01"),
]


def test_only_8k_forms_are_taken_from_the_list_and_amendments_are_not():
    older = [{"name": "CIK0000001111-submissions-001.json", "filingFrom": "2010-01-04"}]
    payload = submissions(1111, "Acme Holdings, Inc.", ROWS, former=["OLD ACME CORP"], files=older)
    filings, files, names = edgar.parse_submissions(payload)
    assert [f["accession"] for f in filings] == [ROWS[0][0], ROWS[1][0], ROWS[4][0]]
    assert filings[0] == {
        "accession": "0001111111-18-000002",
        "filed": "2018-10-25",
        "accepted": "2018-10-25T21:30:44.000Z",
        "items": "2.02,9.01",
        "primary_doc": "form8k.htm",
    }
    assert files == [{"name": older[0]["name"], "first": "2010-01-04", "last": ""}]
    assert names == ["Acme Holdings, Inc.", "OLD ACME CORP"]


def test_an_older_file_has_the_columns_at_the_top_and_columns_may_be_missing():
    table = columns(ROWS)
    del table["items"], table["acceptanceDateTime"]
    filings, files, names = edgar.parse_submissions(table)
    assert len(filings) == 3 and files == [] and names == []
    assert filings[0]["items"] == "" and filings[0]["accepted"] == ""


@pytest.mark.parametrize("payload", [[], {"filings": {"recent": {"form": []}}}, {"filings": 3}])
def test_a_list_that_is_not_one_is_explained(payload):
    with pytest.raises(edgar.EdgarError, match="list of filings"):
        edgar.parse_submissions(payload)


def test_the_older_files_are_read_only_as_far_back_as_needed():
    old_rows = [
        ("0001111111-16-000009", "2016-10-27", "8-K", "2.02"),
        ("0001111111-15-000008", "2015-10-27", "8-K", "2.02"),
        ("0001111111-18-000002", "2018-10-25", "8-K", "2.02,9.01"),  # in both files
        ("not-an-accession", "2016-11-01", "8-K", "2.02"),
    ]
    files = [
        {"name": "CIK0000001111-submissions-001.json", "filingTo": "2016-12-31"},
        {"name": "CIK0000001111-submissions-002.json", "filingTo": "2009-12-31"},
        {"name": "../../etc/passwd.json", "filingTo": "2016-12-31"},
    ]
    pages = {
        edgar.SUBMISSIONS_URL.format(cik=1111): submissions(1111, "Acme", ROWS, files=files),
        edgar.OLDER_SUBMISSIONS_URL.format(name=files[0]["name"]): columns(old_rows),
    }
    sec, fake = make_sec(pages)
    filings, names = edgar.list_filings(sec, 1111, "2016-01-01")
    assert [f["filed"] for f in filings] == ["2016-10-27", "2017-10-26", "2018-10-25", "2018-11-05"]
    assert names == ["Acme"]
    assert len(fake.calls) == 2  # the 2009 file and the odd name were not asked for
    assert fake.calls[0] == "https://data.sec.gov/submissions/CIK0000001111.json"


def test_an_older_list_the_sec_does_not_find_is_a_fault_not_an_unknown_company(archive):
    pages = make_pages()
    del pages[edgar.OLDER_SUBMISSIONS_URL.format(name="CIK0000001111-submissions-001.json")]
    sec, _ = make_sec(pages)
    with pytest.raises(edgar.EdgarError, match="older filings") as caught:
        edgar.list_filings(sec, 1111, "2015-01-01")
    assert not isinstance(caught.value, edgar.NotFound)
    done = edgar.download(archive, sec, say=lambda line: None)
    assert done["companies_failed"] == 1 and done["companies_missing"] == 1  # GAMA only
    assert 1111 in [cik for cik, _ in archive.companies_to_list(refresh=False)]


# --- reading a filing ----------------------------------------------------------------------
def test_a_filing_is_split_into_its_documents():
    raw = filing_text("0001111111-18-000002", "Acme Holdings", 2018)
    found = edgar.split_documents(raw)
    assert [(d["type"], d["filename"]) for d in found] == [
        ("8-K", "form8k.htm"),
        ("EX-99.1", "ex991.htm"),
        ("GRAPHIC", "logo.jpg"),
    ]
    assert found[0]["body"].strip() == COVER
    cut = raw[: raw.index("About Acme")]  # the download stopped inside the press release
    assert [d["type"] for d in edgar.split_documents(cut)] == ["8-K"]


def test_html_becomes_lines_of_text_without_styles_scripts_or_hidden_data():
    html = (
        "<html><head><title>T</title><style>p{color:red}</style></head><body>"
        "<ix:header><ix:hidden>0001111111 false</ix:hidden></ix:header>"
        "<script>var x = '<p>no</p>';</script>"
        "<p>Sales&nbsp;rose <b>12%</b>\n   &amp; profit&#8217;s up.</p>"
        "<pre>kept\n  as written</pre>"
        "<div>Second<br>third</div>"
        "<table><tr><td>Revenue</td><td>1,204</td><td>1,075</td></tr></table>"
        "</body></html>"
    )
    assert [line for line in edgar.to_text(html).split("\n") if line] == [
        "Sales rose 12% & profit\u2019s up.",
        "kept",
        "as written",
        "Second",
        "third",
        "Revenue 1,204 1,075",
    ]


def test_old_plain_text_filings_lose_their_page_marks():
    old = "<PAGE>\n   ACME REPORTS RECORD SALES\n\n\n<TABLE>\n<S>  <C>\nRevenue   1,204\n</TABLE>\n"
    assert edgar.to_text(old) == "ACME REPORTS RECORD SALES\n\nRevenue 1,204"


def docs(*found) -> list[dict]:
    return [{"type": kind, "filename": name, "body": body} for kind, name, body in found]


RELEASE = release_html("Acme Holdings", 2018)


def test_the_press_release_is_the_first_exhibit_99_that_is_text():
    found = edgar.pick_release(
        docs(
            ("8-K", "form8k.htm", COVER),
            ("EX-10.1", "contract.htm", RELEASE),
            ("EX-99.1", "release.pdf", RELEASE),  # a PDF copy
            ("EX-99.2", "pic.htm", PICTURE),  # encoded, not text
            ("EX-99.3", "short.htm", "<p>See our website.</p>"),
            ("EX-99.4", "release.htm", RELEASE),
            ("EX-99.5", "slides.htm", RELEASE.replace("REPORTS", "PRESENTS")),
        ),
        A.EARNINGS,
    )
    assert found is not None
    kind, text = found
    assert kind == "EX-99.4"
    assert text.startswith("ACME HOLDINGS REPORTS THIRD QUARTER 2018 RESULTS")
    assert "Demand was strong" in text and "color:red" not in text


def test_results_told_in_the_form_itself_are_used_when_there_is_no_press_release():
    told = "<p>Revenue rose and margins widened in the quarter.</p>" * 40
    long_form = (
        "<html><body><p>UNITED STATES SECURITIES AND EXCHANGE COMMISSION</p>"
        "<p>Item 2.02 Results of Operations and Financial Condition.</p>"
        f"{told}<p>Item 9.01 Financial Statements and Exhibits.</p><p>None.</p>"
        "<p>SIGNATURES</p><p>Pursuant to the requirements of the Securities Exchange Act</p>"
    )
    assert edgar.pick_release(docs(("8-K", "f.htm", COVER)), A.EARNINGS) is None
    found = edgar.pick_release(docs(("8-K", "f.htm", long_form)), A.EARNINGS)
    assert found is not None and found[0] == "8-K"
    assert found[1].startswith("Results of Operations") and found[1].endswith("in the quarter.")
    assert "SECURITIES AND EXCHANGE" not in found[1] and "Item 9.01" not in found[1]
    # Other news without a press release is the form's legal wording: not used.
    assert edgar.pick_release(docs(("8-K", "f.htm", long_form)), A.OTHER) is None


def test_a_long_cover_page_that_only_points_to_the_press_release_is_not_an_announcement():
    # A modern form 8-K: a page of check boxes and registration details, then
    # one sentence under the item. Long, and nothing to score.
    boxes = "<p>Indicate by check mark whether the registrant is an emerging growth company.</p>"
    form = (
        f"<html><body>{boxes * 60}<p>Item 2.02. Results of Operations and Financial "
        "Condition.</p><p>On October 26 the Company issued a press release announcing its "
        "results. A copy is furnished as Exhibit 99.1.</p><p>Item 9.01. Financial Statements "
        f"and Exhibits.</p>{boxes * 10}<p>SIGNATURE</p></body></html>"
    )
    assert len(edgar.to_text(form)) > 4000
    assert edgar.pick_release(docs(("8-K", "f.htm", form)), A.EARNINGS) is None
    assert edgar.results_section("Nothing about results here.") == ""


def test_figures_in_cells_that_hold_paragraphs_still_make_rows_of_a_table():
    # Filing software wraps every cell's content in a paragraph.
    rows = [("Revenue", "1,204", "1,075"), ("Cost of revenue", "600", "560")]
    rows += [("Gross profit", "604", "515"), ("Operating income", "204", "135")]
    rows += [("Net income", "150", "100")]
    table = "".join(
        "<tr>" + "".join(f"<td><p>{cell}</p></td>" for cell in row) + "</tr>" for row in rows
    )
    text = edgar.to_text(f"<html><body><p>Results follow.</p><table>{table}</table></body></html>")
    lines = [line for line in text.splitlines() if line]
    assert lines[1].split() == ["Revenue", "1,204", "1,075"]
    assert len(lines) == 6
    assert A.drop_number_tables(text).split() == ["Results", "follow.", *A.TABLE_NOTE.split()]


def test_a_page_laid_out_with_a_table_keeps_its_paragraphs():
    first = "The company today announced record results for the quarter, " * 3
    second = "Demand was strong in every region."
    page = f"<html><body><table><tr><td><p>{first}</p><p>{second}</p></td></tr></table></body>"
    assert [line for line in edgar.to_text(page).splitlines() if line] == [first.strip(), second]


def test_a_head_that_is_never_closed_does_not_hide_the_page():
    page = "<html><head><title>Release</title><style>p {}</style><body><p>Sales rose.</p></body>"
    assert edgar.to_text(page) == "Sales rose."


def test_half_a_filing_is_not_taken_for_a_filing_without_a_press_release(archive):
    # The connection closes in the middle of the form, before the press
    # release. Recorded as "no press release", it would never be asked for again.
    pages = make_pages()
    url = filing_url(1111, "0001111111-17-000001")
    whole = pages[url]
    pages[url] = whole[: whole.index("<TYPE>EX-99.1")]
    sec, fake = make_sec(pages)
    done = edgar.download(archive, sec, say=lambda line: None)
    assert done["failed"] == 1
    assert fake.calls.count(url) == edgar.RETRIES
    looked_at = {row[0] for row in archive.db.execute("SELECT accession FROM texts")}
    assert "0001111111-17-000001" not in looked_at
    sec, _ = make_sec({**pages, url: whole})
    assert edgar.download(archive, sec, say=lambda line: None)["texts"] == 1


class Sized(FakeSec):
    """A made-up SEC that states the length of every answer, as the real one mostly does."""

    def __call__(self, request, timeout=None):
        response = super().__call__(request, timeout)
        response.headers = {"Content-Length": str(len(response.getvalue()))}
        return response


def test_a_whole_answer_that_is_no_filing_is_not_taken_for_one_without_a_press_release(archive):
    # An error page sent as a normal answer, complete and with its length
    # stated. Recorded as "no press release", it would never be asked for again.
    pages = make_pages()
    accession = "0001111111-17-000001"
    url = filing_url(1111, accession)
    real = pages[url]
    pages[url] = "<html><body><h1>Request Rate Threshold Exceeded</h1></body></html>"
    sec = edgar.Sec(AGENT, opener=Sized(pages), sleep=lambda s: None)
    with pytest.raises(edgar.EdgarError, match="is not a filing"):
        edgar.fetch_release(sec, 1111, accession, A.EARNINGS)
    done = edgar.download(archive, sec, say=lambda line: None)
    assert done["failed"] == 1 and done["no_release"] == 1
    looked_at = {row[0] for row in archive.db.execute("SELECT accession FROM texts")}
    assert accession not in looked_at
    sec = edgar.Sec(AGENT, opener=Sized({**pages, url: real}), sleep=lambda s: None)
    assert edgar.download(archive, sec, say=lambda line: None)["texts"] == 1


def test_the_download_of_a_filing_stops_when_the_press_release_has_arrived():
    accession = "0001111111-18-000002"
    raw = filing_text(accession, "Acme Holdings", 2018)
    sec, fake = make_sec({filing_url(1111, accession): raw}, gz=True)
    kind, text = edgar.fetch_release(sec, 1111, accession, A.EARNINGS)
    assert kind == "EX-99.1" and "exceeded the guidance" in text
    assert fake.calls == [
        "https://www.sec.gov/Archives/edgar/data/1111/000111111118000002/0001111111-18-000002.txt"
    ]
    plain, plain_fake = make_sec({filing_url(1111, accession): raw})
    edgar.fetch_release(plain, 1111, accession, A.EARNINGS)
    assert plain_fake.responses[0].bytes_read < len(raw) / 2  # the pictures were not read


def test_a_filing_without_a_press_release_and_one_in_an_old_encoding():
    accession = "0001111111-18-000003"
    bare = filing_text(accession, "Acme Holdings", 2018, exhibit=False)
    sec, _ = make_sec({filing_url(1111, accession): bare})
    assert edgar.fetch_release(sec, 1111, accession, A.OTHER) is None
    assert edgar.fetch_release(sec, 1111, accession, A.EARNINGS) is None  # the form is too short
    latin = filing_text(accession, "Acme Holdings", 2018).replace("Jane Doe", "Ren\u00e9e Doe")
    sec, _ = make_sec({filing_url(1111, accession): latin.encode("cp1252")})
    assert "Ren\u00e9e Doe" in edgar.fetch_release(sec, 1111, accession, A.EARNINGS)[1]


# --- which companies, and when -------------------------------------------------------------
def link(cik: int | None) -> str:
    if cik is None:
        return ""
    return f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik:010d}"


def test_the_sec_number_of_a_company_comes_from_sharadars_ticker_list(tmp_path):
    rows = [
        ("stocks", "ACME", "ACME HOLDINGS INC", link(1111)),
        ("fundamentals", "ACME", "ACME HOLDINGS INC", link(1111)),
        ("stocks", "ACMB", "ACME HOLDINGS INC CLASS B", link(1111)),
        ("stocks", "NA", "NATIONAL ALLOYS CORP", link(4444)),  # pandas would read "NA" as missing
        ("stocks", "NONE", "NO NUMBER CORP", link(None)),
        ("stocks", "ZERO", "ZERO CORP", link(0)),
        ("funds", "FUND", "A FUND", link(5555)),
    ]
    table = pd.DataFrame(rows, columns=["table", "ticker", "name", "secfilings"])
    path = tmp_path / "tickers.csv"
    table.to_csv(path, index=False)
    found = edgar.read_companies(path)
    assert found.to_dict("records") == [
        {"ticker": "ACME", "cik": 1111, "name": "ACME HOLDINGS INC"},
        {"ticker": "ACMB", "cik": 1111, "name": "ACME HOLDINGS INC CLASS B"},
        {"ticker": "NA", "cik": 4444, "name": "NATIONAL ALLOYS CORP"},
    ]
    table.drop(columns="secfilings").to_csv(path, index=False)
    with pytest.raises(edgar.EdgarError, match=r"no \['secfilings'\] column"):
        edgar.read_companies(path)


DAYS = pd.bdate_range("2016-01-01", "2019-12-31")
BETA_JOINS = pd.Timestamp("2018-01-01")


def make_prices(days=DAYS) -> pd.DataFrame:
    tickers = ["ACME", "ACMB", "BETA", "GAMA"]
    index = pd.MultiIndex.from_product([days, tickers], names=["date", "ticker"])
    prices = pd.DataFrame({"close": 1.0}, index=index)
    late = index.get_level_values("date") >= BETA_JOINS
    prices[store.UNIVERSE_COLUMN] = (index.get_level_values("ticker") != "BETA") | late
    return prices


def test_announcements_are_wanted_from_a_lead_in_before_a_stock_joins_the_list():
    spans = edgar.scope(make_prices()).set_index("ticker")
    lead = pd.Timedelta(days=edgar.LEAD_DAYS)
    assert spans.loc["ACME", "first"] == DAYS[0] - lead
    assert spans.loc["BETA", "first"] == BETA_JOINS - lead
    assert (spans["last"] == DAYS[-1]).all()
    fixed = edgar.scope(make_prices().drop(columns=store.UNIVERSE_COLUMN)).set_index("ticker")
    assert fixed.loc["BETA", "first"] == DAYS[0] - lead  # a fixed list: every row counts
    # Long enough for the first tradable row to have its announcement and the one before.
    assert edgar.LEAD_DAYS > A.EARNINGS_STALE_DAYS + A.PREVIOUS_WITHIN_DAYS


# --- the archive and the download ----------------------------------------------------------
COMPANIES = pd.DataFrame(
    {
        "ticker": ["ACME", "ACMB", "BETA", "GAMA", "ELSE"],
        "cik": [1111, 1111, 2222, 3333, 9999],
        "name": ["ACME HOLDINGS INC", "ACME HOLDINGS INC CLASS B", "BETA CORP", "GAMMA LTD", "X"],
    }
)
ACME_OLD = [("0001111111-16-000009", "2016-10-27", "8-K", "2.02")]
BETA_ROWS = [
    ("0002222222-16-000001", "2016-10-27", "8-K", "2.02"),  # long before BETA joins the list
    ("0002222222-17-000001", "2017-10-26", "8-K", "2.02"),  # the SEC has lost this one
    ("0002222222-18-000002", "2018-10-25", "8-K", "2.02,9.01"),  # no press release in it
]


def make_pages() -> dict:
    older = [{"name": "CIK0000001111-submissions-001.json", "filingTo": "2016-12-31"}]
    pages = {
        edgar.SUBMISSIONS_URL.format(cik=1111): submissions(
            1111, "Acme Holdings, Inc.", ROWS, former=["OLD ACME CORP"], files=older
        ),
        edgar.OLDER_SUBMISSIONS_URL.format(name=older[0]["name"]): columns(ACME_OLD),
        edgar.SUBMISSIONS_URL.format(cik=2222): submissions(2222, "Beta Corp", BETA_ROWS),
    }
    for accession, year, more in [
        ("0001111111-16-000009", 2016, {"good": False}),
        ("0001111111-17-000001", 2017, {}),
        ("0001111111-18-000002", 2018, {"good": False}),
        ("0001111111-18-000003", 2018, {"exhibit": False}),
    ]:
        pages[filing_url(1111, accession)] = filing_text(accession, "Acme Holdings", year, **more)
    accession = "0002222222-18-000002"
    pages[filing_url(2222, accession)] = filing_text(accession, "Beta", 2018, exhibit=False)
    return pages


@pytest.fixture
def archive(tmp_path):
    with edgar.Archive(tmp_path / "raw" / "edgar" / "a.sqlite") as found:
        found.set_tickers(COMPANIES, edgar.scope(make_prices()))
        yield found


def score(archive, accession, tone=1, usable=True, scorer=SCORER, **more) -> None:
    scores = {"usable": usable, **dict.fromkeys(A.FIELDS, 0), "tone": tone, **more}
    archive.add_score(accession, scorer, scores, 3000, 40)


def test_only_stocks_with_prices_and_an_sec_number_are_wanted(archive):
    assert list(archive.tickers()["ticker"]) == ["ACMB", "ACME", "BETA", "GAMA"]
    todo = archive.companies_to_list(refresh=False)
    lead = pd.Timedelta(days=edgar.LEAD_DAYS)
    assert todo == [
        (1111, (DAYS[0] - lead).date().isoformat()),
        (2222, (BETA_JOINS - lead).date().isoformat()),
        (3333, (DAYS[0] - lead).date().isoformat()),
    ]


def test_the_download_lists_the_filings_and_keeps_the_press_releases(archive):
    sec, fake = make_sec(make_pages(), gz=True)
    said: list[str] = []
    done = edgar.download(archive, sec, kinds=BOTH, workers=2, say=said.append)
    assert done == {
        "companies_listed": 2,
        "companies_missing": 1,  # GAMA: the SEC knows no such number
        "texts": 3,
        "no_release": 2,
        "missing": 1,
        "failed": 0,
        "companies_failed": 0,
        "stopped": "",
    }
    assert said[0] == "listing the filings of 3 companies ..."
    assert said[1] == "downloading 6 announcements ..."
    assert len(fake.calls) == 3 + 1 + 6
    text = archive.text("0001111111-18-000002")
    assert text.startswith("ACME HOLDINGS REPORTS THIRD QUARTER 2018 RESULTS")
    assert archive.text("0001111111-18-000003") is None  # looked at: no press release
    assert archive.text("0002222222-17-000001") is None  # looked at: not there
    assert archive.text("0002222222-16-000001") is None  # never wanted

    counts = archive.counts(BOTH, SCORER)
    assert (counts["tickers"], counts["companies"], counts["listed"]) == (4, 3, 3)
    assert (counts["filings"], counts["fetched"], counts["texts"], counts["scored"]) == (6, 6, 3, 0)
    assert archive.counts((A.EARNINGS,))["filings"] == 5
    by_year = {(row["year"], row["kind"]): row["texts"] for row in counts["years"]}
    assert by_year[("2018", A.EARNINGS)] == 1 and by_year[("2018", A.OTHER)] == 0
    printed = edgar.format_status(counts, BOTH, SCORER)
    assert "announcements wanted (earnings, other): 6" in printed
    assert "with a press release: 3" in printed


def test_a_second_run_downloads_nothing_again(archive):
    sec, fake = make_sec(make_pages())
    edgar.download(archive, sec, kinds=BOTH, say=lambda line: None)
    before = len(fake.calls)
    said: list[str] = []
    done = edgar.download(archive, sec, kinds=BOTH, say=said.append)
    assert len(fake.calls) == before and said == []
    assert not any(done.values())


def test_the_archive_is_a_file_that_is_still_there_after_the_program_stops(tmp_path):
    path = tmp_path / "a.sqlite"
    with edgar.Archive(path) as first:
        first.set_tickers(COMPANIES, edgar.scope(make_prices()))
        sec, fake = make_sec(make_pages())
        edgar.download(first, sec, limit=2, say=lambda line: None)
        assert first.counts((A.EARNINGS,))["fetched"] == 2
    with edgar.Archive(path) as second:
        assert second.counts((A.EARNINGS,))["fetched"] == 2
        assert [row[0] for row in second.filings_without_text((A.EARNINGS,))] == [
            "0002222222-17-000001",
            "0001111111-18-000002",
            "0002222222-18-000002",
        ]  # the oldest two are done
        before = len(fake.calls)
        edgar.download(second, sec, say=lambda line: None)
        assert len(fake.calls) == before + 3
        assert second.counts((A.EARNINGS,))["fetched"] == 5


def test_a_download_that_fails_is_tried_again_by_the_next_run(archive):
    pages = make_pages()
    broken = filing_url(1111, "0001111111-17-000001")
    whole = pages[broken]
    pages[broken] = http_error(500)
    sec, _ = make_sec(pages)
    done = edgar.download(archive, sec, say=lambda line: None)
    assert done["failed"] == 1 and done["texts"] == 2
    assert archive.counts((A.EARNINGS,))["fetched"] == 4
    sec, fake = make_sec({**pages, broken: whole})
    done = edgar.download(archive, sec, say=lambda line: None)
    assert done["texts"] == 1 and fake.calls == [broken]


def test_a_list_of_filings_that_cannot_be_read_does_not_stop_the_other_companies(archive):
    pages = make_pages()
    url = edgar.SUBMISSIONS_URL.format(cik=2222)
    listing = pages[url]
    pages[url] = "<html>Service unavailable</html>"
    sec, _ = make_sec(pages)
    done = edgar.download(archive, sec, say=lambda line: None)
    assert done["companies_failed"] == 1 and done["companies_listed"] == 1
    assert done["texts"] == 3
    assert [cik for cik, _ in archive.companies_to_list(refresh=False)] == [2222]
    sec, _ = make_sec({**pages, url: listing})
    done = edgar.download(archive, sec, say=lambda line: None)
    assert done["companies_listed"] == 1 and done["companies_failed"] == 0


def test_a_network_that_is_down_stops_the_download_after_a_few_failures(archive, monkeypatch):
    # Two, not three: the six filings are asked for oldest first, and the third
    # is the one the SEC does not have, which is an answer and starts the count
    # again. With three in a row the stop would come at the sixth and last, and
    # the test would pass only when the threads happened to hand the results
    # over in another order.
    monkeypatch.setattr(edgar, "FAILURES_IN_A_ROW", 2)
    pages = make_pages()
    for url in list(pages):
        if "Archives" in url:
            pages[url] = http_error(503)
    sec, fake = make_sec(pages)
    done = edgar.download(archive, sec, kinds=BOTH, workers=1, say=lambda line: None)
    assert done["failed"] >= 2 and "seems to be down" in done["stopped"]
    asked = {url for url in fake.calls if "Archives" in url}
    assert len(asked) < 6  # the rest were not gone through one by one
    assert archive.counts(BOTH)["fetched"] <= 1  # only the one the SEC does not have


def test_jobs_under_way_are_told_to_give_up_before_they_are_waited_for():
    # Ctrl-C with the network down: the requests in flight must hear of it at
    # once, not after each has sat out its own waits.
    halted = threading.Event()
    heard: list[bool] = []

    def work(job: int) -> int:
        if job == 0:
            raise KeyboardInterrupt
        heard.append(halted.wait(20))
        return job

    with pytest.raises(KeyboardInterrupt):
        list(edgar._parallel(work, list(range(4)), 2, halted.set))
    assert halted.is_set() and all(heard)

    # The same when the caller stops taking results.
    halted.clear()
    results = edgar._parallel(lambda job: job, list(range(8)), 2, halted.set)
    assert next(results) in range(8)
    results.close()
    assert halted.is_set()
    # A run that ends by itself tells nobody to give up.
    halted.clear()
    assert sorted(edgar._parallel(lambda job: job, list(range(8)), 2, halted.set)) == list(range(8))
    assert not halted.is_set()


def test_jobs_that_finish_together_are_handed_over_in_the_order_they_were_given(monkeypatch):
    """On a busy machine a failed job and the next one are both done when the results are read."""
    waited = edgar.wait

    def held_up(pending, return_when):
        time.sleep(0.02)  # the thread has time to finish everything it was given
        return waited(pending, return_when=return_when)

    monkeypatch.setattr(edgar, "wait", held_up)

    def work(job: int) -> int:
        if job == failing:
            raise ValueError(job)
        return job

    for failing in range(3, 11):
        got = []
        with pytest.raises(ValueError):
            for result in edgar._parallel(work, list(range(14)), 1):
                got.append(result)
        # Everything before the failure and nothing after it.
        assert got == list(range(failing))


def test_a_refusal_by_the_sec_stops_the_download(archive):
    pages = make_pages()
    pages[filing_url(1111, "0001111111-17-000001")] = http_error(403)
    sec, _ = make_sec(pages)
    with pytest.raises(edgar.Blocked):
        edgar.download(archive, sec, workers=1, say=lambda line: None)
    assert archive.counts((A.EARNINGS,))["fetched"] == 1  # what came before it is kept


def test_a_company_is_listed_again_only_for_an_earlier_day_or_on_request(archive):
    sec, _ = make_sec(make_pages())
    edgar.download(archive, sec, say=lambda line: None)
    assert archive.companies_to_list(refresh=False) == []
    assert len(archive.companies_to_list(refresh=True)) == 3
    # The stock list changes: BETA is now wanted from earlier on.
    prices = make_prices()
    prices[store.UNIVERSE_COLUMN] = True
    archive.set_tickers(COMPANIES, edgar.scope(prices))
    assert [cik for cik, _ in archive.companies_to_list(refresh=False)] == [2222]
    edgar.download(archive, sec, say=lambda line: None)
    assert "0002222222-16-000001" in {row[0] for row in archive.db.execute("SELECT * FROM texts")}


def test_a_company_is_listed_again_when_the_prices_reach_past_the_day_it_was_listed(archive):
    sec, _ = make_sec(make_pages())
    edgar.download(archive, sec, say=lambda line: None)
    assert archive.companies_to_list(refresh=False) == []
    # As if the list had been made in the middle of 2019, and the price cache
    # extended since: filings after that day were never looked for.
    archive.db.execute("UPDATE companies SET listed_at = '2019-06-30T12:00:00+00:00'")
    archive.db.commit()
    assert [cik for cik, _ in archive.companies_to_list(refresh=False)] == [1111, 2222, 3333]


def test_a_company_the_sec_stops_finding_keeps_the_names_it_had(archive):
    pages = make_pages()
    sec, _ = make_sec(pages)
    edgar.download(archive, sec, say=lambda line: None)
    before = archive.names_of(1111)
    del pages[edgar.SUBMISSIONS_URL.format(cik=1111)]
    sec, _ = make_sec(pages)
    done = edgar.download(archive, sec, refresh=True, say=lambda line: None)
    assert done["companies_missing"] == 2
    assert archive.names_of(1111) == before  # still hidden in its texts
    assert archive.companies_to_list(refresh=False) == []


def test_new_filings_are_found_by_a_refresh(archive):
    pages = make_pages()
    sec, _ = make_sec(pages)
    edgar.download(archive, sec, say=lambda line: None)
    new = ("0001111111-19-000001", "2019-10-24", "8-K", "2.02,9.01")
    pages[edgar.SUBMISSIONS_URL.format(cik=1111)] = submissions(1111, "Acme", [new, *ROWS])
    pages[filing_url(1111, new[0])] = filing_text(new[0], "Acme Holdings", 2019)
    sec, _ = make_sec(pages)
    assert edgar.download(archive, sec, say=lambda line: None)["texts"] == 0
    assert edgar.download(archive, sec, refresh=True, say=lambda line: None)["texts"] == 1
    assert archive.text(new[0]) is not None


def test_a_long_text_is_kept_up_to_a_limit_and_its_length_without_tables_is_recorded(archive):
    sec, _ = make_sec(make_pages())
    edgar.download(archive, sec, say=lambda line: None)
    archive.add_text("0001111111-17-000001", edgar.OK, "EX-99.1", "word " * 20_000)
    assert len(archive.text("0001111111-17-000001")) == edgar.STORE_CHARS
    pending = archive.texts_without_score((A.EARNINGS,), SCORER).set_index("accession")
    text = archive.text("0001111111-18-000002")
    assert (
        pending.loc["0001111111-18-000002", "narrative_chars"]
        == len(A.drop_number_tables(text))
        < len(text)
    )


def test_texts_wait_for_a_score_newest_first_and_per_scorer(archive):
    sec, _ = make_sec(make_pages())
    edgar.download(archive, sec, kinds=BOTH, say=lambda line: None)
    pending = archive.texts_without_score((A.EARNINGS,), SCORER)
    assert list(pending.columns) == ["accession", "cik", "filed", "kind", "narrative_chars"]
    assert list(pending["filed"]) == ["2018-10-25", "2017-10-26", "2016-10-27"]
    assert set(pending["cik"]) == {1111} and set(pending["kind"]) == {A.EARNINGS}
    assert len(archive.texts_without_score((A.OTHER,), SCORER)) == 0
    since = archive.texts_without_score((A.EARNINGS,), SCORER, since="2017-01-01")
    assert list(since["filed"]) == ["2018-10-25", "2017-10-26"]
    until = archive.texts_without_score((A.EARNINGS,), SCORER, until="2017-10-26")
    assert list(until["filed"]) == ["2017-10-26", "2016-10-27"]

    score(archive, "0001111111-18-000002", tone=-1)
    assert list(archive.texts_without_score((A.EARNINGS,), SCORER)["filed"]) == [
        "2017-10-26",
        "2016-10-27",
    ]
    other = edgar.scorer_name("claude-opus-5-6")
    assert len(archive.texts_without_score((A.EARNINGS,), other)) == 3
    assert archive.scorers() == {SCORER: 1}
    with pytest.raises(edgar.EdgarError, match="kinds"):
        archive.texts_without_score(("rumours",), SCORER)


def test_every_name_and_symbol_of_a_company_is_known_for_hiding(archive):
    sec, _ = make_sec(make_pages())
    edgar.download(archive, sec, say=lambda line: None)
    names, tickers = archive.names_of(1111)
    assert names == [
        "Acme Holdings, Inc.",
        "OLD ACME CORP",
        "ACME HOLDINGS INC CLASS B",
        "ACME HOLDINGS INC",
    ]
    assert sorted(tickers) == ["ACMB", "ACME"]
    assert archive.names_of(3333) == (["GAMMA LTD"], ["GAMA"])


def test_scores_come_back_per_ticker_and_only_the_usable_ones(archive):
    sec, _ = make_sec(make_pages())
    edgar.download(archive, sec, say=lambda line: None)
    score(archive, "0001111111-16-000009", tone=-2, risk=2)
    score(archive, "0001111111-17-000001", tone=2)
    score(archive, "0001111111-18-000002", usable=False)
    score(archive, "0001111111-18-000002", tone=1, scorer="someone-else/v1/10000")
    everything = archive.scored(SCORER)
    assert list(everything.columns) == ["ticker", "filed", "kind", *A.FIELDS]
    table = everything.dropna(subset=["tone"])
    assert list(zip(table["ticker"], table["filed"].dt.year, table["tone"], strict=True)) == [
        ("ACMB", 2016, -2),
        ("ACMB", 2017, 2),
        ("ACME", 2016, -2),
        ("ACME", 2017, 2),
    ]
    # The results announcements without a usable score are there too, blank:
    # the daily table has to know that the company reported.
    blank = everything[everything["tone"].isna()]
    assert set(blank["kind"]) == {A.EARNINGS}
    assert ("ACME", 2018) in set(zip(blank["ticker"], blank["filed"].dt.year, strict=True))
    assert blank[list(A.FIELDS)].isna().all().all()
    score(archive, "0001111111-17-000001", tone=0)  # scored again: the new answer replaces
    assert archive.scored(SCORER)["tone"].dropna().tolist() == [-2, 0, -2, 0]


# --- the daily table from the archive ------------------------------------------------------
def test_the_name_scores_are_stored_under_holds_everything_that_defines_them():
    assert edgar.scorer_name("m") == f"m/v{A.PROMPT_VERSION}/{A.MAX_CHARS}"


@pytest.fixture
def scored_archive(archive):
    sec, _ = make_sec(make_pages())
    edgar.download(archive, sec, say=lambda line: None)
    score(archive, "0001111111-16-000009", tone=-2, risk=2)
    score(archive, "0001111111-17-000001", tone=2)
    score(archive, "0001111111-18-000002", tone=-1)
    return archive


def test_the_table_is_built_for_the_prices_and_checked(scored_archive):
    prices = make_prices()
    panel, summary = edgar.build_table(scored_archive, prices, SCORER)
    assert panel.index.equals(prices.index)
    assert list(panel.columns) == list(A.EARNINGS_COLUMNS)  # no other news was scored
    for ticker in ("ACME", "ACMB"):
        assert np.isnan(panel.loc[(pd.Timestamp("2018-10-25"), ticker), "earn_text_tone"])
        assert panel.loc[(pd.Timestamp("2018-10-26"), ticker), "earn_text_tone"] == -1
    # BETA's announcements have no scores: its score columns are blank, and
    # the days since it reported are still counted.
    beta = panel.xs("BETA", level="ticker")
    assert beta.drop(columns="earn_text_age").isna().all().all()
    assert beta["earn_text_age"].notna().any()

    assert summary["kinds"] == [A.EARNINGS] and summary["columns"] == list(panel.columns)
    assert summary["scorer"] == SCORER and summary["model"] == MODEL
    assert summary["prompt_version"] == A.PROMPT_VERSION
    assert summary["announcements"] == 6 and summary["last_filed"] == "2018-10-25"
    assert summary["partial"] is False
    assert summary["point_in_time_check"]["n_compared"] > 0
    assert set(summary["coverage_by_year"]) == {"2016", "2017", "2018", "2019"}
    assert 0 < summary["coverage"]["earn_text_tone"] < 1
    json.dumps(summary)  # it goes into meta.json
    printed = edgar.format_build_summary(summary)
    assert "7 columns from 6 scored announcements (earnings)" in printed
    assert "look-ahead check passed" in printed and "PARTIAL" not in printed


def test_the_summary_counts_nothing_of_the_sealed_period(scored_archive):
    days = pd.bdate_range("2018-06-01", "2024-03-29")
    index = pd.MultiIndex.from_product([days, ["ACME"]], names=["date", "ticker"])
    prices = pd.DataFrame({"close": 1.0}, index=index)
    scored_archive.set_tickers(COMPANIES, edgar.scope(prices))
    scored_archive.add_filings(
        1111,
        "2015-01-01",
        [dict(accession="0001111111-24-000001", filed="2024-02-07", accepted="", items="2.02")],
        ["Acme"],
    )
    scored_archive.add_text("0001111111-24-000001", edgar.OK, "EX-99.1", "Sales rose. " * 40)
    score(scored_archive, "0001111111-24-000001", tone=2)
    panel, summary = edgar.build_table(scored_archive, prices, SCORER)
    assert panel.loc[(pd.Timestamp("2024-02-08"), "ACME"), "earn_text_tone"] == 2
    assert max(summary["coverage_by_year"]) < str(TEST_START.year)
    open_rows = panel[panel.index.get_level_values("date") < TEST_START]
    assert summary["coverage"]["earn_text_tone"] == pytest.approx(
        open_rows["earn_text_tone"].notna().mean(), abs=1e-4
    )


def test_a_table_for_prices_that_reach_further_than_the_download_is_refused(scored_archive):
    # The price cache was rebuilt with a longer history after the download.
    prices = make_prices(days=pd.bdate_range("2014-01-01", "2019-12-31"))
    scored_archive.set_tickers(COMPANIES, edgar.scope(prices))
    with pytest.raises(edgar.EdgarError, match=r"2 companies of the price cache have not"):
        edgar.build_table(scored_archive, prices, SCORER)
    _, summary = edgar.build_table(scored_archive, prices, SCORER, partial=True)
    assert summary["partial"] and summary["companies_not_listed"] == 2
    assert "2 companies were not listed" in edgar.format_build_summary(summary)


def test_scores_that_are_all_unusable_are_told_apart_from_no_scores(archive):
    sec, _ = make_sec(make_pages())
    edgar.download(archive, sec, say=lambda line: None)
    with pytest.raises(edgar.EdgarError, match="there are no scores by"):
        edgar.build_table(archive, make_prices(), SCORER)
    score(archive, "0001111111-17-000001", usable=False)
    archive.add_unreadable("0001111111-18-000002", SCORER, 3000, 40)
    with pytest.raises(edgar.EdgarError, match="found none of them usable"):
        edgar.build_table(archive, make_prices(), SCORER)
    assert archive.unreadable(SCORER) == 1


def test_an_answer_that_could_not_be_read_counts_as_done_until_asked_for_again(archive):
    sec, _ = make_sec(make_pages())
    edgar.download(archive, sec, say=lambda line: None)
    writes = archive.db.total_changes
    archive.add_unreadable("0001111111-18-000002", SCORER, 3000, 40)
    # One write: a program stopped half-way must not leave zeros standing as scores.
    assert archive.db.total_changes == writes + 1
    score(archive, "0001111111-17-000001", usable=False)
    kinds = (A.EARNINGS,)
    assert len(archive.texts_without_score(kinds, SCORER)) == 1
    again = archive.texts_without_score(kinds, SCORER, retry_unreadable=True)
    assert sorted(again["accession"]) == ["0001111111-16-000009", "0001111111-18-000002"]
    assert len(archive.texts_without_score(kinds, None)) == 3  # every text, scored or not
    assert archive.scored(SCORER)["tone"].notna().sum() == 0


def test_a_table_with_holes_is_refused_unless_asked_for(scored_archive):
    prices = make_prices()
    scored_archive.db.execute("DELETE FROM scores WHERE accession = ?", ("0001111111-17-000001",))
    scored_archive.db.execute("DELETE FROM texts WHERE accession = ?", ("0002222222-18-000002",))
    scored_archive.db.commit()
    with pytest.raises(
        edgar.EdgarError, match=r"1 announcements \(earnings\) are not downloaded.*1 are not"
    ):
        edgar.build_table(scored_archive, prices, SCORER)
    panel, summary = edgar.build_table(scored_archive, prices, SCORER, partial=True)
    assert summary["partial"] and summary["not_scored"] == 1 and summary["not_downloaded"] == 1
    assert "PARTIAL" in edgar.format_build_summary(summary)
    assert np.isnan(panel.loc[(pd.Timestamp("2017-10-27"), "ACME"), "earn_text_tone"])


def test_answers_that_could_not_be_read_are_counted_in_the_summary(scored_archive):
    _, summary = edgar.build_table(scored_archive, make_prices(), SCORER)
    assert summary["unreadable"] == 0
    assert "could not be read" not in edgar.format_build_summary(summary)
    scored_archive.add_unreadable("0001111111-16-000009", SCORER, 3000, 40)
    _, summary = edgar.build_table(scored_archive, make_prices(), SCORER)
    assert summary["unreadable"] == 1 and summary["partial"] is False
    printed = edgar.format_build_summary(summary)
    assert "1 answers of the model could not be read" in printed
    assert "--retry-unreadable" in printed


@pytest.fixture
def both_kinds(archive):
    """Results and other news downloaded and scored for ACME."""
    pages = make_pages()
    accession = "0001111111-18-000003"
    pages[filing_url(1111, accession)] = filing_text(accession, "Acme Holdings", 2018)
    sec, _ = make_sec(pages)
    edgar.download(archive, sec, kinds=BOTH, say=lambda line: None)
    for found in archive.texts_without_score(BOTH, SCORER)["accession"]:
        score(archive, found, tone=1)
    return archive


def test_other_news_enters_the_table_once_some_of_it_is_scored(both_kinds):
    panel, summary = edgar.build_table(both_kinds, make_prices(), SCORER)
    assert summary["kinds"] == list(BOTH) and list(panel.columns) == list(A.COLUMNS)
    assert panel.loc[(pd.Timestamp("2018-11-06"), "ACME"), "news_text_count"] == 1


def test_no_news_is_zero_only_for_a_company_whose_filings_were_listed(both_kinds):
    panel, _ = edgar.build_table(both_kinds, make_prices(), SCORER)
    day = pd.Timestamp("2019-06-03")
    assert both_kinds.covered_tickers() == ["ACMB", "ACME", "BETA"]
    assert panel.loc[(day, "BETA"), "news_text_count"] == 0  # listed: nothing was filed
    # GAMA's number is one the SEC does not know: nothing was looked at.
    assert panel.xs("GAMA", level="ticker").isna().all().all()


def test_the_table_can_be_built_from_the_kinds_that_are_named(both_kinds):
    prices = make_prices()
    panel, summary = edgar.build_table(both_kinds, prices, SCORER, kinds=(A.EARNINGS,))
    assert summary["kinds"] == [A.EARNINGS] and list(panel.columns) == list(A.EARNINGS_COLUMNS)
    # A trial of twenty other announcements must not stand in the way of the
    # results table: one more text of other news, not scored.
    both_kinds.add_filings(
        1111,
        "2015-01-01",
        [dict(accession="0001111111-18-000007", filed="2018-11-20", accepted="", items="8.01")],
        ["Acme Holdings, Inc."],
    )
    both_kinds.add_text("0001111111-18-000007", edgar.OK, "EX-99.1", "A plant opened. " * 40)
    with pytest.raises(edgar.EdgarError, match=r"1 are not scored.*--build --kinds earnings"):
        edgar.build_table(both_kinds, prices, SCORER)
    panel, summary = edgar.build_table(both_kinds, prices, SCORER, kinds=(A.EARNINGS,))
    assert summary["partial"] is False and "news_text_count" not in panel.columns
    panel, summary = edgar.build_table(both_kinds, prices, SCORER, kinds=BOTH, partial=True)
    assert summary["partial"] and summary["not_scored"] == 1


def test_a_named_kind_without_any_score_is_refused(scored_archive):
    with pytest.raises(edgar.EdgarError, match="no usable score for any announcement of the kind"):
        edgar.build_table(scored_archive, make_prices(), SCORER, kinds=BOTH)
    with pytest.raises(edgar.EdgarError, match="no usable score for any announcement of the kind"):
        edgar.build_table(scored_archive, make_prices(), SCORER, kinds=(A.OTHER,))


def test_without_scores_the_build_says_what_there_is(scored_archive):
    with pytest.raises(edgar.EdgarError, match=rf"no scores by other/v1.*{MODEL}.*\(3\)"):
        edgar.build_table(scored_archive, make_prices(), "other/v1/10000")


def test_a_table_that_fails_its_check_is_not_returned(scored_archive, monkeypatch):
    real = A.build_panel
    calls = {"n": 0}

    def leaky(prices, scored, **more):
        calls["n"] += 1
        if calls["n"] == 1:  # the table itself: every announcement known a day early
            scored = scored.assign(filed=scored["filed"] - pd.Timedelta(days=1))
        return real(prices, scored, **more)

    monkeypatch.setattr(A, "build_panel", leaky)
    with pytest.raises(edgar.EdgarError, match="failed its own check"):
        edgar.build_table(scored_archive, make_prices(), SCORER)


# --- which model's scores ------------------------------------------------------------------
def test_without_a_model_named_the_one_that_scored_the_texts_is_used(scored_archive):
    archive = scored_archive
    assert edgar.DEFAULT_MODEL == MODEL
    assert edgar.model_in_use(archive, None) == MODEL
    assert edgar.model_in_use(archive, "claude-opus-5-6") == "claude-opus-5-6"
    archive.db.execute("DELETE FROM scores")
    assert edgar.model_in_use(archive, None) == MODEL  # nothing scored yet: the default
    score(archive, "0001111111-17-000001", scorer=edgar.scorer_name("claude-opus-5-6"))
    assert edgar.model_in_use(archive, None) == "claude-opus-5-6"  # the job was started with it
    score(archive, "0001111111-17-000001", scorer="claude-opus-5-6/v0/8000")  # an old version
    assert edgar.model_in_use(archive, None) == "claude-opus-5-6"
    score(archive, "0001111111-17-000001", scorer=edgar.scorer_name("claude-sonnet-5-6"))
    with pytest.raises(edgar.EdgarError, match=r"several models .*Say which to use with --model"):
        edgar.model_in_use(archive, None)
    score(archive, "0001111111-17-000001")
    assert edgar.model_in_use(archive, None) == MODEL


# --- beside the prices ---------------------------------------------------------------------
def test_the_table_is_stored_beside_the_prices_with_the_test_period_sealed(cache, monkeypatch):
    table = pd.DataFrame(
        {"earn_text_tone": np.float32(1.0), "earn_text_age": np.float32(3.0)}, index=cache.index
    )
    assert not store.has_announcements()
    with pytest.raises(FileNotFoundError, match=r"python -m data\.edgar"):
        load_announcements()
    store.save_announcements(table)
    assert store.has_announcements()
    found = load_announcements()
    assert found.index.equals(load_prices().index)
    assert found.index.get_level_values("date").max() < TEST_START
    assert list(found.columns) == list(table.columns)
    assert len(load_announcements(tickers=["AAA"], start="2020-01-01", end="2020-12-31")) == 262
    with pytest.raises(SealedTestError):
        load_announcements(include_test=True)
    monkeypatch.setenv(UNSEAL_ENV_VAR, "1")
    assert load_announcements(include_test=True).index.equals(table.sort_index().index)
    assert store.ANNOUNCEMENTS_FILE in store.CACHE_FILES
    assert store.TEST_ANNOUNCEMENTS_FILE in store.CACHE_FILES
    assert store.remove_announcements() and not store.has_announcements()
    assert not store.remove_announcements()
    with pytest.raises(ValueError, match="float"):
        store.save_announcements(table.astype("int64"))


# --- the command ---------------------------------------------------------------------------
QUARTERS = [
    f"{year}-{month}"
    for year in range(2020, 2025)
    for month in ("02-10", "05-12", "08-11", "11-10")
    if f"{year}-{month}" < "2024-06-01"
]
NUMBERS = {name: 1000 + i for i, name in enumerate(CAST) if name != "NA"}


def write_companies(directory: Path) -> None:
    """The ticker list with the columns of the real one that lead to the SEC."""
    rows = [
        {
            "table": table,
            "permaticker": 100 + i,
            "ticker": name,
            "name": f"{name}CO HOLDINGS INC",
            "category": category,
            "secfilings": link(NUMBERS.get(name)),
        }
        for i, (name, (category, *_)) in enumerate(CAST.items())
        for table in ("stocks", "fundamentals")
    ]
    with zipfile.ZipFile(directory / "tickers.csv.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("tickers.csv", pd.DataFrame(rows).to_csv(index=False))


def accession_of(cik: int, number: int) -> str:
    return f"{cik:010d}-21-{number:06d}"


def company_pages() -> dict:
    pages = {}
    for name, cik in NUMBERS.items():
        rows = [(accession_of(cik, i), day, "8-K", "2.02,9.01") for i, day in enumerate(QUARTERS)]
        pages[edgar.SUBMISSIONS_URL.format(cik=cik)] = submissions(
            cik, f"{name.title()}co Holdings, Inc.", rows
        )
        for i, day in enumerate(QUARTERS):
            pages[filing_url(cik, accession_of(cik, i))] = filing_text(
                accession_of(cik, i), f"{name.title()}co Holdings", int(day[:4]), good=i % 2 == 0
            )
    return pages


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    directory = write_raw(tmp_path_factory.mktemp("raw_for_edgar"))
    write_companies(directory)
    return directory


@pytest.fixture
def setup(raw, tmp_path, monkeypatch):
    """A Sharadar cache built from the made-up files, and a made-up SEC behind the command."""
    directory = tmp_path / "cache"
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(directory))
    monkeypatch.delenv(UNSEAL_ENV_VAR, raising=False)
    monkeypatch.setenv(edgar.USER_AGENT_ENV_VAR, AGENT)
    monkeypatch.chdir(tmp_path)  # no settings.toml or .env of whoever runs the tests
    args = ["--skip-download", "--raw-dir", str(raw), "--start", START]
    assert sharadar.main([*args, "--size", str(SIZE), "--watchlist", str(WATCHLIST)]) == 0
    fake = FakeSec(company_pages())
    monkeypatch.setattr(
        edgar, "Sec", functools.partial(edgar.Sec, opener=fake, sleep=lambda s: None)
    )
    archive = tmp_path / "edgar" / "a.sqlite"
    return {
        "cache": directory,
        "fake": fake,
        "args": ["--raw", str(raw), "--archive", str(archive)],
        "archive": archive,
    }


def score_everything(path: Path) -> int:
    with edgar.Archive(path) as archive:
        pending = archive.texts_without_score((A.EARNINGS,), SCORER)
        for row in pending.itertuples():
            good = "exceeded" in archive.text(row.accession)
            score(archive, row.accession, tone=2 if good else -1)
        return len(pending)


def test_the_three_commands_make_a_table_the_loader_reads(setup, capsys):
    before = {
        name: (setup["cache"] / name).read_bytes()
        for name in (store.PRICES_FILE, store.TEST_PRICES_FILE)
    }
    assert edgar.main(setup["args"]) == 0
    out = capsys.readouterr().out
    assert "stocks of the cache were matched to an SEC company number" in out
    assert "Everything wanted is downloaded" in out and "text_scoring --estimate" in out
    assert all(request.get_header("User-agent") == AGENT for request in setup["fake"].requests)
    calls = len(setup["fake"].calls)
    assert calls > 20

    assert edgar.main([*setup["args"], "--status"]) == 0
    status = capsys.readouterr().out
    assert "announcements wanted (earnings)" in status and f"scored by {SCORER}: 0" in status
    assert len(setup["fake"].calls) == calls

    assert edgar.main([*setup["args"], "--build"]) == 2  # nothing is scored yet
    assert "no scores by" in capsys.readouterr().err
    assert not store.has_announcements()

    n = score_everything(setup["archive"])
    assert n > 20
    assert edgar.main([*setup["args"], "--build"]) == 0
    out = capsys.readouterr().out
    assert "look-ahead check passed" in out and "The prices were not changed" in out
    assert "--announcements" in out
    assert len(setup["fake"].calls) == calls  # building asks the SEC nothing

    for name, content in before.items():
        assert (setup["cache"] / name).read_bytes() == content
    prices = load_prices()
    table = load_announcements()
    assert table.index.equals(prices.index)
    assert list(table.columns) == list(A.EARNINGS_COLUMNS)
    listed = prices[store.UNIVERSE_COLUMN].to_numpy(dtype=bool)
    assert table[~listed].isna().all().all()
    assert table.loc[listed, "earn_text_tone"].notna().mean() > 0.8
    assert set(table["earn_text_tone"].dropna().unique()) == {2.0, -1.0}
    na = table.xs("NA", level="ticker")  # no SEC number: nothing is known
    assert na.isna().all().all()
    with pytest.raises(SealedTestError):
        load_announcements(include_test=True)

    meta = store.read_meta()["announcements"]
    assert meta["scorer"] == SCORER and meta["kinds"] == [A.EARNINGS]
    # The source names the model: it is shown wherever the columns are described.
    assert meta["source"].startswith(edgar.SOURCE) and meta["source"].endswith(MODEL)
    assert "built_at_utc" in meta and meta["unreadable"] == 0

    # --kinds on the build: a kind that was never scored is refused by name.
    assert edgar.main([*setup["args"], "--build", "--kinds", "earnings,other"]) == 2
    assert "no usable score for any announcement of the kind other" in capsys.readouterr().err
    assert edgar.main([*setup["args"], "--build", "--kinds", "earnings"]) == 0
    assert "look-ahead check passed" in capsys.readouterr().out
    assert max(meta["coverage_by_year"]) == "2023"


def test_the_download_can_be_done_in_parts(setup, capsys):
    assert edgar.main([*setup["args"], "--limit", "5"]) == 0
    out = capsys.readouterr().out
    assert "downloading 5 announcements" in out and "still to download" in out
    assert edgar.main(setup["args"]) == 0
    assert "Everything wanted is downloaded" in capsys.readouterr().out


def test_a_rebuild_of_the_prices_removes_the_table_and_keeps_the_archive(setup, capsys, raw):
    assert edgar.main(setup["args"]) == 0
    score_everything(setup["archive"])
    assert edgar.main([*setup["args"], "--build"]) == 0
    assert store.has_announcements(setup["cache"])
    capsys.readouterr()
    args = ["--skip-download", "--raw-dir", str(raw), "--start", START]
    assert sharadar.main([*args, "--size", str(SIZE), "--watchlist", str(WATCHLIST)]) == 0
    out = capsys.readouterr().out
    assert not store.has_announcements(setup["cache"])
    assert "announcement scores that were in the cache" in out and "--build" in out
    assert "announcements" not in store.read_meta(setup["cache"])
    calls = len(setup["fake"].calls)
    assert edgar.main([*setup["args"], "--build"]) == 0  # nothing to download or score again
    assert len(setup["fake"].calls) == calls


def test_a_download_that_gives_up_says_so_and_can_be_run_again(setup, capsys, monkeypatch):
    monkeypatch.setattr(edgar, "FAILURES_IN_A_ROW", 4)
    pages = dict(setup["fake"].pages)
    setup["fake"].pages = {
        url: http_error(503) if "Archives" in url else page for url, page in pages.items()
    }
    assert edgar.main(setup["args"]) == 3
    captured = capsys.readouterr()
    assert "seems to be down" in captured.err and "tried again" in captured.out
    setup["fake"].pages = pages
    assert edgar.main(setup["args"]) == 0
    assert "Everything wanted is downloaded" in capsys.readouterr().out


def test_scores_by_several_models_do_not_stand_in_the_way_of_a_download(setup, capsys):
    assert edgar.main([*setup["args"], "--limit", "2"]) == 0
    with edgar.Archive(setup["archive"]) as archive:
        pending = archive.texts_without_score((A.EARNINGS,), None)
        for model, row in zip(("model-a", "model-b"), pending.itertuples(), strict=True):
            score(archive, row.accession, scorer=edgar.scorer_name(model))
    capsys.readouterr()
    assert edgar.main(setup["args"]) == 0
    assert "Everything wanted is downloaded" in capsys.readouterr().out
    assert edgar.main([*setup["args"], "--status"]) == 0
    assert edgar.main([*setup["args"], "--build"]) == 2
    assert "Say which to use with --model" in capsys.readouterr().err


def test_an_archive_another_run_is_writing_is_explained(tmp_path):
    import sqlite3

    busy = edgar.archive_problem(
        tmp_path / "a.sqlite", sqlite3.OperationalError("database is locked")
    )
    assert "in use by another run" in busy and "One at a time" in busy
    other = edgar.archive_problem(
        tmp_path / "a.sqlite", sqlite3.DatabaseError("file is not a database")
    )
    assert "could not be read or written: file is not a database" in other


def test_without_a_contact_line_nothing_is_asked_of_the_sec(setup, capsys, monkeypatch):
    monkeypatch.delenv(edgar.USER_AGENT_ENV_VAR)
    assert edgar.main(setup["args"]) == 2
    err = capsys.readouterr().err
    assert "SEC_USER_AGENT=Your Name you@example.com" in err
    assert setup["fake"].calls == []


def test_a_refusal_is_a_message_not_a_traceback(setup, capsys):
    setup["fake"].pages = {url: http_error(403) for url in setup["fake"].pages}
    assert edgar.main(setup["args"]) == 2
    assert "error: the SEC refused the request" in capsys.readouterr().err


def test_without_a_sharadar_cache_the_command_explains(tmp_path, monkeypatch, capsys, raw):
    monkeypatch.setenv(store.DATA_DIR_ENV_VAR, str(tmp_path / "empty"))
    monkeypatch.setenv(edgar.USER_AGENT_ENV_VAR, AGENT)
    args = ["--raw", str(raw), "--archive", str(tmp_path / "a.sqlite")]
    assert edgar.main(args) == 2
    assert "no Sharadar price cache" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["", "rumours", "earnings,rumours"])
def test_unknown_kinds_are_refused(value, capsys):
    with pytest.raises(SystemExit):
        edgar.main(["--kinds", value, "--status"])
    assert "choose from earnings, other" in capsys.readouterr().err


def test_run_as_a_module_the_status_of_an_empty_archive_is_printed(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    done = subprocess.run(
        [sys.executable, "-m", "data.edgar", "--status", "--archive", str(tmp_path / "a.sqlite")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "stocks wanted: 0 tickers" in done.stdout

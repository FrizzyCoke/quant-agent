"""Scores two made-up announcements through the real Claude Code binary and a local server.

Started by test_text_scoring.py in a clean environment. Prints one line,
``SCORING_SUMMARY {json}``, with what the server was sent and what was saved.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]

from sec_stand_in import FakeSec, filing_text, filing_url, submissions  # noqa: E402

from agent import text_scoring  # noqa: E402
from data import announcements as rules  # noqa: E402
from data import edgar  # noqa: E402

ANSWER = {"usable": True, "tone": 1, "surprise": 2, "outlook": -1, "hype": 0, "risk": 1}
REQUESTS: list[dict] = []
OTHER: list[str] = []


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        pass

    def _send(self, status: int, payload: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        OTHER.append(f"GET {self.path}")
        self._send(
            404,
            b'{"type":"error","error":{"type":"not_found_error","message":"mock"}}',
            "application/json",
        )

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}"
        if self.path.split("?")[0] != "/v1/messages":
            OTHER.append(f"POST {self.path}")
            self._send(
                404,
                b'{"type":"error","error":{"type":"not_found_error","message":"x"}}',
                "application/json",
            )
            return
        body = json.loads(raw)
        REQUESTS.append(body)
        text = "Here it is:\n" + json.dumps(ANSWER)
        usage = {
            "input_tokens": 2000,
            "output_tokens": 40,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }
        message = {
            "id": f"msg_{len(REQUESTS):04d}",
            "type": "message",
            "role": "assistant",
            "model": body.get("model"),
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": usage,
        }
        if not body.get("stream"):
            self._send(200, json.dumps(message).encode(), "application/json")
            return
        events = [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {**message, "content": [], "stop_reason": None},
                },
            ),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": text},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": usage,
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        payload = "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)
        self._send(200, payload.encode(), "text/event-stream")


def make_archive(path: Path) -> None:
    """Two results announcements of one made-up company, downloaded from a made-up SEC."""
    import pandas as pd

    rows = [
        ("0001111111-17-000001", "2017-10-26", "8-K", "2.02,9.01"),
        ("0001111111-18-000002", "2018-10-25", "8-K", "2.02,9.01"),
    ]
    pages = {edgar.SUBMISSIONS_URL.format(cik=1111): submissions(1111, "Acme Holdings, Inc.", rows)}
    for accession, day, _, _ in rows:
        pages[filing_url(1111, accession)] = filing_text(accession, "Acme Holdings", int(day[:4]))
    days = pd.bdate_range("2017-01-02", "2018-12-31")
    index = pd.MultiIndex.from_product([days, ["ACME"]], names=["date", "ticker"])
    prices = pd.DataFrame({"close": 1.0}, index=index)
    companies = pd.DataFrame({"ticker": ["ACME"], "cik": [1111], "name": ["ACME HOLDINGS INC"]})
    sec = edgar.Sec("Test Person test@person.org", opener=FakeSec(pages), sleep=lambda s: None)
    with edgar.Archive(path) as archive:
        archive.set_tickers(companies, edgar.scope(prices))
        edgar.download(archive, sec, say=lambda line: None)


def main() -> int:
    work = Path(sys.argv[1])
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    path = work / "a.sqlite"
    make_archive(path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{server.server_address[1]}"
    code = text_scoring.main(["--archive", str(path), "--yes", "--parallel", "2"])
    server.shutdown()

    def text_of(part) -> str:
        if isinstance(part, str):
            return part
        return "\n".join(str(block.get("text", "")) for block in part if isinstance(block, dict))

    scorer = edgar.scorer_name(edgar.DEFAULT_MODEL)
    with edgar.Archive(path) as archive:
        saved = archive.scored(scorer)
    home = Path(os.environ["HOME"])
    summary = {
        "exit": code,
        "requests": [
            {
                "model": body.get("model"),
                "tools": [tool.get("name") for tool in body.get("tools") or []],
                "system": text_of(body.get("system") or ""),
                "messages": [
                    {"role": m.get("role"), "text": text_of(m.get("content") or "")}
                    for m in body.get("messages") or []
                ],
                "thinking": body.get("thinking"),
                "effort": (body.get("output_config") or {}).get("effort"),
            }
            for body in REQUESTS
        ],
        "other": OTHER,
        "saved": saved.assign(filed=saved["filed"].dt.strftime("%Y-%m-%d")).to_dict("records"),
        "session_files": sorted(str(p.relative_to(home)) for p in home.rglob("*.jsonl")),
        "prompt": rules.PROMPT,
    }
    print("SCORING_SUMMARY " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())

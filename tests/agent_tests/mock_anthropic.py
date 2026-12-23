"""A tiny stand-in for the Anthropic Messages API, for end-to-end tests.

It lets the real Claude Code binary run a whole agent session with no API key
and no cost: each request to ``/v1/messages`` is answered with the next step
of a script. A step is a function that receives the request body and returns
a list of content blocks, for example::

    [{"type": "text", "text": "hello"},
     {"type": "tool_use", "name": "mcp__quant__evaluate", "input": {"run_id": "r002"}}]

Only what Claude Code needs is implemented: streaming and non-streaming
message responses with text and tool_use blocks.

A run has two agents, the researcher and then the auditor, and each has a
script of its own. A request belongs to the auditor when the auditor's
verdict tool is among the tools it offers.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

Step = Callable[[dict[str, Any]], list[dict[str, Any]]]


def last_tool_results(body: dict[str, Any]) -> list[dict[str, Any]]:
    """The tool_result blocks in the most recent user message, as plain dicts."""
    for message in reversed(body.get("messages", [])):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            return []
        results = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                inner = block.get("content")
                if isinstance(inner, list):
                    inner = " ".join(
                        str(part.get("text", "")) for part in inner if isinstance(part, dict)
                    )
                results.append({"text": str(inner or ""), "is_error": bool(block.get("is_error"))})
        return results
    return []


AUDIT_TOOL = "mcp__audit__submit_verdict"


class MockAnthropic:
    def __init__(
        self,
        steps: list[Step],
        input_tokens: int = 1000,
        output_tokens: int = 200,
        audit_steps: list[Step] | None = None,
    ) -> None:
        self.steps = list(steps)
        self.audit_steps = list(audit_steps or [])
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        # The researcher's requests, and what it was shown after each step.
        self.requests: list[dict[str, Any]] = []
        self.tool_results: list[list[dict[str, Any]]] = []
        # The same for the auditor.
        self.audit_requests: list[dict[str, Any]] = []
        self.audit_tool_results: list[list[dict[str, Any]]] = []
        self.other_paths: list[str] = []
        self._lock = threading.Lock()
        self._counter = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    def _is_agent_request(self, body: dict[str, Any]) -> bool:
        """Claude Code also makes small side requests (titles and the like)."""
        return bool(body.get("tools"))

    def _is_audit_request(self, body: dict[str, Any]) -> bool:
        return any(t.get("name") == AUDIT_TOOL for t in body.get("tools") or [])

    def _respond(self, body: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
        with self._lock:
            self._counter += 1
            if not self._is_agent_request(body):
                return [{"type": "text", "text": "ok"}], "end_turn"
            if self._is_audit_request(body):
                requests, results, steps = (
                    self.audit_requests,
                    self.audit_tool_results,
                    self.audit_steps,
                )
            else:
                requests, results, steps = self.requests, self.tool_results, self.steps
            requests.append(body)
            results.append(last_tool_results(body))
            index = len(requests) - 1
            serial = self._counter
        if index < len(steps):
            blocks = steps[index](body)
        else:
            blocks = [{"type": "text", "text": "Script finished."}]
        for n, block in enumerate(blocks):
            if block["type"] == "tool_use":
                block.setdefault("id", f"toolu_mock_{serial:05d}_{n}")
        stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
        return blocks, stop

    def _usage(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }

    def _sse(self, body: dict[str, Any], blocks: list[dict[str, Any]], stop: str) -> bytes:
        events: list[tuple[str, dict[str, Any]]] = [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": f"msg_mock_{self._counter:04d}",
                        "type": "message",
                        "role": "assistant",
                        "model": body.get("model", "mock"),
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {**self._usage(), "output_tokens": 1},
                    },
                },
            )
        ]
        for i, block in enumerate(blocks):
            if block["type"] == "text":
                start = {"type": "text", "text": ""}
                delta = {"type": "text_delta", "text": block["text"]}
            else:
                start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
                delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
            events += [
                (
                    "content_block_start",
                    {"type": "content_block_start", "index": i, "content_block": start},
                ),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": i, "delta": delta},
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": i}),
            ]
        events += [
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop, "stop_sequence": None},
                    "usage": {"output_tokens": self.output_tokens},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        return "".join(
            f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events
        ).encode()

    def _json(self, body: dict[str, Any], blocks: list[dict[str, Any]], stop: str) -> bytes:
        return json.dumps(
            {
                "id": f"msg_mock_{self._counter:04d}",
                "type": "message",
                "role": "assistant",
                "model": body.get("model", "mock"),
                "content": blocks,
                "stop_reason": stop,
                "stop_sequence": None,
                "usage": self._usage(),
            }
        ).encode()

    # ------------------------------------------------------------------
    def start(self) -> str:
        mock = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:  # silence
                pass

            def _send(
                self,
                status: int,
                payload: bytes,
                content_type: str,
                headers: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                mock.other_paths.append(f"GET {self.path}")
                self._send(
                    404,
                    b'{"type":"error","error":{"type":"not_found_error","message":"mock"}}',
                    "application/json",
                )

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                path = self.path.split("?")[0]
                if path != "/v1/messages":
                    mock.other_paths.append(f"POST {self.path}")
                    if path.endswith("/count_tokens"):
                        self._send(200, b'{"input_tokens": 100}', "application/json")
                    else:
                        self._send(
                            404,
                            b'{"type":"error","error":{"type":"not_found_error","message":"mock"}}',
                            "application/json",
                        )
                    return
                try:
                    body = json.loads(raw)
                except json.JSONDecodeError:
                    body = {}
                blocks, stop = mock._respond(body)
                if blocks and blocks[0].get("type") == "http_error":
                    # A step that answers with an API error instead of a message.
                    failure = blocks[0]
                    payload = {
                        "type": "error",
                        "error": {
                            "type": failure.get("kind", "api_error"),
                            "message": failure.get("message", "mock failure"),
                        },
                    }
                    self._send(
                        int(failure.get("status", 500)),
                        json.dumps(payload).encode(),
                        "application/json",
                        # Tells the client not to try the request again by itself.
                        {"x-should-retry": "false"},
                    )
                    return
                if body.get("stream"):
                    self._send(200, mock._sse(body, blocks, stop), "text/event-stream")
                else:
                    self._send(200, mock._json(body, blocks, stop), "application/json")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

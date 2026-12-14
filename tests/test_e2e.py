"""The plain HTTP client, exercised against a local stub server.

The stub speaks the same stream shape as an OpenAI-compatible server: an empty
first chunk, one chunk with text, and a final chunk with no choices that carries
the usage object. It runs on an ephemeral loopback port so the checks never
reach the network and never need a GPU.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from prefix_gap import e2e
from prefix_gap.trace import Trace, TraceRequest, write_trace


class WordTokenizer:
    """Tokenizer double: one token per whitespace-separated word."""

    name_or_path = "stub-tokenizer"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(range(len(text.split())))


class StubServer:
    """An OpenAI-compatible endpoint whose readings the test controls.

    Cached tokens follow the longest shared word prefix with an earlier prompt,
    rounded down to a block of 16 and capped one token below the prompt. That is
    close enough to prefix caching to exercise the client without a cache.
    """

    def __init__(self) -> None:
        self.models = ["stub-model"]
        self.include_usage = True
        self.include_details = True
        self.cache = True
        self.prompt_token_offset = 0
        self.first_token_delay = 0.0
        self.fail_on_call: int | None = None
        self.prompts: list[str] = []
        self.arrivals: list[float] = []
        self._history: list[list[str]] = []
        self._lock = threading.Lock()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.httpd.daemon_threads = True

    @property
    def base_url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path.rstrip("/") != "/v1/models":
                    self.send_error(404)
                    return
                body = json.dumps(
                    {
                        "object": "list",
                        "data": [
                            {"id": model, "object": "model", "owned_by": "stub"}
                            for model in stub.models
                        ],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if self.path.rstrip("/") != "/v1/completions":
                    self.send_error(404)
                    return
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
                stub.complete(self, payload)

        return Handler

    def complete(
        self, handler: BaseHTTPRequestHandler, payload: dict[str, Any]
    ) -> None:
        prompt = str(payload.get("prompt") or "")
        words = prompt.split()
        with self._lock:
            self.prompts.append(prompt)
            self.arrivals.append(time.perf_counter())
            call = len(self.prompts)

        if self.fail_on_call == call:
            body = json.dumps({"error": {"message": "stub failure"}}).encode()
            handler.send_response(500)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
            return

        prompt_tokens = len(words) + self.prompt_token_offset
        cached_tokens = 0
        if self.cache:
            shared = max(
                (self._shared_prefix(words, previous) for previous in self._history),
                default=0,
            )
            cached_tokens = min(shared, max(0, prompt_tokens - 1)) // 16 * 16
        self._history.append(words)

        usage: dict[str, Any] | None = None
        if self.include_usage:
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 1,
                "total_tokens": prompt_tokens + 1,
            }
            if self.include_details:
                usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}

        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.end_headers()
        try:
            self._emit(
                handler,
                {"choices": [{"index": 0, "text": "", "finish_reason": None}]},
            )
            if self.first_token_delay:
                time.sleep(self.first_token_delay)
            self._emit(
                handler,
                {"choices": [{"index": 0, "text": "x", "finish_reason": None}]},
            )
            final: dict[str, Any] = {"choices": []}
            if usage is not None:
                final["usage"] = usage
            self._emit(handler, final)
            handler.wfile.write(b"data: [DONE]\n\n")
            handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        handler.close_connection = True

    @staticmethod
    def _shared_prefix(left: list[str], right: list[str]) -> int:
        for index, (one, other) in enumerate(zip(left, right)):
            if one != other:
                return index
        return min(len(left), len(right))

    @staticmethod
    def _emit(handler: BaseHTTPRequestHandler, record: dict[str, Any]) -> None:
        handler.wfile.write(b"data: " + json.dumps(record).encode() + b"\n\n")
        handler.wfile.flush()


@pytest.fixture()
def stub() -> Iterator[StubServer]:
    server = StubServer()
    thread = threading.Thread(target=server.httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.httpd.shutdown()
        server.httpd.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def _closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


BASE = "user: " + " ".join(f"word{index}" for index in range(40))


def _trace(
    entries: Sequence[tuple[str, str]], step_ms: float = 20.0
) -> Trace:
    requests = tuple(
        TraceRequest(
            t_ms=index * step_ms,
            n_input=len(text.split()),
            session=session,
            text=text,
        )
        for index, (session, text) in enumerate(entries)
    )
    return Trace(
        meta={"format": "round-major-jsonl", "n_requests": len(requests)},
        requests=requests,
    )


def test_parse_sse_lines_reads_text_and_usage() -> None:
    lines = [
        b": keep-alive",
        b"",
        b"data:",
        b'data: {"choices":[{"index":0,"text":"","finish_reason":null}],"usage":null}',
        b'data: {"choices":[{"index":0,"text":"Hel","finish_reason":null}],"usage":null}',
        b'data: {"choices":[{"index":0,"text":"lo","finish_reason":"length"}],"usage":null}',
        b'data: {"choices":[],"usage":{"prompt_tokens":12,'
        b'"prompt_tokens_details":{"cached_tokens":8}}}',
        b"data: [DONE]",
        b'data: {"choices":[{"index":0,"text":"ignored"}]}',
    ]

    events = list(e2e.parse_sse_lines(lines))

    assert [event.text for event in events] == ["", "Hel", "lo", ""]
    assert events[-1].usage == {
        "prompt_tokens": 12,
        "prompt_tokens_details": {"cached_tokens": 8},
    }
    assert all(event.usage is None for event in events[:-1])


def test_parse_sse_lines_stops_at_done() -> None:
    events = list(
        e2e.parse_sse_lines(
            ['data: {"choices":[]}', "data: [DONE]", 'data: {"choices":[]}']
        )
    )

    assert len(events) == 1


def test_parse_sse_lines_rejects_a_non_json_data_line() -> None:
    with pytest.raises(e2e.ProbeError, match="not JSON"):
        list(e2e.parse_sse_lines(["data: not json"]))


def test_measure_ttft_times_the_first_text_chunk() -> None:
    def lines() -> Iterator[bytes]:
        yield b'data: {"choices":[{"index":0,"text":""}],"usage":null}'
        time.sleep(0.2)
        yield b'data: {"choices":[{"index":0,"text":"x"}],"usage":null}'
        yield (
            b'data: {"choices":[],"usage":{"prompt_tokens":4,'
            b'"prompt_tokens_details":{"cached_tokens":0}}}'
        )
        yield b"data: [DONE]"

    reading = e2e.measure_ttft_and_usage(lines())

    assert reading.ttft_ms >= 150
    assert reading.prompt_tokens == 4
    assert reading.cached_tokens == 0


def test_measure_reports_absent_details_as_none() -> None:
    reading = e2e.measure_ttft_and_usage(
        [
            'data: {"choices":[{"index":0,"text":"x"}],"usage":null}',
            'data: {"choices":[],"usage":{"prompt_tokens":5}}',
        ]
    )

    assert reading.prompt_tokens == 5
    assert reading.cached_tokens is None


def test_measure_accepts_a_first_chunk_that_stops_without_text() -> None:
    reading = e2e.measure_ttft_and_usage(
        [
            'data: {"choices":[{"index":0,"text":"","finish_reason":"stop"}],'
            '"usage":null}',
            'data: {"choices":[],"usage":{"prompt_tokens":8,'
            '"prompt_tokens_details":{"cached_tokens":4}}}',
        ]
    )

    assert reading.prompt_tokens == 8
    assert reading.cached_tokens == 4


def test_measure_rejects_a_stream_without_text() -> None:
    with pytest.raises(e2e.ProbeError, match="without a chunk that carries text"):
        e2e.measure_ttft_and_usage(['data: {"choices":[]}', "data: [DONE]"])


def test_probe_prompt_is_ascii_and_near_the_target() -> None:
    prompt = e2e.build_probe_prompt(WordTokenizer())

    assert prompt.isascii()
    assert len(prompt.split()) == e2e.DEFAULT_PROBE_TOKENS


def test_preflight_accepts_a_server_that_reports_cached_tokens(
    stub: StubServer,
) -> None:
    report = e2e.preflight(
        tokenizer=WordTokenizer(),
        model="stub-model",
        base_url=stub.base_url,
        timeout=5.0,
    )

    assert report.prompt_tokens == report.local_tokens == e2e.DEFAULT_PROBE_TOKENS
    assert report.first_cached_tokens == 0
    assert report.cached_tokens > 0
    assert report.ttft_ms >= 0
    assert stub.prompts[0] == stub.prompts[1]
    assert len(stub.prompts) == 2


def test_preflight_ttft_includes_a_slow_first_token(stub: StubServer) -> None:
    stub.first_token_delay = 0.2

    report = e2e.preflight(
        tokenizer=WordTokenizer(),
        model="stub-model",
        base_url=stub.base_url,
        timeout=5.0,
    )

    assert report.ttft_ms >= 150


def test_preflight_rejects_zero_cached_tokens(stub: StubServer) -> None:
    stub.cache = False

    with pytest.raises(e2e.ProbeError) as excinfo:
        e2e.preflight(
            tokenizer=WordTokenizer(),
            model="stub-model",
            base_url=stub.base_url,
            timeout=5.0,
        )

    message = str(excinfo.value)
    assert "--enable-prefix-caching" in message
    assert "0 cached" in message


@pytest.mark.parametrize("usage", [True, False])
def test_preflight_reports_missing_prompt_token_details(
    stub: StubServer, usage: bool
) -> None:
    stub.include_usage = usage
    stub.include_details = False

    with pytest.raises(e2e.ProbeError) as excinfo:
        e2e.preflight(
            tokenizer=WordTokenizer(),
            model="stub-model",
            base_url=stub.base_url,
            timeout=5.0,
        )

    assert "--enable-prompt-tokens-details" in str(excinfo.value)


def test_preflight_rejects_a_model_the_server_does_not_serve(
    stub: StubServer,
) -> None:
    with pytest.raises(e2e.ProbeError) as excinfo:
        e2e.preflight(
            tokenizer=WordTokenizer(),
            model="other-model",
            base_url=stub.base_url,
            timeout=5.0,
        )

    message = str(excinfo.value)
    assert "not served" in message
    assert "stub-model" in message
    assert stub.prompts == []


def test_preflight_reports_an_unreachable_server() -> None:
    base_url = f"http://127.0.0.1:{_closed_port()}"

    with pytest.raises(e2e.ProbeError) as excinfo:
        e2e.preflight(
            tokenizer=WordTokenizer(),
            model="stub-model",
            base_url=base_url,
            timeout=1.0,
        )

    assert "cannot reach" in str(excinfo.value)


def test_preflight_rejects_a_tokenizer_mismatch(stub: StubServer) -> None:
    stub.prompt_token_offset = 1

    with pytest.raises(e2e.ProbeError) as excinfo:
        e2e.preflight(
            tokenizer=WordTokenizer(),
            model="stub-model",
            base_url=stub.base_url,
            timeout=5.0,
        )

    message = str(excinfo.value)
    assert "--tokenizer" in message
    assert str(e2e.DEFAULT_PROBE_TOKENS) in message
    assert str(e2e.DEFAULT_PROBE_TOKENS + 1) in message


def test_replay_sends_in_trace_order_and_writes_raw_rows(
    stub: StubServer, tmp_path: Path
) -> None:
    trace = _trace(
        [("sess-aaaa", BASE), ("sess-bbbb", "user: other prompt"), ("sess-aaaa", BASE + " tail")]
    )
    raw_path = tmp_path / "runs" / "e2e-native.jsonl"

    readings = e2e.replay_trace(
        trace=trace,
        tokenizer=WordTokenizer(),
        model="stub-model",
        base_url=stub.base_url,
        timeout=5.0,
        raw_path=raw_path,
    )

    assert stub.prompts == [request.text for request in trace.requests]
    assert stub.arrivals == sorted(stub.arrivals)
    assert [reading.index for reading in readings] == [0, 1, 2]
    assert [reading.session for reading in readings] == [
        request.session for request in trace.requests
    ]
    assert readings[0].cached_tokens == 0
    assert readings[2].cached_tokens > 0

    rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
    assert [row["index"] for row in rows] == [0, 1, 2]
    assert all(row["prompt_tokens"] == row["local_tokens"] for row in rows)
    assert all(
        row["prefill_tokens"] == row["prompt_tokens"] - row["cached_tokens"]
        for row in rows
    )
    assert all(row["ttft_ms"] >= 0 for row in rows)


def test_aggregate_carries_totals_without_per_request_rows(
    stub: StubServer, tmp_path: Path
) -> None:
    trace = _trace(
        [("sess-aaaa", BASE), ("sess-bbbb", "user: other prompt"), ("sess-aaaa", BASE + " tail")]
    )
    readings = e2e.replay_trace(
        trace=trace,
        tokenizer=WordTokenizer(),
        model="stub-model",
        base_url=stub.base_url,
        timeout=5.0,
        raw_path=tmp_path / "raw.jsonl",
    )

    aggregate = e2e.summarize(
        readings,
        label="patched",
        model="stub-model",
        base_url=stub.base_url,
        measured_at="2026-01-01T00:00:00+00:00",
    )

    assert aggregate.label == "patched"
    assert aggregate.n_requests == 3
    assert aggregate.n_sessions == 2
    assert aggregate.prompt_tokens == sum(row.prompt_tokens for row in readings)
    assert aggregate.cached_tokens == sum(row.cached_tokens for row in readings)
    assert aggregate.prefill_tokens == aggregate.prompt_tokens - aggregate.cached_tokens
    assert 0 < aggregate.cached_share < 1
    assert aggregate.ttft_p50_ms <= aggregate.ttft_p90_ms

    markdown_path, json_path = e2e.write_results(aggregate, tmp_path / "results")
    markdown = markdown_path.read_text(encoding="utf-8")
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    assert "End-to-end replay readings" in markdown
    assert str(aggregate.n_requests) in markdown
    assert "sess-aaaa" not in markdown
    assert "sess-bbbb" not in markdown
    assert payload["label"] == "patched"
    assert payload["n_requests"] == 3
    assert payload["cached_share"] == round(aggregate.cached_share, 6)
    assert payload["measured_at"] == "2026-01-01T00:00:00+00:00"
    assert set(payload) == {
        "label",
        "model",
        "base_url",
        "measured_at",
        "n_requests",
        "n_sessions",
        "prompt_tokens",
        "cached_tokens",
        "cached_share",
        "prefill_tokens",
        "ttft_ms",
    }
    assert set(payload["ttft_ms"]) == {"p50", "p90"}
    assert "sess-aaaa" not in json.dumps(payload)


def test_replay_keeps_raw_rows_when_a_later_request_fails(
    stub: StubServer, tmp_path: Path
) -> None:
    stub.fail_on_call = 2
    trace = _trace([("sess-aaaa", BASE), ("sess-aaaa", BASE + " tail")])
    raw_path = tmp_path / "raw.jsonl"

    with pytest.raises(e2e.ProbeError) as excinfo:
        e2e.replay_trace(
            trace=trace,
            tokenizer=WordTokenizer(),
            model="stub-model",
            base_url=stub.base_url,
            timeout=5.0,
            raw_path=raw_path,
        )

    assert "HTTP 500" in str(excinfo.value)
    assert "1 row(s)" in str(excinfo.value)
    rows = raw_path.read_text().splitlines()
    assert len(rows) == 1
    assert json.loads(rows[0])["index"] == 0


def test_replay_stops_when_the_server_hides_usage(
    stub: StubServer, tmp_path: Path
) -> None:
    stub.include_usage = False
    trace = _trace([("sess-aaaa", BASE), ("sess-aaaa", BASE + " tail")])
    raw_path = tmp_path / "raw.jsonl"

    with pytest.raises(e2e.ProbeError) as excinfo:
        e2e.replay_trace(
            trace=trace,
            tokenizer=WordTokenizer(),
            model="stub-model",
            base_url=stub.base_url,
            timeout=5.0,
            raw_path=raw_path,
        )

    assert "--enable-prompt-tokens-details" in str(excinfo.value)
    assert raw_path.read_text() == ""


def test_replay_rejects_an_empty_trace(tmp_path: Path) -> None:
    with pytest.raises(e2e.ProbeError, match="no requests"):
        e2e.replay_trace(
            trace=Trace(meta={}, requests=()),
            tokenizer=WordTokenizer(),
            model="stub-model",
            base_url="http://127.0.0.1:1",
            timeout=1.0,
            raw_path=tmp_path / "raw.jsonl",
        )


def test_dry_run_describes_the_trace_without_network(tmp_path: Path) -> None:
    trace = _trace(
        [
            ("sess-aaaa", BASE),
            ("sess-bbbb", "user: other prompt"),
            ("sess-aaaa", BASE + " tail"),
        ],
        step_ms=1000.0,
    )
    trace_path = tmp_path / "trace.jsonl"
    write_trace(trace_path, trace)

    summary = e2e.dry_run(trace, tokenizer=WordTokenizer())

    assert summary.n_requests == 3
    assert summary.n_sessions == 2
    assert summary.total_tokens == sum(
        len(request.text.split()) for request in trace.requests
    )
    assert summary.first_timings == ((0.0, 41), (1000.0, 3), (2000.0, 42))
    assert summary.span_ms == 2000.0

    text = e2e.render_dry_run(summary)
    assert "3 requests" in text
    assert "2 sessions" in text
    assert str(summary.total_tokens) in text
    assert "0 ms/41 tokens" in text


def test_dry_run_rejects_a_trace_built_with_another_tokenizer() -> None:
    trace = Trace(
        meta={},
        requests=(
            TraceRequest(t_ms=0.0, n_input=99, session="sess-aaaa", text="a b c"),
        ),
    )

    with pytest.raises(e2e.ProbeError) as excinfo:
        e2e.dry_run(trace, tokenizer=WordTokenizer())

    assert "99" in str(excinfo.value)
    assert "3" in str(excinfo.value)


def test_dry_run_rejects_an_empty_trace() -> None:
    with pytest.raises(e2e.ProbeError, match="no requests"):
        e2e.dry_run(Trace(meta={}, requests=()), tokenizer=WordTokenizer())


def test_dry_run_rejects_requests_that_move_backwards() -> None:
    trace = Trace(
        meta={},
        requests=(
            TraceRequest(t_ms=10.0, n_input=1, session="sess-aaaa", text="a"),
            TraceRequest(t_ms=5.0, n_input=1, session="sess-aaaa", text="b"),
        ),
    )

    with pytest.raises(e2e.ProbeError, match="before the previous"):
        e2e.dry_run(trace, tokenizer=WordTokenizer())


def test_parser_defaults_and_the_arm_alias() -> None:
    args = e2e.build_parser().parse_args([])

    assert args.base_url == "http://127.0.0.1:8000"
    assert args.label == "native"
    assert args.out == Path("results")
    assert args.timeout == 120.0
    assert args.preflight is False
    assert args.dry_run is False
    assert args.trace is None

    assert e2e.build_parser().parse_args(["--arm", "patched"]).label == "patched"
    assert e2e.build_parser().parse_args(["--label", "native"]).label == "native"


def test_cli_preflight_prints_the_report(
    stub: StubServer, capsys: pytest.CaptureFixture[str]
) -> None:
    code = e2e.main(
        [
            "--preflight",
            "--base-url",
            stub.base_url,
            "--model",
            "stub-model",
            "--tokenizer",
            "injected-tokenizer",
        ],
        tokenizer=WordTokenizer(),
    )

    assert code == 0
    assert "preflight ok: stub-model" in capsys.readouterr().out


def test_cli_preflight_fails_with_a_message(capsys: pytest.CaptureFixture[str]) -> None:
    base_url = f"http://127.0.0.1:{_closed_port()}"

    code = e2e.main(
        [
            "--preflight",
            "--base-url",
            base_url,
            "--model",
            "stub-model",
            "--tokenizer",
            "injected-tokenizer",
        ],
        tokenizer=WordTokenizer(),
    )

    assert code == 1
    assert "cannot reach" in capsys.readouterr().err


def test_cli_replay_writes_raw_rows_and_the_aggregate(
    stub: StubServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    trace = _trace(
        [("sess-aaaa", BASE), ("sess-aaaa", BASE + " tail")], step_ms=0.0
    )
    trace_path = tmp_path / "trace.jsonl"
    write_trace(trace_path, trace)

    code = e2e.main(
        [
            "--base-url",
            stub.base_url,
            "--model",
            "stub-model",
            "--tokenizer",
            "injected-tokenizer",
            "--trace",
            str(trace_path),
            "--arm",
            "patched",
            "--out",
            "results",
        ],
        tokenizer=WordTokenizer(),
    )

    assert code == 0
    raw_path = tmp_path / "runs" / "e2e-patched.jsonl"
    assert len(raw_path.read_text().splitlines()) == 2
    markdown_path = tmp_path / "results" / "e2e.md"
    json_path = tmp_path / "results" / "e2e.json"
    assert markdown_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["label"] == "patched"
    assert payload["n_requests"] == 2
    assert "sess-aaaa" not in markdown_path.read_text(encoding="utf-8")
    assert "replayed 2 requests" in capsys.readouterr().out

"""Replay a request trace against an OpenAI-compatible server over HTTP.

The readings come from the server's own account of the cache, not from an
instrumented build: ``usage.prompt_tokens`` is the full prompt, and
``usage.prompt_tokens_details.cached_tokens`` is the part the prefix cache
served. The difference is the prefill work the server actually did. A client
therefore needs no access to the serving process, and the numbers describe a
stock deployment.

TTFT is measured from the moment a request is sent to the first streamed chunk
that carries text, so it includes queueing and prefill but excludes the time
spent parsing the rest of the stream.

``--label`` only names the run. The server decides which code path answers, so
the label must not be read as a description of the request handling. Nothing in
this module imports vLLM or patches the server; the two supported server
invocations differ only in their flags and are described in the README.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from prefix_gap.trace import Trace, load_tokenizer, load_trace

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_OUT = Path("results")
DEFAULT_RAW_DIR = Path("runs")
DEFAULT_LABEL = "native"
DEFAULT_TIMEOUT = 120.0
DEFAULT_PROBE_TOKENS = 1600
MAX_TOKENS = 1
FIRST_TIMINGS = 5

_PROBE_WORDS = (
    "alpha",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
    "kilo",
    "lima",
)


class ProbeError(RuntimeError):
    """A reading could not be taken, with a message that says what to change."""


@dataclass(frozen=True)
class SSEEvent:
    """One decoded server-sent event: the JSON payload and the text it carries.

    The payload is kept whole because the final event of a stream carries the
    usage object and no text, while the earlier events carry text and no usage.
    """

    payload: dict[str, Any]
    text: str

    @property
    def usage(self) -> dict[str, Any] | None:
        usage = self.payload.get("usage")
        return usage if isinstance(usage, dict) else None


@dataclass(frozen=True)
class StreamReading:
    """What one streamed completion revealed before it closed.

    ``cached_tokens`` distinguishes an absent ``prompt_tokens_details`` object
    (``None``) from a reported zero (``0``): the first means prompt token
    details are off, the second means the cache served nothing.
    """

    ttft_ms: float
    prompt_tokens: int | None
    cached_tokens: int | None


@dataclass(frozen=True)
class PreflightReport:
    """The result of the readiness probe against a running server."""

    base_url: str
    model: str
    local_tokens: int
    prompt_tokens: int
    first_cached_tokens: int
    cached_tokens: int
    ttft_ms: float


@dataclass(frozen=True)
class RawReading:
    """One request as the server reported it.

    Raw rows stay under ``runs/`` because they identify individual requests.
    The trace text itself is never repeated in a row.
    """

    index: int
    t_ms: float
    session: str
    local_tokens: int
    prompt_tokens: int
    cached_tokens: int
    prefill_tokens: int
    ttft_ms: float


@dataclass(frozen=True)
class Aggregate:
    """Totals over one replay, the only readings that reach a result document."""

    label: str
    model: str
    base_url: str
    measured_at: str
    n_requests: int
    n_sessions: int
    prompt_tokens: int
    cached_tokens: int
    prefill_tokens: int
    cached_share: float
    ttft_p50_ms: float
    ttft_p90_ms: float


@dataclass(frozen=True)
class DryRunSummary:
    """What a trace would send, computed without touching the network."""

    n_requests: int
    n_sessions: int
    total_tokens: int
    span_ms: float
    first_timings: tuple[tuple[float, int], ...]


def _chunk_text(record: dict[str, Any]) -> str:
    """Return the completion text of a stream chunk, empty when it has none."""
    choices = record.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    text = first.get("text")
    return text if isinstance(text, str) else ""


def _chunk_finished(record: dict[str, Any]) -> bool:
    """True when a chunk reports a finish reason, even with no text.

    A model that stops on its first token yields a chunk whose text is empty and
    whose finish reason is set. That chunk still marks the end of prefill, so the
    reading is real rather than missing.
    """
    choices = record.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    first = choices[0]
    return isinstance(first, dict) and first.get("finish_reason") is not None


def parse_sse_lines(lines: Iterable[str | bytes]) -> Iterator[SSEEvent]:
    """Decode a server-sent event stream into events, lazily.

    The stream is consumed one line at a time so the caller can timestamp the
    first text event while the rest of the response is still arriving. Comments,
    blank separators and non-data fields are skipped; ``[DONE]`` ends the
    stream. A data line that is not a JSON object means the endpoint is not
    OpenAI-compatible, so it fails loudly instead of being ignored.
    """
    for raw in lines:
        if raw is None:
            continue
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if not payload:
            continue
        if payload == "[DONE]":
            return
        try:
            record = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ProbeError(
                f"the server sent a data line that is not JSON: {payload[:120]!r}"
            ) from exc
        if not isinstance(record, dict):
            raise ProbeError(
                "the server sent a data line that is not a JSON object: "
                f"{payload[:120]!r}"
            )
        yield SSEEvent(payload=record, text=_chunk_text(record))


def _usage_counts(
    usage: dict[str, Any] | None,
) -> tuple[int | None, int | None]:
    """Split a usage object into the prompt total and the cached part."""
    if usage is None:
        return None, None
    prompt = usage.get("prompt_tokens")
    prompt_tokens = int(prompt) if isinstance(prompt, (int, float)) else None
    details = usage.get("prompt_tokens_details")
    cached_tokens = 0 if isinstance(details, dict) else None
    if isinstance(details, dict):
        cached = details.get("cached_tokens")
        if isinstance(cached, (int, float)):
            cached_tokens = int(cached)
    return prompt_tokens, cached_tokens


def measure_ttft_and_usage(
    lines: Iterable[str | bytes],
    *,
    sent_at: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> StreamReading:
    """Consume an SSE stream and time the first chunk that carries text.

    A chunk that carries a finish reason but no text counts too, because a model
    that stops on its first token still ends prefill at that chunk.

    ``sent_at`` is the moment the request was sent, so TTFT includes the wait
    for the connection and for prefill. When it is omitted the stream iterator
    is assumed to start at the send. The stream must end with a usage object:
    without it the cached share cannot be read, and a zero would be a guess.
    """
    started = clock() if sent_at is None else sent_at
    first_chunk_at: float | None = None
    usage: dict[str, Any] | None = None

    for event in parse_sse_lines(lines):
        if first_chunk_at is None and (event.text or _chunk_finished(event.payload)):
            first_chunk_at = clock()
        if event.usage is not None:
            usage = event.usage

    if first_chunk_at is None:
        raise ProbeError(
            "the stream ended without a chunk that carries text; check that the "
            "server returns completions and not an error object"
        )

    prompt_tokens, cached_tokens = _usage_counts(usage)
    return StreamReading(
        ttft_ms=max(0.0, (first_chunk_at - started) * 1000.0),
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
    )


def _require_counts(reading: StreamReading, where: str) -> tuple[int, int]:
    """Return ``(prompt, cached)`` or explain which server flag is missing."""
    if reading.prompt_tokens is None:
        raise ProbeError(
            f"{where}: the response carried no usage.prompt_tokens, so cached "
            "prompt tokens are invisible. Start the server with "
            "--enable-prompt-tokens-details and keep streaming with "
            "stream_options.include_usage."
        )
    if reading.cached_tokens is None:
        raise ProbeError(
            f"{where}: usage.prompt_tokens_details is absent, so cached prompt "
            "tokens are invisible. Start the server with "
            "--enable-prompt-tokens-details."
        )
    if not 0 <= reading.cached_tokens <= reading.prompt_tokens:
        raise ProbeError(
            f"{where}: the server reported {reading.cached_tokens} cached tokens "
            f"out of {reading.prompt_tokens} prompt tokens, which is not a "
            "usable reading."
        )
    return reading.prompt_tokens, reading.cached_tokens


def _count_tokens(tokenizer: Any, text: str) -> int:
    """Count prompt tokens the way the server counts them, without specials."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def build_probe_prompt(
    tokenizer: Any, target_tokens: int = DEFAULT_PROBE_TOKENS
) -> str:
    """Build an ASCII prompt of roughly ``target_tokens`` tokens.

    The prompt repeats a fixed word list so the text is harmless and tokenizer
    independent. It is grown in word blocks for speed and then trimmed word by
    word, because the exact token count is what the preflight compares.
    """
    if target_tokens < 1:
        raise ProbeError(f"probe token count must be positive, got {target_tokens}")

    block = " ".join(_PROBE_WORDS * 21)
    text = block
    count = _count_tokens(tokenizer, text)
    while count < target_tokens:
        text = f"{text} {block}"
        count = _count_tokens(tokenizer, text)
    while count > target_tokens and " " in text:
        text = text.rsplit(" ", 1)[0]
        count = _count_tokens(tokenizer, text)
    if not text.isascii():
        raise ProbeError("the probe prompt is not ASCII")
    return text


def _normalize_base_url(base_url: str) -> str:
    return str(base_url).strip().rstrip("/")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _snippet(response: requests.Response) -> str:
    body = response.text.strip()
    return body[:200] if body else "no response body"


def _models_url(base_url: str) -> str:
    return f"{base_url}/v1/models"


def _completions_url(base_url: str) -> str:
    return f"{base_url}/v1/completions"


def _served_models(
    *, session: requests.Session, base_url: str, timeout: float
) -> tuple[str, ...]:
    """Ask the server which model ids it serves, or explain why it cannot."""
    url = _models_url(base_url)
    try:
        response = session.get(url, timeout=timeout)
    except requests.RequestException as exc:
        raise ProbeError(
            f"cannot reach {url}: {exc}. Start an OpenAI-compatible server "
            "there, or pass --base-url."
        ) from exc

    with response:
        if response.status_code != 200:
            raise ProbeError(
                f"GET {url} returned HTTP {response.status_code}: "
                f"{_snippet(response)}. Start an OpenAI-compatible server "
                "there, or pass --base-url."
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise ProbeError(
                f"GET {url} did not return JSON; is this an OpenAI-compatible server?"
            ) from exc

    data = payload.get("data") if isinstance(payload, dict) else None
    ids = tuple(
        str(item["id"])
        for item in data or ()
        if isinstance(item, dict) and item.get("id")
    )
    return ids


def _stream_completion(
    *,
    session: requests.Session,
    base_url: str,
    model: str,
    prompt: str,
    timeout: float,
    clock: Callable[[], float],
) -> StreamReading:
    """Send one completion request and read the stream until usage arrives."""
    url = _completions_url(base_url)
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    sent_at = clock()
    try:
        response = session.post(
            url, json=payload, stream=True, timeout=timeout
        )
    except requests.RequestException as exc:
        raise ProbeError(
            f"cannot reach {url}: {exc}. Start an OpenAI-compatible server "
            "there, or pass --base-url."
        ) from exc

    with response:
        if response.status_code != 200:
            hint = (
                " Check --model against /v1/models."
                if response.status_code == 404
                else ""
            )
            raise ProbeError(
                f"POST {url} returned HTTP {response.status_code}: "
                f"{_snippet(response)}.{hint}"
            )
        try:
            return measure_ttft_and_usage(
                response.iter_lines(), sent_at=sent_at, clock=clock
            )
        except requests.RequestException as exc:
            raise ProbeError(f"the stream from {url} failed: {exc}") from exc


def _tokenizer_mismatch_message(server_tokens: int, local_tokens: int) -> str:
    return (
        f"the server counted {server_tokens} prompt tokens, the local tokenizer "
        f"counted {local_tokens} for the same prompt. Pass the tokenizer the "
        "served model uses as --tokenizer."
    )


def preflight(
    *,
    tokenizer: Any,
    model: str,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = DEFAULT_TIMEOUT,
    session: requests.Session | None = None,
    clock: Callable[[], float] = time.perf_counter,
    probe_tokens: int = DEFAULT_PROBE_TOKENS,
) -> PreflightReport:
    """Check that a server can report cache hits before a trace is replayed.

    A server can answer completions and still hide the reading: prefix caching
    off means every prompt is prefilled, and prompt token details off means the
    usage object carries no cached count. Both look like a working endpoint, so
    the probe sends the same long prompt twice and requires the second send to
    report cached tokens. It also compares the reported prompt length with the
    local tokenizer, which catches a tokenizer mismatch before the trace runs.
    """
    base = _normalize_base_url(base_url)
    if not model:
        raise ProbeError(
            "pass --model with the id the server serves; see /v1/models."
        )

    owned = session is None
    client = session or requests.Session()
    try:
        models = _served_models(session=client, base_url=base, timeout=timeout)
        if model not in models:
            served = ", ".join(models) if models else "none"
            raise ProbeError(
                f"model {model!r} is not served at {base}. Served ids: {served}. "
                "Pass one of them as --model."
            )

        prompt = build_probe_prompt(tokenizer, probe_tokens)
        local_tokens = _count_tokens(tokenizer, prompt)

        first = _stream_completion(
            session=client,
            base_url=base,
            model=model,
            prompt=prompt,
            timeout=timeout,
            clock=clock,
        )
        first_prompt, first_cached = _require_counts(first, "first preflight send")
        if first_prompt != local_tokens:
            raise ProbeError(_tokenizer_mismatch_message(first_prompt, local_tokens))

        second = _stream_completion(
            session=client,
            base_url=base,
            model=model,
            prompt=prompt,
            timeout=timeout,
            clock=clock,
        )
        prompt_tokens, cached_tokens = _require_counts(second, "second preflight send")
        if prompt_tokens != local_tokens:
            raise ProbeError(
                _tokenizer_mismatch_message(prompt_tokens, local_tokens)
            )
        if cached_tokens <= 0:
            raise ProbeError(
                f"the second preflight send reported {cached_tokens} cached "
                f"tokens out of {prompt_tokens}. Prefix caching is off or the "
                "prompt is shorter than one cache block. Start the server with "
                "--enable-prefix-caching."
            )

        return PreflightReport(
            base_url=base,
            model=model,
            local_tokens=local_tokens,
            prompt_tokens=prompt_tokens,
            first_cached_tokens=first_cached,
            cached_tokens=cached_tokens,
            ttft_ms=second.ttft_ms,
        )
    finally:
        if owned:
            client.close()


def _raw_path(label: str) -> Path:
    """Name the raw file after the label, keeping the name inside ``runs/``."""
    safe = "".join(
        char if char.isalnum() or char in "-_" else "-" for char in label
    ).strip("-")
    return DEFAULT_RAW_DIR / f"e2e-{safe or DEFAULT_LABEL}.jsonl"


def _raw_row(reading: RawReading) -> dict[str, Any]:
    return {
        "index": reading.index,
        "t_ms": reading.t_ms,
        "session": reading.session,
        "local_tokens": reading.local_tokens,
        "prompt_tokens": reading.prompt_tokens,
        "cached_tokens": reading.cached_tokens,
        "prefill_tokens": reading.prefill_tokens,
        "ttft_ms": round(reading.ttft_ms, 3),
    }


def replay_trace(
    *,
    trace: Trace,
    tokenizer: Any,
    model: str,
    base_url: str = DEFAULT_BASE_URL,
    label: str = DEFAULT_LABEL,
    timeout: float = DEFAULT_TIMEOUT,
    raw_path: Path | str | None = None,
    session: requests.Session | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[RawReading, ...]:
    """Send every request of a trace in order and time each one.

    Requests go out at their ``t_ms`` offset from the first send, which keeps
    the arrival pattern of the trace. Each row is written and flushed as soon as
    the response closes, so a failure leaves the completed rows on disk instead
    of discarding a whole run. A missing usage object, an unreadable cached
    count or a prompt length that disagrees with the local tokenizer stops the
    replay: continuing would mix different servers or tokenizers in one total.
    """
    if not trace.requests:
        raise ProbeError("the trace has no requests")

    target = Path(raw_path) if raw_path is not None else _raw_path(label)
    target.parent.mkdir(parents=True, exist_ok=True)
    owned = session is None
    client = session or requests.Session()
    readings: list[RawReading] = []
    base = _normalize_base_url(base_url)

    try:
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            started = clock()
            for index, request in enumerate(trace.requests):
                delay = started + request.t_ms / 1000.0 - clock()
                if delay > 0:
                    time.sleep(delay)

                where = f"request {index} (session {request.session})"
                local_tokens = _count_tokens(tokenizer, request.text)
                reading = _stream_completion(
                    session=client,
                    base_url=base,
                    model=model,
                    prompt=request.text,
                    timeout=timeout,
                    clock=clock,
                )
                prompt_tokens, cached_tokens = _require_counts(reading, where)
                if prompt_tokens != local_tokens:
                    raise ProbeError(
                        f"{where}: "
                        + _tokenizer_mismatch_message(prompt_tokens, local_tokens)
                    )

                row = RawReading(
                    index=index,
                    t_ms=request.t_ms,
                    session=request.session,
                    local_tokens=local_tokens,
                    prompt_tokens=prompt_tokens,
                    cached_tokens=cached_tokens,
                    prefill_tokens=prompt_tokens - cached_tokens,
                    ttft_ms=reading.ttft_ms,
                )
                readings.append(row)
                handle.write(json.dumps(_raw_row(row), separators=(",", ":")) + "\n")
                handle.flush()
    except ProbeError as exc:
        raise ProbeError(
            f"{exc} Raw readings kept so far: {len(readings)} row(s) in {target}."
        ) from exc
    finally:
        if owned:
            client.close()

    return tuple(readings)


def _percentile(values: Sequence[float], fraction: float) -> float:
    """Linear interpolation between the closest ranks."""
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(
    readings: Sequence[RawReading],
    *,
    label: str,
    model: str,
    base_url: str,
    measured_at: str | None = None,
) -> Aggregate:
    """Reduce per-request rows to the totals a result document may carry."""
    if not readings:
        raise ProbeError("no readings to summarize")

    prompt_tokens = sum(reading.prompt_tokens for reading in readings)
    cached_tokens = sum(reading.cached_tokens for reading in readings)
    ttfts = [reading.ttft_ms for reading in readings]
    return Aggregate(
        label=label,
        model=model,
        base_url=_normalize_base_url(base_url),
        measured_at=measured_at or _now(),
        n_requests=len(readings),
        n_sessions=len({reading.session for reading in readings}),
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        prefill_tokens=prompt_tokens - cached_tokens,
        cached_share=(cached_tokens / prompt_tokens) if prompt_tokens else 0.0,
        ttft_p50_ms=_percentile(ttfts, 0.5),
        ttft_p90_ms=_percentile(ttfts, 0.9),
    )


def render_document(aggregate: Aggregate) -> str:
    """Render one aggregate as Markdown; per-request rows never appear here."""
    lines = [
        "# End-to-end replay readings",
        "",
        f"Replayed {aggregate.n_requests} requests from a trace against an "
        f"OpenAI-compatible server at `{aggregate.base_url}` serving "
        f"`{aggregate.model}`. The label `{aggregate.label}` names the run; the "
        "server decides which code path answers, so the label describes the "
        "output rather than the request handling.",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Requests | {aggregate.n_requests} |",
        f"| Sessions | {aggregate.n_sessions} |",
        f"| Prompt tokens | {aggregate.prompt_tokens} |",
        f"| Cached tokens | {aggregate.cached_tokens} |",
        f"| Cached share | {aggregate.cached_share * 100:.1f}% |",
        f"| Prefill tokens | {aggregate.prefill_tokens} |",
        f"| TTFT p50 (ms) | {aggregate.ttft_p50_ms:.1f} |",
        f"| TTFT p90 (ms) | {aggregate.ttft_p90_ms:.1f} |",
        f"| Label | {aggregate.label} |",
        f"| Model | `{aggregate.model}` |",
        f"| Base URL | `{aggregate.base_url}` |",
        f"| Measured at | {aggregate.measured_at} |",
        "",
        "## Metrics",
        "",
        "- `prompt tokens`: `usage.prompt_tokens` summed over the responses.",
        "- `cached tokens`: `usage.prompt_tokens_details.cached_tokens` summed "
        "over the responses. A cached token is one the server did not recompute.",
        "- `cached share`: `cached tokens / prompt tokens`.",
        "- `prefill tokens`: `prompt tokens - cached tokens`, the tokens the "
        "server computed before the first output token.",
        "- `TTFT`: milliseconds from sending a request to the first streamed "
        "chunk that carries text. `p50` and `p90` interpolate between the "
        "closest measured values.",
        "",
        "The client writes one row per request under `runs/`, which is not "
        "version controlled. This document holds totals only.",
        "",
    ]
    return "\n".join(lines)


def _payload(aggregate: Aggregate) -> dict[str, Any]:
    return {
        "label": aggregate.label,
        "model": aggregate.model,
        "base_url": aggregate.base_url,
        "measured_at": aggregate.measured_at,
        "n_requests": aggregate.n_requests,
        "n_sessions": aggregate.n_sessions,
        "prompt_tokens": aggregate.prompt_tokens,
        "cached_tokens": aggregate.cached_tokens,
        "cached_share": round(aggregate.cached_share, 6),
        "prefill_tokens": aggregate.prefill_tokens,
        "ttft_ms": {
            "p50": round(aggregate.ttft_p50_ms, 3),
            "p90": round(aggregate.ttft_p90_ms, 3),
        },
    }


def write_results(
    aggregate: Aggregate, out_dir: str | Path = DEFAULT_OUT
) -> tuple[Path, Path]:
    """Write the Markdown and JSON aggregates and return both paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    markdown_path = out / "e2e.md"
    json_path = out / "e2e.json"
    markdown_path.write_text(render_document(aggregate), encoding="utf-8")
    json_path.write_text(
        json.dumps(_payload(aggregate), indent=2) + "\n", encoding="utf-8"
    )
    return markdown_path, json_path


def dry_run(
    trace: Trace, *, tokenizer: Any, first: int = FIRST_TIMINGS
) -> DryRunSummary:
    """Validate a trace and describe it without sending anything.

    The run is worth checking first because a trace built with another
    tokenizer, an inverted arrival order or an empty request list fails in the
    middle of a replay after the server has done the work.
    """
    if not trace.requests:
        raise ProbeError("the trace has no requests")

    sessions: dict[str, int] = {}
    total_tokens = 0
    previous = -math.inf
    for index, request in enumerate(trace.requests):
        if request.t_ms < 0:
            raise ProbeError(
                f"request {index} has a negative t_ms ({request.t_ms}); a trace "
                "must send in order"
            )
        if request.t_ms < previous:
            raise ProbeError(
                f"request {index} has t_ms {request.t_ms} before the previous "
                f"request's {previous}; replay order would invert"
            )
        previous = request.t_ms

        measured = _count_tokens(tokenizer, request.text)
        if measured != request.n_input:
            raise ProbeError(
                f"request {index} (session {request.session}) records "
                f"{request.n_input} input tokens, the local tokenizer counts "
                f"{measured}. Rebuild the trace with this tokenizer."
            )
        total_tokens += measured
        sessions[request.session] = sessions.get(request.session, 0) + 1

    return DryRunSummary(
        n_requests=len(trace.requests),
        n_sessions=len(sessions),
        total_tokens=total_tokens,
        span_ms=trace.requests[-1].t_ms - trace.requests[0].t_ms,
        first_timings=tuple(
            (request.t_ms, request.n_input) for request in trace.requests[:first]
        ),
    )


def render_dry_run(summary: DryRunSummary) -> str:
    """Print the trace shape that a replay would produce."""
    timings = ", ".join(
        f"{t_ms:g} ms/{tokens} tokens" for t_ms, tokens in summary.first_timings
    )
    return "\n".join(
        [
            f"dry run: {summary.n_requests} requests from {summary.n_sessions} "
            f"sessions, {summary.total_tokens} prompt tokens",
            f"first sends (t_ms/prompt tokens): {timings}",
            f"span: {summary.span_ms:g} ms",
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    """Describe the command line of the replay client."""
    parser = argparse.ArgumentParser(
        prog="python -m prefix_gap.e2e",
        description=(
            "Replay a request trace against an OpenAI-compatible server over "
            "HTTP. Cached prompt tokens come from the response usage object and "
            "TTFT is timed from the first streamed chunk that carries text."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "The server must run with --enable-prefix-caching and "
            "--enable-prompt-tokens-details, otherwise cached prompt tokens are "
            "not reported.\n"
            "\n"
            "--label only names the output. The server decides which code path "
            "answers a request, so the label is metadata.\n"
            "\n"
            "Raw rows go to runs/e2e-<label>.jsonl, which is not version "
            "controlled. The aggregate goes to <out>/e2e.md and <out>/e2e.json.\n"
        ),
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"server root URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--model",
        default="",
        help="model id the server serves; read /v1/models to find it",
    )
    parser.add_argument(
        "--tokenizer",
        default="",
        help="local tokenizer directory used to count prompt tokens",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=None,
        help="trace file to replay, or the trace a dry run describes",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"directory for e2e.md and e2e.json (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--label",
        "--arm",
        dest="label",
        default=DEFAULT_LABEL,
        help=(
            "name recorded in the output; it does not select a code path "
            f"(default: {DEFAULT_LABEL})"
        ),
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="check /v1/models and verify that cached prompt tokens are reported",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help="validate the trace and print its shape without touching the network",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"per-request timeout in seconds (default: {DEFAULT_TIMEOUT:g})",
    )
    return parser


def _load_local_tokenizer(path: str | Path) -> Any:
    if not str(path):
        raise ProbeError("pass --tokenizer with a local tokenizer directory")
    return load_tokenizer(str(path))


def _run_dry(args: argparse.Namespace, *, tokenizer: Any) -> int:
    if args.trace is None:
        print("a dry run needs --trace", file=sys.stderr)
        return 2
    trace = load_trace(args.trace)
    local = tokenizer if tokenizer is not None else _load_local_tokenizer(args.tokenizer)
    summary = dry_run(trace, tokenizer=local)
    print(render_dry_run(summary))
    return 0


def _run_preflight(
    args: argparse.Namespace,
    *,
    tokenizer: Any,
    session: requests.Session | None,
    clock: Callable[[], float],
) -> int:
    if not args.model:
        print("preflight needs --model", file=sys.stderr)
        return 2
    local = tokenizer if tokenizer is not None else _load_local_tokenizer(args.tokenizer)
    report = preflight(
        tokenizer=local,
        model=args.model,
        base_url=args.base_url,
        timeout=args.timeout,
        session=session,
        clock=clock,
    )
    print(
        f"preflight ok: {report.model} at {report.base_url}, "
        f"{report.prompt_tokens} prompt tokens, {report.cached_tokens} cached on "
        f"the second send, TTFT {report.ttft_ms:.1f} ms"
    )
    return 0


def _run_trace(
    args: argparse.Namespace,
    *,
    tokenizer: Any,
    session: requests.Session | None,
    clock: Callable[[], float],
) -> int:
    if not args.model:
        print("trace replay needs --model", file=sys.stderr)
        return 2
    local = tokenizer if tokenizer is not None else _load_local_tokenizer(args.tokenizer)
    trace = load_trace(args.trace)
    readings = replay_trace(
        trace=trace,
        tokenizer=local,
        model=args.model,
        base_url=args.base_url,
        label=args.label,
        timeout=args.timeout,
        session=session,
        clock=clock,
    )
    aggregate = summarize(
        readings,
        label=args.label,
        model=args.model,
        base_url=args.base_url,
    )
    markdown_path, json_path = write_results(aggregate, args.out)
    print(
        f"replayed {aggregate.n_requests} requests from "
        f"{aggregate.n_sessions} sessions"
    )
    print(markdown_path)
    print(json_path)
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    tokenizer: Any = None,
    session: requests.Session | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> int:
    """Command line entry point.

    ``tokenizer``, ``session`` and ``clock`` are injectable so tests can drive
    the client against a stub server without loading a real tokenizer.
    """
    args = build_parser().parse_args(argv)
    if args.timeout <= 0:
        print("--timeout must be positive", file=sys.stderr)
        return 2

    try:
        if args.dry_run:
            return _run_dry(args, tokenizer=tokenizer)
        if args.preflight:
            return _run_preflight(
                args, tokenizer=tokenizer, session=session, clock=clock
            )
        if args.trace is not None:
            return _run_trace(
                args, tokenizer=tokenizer, session=session, clock=clock
            )
    except ProbeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        "nothing to run: pass --preflight, --trace, or --dry-run",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Turn conversation logs into a request trace whose rounds share prefixes.

Every round of a conversation sends the whole conversation up to that round, so
round k's prompt is a literal prefix of round k+1's prompt. Replaying such a
trace produces prefix-cache hits without synthetic text: the shared part is
whatever the dataset itself repeats.

Rounds are emitted round-major (round 0 of every selected session, then round 1,
and so on) so that concurrent sessions sit at comparable depths and the cache
holds fragments of many prompts at once rather than one prompt growing alone.

Token counts are measured with the target tokenizer. The cache file carries no
timestamps, so arrival times advance by a fixed step; no timestamp is invented.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DATASET = "AI-ModelScope/lmsys-chat-1m"
FORMAT = "round-major-jsonl"

DEFAULT_CACHE = Path("~/.cache/prefix-gap-probe/lmsys-chat-1m/conversations.jsonl")
DEFAULT_OUT = Path("traces/trace.jsonl")
DEFAULT_SESSIONS = 200
DEFAULT_MAX_PROMPT_TOKENS = 8192
DEFAULT_SCAN_LINES = 20000
DEFAULT_STEP_MS = 1000.0
DEFAULT_SEED = 42


@dataclass(frozen=True)
class Turn:
    """One message of a conversation."""

    role: str
    content: str


@dataclass(frozen=True)
class Conversation:
    """A conversation as stored in the dataset cache."""

    conversation_id: str
    model: str
    language: str
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class TraceRequest:
    """One request of a replay trace."""

    t_ms: float
    n_input: int
    session: str
    text: str


@dataclass(frozen=True)
class Trace:
    """A replay trace: one metadata record and the requests in replay order."""

    meta: dict[str, Any]
    requests: tuple[TraceRequest, ...]


def load_conversations(path: Path, limit: int | None = None) -> list[Conversation]:
    """Read the JSONL cache, one conversation per line.

    ``limit`` bounds how many cache lines are read. The cache row format is the
    one ``tools/fetch_lmsys.py`` writes: ``conversation_id``, ``model``,
    ``language``, and ``turns`` of ``role``/``content``. A ``timestamp`` key may
    be present and is ignored; the dataset has no timestamps.
    """
    conversations: list[Conversation] = []
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            conversations.append(_conversation_from_json(json.loads(line)))
            if limit is not None and len(conversations) >= limit:
                break
    return conversations


def _conversation_from_json(record: dict[str, Any]) -> Conversation:
    turns = tuple(
        Turn(role=str(turn.get("role") or ""), content=str(turn.get("content") or ""))
        for turn in record.get("turns") or ()
    )
    return Conversation(
        conversation_id=str(record.get("conversation_id") or ""),
        model=str(record.get("model") or ""),
        language=str(record.get("language") or ""),
        turns=turns,
    )


def render_prompt(turns: Sequence[Turn]) -> str:
    """Render the conversation up to and including the last given turn.

    Each turn is one line, so appending a turn only appends text and the
    prefix property holds at the character level, not just approximately.
    """
    return "\n".join(f"{turn.role}: {turn.content}" for turn in turns)


def load_tokenizer(model: str) -> Any:
    """Load a tokenizer from a local directory, without network access."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(Path(model).expanduser()), local_files_only=True
    )


def _count_tokens(tokenizer: Any, text: str) -> int:
    """Measure the prompt length the way a serving stack would count it."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def _tokenizer_name(tokenizer: Any) -> str:
    """Name the tokenizer in the trace metadata."""
    name = getattr(tokenizer, "name_or_path", "")
    return str(name) if name else type(tokenizer).__name__


def build_trace(
    conversations: Iterable[Conversation],
    tokenizer: Any,
    *,
    sessions: int,
    max_prompt_tokens: int,
    step_ms: float,
    seed: int,
) -> Trace:
    """Select conversations with a seeded sample and expand them into requests.

    A conversation qualifies when it has at least two turns and its final prompt
    fits ``max_prompt_tokens``. The final prompt is the longest one, since each
    round extends the previous prompt, so the cap bounds every request of the
    session.

    Requests are emitted round-major. ``t_ms`` is the request index times
    ``step_ms``; the cache has no timestamps, and none are invented.
    """
    if sessions < 1:
        raise ValueError(f"sessions must be at least 1, got {sessions}")
    if max_prompt_tokens < 1:
        raise ValueError(
            f"max_prompt_tokens must be at least 1, got {max_prompt_tokens}"
        )

    candidates: list[Conversation] = []
    for conversation in conversations:
        if len(conversation.turns) < 2:
            continue
        final_tokens = _count_tokens(tokenizer, render_prompt(conversation.turns))
        if final_tokens <= max_prompt_tokens:
            candidates.append(conversation)

    if not candidates:
        raise ValueError(
            "no conversation has at least two turns and a final prompt within "
            f"{max_prompt_tokens} tokens"
        )

    selected = random.Random(seed).sample(
        candidates, min(sessions, len(candidates))
    )

    requests: list[TraceRequest] = []
    max_rounds = max(len(conversation.turns) for conversation in selected)
    for round_index in range(max_rounds):
        for conversation in selected:
            if round_index >= len(conversation.turns):
                continue
            text = render_prompt(conversation.turns[: round_index + 1])
            requests.append(
                TraceRequest(
                    t_ms=len(requests) * step_ms,
                    n_input=_count_tokens(tokenizer, text),
                    session=conversation.conversation_id,
                    text=text,
                )
            )

    meta = {
        "dataset": DATASET,
        "tokenizer": _tokenizer_name(tokenizer),
        "n_sessions": len(selected),
        "n_requests": len(requests),
        "step_ms": step_ms,
        "max_prompt_tokens": max_prompt_tokens,
        "seed": seed,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "format": FORMAT,
    }
    return Trace(meta=meta, requests=tuple(requests))


def _dumps(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


def write_trace(path: Path, trace: Trace) -> None:
    """Write the metadata line followed by one line per request.

    The trace embeds dataset text, so callers keep it outside version control.
    """
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(_dumps(trace.meta) + "\n")
        for request in trace.requests:
            handle.write(
                _dumps(
                    {
                        "t_ms": request.t_ms,
                        "n_input": request.n_input,
                        "session": request.session,
                        "text": request.text,
                    }
                )
                + "\n"
            )


def load_trace(path: Path) -> Trace:
    """Read a trace written by :func:`write_trace`."""
    target = Path(path).expanduser()
    meta: dict[str, Any] | None = None
    requests: list[TraceRequest] = []
    with target.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if meta is None:
                if not isinstance(record, dict):
                    raise ValueError(f"trace metadata is not an object: {target}")
                meta = record
                continue
            try:
                requests.append(
                    TraceRequest(
                        t_ms=float(record["t_ms"]),
                        n_input=int(record["n_input"]),
                        session=str(record["session"]),
                        text=str(record["text"]),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"malformed trace request in {target}: {line.strip()[:80]!r}"
                ) from exc
    if meta is None:
        raise ValueError(f"trace has no metadata line: {target}")
    return Trace(meta=meta, requests=tuple(requests))


def build_parser() -> argparse.ArgumentParser:
    """Describe the command line of the trace builder."""
    parser = argparse.ArgumentParser(
        prog="python -m prefix_gap.trace",
        description=(
            "Build a round-major request trace from cached LMSYS-Chat-1M "
            "conversations. Each round of a conversation resends the "
            "conversation so far, which makes round k's prompt a literal "
            "prefix of round k+1's prompt."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Trace layout: one metadata JSON line, then one JSON line per "
            "request with t_ms, n_input, session and text.\n"
            "\n"
            "The trace embeds dataset text. Keep it out of version control.\n"
        ),
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_CACHE,
        help=f"conversation cache to read (default: {DEFAULT_CACHE})",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="local tokenizer directory used to measure prompt tokens",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"trace file to write (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--sessions",
        type=int,
        default=DEFAULT_SESSIONS,
        help=f"number of conversations to sample (default: {DEFAULT_SESSIONS})",
    )
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=DEFAULT_MAX_PROMPT_TOKENS,
        help=(
            "drop conversations whose final prompt exceeds this token count "
            f"(default: {DEFAULT_MAX_PROMPT_TOKENS})"
        ),
    )
    parser.add_argument(
        "--scan-lines",
        type=int,
        default=DEFAULT_SCAN_LINES,
        help=(
            "read at most this many cache lines before sampling; 0 reads the "
            f"whole cache (default: {DEFAULT_SCAN_LINES})"
        ),
    )
    parser.add_argument(
        "--step-ms",
        type=float,
        default=DEFAULT_STEP_MS,
        help=f"milliseconds between consecutive requests (default: {DEFAULT_STEP_MS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"sampling seed (default: {DEFAULT_SEED})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    args = build_parser().parse_args(argv)

    if args.sessions < 1:
        print("--sessions must be at least 1", file=sys.stderr)
        return 2
    if args.max_prompt_tokens < 1:
        print("--max-prompt-tokens must be at least 1", file=sys.stderr)
        return 2
    if args.step_ms <= 0:
        print("--step-ms must be positive", file=sys.stderr)
        return 2
    if args.scan_lines < 0:
        print("--scan-lines must not be negative", file=sys.stderr)
        return 2

    data_path = Path(args.data).expanduser()
    if not data_path.is_file():
        print(f"conversation cache not found: {data_path}", file=sys.stderr)
        return 2

    scan_lines = args.scan_lines or None
    try:
        conversations = load_conversations(data_path, scan_lines)
        tokenizer = load_tokenizer(args.model)
        trace = build_trace(
            conversations,
            tokenizer,
            sessions=args.sessions,
            max_prompt_tokens=args.max_prompt_tokens,
            step_ms=args.step_ms,
            seed=args.seed,
        )
    except (OSError, ValueError) as exc:
        print(f"cannot build trace: {exc}", file=sys.stderr)
        return 1

    write_trace(args.out, trace)
    print(
        f"wrote {trace.meta['n_requests']} requests from "
        f"{trace.meta['n_sessions']} sessions to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

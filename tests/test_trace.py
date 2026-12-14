"""Trace construction: selection, round-major order, measured tokens, round trip."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from prefix_gap.trace import (
    DATASET,
    FORMAT,
    Conversation,
    Turn,
    build_trace,
    load_conversations,
    load_tokenizer,
    load_trace,
    render_prompt,
    write_trace,
)

REAL_TOKENIZER = os.environ.get("PREFIX_GAP_TOKENIZER", "")


class WordTokenizer:
    """A tokenizer double that counts whitespace-separated words."""

    name_or_path = "stub-tokenizer"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(range(len(text.split())))


def _conversation(
    conversation_id: str, turns: list[tuple[str, str]]
) -> Conversation:
    return Conversation(
        conversation_id=conversation_id,
        model="stub-model",
        language="English",
        turns=tuple(Turn(role=role, content=content) for role, content in turns),
    )


def _three_sessions() -> list[Conversation]:
    return [
        _conversation(
            "a", [("user", "a0"), ("assistant", "a1"), ("user", "a2")]
        ),
        _conversation("b", [("user", "b0"), ("assistant", "b1")]),
        _conversation(
            "c",
            [
                ("user", "c0"),
                ("assistant", "c1"),
                ("user", "c2"),
                ("assistant", "c3"),
            ],
        ),
    ]


def test_render_prompt_uses_one_line_per_turn() -> None:
    turns = (Turn("user", "hello there"), Turn("assistant", "hi"))

    assert render_prompt(turns) == "user: hello there\nassistant: hi"
    assert render_prompt(()) == ""


def test_render_prompt_extends_the_previous_prompt_literally() -> None:
    turns = (
        Turn("user", "first"),
        Turn("assistant", "second"),
        Turn("user", "third"),
    )

    prompts = [render_prompt(turns[: index + 1]) for index in range(len(turns))]

    for earlier, later in zip(prompts, prompts[1:]):
        assert later.startswith(earlier)


def test_load_conversations_reads_the_cache_format(tmp_path: Path) -> None:
    path = tmp_path / "conversations.jsonl"
    records = [
        {
            "conversation_id": "a",
            "model": "m",
            "language": "English",
            "turns": [
                {"role": "user", "content": "hi", "timestamp": None},
                {"role": "assistant", "content": "hello", "timestamp": None},
            ],
        },
        {"conversation_id": "b", "model": "m", "language": "French", "turns": []},
    ]
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n\n",
        encoding="utf-8",
    )

    conversations = load_conversations(path)

    assert [conversation.conversation_id for conversation in conversations] == [
        "a",
        "b",
    ]
    assert conversations[0].turns == (
        Turn("user", "hi"),
        Turn("assistant", "hello"),
    )
    assert conversations[1].turns == ()
    assert conversations[0].model == "m"
    assert conversations[0].language == "English"
    assert [c.conversation_id for c in load_conversations(path, 1)] == ["a"]


def test_build_trace_drops_single_turn_and_empty_conversations() -> None:
    conversations = [
        _conversation("single", [("user", "only one turn")]),
        _conversation("empty", []),
        _conversation("pair", [("user", "question"), ("assistant", "answer")]),
    ]

    trace = build_trace(
        conversations,
        WordTokenizer(),
        sessions=10,
        max_prompt_tokens=100,
        step_ms=1.0,
        seed=1,
    )

    assert {request.session for request in trace.requests} == {"pair"}
    assert trace.meta["n_sessions"] == 1


def test_build_trace_drops_conversations_over_the_token_cap() -> None:
    long_conversation = _conversation(
        "long",
        [
            ("user", "a b c d e f"),
            ("assistant", "g h i j k l"),
            ("user", "m n o p q r"),
        ],
    )
    short_conversation = _conversation(
        "short", [("user", "a b"), ("assistant", "c d")]
    )

    trace = build_trace(
        [long_conversation, short_conversation],
        WordTokenizer(),
        sessions=10,
        max_prompt_tokens=12,
        step_ms=1.0,
        seed=1,
    )

    assert {request.session for request in trace.requests} == {"short"}
    assert all(request.n_input <= 12 for request in trace.requests)


def test_build_trace_rejects_a_candidate_set_that_is_empty() -> None:
    conversations = [_conversation("single", [("user", "only one turn")])]

    with pytest.raises(ValueError):
        build_trace(
            conversations,
            WordTokenizer(),
            sessions=1,
            max_prompt_tokens=100,
            step_ms=1.0,
            seed=1,
        )


def test_requests_are_emitted_round_major() -> None:
    conversations = _three_sessions()

    trace = build_trace(
        conversations,
        WordTokenizer(),
        sessions=3,
        max_prompt_tokens=200,
        step_ms=10.0,
        seed=3,
    )

    session_order: list[str] = []
    for request in trace.requests:
        if request.session not in session_order:
            session_order.append(request.session)

    turn_counts = {
        conversation.conversation_id: len(conversation.turns)
        for conversation in conversations
    }
    max_rounds = max(turn_counts.values())
    expected = [
        (session, round_index)
        for round_index in range(max_rounds)
        for session in session_order
        if round_index < turn_counts[session]
    ]

    actual: list[tuple[str, int]] = []
    seen: dict[str, int] = {}
    for request in trace.requests:
        round_index = seen.get(request.session, 0)
        seen[request.session] = round_index + 1
        actual.append((request.session, round_index))

    assert actual == expected
    assert [request.t_ms for request in trace.requests] == [
        index * 10.0 for index in range(len(trace.requests))
    ]


def test_first_round_of_every_session_comes_before_any_second_round() -> None:
    trace = build_trace(
        _three_sessions(),
        WordTokenizer(),
        sessions=3,
        max_prompt_tokens=200,
        step_ms=1.0,
        seed=4,
    )

    sessions = trace.meta["n_sessions"]
    first_round = trace.requests[:sessions]
    later_rounds = trace.requests[sessions:]

    assert len({request.session for request in first_round}) == sessions
    assert all("\n" not in request.text for request in first_round)
    assert all("\n" in request.text for request in later_rounds)


def test_n_input_is_measured_from_each_round_prompt() -> None:
    conversation = _conversation(
        "a",
        [
            ("user", "one two"),
            ("assistant", "three four five"),
            ("user", "six"),
        ],
    )

    trace = build_trace(
        [conversation],
        WordTokenizer(),
        sessions=1,
        max_prompt_tokens=100,
        step_ms=1.0,
        seed=1,
    )

    assert [request.n_input for request in trace.requests] == [3, 7, 9]
    assert [request.n_input for request in trace.requests] == [
        len(request.text.split()) for request in trace.requests
    ]
    assert trace.requests[-1].text == render_prompt(conversation.turns)


def test_each_round_prompt_extends_the_previous_one() -> None:
    conversations = [
        _conversation(
            "a",
            [
                ("user", "one"),
                ("assistant", "two"),
                ("user", "three"),
                ("assistant", "four"),
            ],
        ),
        _conversation(
            "b", [("user", "alpha"), ("assistant", "beta"), ("user", "gamma")]
        ),
    ]

    trace = build_trace(
        conversations,
        WordTokenizer(),
        sessions=2,
        max_prompt_tokens=200,
        step_ms=1.0,
        seed=2,
    )

    by_session: dict[str, list[str]] = {}
    by_session_tokens: dict[str, list[int]] = {}
    for request in trace.requests:
        by_session.setdefault(request.session, []).append(request.text)
        by_session_tokens.setdefault(request.session, []).append(request.n_input)

    for session, texts in by_session.items():
        assert len(texts) >= 2
        for earlier, later in zip(texts, texts[1:]):
            assert later.startswith(earlier)
        tokens = by_session_tokens[session]
        assert all(later >= earlier for earlier, later in zip(tokens, tokens[1:]))


def test_metadata_records_the_selection_and_the_measurement() -> None:
    trace = build_trace(
        _three_sessions(),
        WordTokenizer(),
        sessions=2,
        max_prompt_tokens=50,
        step_ms=5.0,
        seed=11,
    )

    meta = trace.meta

    assert meta["dataset"] == DATASET
    assert meta["format"] == FORMAT
    assert meta["tokenizer"] == "stub-tokenizer"
    assert meta["n_sessions"] == 2
    assert meta["n_requests"] == len(trace.requests)
    assert meta["step_ms"] == 5.0
    assert meta["max_prompt_tokens"] == 50
    assert meta["seed"] == 11
    assert datetime.fromisoformat(meta["created_at"]).tzinfo is not None
    assert set(meta) == {
        "dataset",
        "tokenizer",
        "n_sessions",
        "n_requests",
        "step_ms",
        "max_prompt_tokens",
        "seed",
        "created_at",
        "format",
    }


def test_sampling_is_reproducible_for_a_seed() -> None:
    conversations = _three_sessions()

    first = build_trace(
        conversations,
        WordTokenizer(),
        sessions=2,
        max_prompt_tokens=50,
        step_ms=1.0,
        seed=99,
    )
    second = build_trace(
        conversations,
        WordTokenizer(),
        sessions=2,
        max_prompt_tokens=50,
        step_ms=1.0,
        seed=99,
    )

    assert first.requests == second.requests
    assert first.meta["n_sessions"] == second.meta["n_sessions"] == 2


def test_sampling_clamps_to_the_number_of_candidates() -> None:
    conversations = [
        _conversation("a", [("user", "one"), ("assistant", "two")]),
        _conversation("b", [("user", "three"), ("assistant", "four")]),
    ]

    trace = build_trace(
        conversations,
        WordTokenizer(),
        sessions=100,
        max_prompt_tokens=50,
        step_ms=1.0,
        seed=5,
    )

    assert trace.meta["n_sessions"] == 2
    assert trace.meta["n_requests"] == 4


def test_write_and_load_trace_round_trip(tmp_path: Path) -> None:
    trace = build_trace(
        _three_sessions(),
        WordTokenizer(),
        sessions=2,
        max_prompt_tokens=50,
        step_ms=2.0,
        seed=7,
    )
    path = tmp_path / "nested" / "trace.jsonl"

    write_trace(path, trace)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + len(trace.requests)
    assert json.loads(lines[0]) == trace.meta
    assert load_trace(path) == trace


def test_load_trace_rejects_an_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        load_trace(path)


def test_load_trace_rejects_a_malformed_request(tmp_path: Path) -> None:
    path = tmp_path / "broken.jsonl"
    path.write_text('{"format": "round-major-jsonl"}\n{"t_ms": 0.0}\n', encoding="utf-8")

    with pytest.raises(ValueError):
        load_trace(path)


@pytest.mark.skipif(
    not REAL_TOKENIZER or not Path(REAL_TOKENIZER).is_dir(),
    reason="set PREFIX_GAP_TOKENIZER to a local tokenizer directory",
)
def test_real_tokenizer_measures_prompt_tokens() -> None:
    tokenizer = load_tokenizer(REAL_TOKENIZER)
    conversations = [
        _conversation(
            "a",
            [
                ("user", "Summarize the meeting notes in one paragraph."),
                ("assistant", "The team agreed to ship the cache change."),
                ("user", "Now list the risks."),
            ],
        )
    ]

    trace = build_trace(
        conversations,
        tokenizer,
        sessions=1,
        max_prompt_tokens=8192,
        step_ms=1.0,
        seed=1,
    )

    assert len(trace.requests) == 3
    for request in trace.requests:
        measured = len(tokenizer.encode(request.text, add_special_tokens=False))
        assert request.n_input == measured
        assert trace.requests[0].text.startswith("user: Summarize")
    assert all(
        later.text.startswith(earlier.text)
        for earlier, later in zip(trace.requests, trace.requests[1:])
    )
    assert trace.meta["tokenizer"] == str(Path(REAL_TOKENIZER).expanduser())

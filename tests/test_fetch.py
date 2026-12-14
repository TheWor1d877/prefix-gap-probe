"""Dataset fetch helpers: conversation-column parsing, cache writing, metadata.

Nothing here reaches the network. The download paths need ModelScope and are
covered by the checksum and reuse helpers they call.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from tools.fetch_lmsys import (
    CACHE_NAME,
    DATASET_ID,
    REVISION,
    CacheStats,
    FetchError,
    ShardInfo,
    cache_is_usable,
    count_lines,
    iter_rows,
    parse_turns,
    read_meta,
    sha256_of,
    shard_is_verified,
    write_cache,
    write_meta,
)

HEADER = [
    "conversation_id",
    "model",
    "conversation",
    "turn",
    "language",
    "openai_moderation",
    "redacted",
]

#: The shape the CSV uses: one dict repr per line, no commas between entries.
#: The assistant message is double-quoted because its text holds a single quote,
#: and it carries escaped quotes, an escaped backslash and an escape sequence.
REPR_FIELD = (
    "[{'content': 'line one\\nline two', 'role': 'user'}\n"
    " {'content': \"it's a \\\"quoted\\\" answer with a backslash \\\\ "
    "and a tab\\t\", 'role': 'assistant'}]"
)

SIMPLE_FIELD = (
    "[{'content': 'hi', 'role': 'user'}\n"
    " {'content': 'hello', 'role': 'assistant'}]"
)


def test_parse_turns_decodes_string_literals_and_escapes() -> None:
    turns = parse_turns(REPR_FIELD)

    assert [turn["role"] for turn in turns] == ["user", "assistant"]
    assert turns[0]["content"] == "line one\nline two"
    assert turns[1]["content"] == (
        "it's a \"quoted\" answer with a backslash \\ and a tab\t"
    )
    assert all(turn["timestamp"] is None for turn in turns)


def test_parse_turns_keeps_unicode() -> None:
    field = "[{'content': 'café — ünïcode', 'role': 'user'}]"

    assert parse_turns(field)[0]["content"] == "café — ünïcode"


def test_parse_turns_accepts_a_single_message() -> None:
    turns = parse_turns("[{'content': 'only', 'role': 'user'}]")

    assert turns == [{"role": "user", "content": "only", "timestamp": None}]


@pytest.mark.parametrize(
    "field",
    [
        "",
        "   ",
        "no literals here",
        "[{'content': 'only one key pair'}]",
        "[{'role': 'user', 'content': 'swapped'}]",
        "[{'content': 'unterminated, 'role':}]",
    ],
)
def test_parse_turns_rejects_malformed_input(field: str) -> None:
    with pytest.raises(ValueError):
        parse_turns(field)


def _write_shard(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows(rows)


def test_iter_rows_and_write_cache_preserve_the_conversation(tmp_path: Path) -> None:
    shard = tmp_path / "shard.csv"
    _write_shard(
        shard,
        [
            ["c1", "model-a", REPR_FIELD, "1", "English", "0", "False"],
            ["c2", "model-b", SIMPLE_FIELD, "1", "French", "0", "False"],
            ["c3", "model-a", "not a conversation", "0", "English", "0", "False"],
        ],
    )

    stats = write_cache(tmp_path / "cache", iter_rows(shard))

    assert stats.n_rows == 3
    assert stats.n_conversations == 2
    assert stats.n_parse_failures == 1
    assert stats.n_messages == 4
    assert stats.min_messages == 2
    assert stats.max_messages == 2
    assert stats.models == {"model-a": 1, "model-b": 1}
    assert stats.languages["English"] == 1
    assert len(stats.errors) == 1

    lines = (tmp_path / "cache" / CACHE_NAME).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["conversation_id"] for line in lines] == ["c1", "c2"]
    record = json.loads(lines[0])
    assert set(record) == {"conversation_id", "model", "language", "turns"}
    assert record["turns"][1]["content"].startswith("it's a \"quoted\" answer")
    assert record["turns"][0]["timestamp"] is None


def test_write_cache_stops_at_the_limit(tmp_path: Path) -> None:
    shard = tmp_path / "shard.csv"
    _write_shard(
        shard,
        [
            ["c1", "model-a", SIMPLE_FIELD, "1", "English", "0", "False"],
            ["c2", "model-a", SIMPLE_FIELD, "1", "English", "0", "False"],
        ],
    )

    stats = write_cache(tmp_path / "cache", iter_rows(shard), limit=1)

    assert stats.n_conversations == 1
    assert count_lines(tmp_path / "cache" / CACHE_NAME) == 1


def test_iter_rows_rejects_a_header_without_the_conversation_column(
    tmp_path: Path,
) -> None:
    shard = tmp_path / "shard.csv"
    shard.write_text(
        "conversation_id,model,language\nc1,model-a,English\n", encoding="utf-8"
    )

    with pytest.raises(FetchError):
        list(iter_rows(shard))


def test_meta_round_trip_and_cache_reuse(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / CACHE_NAME).write_text("{}\n", encoding="utf-8")
    meta = {
        "dataset": DATASET_ID,
        "revision": REVISION,
        "limit": 0,
        "complete": True,
        "n_conversations": 1,
    }

    assert read_meta(cache_dir) is None
    write_meta(cache_dir, meta)

    assert read_meta(cache_dir) == meta
    assert cache_is_usable(cache_dir, meta, 0)
    assert not cache_is_usable(cache_dir, meta, 5)
    assert not cache_is_usable(cache_dir, {**meta, "dataset": "other/dataset"}, 0)
    assert not cache_is_usable(cache_dir, {**meta, "n_conversations": 2}, 0)
    assert not cache_is_usable(cache_dir, {**meta, "complete": False}, 0)


def test_read_meta_tolerates_a_broken_file(tmp_path: Path) -> None:
    (tmp_path / "meta.json").write_text("{not json", encoding="utf-8")

    assert read_meta(tmp_path) is None


def test_shard_is_verified_checks_size_and_checksum(tmp_path: Path) -> None:
    shard_path = tmp_path / "shard.csv"
    shard_path.write_bytes(b"a,b,c\n")
    digest = sha256_of(shard_path)
    shard = ShardInfo(path="data/shard.csv", size=6, sha256=digest)
    state = {"data/shard.csv": {"size": 6, "sha256": digest}}

    assert shard_is_verified(shard_path, shard, state)
    assert not shard_is_verified(shard_path, shard, {})
    assert not shard_is_verified(
        shard_path, ShardInfo(path="data/shard.csv", size=7, sha256=digest), state
    )
    assert not shard_is_verified(
        shard_path,
        ShardInfo(path="data/shard.csv", size=6, sha256="0" * 64),
        state,
    )
    assert not shard_is_verified(tmp_path / "missing.csv", shard, state)


def test_stats_to_dict_reports_counts_and_distributions() -> None:
    stats = CacheStats(
        n_rows=3,
        n_conversations=2,
        n_messages=5,
        min_messages=2,
        max_messages=3,
        n_parse_failures=1,
        models=Counter({"model-a": 2}),
        languages=Counter({"English": 2}),
        errors=["c3: ValueError: broken"],
    )

    payload = stats.to_dict()

    assert payload["n_conversations"] == 2
    assert payload["n_messages"] == 5
    assert payload["mean_messages_per_conversation"] == 2.5
    assert payload["min_messages_per_conversation"] == 2
    assert payload["max_messages_per_conversation"] == 3
    assert payload["model_distribution"] == {"model-a": 2}
    assert payload["language_distribution"] == {"English": 2}
    assert payload["n_csv_rows"] == 3
    assert payload["n_parse_failures"] == 1
    assert payload["errors"] == ["c3: ValueError: broken"]

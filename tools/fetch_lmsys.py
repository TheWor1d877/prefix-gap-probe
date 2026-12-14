"""Fetch the public LMSYS-Chat-1M dataset into a local conversation cache.

The dataset holds one million real multi-turn conversations collected between
April and August 2023. It is not distributed with this repository; this tool
downloads the public CSV shards from ModelScope and rewrites them into a small
JSONL cache so the trace builder can read conversations without a CSV parser.

Cache layout under ``~/.cache/prefix-gap-probe/lmsys-chat-1m/``::

    conversations.jsonl   one conversation per line, the whole dataset
    meta.json             source, fields, counts and per-shard checksums
    raw/                  the downloaded CSV shards
    debug/limit-N/        a small sample requested with --limit N

Each cache line is::

    {"conversation_id": "...", "model": "...", "language": "...",
     "turns": [{"role": "user", "content": "...", "timestamp": null}]}

Two facts about the source shape the parser. The CSV has no timestamp column,
so every turn carries ``timestamp: null`` and no time is invented. The
``conversation`` column is a repr-style string: one dict per line with no
commas between them, so it is neither valid JSON nor a valid Python literal.
The parser splits it into string literals and decodes each one with Python
escape rules.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

DATASET_ID = "AI-ModelScope/lmsys-chat-1m"
DATASET_URL = f"https://www.modelscope.cn/datasets/{DATASET_ID}"
ENDPOINT = "https://www.modelscope.cn"
REVISION = "master"

DEFAULT_CACHE_DIR = Path("~/.cache/prefix-gap-probe/lmsys-chat-1m")
CACHE_NAME = "conversations.jsonl"
META_NAME = "meta.json"
RAW_DIR_NAME = "raw"
SHARD_STATE_NAME = "shards.json"
PREFIX_CHUNK = 8 * 1024 * 1024

CACHE_FIELDS = ("conversation_id", "model", "language", "turns")
RAW_FIELDS = (
    "conversation_id",
    "model",
    "conversation",
    "turn",
    "language",
    "openai_moderation",
    "redacted",
)
REQUIRED_COLUMNS = ("conversation_id", "model", "conversation", "language")

#: One string literal from the ``conversation`` column. ``\\.`` consumes an
#: escape sequence, the backreference keeps the closing quote type, and the
#: negated class lets the other quote type appear unescaped.
_STRING_TOKEN_RE = re.compile(r"""(?P<q>['"])(?:\\.|[^\\])*?(?P=q)""")


class FetchError(RuntimeError):
    """A download or parse condition that cannot be recovered from."""


@dataclass(frozen=True)
class ShardInfo:
    """One CSV shard of the dataset."""

    path: str
    size: int
    sha256: str
    revision: str = REVISION

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    @property
    def url(self) -> str:
        """Direct download URL for this shard."""
        return (
            f"{ENDPOINT}/api/v1/datasets/{DATASET_ID}/repo"
            f"?Revision={quote_plus(self.revision)}&FilePath={quote_plus(self.path)}"
        )


@dataclass
class CacheStats:
    """Counts collected while rewriting CSV rows into the cache."""

    n_rows: int = 0
    n_conversations: int = 0
    n_messages: int = 0
    min_messages: int = 0
    max_messages: int = 0
    n_parse_failures: int = 0
    models: Counter[str] = field(default_factory=Counter)
    languages: Counter[str] = field(default_factory=Counter)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Render the counts for ``meta.json``."""
        mean = self.n_messages / self.n_conversations if self.n_conversations else 0.0
        return {
            "n_conversations": self.n_conversations,
            "n_messages": self.n_messages,
            "mean_messages_per_conversation": round(mean, 4),
            "min_messages_per_conversation": self.min_messages,
            "max_messages_per_conversation": self.max_messages,
            "n_models": len(self.models),
            "model_distribution": dict(self.models.most_common()),
            "n_languages": len(self.languages),
            "language_distribution": dict(self.languages.most_common()),
            "n_csv_rows": self.n_rows,
            "n_parse_failures": self.n_parse_failures,
            "errors": self.errors[:10],
        }


def _modelscope_api() -> tuple[type, Any]:
    """Import the ModelScope entry points, or explain what is missing.

    The import is deferred so that ``--help`` and the cache helpers work in an
    interpreter without ModelScope. Only the download paths need it.
    """
    try:
        from modelscope.hub.api import HubApi
        from modelscope.hub.file_download import dataset_file_download
    except ImportError as exc:
        raise FetchError(
            "the modelscope package is required to download the dataset; "
            "install it with `pip install modelscope`, or place the CSV shards "
            "under <cache>/raw/ yourself"
        ) from exc
    return HubApi, dataset_file_download


def _decode_literal(token: str) -> str:
    """Decode one Python string literal from the ``conversation`` column."""
    body = token[1:-1]
    if "\\" not in body:
        return body
    return ast.literal_eval(token)


def parse_turns(field: str) -> list[dict[str, Any]]:
    """Parse the ``conversation`` column into the cache turn list.

    Each message contributes four literals: the key ``content``, its value, the
    key ``role``, and the role value. The order is the one the source uses.
    """
    tokens = [match.group(0) for match in _STRING_TOKEN_RE.finditer(field)]
    if not tokens:
        raise ValueError("conversation column holds no string literal")
    if len(tokens) % 4:
        raise ValueError(
            f"conversation column holds {len(tokens)} string literals, "
            "which is not a multiple of four"
        )

    turns: list[dict[str, Any]] = []
    for index in range(0, len(tokens), 4):
        if (
            _decode_literal(tokens[index]) != "content"
            or _decode_literal(tokens[index + 2]) != "role"
        ):
            raise ValueError(
                f"message {index // 4} does not list content then role"
            )
        turns.append(
            {
                "role": _decode_literal(tokens[index + 3]),
                "content": _decode_literal(tokens[index + 1]),
                "timestamp": None,
            }
        )
    return turns


def build_record(index: dict[str, int], row: list[str]) -> dict[str, Any]:
    """Turn one CSV row into one cache record."""
    return {
        "conversation_id": row[index["conversation_id"]],
        "model": row[index["model"]],
        "language": row[index["language"]],
        "turns": parse_turns(row[index["conversation"]]),
    }


def iter_rows(csv_path: Path) -> Iterator[tuple[dict[str, int], list[str]]]:
    """Yield the column index and each complete row of a shard.

    Rows whose field count does not match the header are truncated or merged by
    a newline inside a quoted cell; they are skipped rather than guessed at.
    """
    csv.field_size_limit(sys.maxsize)
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            return
        index = {name: position for position, name in enumerate(header)}
        missing = [name for name in REQUIRED_COLUMNS if name not in index]
        if missing:
            raise FetchError(
                f"missing columns {missing} in {csv_path}; header is {header}"
            )
        for row in reader:
            if len(row) != len(header):
                continue
            yield index, row


def write_cache(
    target_dir: Path,
    rows: Iterable[tuple[dict[str, int], list[str]]],
    *,
    limit: int = 0,
) -> CacheStats:
    """Write the cache JSONL and return what was counted.

    The file is written under a temporary name and moved into place, so an
    interrupted run leaves no half cache behind. ``limit`` stops after that
    many conversations; zero means no bound.
    """
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    cache_path = target / CACHE_NAME
    tmp_path = target / (CACHE_NAME + ".tmp")
    stats = CacheStats()

    with tmp_path.open("w", encoding="utf-8") as handle:
        for index, row in rows:
            stats.n_rows += 1
            try:
                record = build_record(index, row)
            except (ValueError, SyntaxError) as exc:
                stats.n_parse_failures += 1
                if len(stats.errors) < 10:
                    stats.errors.append(
                        f"{row[0][:32]}: {type(exc).__name__}: {exc}"
                    )
                continue

            n_messages = len(record["turns"])
            if stats.n_conversations == 0:
                stats.min_messages = n_messages
                stats.max_messages = n_messages
            stats.min_messages = min(stats.min_messages, n_messages)
            stats.max_messages = max(stats.max_messages, n_messages)
            stats.models[record["model"]] += 1
            stats.languages[record["language"]] += 1
            stats.n_messages += n_messages
            stats.n_conversations += 1
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")

            if limit and stats.n_conversations >= limit:
                break
        handle.flush()

    tmp_path.replace(cache_path)
    return stats


def count_lines(path: Path) -> int:
    """Count newline-terminated lines without loading the file."""
    total = 0
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            total += chunk.count(b"\n")
    return total


def read_meta(target_dir: Path) -> dict[str, Any] | None:
    """Read ``meta.json``, or return None when it is absent or unreadable."""
    path = Path(target_dir) / META_NAME
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_meta(target_dir: Path, meta: dict[str, Any]) -> None:
    """Write ``meta.json``."""
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    with (target / META_NAME).open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def cache_is_usable(
    target_dir: Path, meta: dict[str, Any] | None, limit: int
) -> bool:
    """Say whether an existing cache can be reused instead of rebuilt."""
    if not meta:
        return False
    if meta.get("dataset") != DATASET_ID or meta.get("revision") != REVISION:
        return False
    if int(meta.get("limit") or 0) != limit:
        return False
    if bool(meta.get("complete")) != (limit == 0):
        return False
    cache_path = Path(target_dir) / CACHE_NAME
    if not cache_path.exists():
        return False
    expected = meta.get("n_conversations")
    if not isinstance(expected, int):
        return False
    return count_lines(cache_path) == expected


def sha256_of(path: Path) -> str:
    """Hash a file in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shard_is_verified(
    local_path: Path, shard: ShardInfo, state: dict[str, dict[str, Any]]
) -> bool:
    """Say whether a local shard matches the size and checksum already verified."""
    if not Path(local_path).exists():
        return False
    if shard.size and Path(local_path).stat().st_size != shard.size:
        return False
    recorded = state.get(shard.path)
    if not isinstance(recorded, dict):
        return False
    return bool(shard.sha256) and recorded.get("sha256") == shard.sha256


def _shard_state_path(raw_dir: Path) -> Path:
    return Path(raw_dir) / SHARD_STATE_NAME


def read_shard_state(raw_dir: Path) -> dict[str, dict[str, Any]]:
    """Read the checksums of shards verified in earlier runs."""
    path = _shard_state_path(raw_dir)
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_shard_state(raw_dir: Path, state: dict[str, dict[str, Any]]) -> None:
    """Persist the checksums of verified shards."""
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    with _shard_state_path(raw).open("w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def list_shards(revision: str = REVISION) -> list[ShardInfo]:
    """List the CSV shards the dataset publishes."""
    hub_api, _ = _modelscope_api()
    api = hub_api()
    files = api.get_dataset_files(
        DATASET_ID, revision=revision, root_path="data", recursive=True
    )
    shards: list[ShardInfo] = []
    for item in files or []:
        path = item.get("Path") or ""
        if item.get("Type") != "blob" or not path.endswith(".csv"):
            continue
        shards.append(
            ShardInfo(
                path=path,
                size=int(item.get("Size") or 0),
                sha256=str(item.get("Sha256") or ""),
                revision=revision,
            )
        )
    if not shards:
        raise FetchError(f"dataset {DATASET_ID} publishes no CSV shard under data/")
    shards.sort(key=lambda shard: shard.path)
    return shards


def download_shards(
    raw_dir: Path, shards: Sequence[ShardInfo], *, force: bool = False
) -> list[Path]:
    """Download the shards, reusing files whose checksum was verified before."""
    _, file_download = _modelscope_api()
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    state = {} if force else read_shard_state(raw)
    local_paths: list[Path] = []

    for position, shard in enumerate(shards, start=1):
        local = raw / shard.path
        local.parent.mkdir(parents=True, exist_ok=True)
        if not force and shard_is_verified(local, shard, state):
            print(
                f"[{position}/{len(shards)}] reusing verified shard {local}",
                file=sys.stderr,
                flush=True,
            )
            local_paths.append(local)
            continue

        print(
            f"[{position}/{len(shards)}] downloading {shard.path} "
            f"({shard.size / 1e6:.1f} MB)",
            file=sys.stderr,
            flush=True,
        )
        started = time.monotonic()
        file_download(
            DATASET_ID, shard.path, revision=shard.revision, local_dir=str(raw)
        )
        if not local.exists():
            raise FetchError(f"shard download produced no file at {local}")

        size = local.stat().st_size
        if shard.size and size != shard.size:
            raise FetchError(
                f"shard {shard.path} has size {size}, expected {shard.size}"
            )
        digest = sha256_of(local)
        if shard.sha256 and digest != shard.sha256:
            raise FetchError(
                f"shard {shard.path} has sha256 {digest}, expected {shard.sha256}"
            )

        state[shard.path] = {"size": size, "sha256": digest}
        write_shard_state(raw, state)
        print(
            f"[{position}/{len(shards)}] verified {shard.path} "
            f"in {time.monotonic() - started:.1f} s",
            file=sys.stderr,
            flush=True,
        )
        local_paths.append(local)

    return local_paths


def download_prefix(url: str, nbytes: int, destination: Path) -> int:
    """Download the first bytes of a shard and return how many were written.

    A small sample does not justify a whole shard. If the server ignores the
    range request, reading stops at ``nbytes`` anyway.
    """
    try:
        import requests
    except ImportError as exc:
        raise FetchError(
            "the requests package is required for --limit; install it with "
            "`pip install requests`"
        ) from exc

    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with requests.get(
        url,
        headers={"Range": f"bytes=0-{nbytes - 1}"},
        stream=True,
        timeout=(30, 300),
    ) as response:
        response.raise_for_status()
        with target.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                if written >= nbytes:
                    break
    return written


def _build_meta(
    *,
    revision: str,
    limit: int,
    n_conversations: int,
    stats: CacheStats,
    shards: Sequence[ShardInfo],
    source_url: str,
) -> dict[str, Any]:
    notes = [
        "The source CSV has no timestamp column, so every turn carries "
        "timestamp null and no time is invented.",
        "The conversation column is a repr-style string with newline-separated "
        "dict entries and no commas; it is parsed as string literals with "
        "Python escape decoding.",
        "Dataset text is not part of this repository.",
    ]
    if limit:
        notes.append(
            f"This is a {limit}-conversation sample taken from the start of the "
            "first shard; it is not the full dataset."
        )
    return {
        "dataset": DATASET_ID,
        "dataset_url": DATASET_URL,
        "source_url": source_url,
        "revision": revision,
        "fetched_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "limit": limit,
        "complete": limit == 0,
        "n_conversations": n_conversations,
        "raw_fields": list(RAW_FIELDS),
        "cache_fields": list(CACHE_FIELDS),
        "timestamp_field": None,
        "notes": notes,
        "shards": [
            {"path": shard.path, "size": shard.size, "sha256": shard.sha256}
            for shard in shards
        ],
        "stats": stats.to_dict(),
    }


def _print_summary(
    stats: dict[str, Any], *, target_dir: Path, limit: int
) -> None:
    print(f"cache dir: {target_dir}")
    print(f"cache file: {target_dir / CACHE_NAME}")
    print(f"conversations: {stats.get('n_conversations', 0)}")
    print(
        "messages: {n} (min {lo} / max {hi} / mean {mean:.2f} per conversation)".format(
            n=stats.get("n_messages", 0),
            lo=stats.get("min_messages_per_conversation", 0),
            hi=stats.get("max_messages_per_conversation", 0),
            mean=stats.get("mean_messages_per_conversation", 0.0),
        )
    )
    print(
        f"CSV rows: {stats.get('n_csv_rows', 0)}, "
        f"parse failures: {stats.get('n_parse_failures', 0)}"
    )
    print(f"models: {stats.get('n_models', 0)}")
    for name, count in _top_items(stats.get("model_distribution") or {}, 5):
        print(f"    {name}: {count}")
    print(f"languages: {stats.get('n_languages', 0)}")
    for name, count in _top_items(stats.get("language_distribution") or {}, 5):
        print(f"    {name}: {count}")
    if limit:
        print(f"sample: {limit} conversations from the first shard")


def _top_items(distribution: dict[str, int], count: int) -> list[tuple[str, int]]:
    return sorted(distribution.items(), key=lambda item: (-item[1], item[0]))[:count]


def _run_full(target_dir: Path, *, force: bool, revision: str) -> int:
    meta = read_meta(target_dir)
    if not force and cache_is_usable(target_dir, meta, 0):
        print("cache is complete and verified; reusing it", file=sys.stderr)
        _print_summary(
            dict((meta or {}).get("stats") or {}), target_dir=target_dir, limit=0
        )
        return 0

    shards = list_shards(revision)
    total_bytes = sum(shard.size for shard in shards)
    print(
        f"{DATASET_ID} (revision {revision}): {len(shards)} shards, "
        f"{total_bytes / 1e9:.2f} GB",
        file=sys.stderr,
    )
    local_paths = download_shards(
        target_dir / RAW_DIR_NAME, shards, force=force
    )

    def rows() -> Iterator[tuple[dict[str, int], list[str]]]:
        for path in local_paths:
            print(f"reading {path}", file=sys.stderr, flush=True)
            yield from iter_rows(path)

    stats = write_cache(target_dir, rows())
    meta = _build_meta(
        revision=revision,
        limit=0,
        n_conversations=stats.n_conversations,
        stats=stats,
        shards=shards,
        source_url=shards[0].url,
    )
    write_meta(target_dir, meta)
    _print_summary(meta["stats"], target_dir=target_dir, limit=0)
    return 0


def _run_limit(target_dir: Path, limit: int, *, force: bool, revision: str) -> int:
    sample_dir = target_dir / "debug" / f"limit-{limit}"
    meta = read_meta(sample_dir)
    if not force and cache_is_usable(sample_dir, meta, limit):
        print("sample cache is complete and verified; reusing it", file=sys.stderr)
        _print_summary(
            dict((meta or {}).get("stats") or {}),
            target_dir=sample_dir,
            limit=limit,
        )
        return 0

    shards = list_shards(revision)
    shard = shards[0]
    prefix_dir = target_dir / RAW_DIR_NAME / "prefix"
    prefix_path = prefix_dir / f"{shard.name}.prefix"
    wanted = PREFIX_CHUNK
    stats: CacheStats | None = None
    while True:
        print(
            f"sample: fetching the first {wanted / 1e6:.1f} MB of {shard.path}",
            file=sys.stderr,
            flush=True,
        )
        written = download_prefix(shard.url, wanted, prefix_path)
        stats = write_cache(sample_dir, iter_rows(prefix_path), limit=limit)
        if stats.n_conversations >= limit or written >= shard.size:
            break
        wanted = min(wanted * 4, shard.size)
        print(
            f"sample: only {stats.n_conversations} conversations fit in that "
            "prefix; fetching a longer prefix",
            file=sys.stderr,
            flush=True,
        )
    prefix_path.unlink(missing_ok=True)
    try:
        prefix_dir.rmdir()
    except OSError:
        pass

    meta = _build_meta(
        revision=revision,
        limit=limit,
        n_conversations=stats.n_conversations,
        stats=stats,
        shards=[shard],
        source_url=shard.url,
    )
    write_meta(sample_dir, meta)
    _print_summary(meta["stats"], target_dir=sample_dir, limit=limit)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Describe the command line of the fetch tool."""
    parser = argparse.ArgumentParser(
        prog="python tools/fetch_lmsys.py",
        description=(
            "Download the public LMSYS-Chat-1M dataset from ModelScope and "
            "write a JSONL conversation cache. The dataset is not part of this "
            "repository."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Cache layout:\n"
            f"  {DEFAULT_CACHE_DIR}/conversations.jsonl  one conversation per line\n"
            f"  {DEFAULT_CACHE_DIR}/meta.json            source, fields and counts\n"
            f"  {DEFAULT_CACHE_DIR}/raw/                 downloaded CSV shards\n"
            f"  {DEFAULT_CACHE_DIR}/debug/limit-N/       sample requested with --limit N\n"
            "\n"
            "Cache line format:\n"
            '  {"conversation_id": "...", "model": "...", "language": "...",\n'
            '   "turns": [{"role": "user", "content": "...", "timestamp": null}]}\n'
            "\n"
            "The source has no timestamp column, so every turn carries "
            "timestamp null.\n"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"cache directory (default: {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help=(
            "fetch only the first N conversations into <out>/debug/limit-N/; "
            "zero fetches the whole dataset"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="download the shards again and rebuild the cache",
    )
    parser.add_argument(
        "--revision",
        default=REVISION,
        help=f"dataset branch or commit (default: {REVISION})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    args = build_parser().parse_args(argv)
    if args.limit < 0:
        print("--limit must not be negative", file=sys.stderr)
        return 2

    target_dir = Path(args.out).expanduser()
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        if args.limit:
            return _run_limit(
                target_dir, args.limit, force=args.force, revision=args.revision
            )
        return _run_full(target_dir, force=args.force, revision=args.revision)
    except FetchError as exc:
        print(f"fetch failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

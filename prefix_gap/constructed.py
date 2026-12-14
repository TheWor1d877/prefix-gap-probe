"""Three constructed prefixes measured against a real vLLM block pool.

The fixtures isolate one question: when a prefix cache holds most of a prompt
but a lookup stops early, how many tokens are recomputed that the cache could
have served? Each fixture is a warm-up prefix plus a replay request, so the
pool state is whatever the warm-up left behind and the replay reading is taken
before any allocation happens.

The same warm-up state is read three ways. ``native`` is the configuration a
serving engine builds. ``fine`` invokes the fine-grained probe directly, which
an engine cannot be configured to do for a single KV cache group. ``skip``
scans the fine pool without stopping at the first miss, which makes it an
offline upper bound on reuse rather than a simulation of a schedule.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.request import Request

from prefix_gap.pool import build_pool, build_request, lookup, scan_residency

BLOCK_SIZE = 16
PREFIX_BLOCKS = 100
NATIVE_HASH_UNIT = 16
FINE_HASH_UNIT = 4
FINE_ALIGNMENT_TOKENS = 4
_KV_CACHE_GROUP_ID = 0


@dataclass(frozen=True)
class Fixture:
    """A warm-up prefix and the request replayed against it."""

    key: str
    warmup_tokens: int
    replay_tokens: int
    holes: tuple[int, ...]

    @property
    def cached_partial_tokens(self) -> int:
        """Tokens of the warm-up tail that sit inside the block after the prefix."""
        return self.warmup_tokens % BLOCK_SIZE

    @property
    def cached_partial_offset(self) -> int:
        return (self.warmup_tokens // BLOCK_SIZE) * BLOCK_SIZE


FIXTURES: tuple[Fixture, ...] = (
    Fixture(key="tail", warmup_tokens=1604, replay_tokens=1607, holes=()),
    Fixture(key="gap", warmup_tokens=1600, replay_tokens=1600, holes=(1,)),
    Fixture(key="gap_tail", warmup_tokens=1604, replay_tokens=1607, holes=(1,)),
)


@dataclass(frozen=True)
class CaseResult:
    """One fixture read by the three arms."""

    key: str
    replay_tokens: int
    native_hit: int
    fine_hit: int
    skip_hit: int
    native_recompute: int
    fine_recompute: int
    skip_recompute: int
    shadow_tokens: int


def _runs(full_blocks: int, holes: Sequence[int]) -> list[tuple[int, int]]:
    """Split ``[0, full_blocks)`` into the runs the warm-up left cached."""
    runs: list[tuple[int, int]] = []
    start = 0
    for hole in sorted(holes):
        if start < hole:
            runs.append((start, hole))
        start = hole + 1
    if start < full_blocks:
        runs.append((start, full_blocks))
    return runs


def register_runs(
    pool: BlockPool,
    request: Request,
    blocks: Sequence[KVCacheBlock],
    full_blocks: int,
    holes: Sequence[int],
) -> None:
    """Register every full-block run of the warm-up prefix.

    A hole is a block the warm-up never cached. Registration is called once per
    run, so the hashes behind a hole are never inserted and the hole survives
    as a gap in the pool.
    """
    for start, stop in _runs(full_blocks, holes):
        pool.cache_full_blocks(request, list(blocks), start, stop, BLOCK_SIZE, _KV_CACHE_GROUP_ID)


def build_warm_pool(fixture: Fixture, hash_unit: int) -> BlockPool:
    """Leave the pool in the state a finished warm-up request would leave it in.

    The warm-up allocates the blocks its prompt needs, registers the full-block
    runs, registers the partial tail when the prompt ends inside a block, and
    then releases the blocks in reverse order. Releasing them keeps the cache
    entries while making the blocks evictable, which is the state the replay
    request sees.
    """
    request = build_request(
        f"{fixture.key}-warmup",
        range(fixture.warmup_tokens),
        BLOCK_SIZE,
        hash_unit,
    )
    num_blocks = -(-fixture.warmup_tokens // BLOCK_SIZE)
    pool = build_pool(num_blocks + 1, BLOCK_SIZE, hash_unit)
    blocks = pool.get_new_blocks(num_blocks)
    register_runs(pool, request, blocks, fixture.warmup_tokens // BLOCK_SIZE, fixture.holes)

    if hash_unit < BLOCK_SIZE and fixture.cached_partial_tokens:
        pool.cache_partial_block(
            request,
            blocks[fixture.warmup_tokens // BLOCK_SIZE],
            fixture.warmup_tokens,
            _KV_CACHE_GROUP_ID,
            BLOCK_SIZE,
        )

    for block in reversed(blocks):
        pool.free_blocks([block])
    return pool


def measure(fixture: Fixture) -> CaseResult:
    """Read one fixture with the native lookup, the fine lookup, and the scan."""
    replay_ids = range(fixture.replay_tokens)

    native_pool = build_warm_pool(fixture, NATIVE_HASH_UNIT)
    native_request = build_request(
        f"{fixture.key}-native", replay_ids, BLOCK_SIZE, NATIVE_HASH_UNIT
    )
    native = lookup(
        native_pool,
        native_request,
        BLOCK_SIZE,
        NATIVE_HASH_UNIT,
        fixture.replay_tokens,
    )

    fine_pool = build_warm_pool(fixture, FINE_HASH_UNIT)
    fine_request = build_request(
        f"{fixture.key}-fine", replay_ids, BLOCK_SIZE, FINE_HASH_UNIT
    )
    fine = lookup(
        fine_pool,
        fine_request,
        BLOCK_SIZE,
        FINE_ALIGNMENT_TOKENS,
        fixture.replay_tokens,
    )
    scan = scan_residency(
        fine_pool,
        fine_request,
        BLOCK_SIZE,
        FINE_HASH_UNIT,
        fixture.replay_tokens,
    )

    return CaseResult(
        key=fixture.key,
        replay_tokens=fixture.replay_tokens,
        native_hit=native.tokens,
        fine_hit=fine.tokens,
        skip_hit=scan.tokens,
        native_recompute=fixture.replay_tokens - native.tokens,
        fine_recompute=fixture.replay_tokens - fine.tokens,
        skip_recompute=fixture.replay_tokens - scan.tokens,
        shadow_tokens=scan.tokens - native.tokens,
    )


def run_all() -> tuple[CaseResult, ...]:
    return tuple(measure(fixture) for fixture in FIXTURES)


def _fixture_table() -> list[str]:
    lines = [
        "| Fixture | Warm-up tokens | Hole blocks | Cached partial | Replay tokens |",
        "| --- | ---: | --- | --- | ---: |",
    ]
    for fixture in FIXTURES:
        holes = ", ".join(str(hole) for hole in fixture.holes) or "none"
        if fixture.cached_partial_tokens:
            partial = (
                f"{fixture.cached_partial_tokens} tokens at offset "
                f"{fixture.cached_partial_offset}"
            )
        else:
            partial = "none"
        lines.append(
            f"| `{fixture.key}` | {fixture.warmup_tokens} | {holes} | {partial} | "
            f"{fixture.replay_tokens} |"
        )
    return lines


def render_document(results: Sequence[CaseResult]) -> str:
    """Render the measured rows into the result document."""
    lines = [
        "# Constructed prefix-gap measurements",
        "",
        f"Three fixtures build a {PREFIX_BLOCKS}-block warm-up prefix in a real "
        f"vLLM block pool of block size {BLOCK_SIZE} and then replay a request "
        "against it. Prompt token ids are `0..N-1` in every fixture, so each "
        "block hashes over distinct content. The `native` arm reads the pool "
        "the way a serving engine does, the `fine` arm invokes the same lookup "
        "with a four-token hash unit and a four-token alignment, and the `skip` "
        "arm scans the fine pool without stopping at the first miss.",
        "",
        "| Fixture | Replay tokens | Native hit | Native recompute | Fine hit "
        "| Fine recompute | Skip hit | Skip recompute | Shadow tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in results:
        lines.append(
            f"| `{case.key}` | {case.replay_tokens} | {case.native_hit} | "
            f"{case.native_recompute} | {case.fine_hit} | {case.fine_recompute} | "
            f"{case.skip_hit} | {case.skip_recompute} | {case.shadow_tokens} |"
        )

    lines += [
        "",
        "## Fixtures",
        "",
        *_fixture_table(),
        "",
        f"The warm-up request allocates `ceil(warm-up tokens / {BLOCK_SIZE})` "
        "blocks, registers the full-block runs `[0, hole)` and "
        f"`[hole + 1, {PREFIX_BLOCKS})` with `cache_full_blocks`, registers the "
        "partial tail on the fine pool, and then releases its blocks in reverse "
        "order. A replay request is one token longer than the cached prefix "
        "when the fixture carries a cached partial, because a request reserves "
        "at least one token for its own output and a lookup never reports that "
        "token as cached.",
        "",
        "`gap` and `gap_tail` leave block 1 uncached, so the native lookup "
        f"stops after block 0 and the other {PREFIX_BLOCKS - 2} full blocks of "
        "the prefix stay resident while contributing nothing to the hit.",
        "",
        "## Metrics",
        "",
        "- `hit`: prompt tokens the lookup reports as already cached and "
        "therefore not recomputed.",
        "- `recompute`: `replay tokens - hit`.",
        "- `shadow tokens`: `skip hit - native hit`, the tokens the pool holds "
        "but the native lookup cannot reach.",
        "",
        "## Arms",
        "",
        f"- `native`: pool hash unit {NATIVE_HASH_UNIT}, lookup alignment "
        f"{NATIVE_HASH_UNIT}. This is the configuration a serving engine builds "
        f"for block size {BLOCK_SIZE}.",
        f"- `fine`: pool hash unit {FINE_HASH_UNIT}, lookup alignment "
        f"{FINE_ALIGNMENT_TOKENS}. The pool and the lookup are constructed "
        "directly; an engine rejects a KV cache group whose prefix match unit "
        "differs from its block size, so this arm is not an engine "
        "configuration. It reports what the fine-grained probe reaches when the "
        "cache is indexed at four tokens.",
        "- `skip`: the same fine pool, scanned without stopping at the first "
        "miss. This is an offline reuse upper bound, not a re-simulation of "
        "cache state: it counts every resident full block plus a cached "
        "four-token partial tail, whether or not a prefix walk can reach them.",
        "",
        "The fine arm equals the native arm for `gap` and `gap_tail` because "
        "the missing block is block 1 (block indices start at zero), so the "
        "contiguous hit is block 0 alone; the fine-grained probe only looks "
        "inside that missing block; the cached tail partial lies behind the "
        "hole and cannot be reached.",
        "",
    ]
    return "\n".join(lines)


def _payload(results: Sequence[CaseResult]) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "block_size": BLOCK_SIZE,
        "prefix_blocks": PREFIX_BLOCKS,
        "arms": {
            "native": {"hash_unit": NATIVE_HASH_UNIT, "alignment_tokens": NATIVE_HASH_UNIT},
            "fine": {"hash_unit": FINE_HASH_UNIT, "alignment_tokens": FINE_ALIGNMENT_TOKENS},
            "skip": {"hash_unit": FINE_HASH_UNIT, "stopping": "scan"},
        },
        "fixtures": [
            {
                "key": fixture.key,
                "warmup_tokens": fixture.warmup_tokens,
                "replay_tokens": fixture.replay_tokens,
                "holes": list(fixture.holes),
                "cached_partial_tokens": fixture.cached_partial_tokens,
                "cached_partial_offset": fixture.cached_partial_offset,
            }
            for fixture in FIXTURES
        ],
        "cases": [
            {
                "fixture": case.key,
                "replay_tokens": case.replay_tokens,
                "native": {
                    "hit_tokens": case.native_hit,
                    "recompute_tokens": case.native_recompute,
                },
                "fine": {
                    "hit_tokens": case.fine_hit,
                    "recompute_tokens": case.fine_recompute,
                },
                "skip": {
                    "hit_tokens": case.skip_hit,
                    "recompute_tokens": case.skip_recompute,
                },
                "shadow_tokens": case.shadow_tokens,
            }
            for case in results
        ],
    }


def write_results(out_dir: str | Path) -> tuple[Path, Path]:
    """Measure every fixture and write the Markdown and JSON documents."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = run_all()

    markdown_path = out / "constructed.md"
    json_path = out / "constructed.json"
    markdown_path.write_text(render_document(results), encoding="utf-8")
    json_path.write_text(json.dumps(_payload(results), indent=2) + "\n", encoding="utf-8")
    return markdown_path, json_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Measure constructed prefix gaps in a vLLM block pool."
    )
    parser.add_argument("--out", default="results", help="directory for the result documents")
    args = parser.parse_args(argv)
    markdown_path, json_path = write_results(args.out)
    print(markdown_path)
    print(json_path)


if __name__ == "__main__":
    main()

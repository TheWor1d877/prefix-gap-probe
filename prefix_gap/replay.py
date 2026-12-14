"""Replay a request trace through a real block pool of a fixed size.

A served trace reaches only the prefix a prefix walk returns, so a cache that
holds most of a prompt can still serve a small part of it. Measuring that over a
real trace needs the cache state to evolve the way a scheduler evolves it:
allocate what the walk did not return, register every full block, release the
blocks in reverse order, and let eviction take the oldest free block first. The
capacity must be small enough that eviction happens at all, which is why the
capacities are fractions of the trace's own working set.

Two arms replay the same requests from an empty pool of the same size.

``native`` is the baseline: it touches the contiguous hit, allocates the rest,
registers every full block behind the hit in one call, and releases the blocks in
reverse order. Every reading in this arm is taken against the state a scheduler
would build.

``skip`` is a measurement simulation: it reuses every resident block at its own
index, allocates only the blocks the cache does not hold, and registers each
missing block on its own. It answers how much of a prompt a cache could serve if
a missing block did not stop reuse. It is not a serving configuration.

Each arm owns its pool, because the state one arm leaves behind is not the state
the other arm would have. Reading the two arms against each other therefore
compares two cache states of equal capacity rather than one state read twice.

That pool keeps the resident blocks of a prompt contiguous, so it measures what
a prefix-preserving cache does with this trace: it truncates a prompt instead of
punching a hole in it. The ``independent`` cache model answers the different
question of what a cache does when eviction ignores the shape of a prompt. It
holds the same chained full-block hashes at a fixed number of slots and evicts a
uniformly chosen block when the set overflows, so a block behind a removed one
can stay resident and the walk stops in the middle of a prompt. Both models read
the same trace at the same capacities and report the same fields; they differ
only in how the cache decides what to keep.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock

from prefix_gap.bitmap import analyze, pack
from prefix_gap.pool import build_pool, build_request, lookup, scan_residency
from prefix_gap.trace import Trace, TraceRequest, load_tokenizer, load_trace

BLOCK_SIZE = 16
HASH_UNIT = 16
ALIGNMENT_TOKENS = 16
_KV_CACHE_GROUP_ID = 0

ARMS = ("native", "skip")
CACHE_MODELS = ("prefix_pool", "independent")
CACHE_MODEL_CHOICES = (*CACHE_MODELS, "both")
DEFAULT_SEED = 0
CATEGORIES = ("full", "head", "middle", "tail", "short")
DEFAULT_RATIOS = (0.5, 0.75, 0.9)
# Missing-run lengths grouped as a single block, two to four blocks, and more.
RUN_LENGTH_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("1", 1, 1),
    ("2-4", 2, 4),
    ("5+", 5, None),
)


@dataclass(frozen=True)
class RequestReading:
    """What one request saw before it allocated a single block."""

    category: str
    n_input: int
    native_hit: int
    shadow_hit: int
    missing_runs: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class TraceProfile:
    """The trace measured without a cache: its size and its working set."""

    requests: int
    sessions: int
    input_tokens: int
    working_set_blocks: int
    max_request_blocks: int


@dataclass(frozen=True)
class CapacityReading:
    """Both arms of the replay at one capacity."""

    ratio: float
    capacity_blocks: int
    native: dict[str, Any]
    skip: dict[str, Any]


@dataclass(frozen=True)
class ModelReading:
    """Both arms of one cache model at every capacity."""

    cache_model: str
    capacities: tuple[CapacityReading, ...]


@dataclass(frozen=True)
class ReplayResult:
    """The trace profile and one reading per capacity per cache model."""

    profile: TraceProfile
    models: tuple[ModelReading, ...]
    seed: int


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    """Tokenize a prompt the way a serving stack counts it."""
    return list(tokenizer.encode(text, add_special_tokens=False))


def _blocks(num_tokens: int) -> int:
    """Blocks a prompt of ``num_tokens`` occupies, rounding the tail up."""
    return -(-num_tokens // BLOCK_SIZE)


def _classify(flags: Sequence[bool]) -> str:
    """Name where the first missing full block sits.

    The walk stops at the first missing block, so what the residency is worth
    depends on whether anything sits behind that block: a missing head stops
    the walk outright, a truncated end costs only the blocks the walk already
    passed, and a hole with resident blocks behind it wastes them.
    """
    if not flags:
        return "short"
    if all(flags):
        return "full"
    first_missing = flags.index(False)
    if first_missing == 0:
        return "head"
    if not any(flags[first_missing + 1 :]):
        return "tail"
    return "middle"


def _bucket(length: int) -> str:
    """Name the bucket a missing run of ``length`` blocks falls into."""
    for label, low, high in RUN_LENGTH_BUCKETS:
        if length >= low and (high is None or length <= high):
            return label
    return RUN_LENGTH_BUCKETS[-1][0]


def trace_profile(requests: Sequence[TraceRequest], tokenizer: Any) -> TraceProfile:
    """Count the distinct full-block hashes and the largest request in blocks.

    The working set is what the trace touches when memory is unlimited, so a
    capacity below it forces eviction and a capacity at or above it never does.
    Sizing the pool from the trace keeps the ratio meaningful across traces of
    different lengths.
    """
    hashes: set[bytes] = set()
    sessions: set[str] = set()
    input_tokens = 0
    max_blocks = 0
    for index, item in enumerate(requests):
        token_ids = _token_ids(tokenizer, item.text)
        request = build_request(f"profile-{index}", token_ids, BLOCK_SIZE, HASH_UNIT)
        hashes.update(request.block_hashes)
        sessions.add(item.session)
        input_tokens += len(token_ids)
        max_blocks = max(max_blocks, _blocks(len(token_ids)))
    return TraceProfile(
        requests=len(requests),
        sessions=len(sessions),
        input_tokens=input_tokens,
        working_set_blocks=len(hashes),
        max_request_blocks=max_blocks,
    )


def capacity_sizes(
    working_set_blocks: int,
    max_request_blocks: int,
    ratios: Sequence[float] = DEFAULT_RATIOS,
) -> tuple[tuple[float, int], ...]:
    """Turn capacity ratios into block counts the replay can actually run.

    A pool that cannot hold one whole request would fail inside the simulation
    rather than measure anything, so a capacity below the largest request plus
    the null block is rejected here with the numbers that produced it.
    """
    minimum = max_request_blocks + 1
    sizes: list[tuple[float, int]] = []
    for ratio in ratios:
        capacity = math.ceil(Fraction(str(ratio)) * working_set_blocks)
        if capacity < minimum:
            raise ValueError(
                f"ratio {ratio:g} gives {capacity} blocks, below the minimum of "
                f"{minimum}: one request of {max_request_blocks} blocks plus the "
                "null block"
            )
        sizes.append((float(ratio), capacity))
    return tuple(sizes)


def _allocate_native(
    pool: BlockPool,
    request: Any,
    scan: Any,
    hit_blocks: int,
    num_tokens: int,
) -> list[KVCacheBlock]:
    """Reuse the contiguous hit and register everything behind it in one call."""
    reused = [entry[0] for entry in scan.block_objects[:hit_blocks]]
    pool.touch(reused)
    blocks = list(reused)
    blocks.extend(pool.get_new_blocks(_blocks(num_tokens) - hit_blocks))
    pool.cache_full_blocks(
        request,
        blocks,
        hit_blocks,
        num_tokens // BLOCK_SIZE,
        BLOCK_SIZE,
        _KV_CACHE_GROUP_ID,
    )
    return blocks


def _allocate_skip(
    pool: BlockPool,
    request: Any,
    scan: Any,
    num_tokens: int,
) -> list[KVCacheBlock]:
    """Reuse every resident block at its own index and register each gap alone.

    Placing a reused block at its own index is what makes the residency
    non-contiguous: a block behind a gap keeps its cache entry on the object
    that already holds it instead of being copied onto a freshly allocated one.
    """
    total = _blocks(num_tokens)
    full_blocks = num_tokens // BLOCK_SIZE
    reused = [entry[0] for entry in scan.block_objects if entry is not None]
    pool.touch(reused)

    slots: list[Any] = [None] * total
    for index, entry in enumerate(scan.block_objects):
        if entry is not None:
            slots[index] = entry[0]

    fresh = iter(pool.get_new_blocks(total - len(reused)))
    gaps: list[int] = []
    for index in range(total):
        if slots[index] is None:
            slots[index] = next(fresh)
            if index < full_blocks:
                gaps.append(index)

    blocks: list[KVCacheBlock] = slots
    for index in gaps:
        pool.cache_full_blocks(
            request,
            blocks,
            index,
            index + 1,
            BLOCK_SIZE,
            _KV_CACHE_GROUP_ID,
        )
    return blocks


class _BlockCache:
    """A block cache of a fixed number of slots that evicts without a position bias.

    Membership is a dict from hash to slot and the slots are a list, so
    membership is O(1), an insertion is O(1), and a removal swaps the last slot
    into the vacated one. Eviction draws a slot uniformly over the resident
    blocks, which is what makes the model neutral: a block leaves the cache
    without regard to where it sits in a prompt, whether it was just read, or
    whether it carries a prefix of anything.
    """

    def __init__(self, capacity_blocks: int, seed: int) -> None:
        if capacity_blocks < 1:
            raise ValueError(
                f"capacity must be at least 1 block, got {capacity_blocks}"
            )
        self.capacity_blocks = capacity_blocks
        self._slots: dict[bytes, int] = {}
        self._hashes: list[bytes] = []
        self._random = random.Random(seed)

    def __len__(self) -> int:
        return len(self._hashes)

    def __contains__(self, block_hash: object) -> bool:
        return block_hash in self._slots

    def add(self, block_hash: bytes) -> None:
        """Insert a hash; a hash already resident keeps the slot it holds."""
        if block_hash in self._slots:
            return
        self._slots[block_hash] = len(self._hashes)
        self._hashes.append(block_hash)

    def trim(self) -> None:
        """Evict uniformly chosen blocks until the cache fits its capacity."""
        while len(self._hashes) > self.capacity_blocks:
            self._evict()

    def _evict(self) -> None:
        index = self._random.randrange(len(self._hashes))
        victim = self._hashes[index]
        last = self._hashes.pop()
        if index < len(self._hashes):
            self._hashes[index] = last
            self._slots[last] = index
        del self._slots[victim]


def _simulate_pool(
    requests: Sequence[TraceRequest],
    tokenizer: Any,
    capacity_blocks: int,
    arm: str,
) -> list[RequestReading]:
    """Replay ``requests`` in order through one pool of ``capacity_blocks`` blocks.

    Every reading is taken before the request allocates, so the hit numbers
    describe the cache state the previous requests left behind. The request is
    then allocated, registered, and released in reverse order, which is the
    order a finishing vLLM request releases its blocks in.
    """
    pool = build_pool(capacity_blocks + 1, BLOCK_SIZE, HASH_UNIT)

    readings: list[RequestReading] = []
    for index, item in enumerate(requests):
        token_ids = _token_ids(tokenizer, item.text)
        num_tokens = len(token_ids)
        request = build_request(f"replay-{index}", token_ids, BLOCK_SIZE, HASH_UNIT)
        hit = lookup(pool, request, BLOCK_SIZE, ALIGNMENT_TOKENS, num_tokens)
        scan = scan_residency(pool, request, BLOCK_SIZE, HASH_UNIT, num_tokens)
        residency = analyze(pack(scan.flags), len(scan.flags), BLOCK_SIZE)

        readings.append(
            RequestReading(
                category=_classify(scan.flags),
                n_input=num_tokens,
                native_hit=hit.tokens,
                shadow_hit=scan.tokens,
                missing_runs=residency.missing_runs,
            )
        )

        if arm == "native":
            blocks = _allocate_native(pool, request, scan, hit.blocks, num_tokens)
        else:
            blocks = _allocate_skip(pool, request, scan, num_tokens)
        pool.free_blocks(reversed(blocks))

    return readings


def _simulate_independent(
    requests: Sequence[TraceRequest],
    tokenizer: Any,
    capacity_blocks: int,
    seed: int,
) -> list[RequestReading]:
    """Replay ``requests`` in order through a block-hash cache with random eviction.

    The hashes are the request's own chained hashes at hash unit one block, so
    each entry of ``Request.block_hashes`` is one full block. The reading comes
    from the resident set the previous requests left behind: the walk reaches
    the resident blocks up to the first gap, and the shadow total counts every
    resident full block. The request then registers all of its full blocks,
    which is the same set of insertions whichever arm is asking, and the cache
    sheds blocks until it fits. A block behind a gap can therefore survive the
    request that owns the gap, which the prefix-preserving pool cannot produce.
    """
    cache = _BlockCache(capacity_blocks, seed)

    readings: list[RequestReading] = []
    for index, item in enumerate(requests):
        token_ids = _token_ids(tokenizer, item.text)
        request = build_request(f"replay-{index}", token_ids, BLOCK_SIZE, HASH_UNIT)
        hashes = request.block_hashes
        flags = tuple(block_hash in cache for block_hash in hashes)
        residency = analyze(pack(flags), len(flags), BLOCK_SIZE)

        readings.append(
            RequestReading(
                category=_classify(flags),
                n_input=len(token_ids),
                native_hit=residency.contiguous_blocks * BLOCK_SIZE,
                shadow_hit=residency.resident_blocks * BLOCK_SIZE,
                missing_runs=residency.missing_runs,
            )
        )

        for block_hash in hashes:
            cache.add(block_hash)
        cache.trim()

    return readings


def simulate(
    requests: Sequence[TraceRequest],
    tokenizer: Any,
    *,
    capacity_blocks: int,
    arm: str,
    cache_model: str = "prefix_pool",
    seed: int = DEFAULT_SEED,
) -> list[RequestReading]:
    """Replay ``requests`` in order through one cache of ``capacity_blocks`` blocks.

    ``cache_model`` selects how the cache decides what to keep: ``prefix_pool``
    is a real vLLM block pool, ``independent`` is a fixed-capacity block-hash
    set with uniform random eviction. ``seed`` drives the eviction in the
    independent model and has no effect on the pool, which makes no random
    choice of its own.

    Both arms insert the same blocks in the independent model, so ``arm``
    changes neither what that cache holds nor any reading taken from it. The
    documents report one row per capacity for that model, carrying the walk's
    hit and the resident total of the same state.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}, expected one of {ARMS}")
    if cache_model not in CACHE_MODELS:
        raise ValueError(
            f"unknown cache model {cache_model!r}, expected one of {CACHE_MODELS}"
        )
    if cache_model == "independent":
        return _simulate_independent(requests, tokenizer, capacity_blocks, seed)
    return _simulate_pool(requests, tokenizer, capacity_blocks, arm)


def summarize(readings: Sequence[RequestReading]) -> dict[str, Any]:
    """Total the readings into the quantities the documents report."""
    category_requests = dict.fromkeys(CATEGORIES, 0)
    category_wasted = dict.fromkeys(CATEGORIES, 0)
    buckets = {label: {"runs": 0, "blocks": 0} for label, _, _ in RUN_LENGTH_BUCKETS}

    input_tokens = 0
    native_hit = 0
    shadow_hit = 0
    for reading in readings:
        input_tokens += reading.n_input
        native_hit += reading.native_hit
        shadow_hit += reading.shadow_hit
        wasted = reading.shadow_hit - reading.native_hit
        category_requests[reading.category] += 1
        category_wasted[reading.category] += wasted
        for _, length in reading.missing_runs:
            bucket = buckets[_bucket(length)]
            bucket["runs"] += 1
            bucket["blocks"] += length

    wasted = shadow_hit - native_hit
    return {
        "requests": len(readings),
        "input_tokens": input_tokens,
        "native_hit_tokens": native_hit,
        "shadow_hit_tokens": shadow_hit,
        "wasted_tokens": wasted,
        "wasted_share": wasted / shadow_hit if shadow_hit else 0.0,
        "native_recompute_tokens": input_tokens - native_hit,
        "skip_recompute_tokens": input_tokens - shadow_hit,
        "categories": {
            category: {
                "requests": category_requests[category],
                "wasted_tokens": category_wasted[category],
            }
            for category in CATEGORIES
        },
        "missing_runs": buckets,
    }


def run_replay(
    trace: Trace,
    tokenizer: Any,
    ratios: Sequence[float] = DEFAULT_RATIOS,
    *,
    cache_models: Sequence[str] = CACHE_MODELS,
    seed: int = DEFAULT_SEED,
) -> ReplayResult:
    """Measure the trace at every capacity in both arms of each cache model."""
    if not trace.requests:
        raise ValueError("the trace contains no requests")
    if not cache_models:
        raise ValueError("at least one cache model is required")
    for cache_model in cache_models:
        if cache_model not in CACHE_MODELS:
            raise ValueError(
                f"unknown cache model {cache_model!r}, expected one of {CACHE_MODELS}"
            )
    profile = trace_profile(trace.requests, tokenizer)
    sizes = capacity_sizes(
        profile.working_set_blocks, profile.max_request_blocks, ratios
    )

    models: list[ModelReading] = []
    for cache_model in cache_models:
        capacities: list[CapacityReading] = []
        for ratio, capacity in sizes:
            if cache_model == "prefix_pool":
                native = summarize(
                    simulate(
                        trace.requests,
                        tokenizer,
                        capacity_blocks=capacity,
                        arm="native",
                        cache_model=cache_model,
                    )
                )
                skip = summarize(
                    simulate(
                        trace.requests,
                        tokenizer,
                        capacity_blocks=capacity,
                        arm="skip",
                        cache_model=cache_model,
                    )
                )
            else:
                # Both arms insert the same blocks here, so the state is one cache
                # per capacity: the skip column reuses every resident block of the
                # state the native column reads.
                shared = summarize(
                    simulate(
                        trace.requests,
                        tokenizer,
                        capacity_blocks=capacity,
                        arm="native",
                        cache_model=cache_model,
                        seed=seed,
                    )
                )
                native = skip = shared
            capacities.append(
                CapacityReading(
                    ratio=ratio,
                    capacity_blocks=capacity,
                    native=native,
                    skip=skip,
                )
            )
        models.append(
            ModelReading(cache_model=cache_model, capacities=tuple(capacities))
        )
    return ReplayResult(profile=profile, models=tuple(models), seed=seed)


def _share(value: float) -> str:
    return f"{value * 100:.2f}%"


def _composition_table(profile: TraceProfile) -> list[str]:
    rows = (
        ("Requests", profile.requests),
        ("Conversations", profile.sessions),
        ("Input tokens", profile.input_tokens),
        ("Working set blocks", profile.working_set_blocks),
        ("Largest request blocks", profile.max_request_blocks),
        ("Block size", BLOCK_SIZE),
        ("Hash unit", HASH_UNIT),
    )
    lines = ["| Quantity | Value |", "| --- | ---: |"]
    lines.extend(f"| {label} | {value} |" for label, value in rows)
    return lines


def _reuse_table(capacities: Sequence[CapacityReading]) -> list[str]:
    lines = [
        "| Capacity blocks | Ratio | Arm | Native hit tokens | Shadow hit tokens "
        "| Wasted tokens | Wasted share | Native recompute | Skip recompute |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in capacities:
        for arm in ARMS:
            summary = entry.native if arm == "native" else entry.skip
            lines.append(
                f"| {entry.capacity_blocks} | {entry.ratio:g} | `{arm}` | "
                f"{summary['native_hit_tokens']} | {summary['shadow_hit_tokens']} | "
                f"{summary['wasted_tokens']} | {_share(summary['wasted_share'])} | "
                f"{summary['native_recompute_tokens']} | "
                f"{summary['skip_recompute_tokens']} |"
            )
    return lines


def _category_table(capacities: Sequence[CapacityReading]) -> list[str]:
    lines = [
        "| Capacity blocks | Arm | Category | Requests | Wasted tokens |",
        "| ---: | --- | --- | ---: | ---: |",
    ]
    for entry in capacities:
        for arm in ARMS:
            summary = entry.native if arm == "native" else entry.skip
            for category in CATEGORIES:
                cell = summary["categories"][category]
                lines.append(
                    f"| {entry.capacity_blocks} | `{arm}` | `{category}` | "
                    f"{cell['requests']} | {cell['wasted_tokens']} |"
                )
    return lines


def _missing_run_table(capacities: Sequence[CapacityReading]) -> list[str]:
    lines = [
        "| Capacity blocks | Arm | Missing run length | Runs | Blocks |",
        "| ---: | --- | --- | ---: | ---: |",
    ]
    for entry in capacities:
        for arm in ARMS:
            summary = entry.native if arm == "native" else entry.skip
            for label, _, _ in RUN_LENGTH_BUCKETS:
                cell = summary["missing_runs"][label]
                lines.append(
                    f"| {entry.capacity_blocks} | `{arm}` | {label} | "
                    f"{cell['runs']} | {cell['blocks']} |"
                )
    return lines


def _shared_state_reuse_table(capacities: Sequence[CapacityReading]) -> list[str]:
    """One row per capacity: the walk's hit and the resident total of one state."""
    lines = [
        "| Capacity blocks | Ratio | Native hit tokens | Skip hit tokens "
        "| Wasted tokens | Wasted share | Native recompute | Skip recompute |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in capacities:
        summary = entry.native
        lines.append(
            f"| {entry.capacity_blocks} | {entry.ratio:g} | "
            f"{summary['native_hit_tokens']} | {summary['shadow_hit_tokens']} | "
            f"{summary['wasted_tokens']} | {_share(summary['wasted_share'])} | "
            f"{summary['native_recompute_tokens']} | "
            f"{summary['skip_recompute_tokens']} |"
        )
    return lines


def _shared_state_category_table(capacities: Sequence[CapacityReading]) -> list[str]:
    """One row per capacity and category, read from the same single state."""
    lines = [
        "| Capacity blocks | Category | Requests | Wasted tokens |",
        "| ---: | --- | ---: | ---: |",
    ]
    for entry in capacities:
        summary = entry.native
        for category in CATEGORIES:
            cell = summary["categories"][category]
            lines.append(
                f"| {entry.capacity_blocks} | `{category}` | "
                f"{cell['requests']} | {cell['wasted_tokens']} |"
            )
    return lines


def _shared_state_missing_run_table(
    capacities: Sequence[CapacityReading],
) -> list[str]:
    """One row per capacity and missing-run bucket, read from the same state."""
    lines = [
        "| Capacity blocks | Missing run length | Runs | Blocks |",
        "| ---: | --- | ---: | ---: |",
    ]
    for entry in capacities:
        summary = entry.native
        for label, _, _ in RUN_LENGTH_BUCKETS:
            cell = summary["missing_runs"][label]
            lines.append(
                f"| {entry.capacity_blocks} | {label} | "
                f"{cell['runs']} | {cell['blocks']} |"
            )
    return lines


def _prefix_pool_section(model: ModelReading) -> list[str]:
    """Describe the prefix-preserving pool as the control it is."""
    return [
        "## Prefix-preserving pool",
        "",
        "The pool stores one chained hash per full block, and a block's hash "
        "covers every token before it, so a block is only found when every "
        "earlier block is registered as well. A finishing request releases its "
        "blocks in reverse order and the free queue hands the oldest free block "
        "to the next allocation, so eviction removes the end of a prompt: the "
        "resident blocks of a prompt form a prefix of that prompt, and the walk "
        "that stops at the first missing block stops where the residency stops.",
        "",
        "Middle gaps and shadow waste are therefore structurally absent under "
        "this model. That is the control result, not evidence that the workload "
        "costs nothing: it says the block pool used here preserves prefixes, so "
        "the pool itself cannot put a resident block behind a missing one. A "
        "cache whose eviction ignores the shape of a prompt can drop a block in "
        "the middle and keep the blocks behind it, which the next section "
        "measures.",
        "",
        *_reuse_table(model.capacities),
        "",
        "The wasted column carries no tokens in any row, and no request falls in "
        "the `middle` category: what the pool keeps is always the front of a "
        "prompt, so the walk and the residency stop at the same block.",
        "",
        "### Request categories",
        "",
        *_category_table(model.capacities),
        "",
        "### Missing runs",
        "",
        *_missing_run_table(model.capacities),
        "",
    ]


def _independent_section(model: ModelReading, seed: int) -> list[str]:
    """Describe the randomly evicting cache and what its columns mean."""
    return [
        "## Independent block cache",
        "",
        "The second model holds the same chained full-block hashes at a fixed "
        "number of slots. Before each request it reads which of the request's "
        "full blocks are present: `native hit` is the longest run of resident "
        "blocks from the start of the prompt, and `skip hit` is the total "
        "resident full-block tokens. After the request it inserts every "
        "full-block hash of that request and drops a uniformly chosen resident "
        "block until the set fits again. A block behind a gap can therefore "
        "outlive the request that left the gap, and the walk then stops before "
        "tokens the cache still holds.",
        "",
        "Insertion is identical in both arms, so there is one cache state per "
        "capacity and one row per capacity. The `skip hit` column reports every "
        "resident block of that state, which makes it the lookup upper bound at "
        "that capacity, and the difference between the two hit columns is "
        "exactly the part of a prompt the cache holds behind a missing block.",
        "",
        "Eviction draws a slot without regard to a block's position in a prompt, "
        "to when it was last read, or to what it prefixes: nothing is touched, "
        "protected, or refreshed. This is a neutral stand-in for an external KV "
        "layer that evicts blocks independently, not a description of the "
        f"replacement policy of any particular product. Every reading below uses "
        f"seed {seed}.",
        "",
        *_shared_state_reuse_table(model.capacities),
        "",
        "A capacity is one row with two hit readings on that one state: "
        "`native hit tokens` is what the walk reaches, and `skip hit tokens` is "
        "what a lookup that reused every resident block would reach. `wasted "
        "tokens` is the difference between them, and `skip recompute` is what "
        "remains once that upper bound is served.",
        "",
        "### Position distribution",
        "",
        "Each request is named by where its first missing full block sits: `full` "
        "when none is missing, `head` when the prompt starts with one, `middle` "
        "when the walk stops at a hole and blocks behind that hole stay resident, "
        "`tail` when only the end of the prompt is missing, and `short` when the "
        "prompt has no full block at all.",
        "",
        *_shared_state_category_table(model.capacities),
        "",
        "### Missing runs",
        "",
        *_shared_state_missing_run_table(model.capacities),
        "",
    ]


def _model_overview(models: Sequence[ModelReading]) -> str:
    """Name the cache models this run actually contains."""
    seen = tuple(model.cache_model for model in models)
    if seen == CACHE_MODELS:
        return (
            "Two cache models replay the same requests at the same capacities. "
            "The first is a real vLLM block pool. The second is a fixed-capacity "
            "block cache that evicts uniformly at random, standing in for a KV "
            "layer whose eviction is not prefix-preserving. They share the trace, "
            "the tokenizer, the capacities, the categories, and the summary."
        )
    if seen == ("independent",):
        return (
            "The independent block cache replays these requests at the stated "
            "capacities. It evicts blocks without regard to a prompt's shape, so "
            "it bounds what a KV layer outside the serving stack can keep "
            "reachable."
        )
    return (
        "The prefix-preserving block pool replays these requests at the stated "
        "capacities. It is the control: its eviction keeps the resident blocks of "
        "a prompt contiguous, so it measures what this trace costs a cache that "
        "preserves prefixes."
    )


def render_document(result: ReplayResult) -> str:
    """Render the aggregate readings into the result document."""
    profile = result.profile
    ratios = ", ".join(f"{entry.ratio:g}" for entry in result.models[0].capacities)
    lines = [
        "# Capacity-limited prefix-cache replay",
        "",
        f"{profile.requests} requests from {profile.sessions} conversations are "
        "replayed against a cache of a fixed size. Each round of a conversation "
        "resends the conversation so far, so round k's prompt is a literal prefix "
        "of round k+1's prompt and the shared part is text the dataset itself "
        "repeats. The trace is built from a public conversation log and stays "
        "outside this repository.",
        "",
        f"Every request is tokenized with the same tokenizer used to build the "
        f"trace and replayed at block size {BLOCK_SIZE} and hash unit "
        f"{HASH_UNIT}, at capacities of {ratios} times the working set. The "
        "working set counts the distinct full-block hashes the trace produces, "
        "so a ratio describes a cache smaller than the trace rather than a fixed "
        "machine size. Both arms start from an empty cache at the same capacity "
        "and run to the end of the trace.",
        "",
        _model_overview(result.models),
        "",
        "## Cache composition",
        "",
        *_composition_table(profile),
        "",
        "Each capacity is `ceil(working set * ratio)` blocks. The pool holds one "
        "slot beyond that number for the null block; the independent cache holds "
        "exactly the capacity.",
        "",
    ]
    for model in result.models:
        if model.cache_model == "independent":
            lines.extend(_independent_section(model, result.seed))
        else:
            lines.extend(_prefix_pool_section(model))
    lines.extend(
        [
            "## Metrics",
            "",
            "- `native hit`: prompt tokens the scheduler-style walk reports as "
            "cached. The walk returns the blocks before the first missing one. "
            "In the independent cache this is the longest run of resident blocks "
            "from the start of the prompt.",
            "- `skip hit`: prompt tokens the cache holds for the same request, "
            "counting every resident full block. The pool table labels this column "
            "`shadow hit`. The independent cache stores whole blocks only, so no "
            "partial block is counted there.",
            "- `wasted`: `skip hit - native hit`, the tokens the cache holds "
            "that the walk does not return.",
            "- `wasted share`: `wasted / skip hit`.",
            "- `native recompute`: `input tokens - native hit`.",
            "- `skip recompute`: `input tokens - skip hit`.",
            "- `category`: `short` when the prompt has no full block, `full` when "
            "every full block is resident, `head` when block 0 is missing, "
            "`middle` when a missing block has resident blocks behind it, and "
            "`tail` when every missing block sits behind the last resident one.",
            "- `missing run`: a run of consecutive missing full blocks, counted "
            "in the buckets 1, 2-4, and 5 or more.",
            "",
            "## Arms",
            "",
            "- `native`: the baseline. The arm touches the contiguous hit, "
            "allocates the blocks the walk did not return, registers every full "
            "block behind the hit in one call, and releases the request's blocks "
            "in reverse order. The cache state a finishing request leaves behind "
            "is the state this arm produces, so each native row is read against "
            "the state a scheduler builds.",
            "- `skip`: a measurement simulation that reuses every resident block "
            "at its own index, allocates only the blocks the cache does not hold, "
            "and registers each missing block on its own. It answers how much of "
            "a prompt a cache could serve if a missing block did not stop reuse. "
            "It is not a serving configuration.",
            "",
            "In the pool model the cache-state evolution of each arm is simulated "
            "separately: each arm owns its pool, so an allocation, a "
            "registration, or an eviction in one arm never reaches the other. "
            "Comparing a skip row with a native row of the same capacity "
            "therefore compares two cache states, not one state read twice. In "
            "the independent model both arms insert the same blocks, so that "
            "model reports one row per capacity: `native hit` is the lookup bound "
            "and `skip hit` the resident total of that one state.",
            "",
        ]
    )
    return "\n".join(lines)


def _model_parameters(cache_model: str, seed: int) -> dict[str, Any]:
    """Name the choices that separate one cache model from the other."""
    if cache_model == "independent":
        return {
            "eviction": "uniform-random",
            "touch": False,
            "partial_blocks": False,
            "seed": seed,
        }
    return {
        "eviction": "free-queue-order",
        "touch": True,
        "partial_blocks": False,
    }


def _payload(result: ReplayResult) -> dict[str, Any]:
    profile = result.profile
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "block_size": BLOCK_SIZE,
        "hash_unit": HASH_UNIT,
        "alignment_tokens": ALIGNMENT_TOKENS,
        "seed": result.seed,
        "arms": {
            "native": {
                "reuse": "contiguous-prefix",
                "registration": "single-call",
                "baseline": True,
            },
            "skip": {
                "reuse": "every-resident-block",
                "registration": "per-block",
                "baseline": False,
            },
        },
        "profile": {
            "requests": profile.requests,
            "sessions": profile.sessions,
            "input_tokens": profile.input_tokens,
            "working_set_blocks": profile.working_set_blocks,
            "max_request_blocks": profile.max_request_blocks,
        },
        "cache_models": {
            model.cache_model: {
                "parameters": _model_parameters(model.cache_model, result.seed),
                "capacities": [
                    {
                        "ratio": entry.ratio,
                        "capacity_blocks": entry.capacity_blocks,
                        "native": entry.native,
                        "skip": entry.skip,
                    }
                    for entry in model.capacities
                ],
            }
            for model in result.models
        },
    }


def write_results(out_dir: str | Path, result: ReplayResult) -> tuple[Path, Path]:
    """Write the Markdown and JSON documents for one replay."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    markdown_path = out / "replay.md"
    json_path = out / "replay.json"
    markdown_path.write_text(render_document(result), encoding="utf-8")
    json_path.write_text(
        json.dumps(_payload(result), indent=2) + "\n", encoding="utf-8"
    )
    return markdown_path, json_path


def build_parser() -> argparse.ArgumentParser:
    """Describe the command line of the replay."""
    parser = argparse.ArgumentParser(
        prog="python -m prefix_gap.replay",
        description=(
            "Replay a request trace against a fixed-size cache at fixed "
            "capacities and report how much of each prompt a prefix walk serves, "
            "using a prefix-preserving block pool and an independently evicting "
            "block cache."
        ),
    )
    parser.add_argument(
        "--trace",
        type=Path,
        required=True,
        help="trace file written by python -m prefix_gap.trace",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="local tokenizer directory used to tokenize each request",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="directory for the result documents (default: results)",
    )
    parser.add_argument(
        "--ratios",
        type=float,
        nargs="+",
        default=list(DEFAULT_RATIOS),
        help=(
            "capacities as fractions of the trace's working set "
            f"(default: {' '.join(f'{ratio:g}' for ratio in DEFAULT_RATIOS)})"
        ),
    )
    parser.add_argument(
        "--cache-model",
        choices=list(CACHE_MODEL_CHOICES),
        default="both",
        help=(
            "cache model to replay: the prefix-preserving block pool, the "
            "independently evicting block cache, or both (default: both)"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=(
            "seed for the eviction of the independent block cache "
            f"(default: {DEFAULT_SEED})"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    args = build_parser().parse_args(argv)

    for ratio in args.ratios:
        if not 0 < ratio <= 1:
            print(f"--ratios must be in (0, 1], got {ratio:g}", file=sys.stderr)
            return 2

    try:
        trace = load_trace(args.trace)
    except (OSError, ValueError) as exc:
        print(f"cannot read trace: {exc}", file=sys.stderr)
        return 2

    try:
        tokenizer = load_tokenizer(args.model)
    except (OSError, ValueError) as exc:
        print(f"cannot load tokenizer: {exc}", file=sys.stderr)
        return 2

    models = CACHE_MODELS if args.cache_model == "both" else (args.cache_model,)
    try:
        result = run_replay(
            trace,
            tokenizer,
            tuple(args.ratios),
            cache_models=models,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"cannot replay the trace: {exc}", file=sys.stderr)
        return 2

    markdown_path, json_path = write_results(args.out, result)
    print(markdown_path)
    print(json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Request construction, prefix lookup, and residency scan against a real pool."""

from __future__ import annotations

import pytest

pytest.importorskip(
    "vllm",
    reason="the pool interface wraps the vLLM 0.34.0 prefix-cache objects",
)

from prefix_gap.pool import (  # noqa: E402
    Lookup,
    build_pool,
    build_request,
    lookup,
    scan_residency,
)

BLOCK = 16
FINE = 4
GROUP = 0


def _register_runs(pool, request, blocks, full_blocks: int, holes: tuple[int, ...] = ()) -> None:
    """Register every full-block run of the warm-up prefix."""
    start = 0
    for hole in sorted(holes):
        if start < hole:
            pool.cache_full_blocks(request, blocks, start, hole, BLOCK, GROUP)
        start = hole + 1
    if start < full_blocks:
        pool.cache_full_blocks(request, blocks, start, full_blocks, BLOCK, GROUP)


def _release(pool, blocks) -> None:
    """Release the warm-up blocks in reverse order, as a finishing request does."""
    for block in reversed(blocks):
        pool.free_blocks([block])


def test_build_request_hashes_at_the_hash_unit() -> None:
    request = build_request("r", range(40), BLOCK, BLOCK)

    assert request.num_tokens == 40
    assert list(request.prompt_token_ids) == list(range(40))
    assert len(request.block_hashes) == 40 // BLOCK


def test_build_request_drops_the_trailing_partial_hash() -> None:
    request = build_request("r", range(37), BLOCK, FINE)

    assert len(request.block_hashes) == 37 // FINE


def test_build_request_rejects_a_hash_unit_that_does_not_divide_the_block() -> None:
    with pytest.raises(ValueError):
        build_request("r", range(8), BLOCK, 5)


def test_build_pool_reserves_the_null_block() -> None:
    pool = build_pool(5, BLOCK, BLOCK)

    assert pool.num_gpu_blocks == 5
    assert pool.hash_block_size == BLOCK
    assert pool.get_num_free_blocks() == 4


def test_build_pool_rejects_a_pool_without_usable_blocks() -> None:
    with pytest.raises(ValueError):
        build_pool(1, BLOCK, BLOCK)


def test_lookup_reaches_the_contiguous_head() -> None:
    warm = build_request("warm", range(32), BLOCK, BLOCK)
    pool = build_pool(3, BLOCK, BLOCK)
    blocks = pool.get_new_blocks(2)
    _register_runs(pool, warm, blocks, 2)
    _release(pool, blocks)

    replay = build_request("replay", range(40), BLOCK, BLOCK)

    assert lookup(pool, replay, BLOCK, BLOCK, 40) == Lookup(tokens=32, blocks=2)


def test_lookup_stops_at_the_first_missing_block() -> None:
    warm = build_request("warm", range(48), BLOCK, BLOCK)
    pool = build_pool(4, BLOCK, BLOCK)
    blocks = pool.get_new_blocks(3)
    _register_runs(pool, warm, blocks, 3, holes=(1,))
    _release(pool, blocks)

    replay = build_request("replay", range(48), BLOCK, BLOCK)

    assert lookup(pool, replay, BLOCK, BLOCK, 48) == Lookup(tokens=16, blocks=1)


def test_lookup_without_any_cached_block_returns_zero() -> None:
    pool = build_pool(3, BLOCK, BLOCK)
    replay = build_request("replay", range(32), BLOCK, BLOCK)

    assert lookup(pool, replay, BLOCK, BLOCK, 32) == Lookup(tokens=0, blocks=0)


def test_lookup_reaches_a_cached_partial_tail_with_fine_alignment() -> None:
    warm = build_request("warm", range(20), BLOCK, FINE)
    pool = build_pool(3, BLOCK, FINE)
    blocks = pool.get_new_blocks(2)
    _register_runs(pool, warm, blocks, 1)
    pool.cache_partial_block(warm, blocks[1], 20, GROUP, BLOCK)
    _release(pool, blocks)

    replay = build_request("replay", range(24), BLOCK, FINE)

    assert lookup(pool, replay, BLOCK, FINE, 24) == Lookup(tokens=20, blocks=2)


def test_lookup_rejects_alignment_that_does_not_divide_the_block() -> None:
    pool = build_pool(3, BLOCK, BLOCK)
    request = build_request("r", range(32), BLOCK, BLOCK)

    with pytest.raises(ValueError):
        lookup(pool, request, BLOCK, 5, 32)


def test_scan_counts_resident_blocks_behind_a_hole() -> None:
    warm = build_request("warm", range(48), BLOCK, BLOCK)
    pool = build_pool(4, BLOCK, BLOCK)
    blocks = pool.get_new_blocks(3)
    _register_runs(pool, warm, blocks, 3, holes=(1,))
    _release(pool, blocks)

    replay = build_request("replay", range(48), BLOCK, BLOCK)
    scan = scan_residency(pool, replay, BLOCK, BLOCK, 48)

    assert scan.tokens == 32
    assert scan.blocks == 2
    assert scan.flags == (True, False, True)
    assert len(scan.block_objects) == 3
    assert scan.block_objects[1] is None
    assert scan.block_objects[0][0] is blocks[0]
    assert scan.block_objects[2][0] is blocks[2]


def test_scan_counts_a_cached_partial_tail() -> None:
    warm = build_request("warm", range(20), BLOCK, FINE)
    pool = build_pool(3, BLOCK, FINE)
    blocks = pool.get_new_blocks(2)
    _register_runs(pool, warm, blocks, 1)
    pool.cache_partial_block(warm, blocks[1], 20, GROUP, BLOCK)
    _release(pool, blocks)

    replay = build_request("replay", range(24), BLOCK, FINE)
    scan = scan_residency(pool, replay, BLOCK, FINE, 24)

    assert scan.tokens == 20
    assert scan.blocks == 1
    assert scan.flags == (True,)


def test_scan_counts_trailing_units_behind_an_uncached_block() -> None:
    warm = build_request("warm", range(20), BLOCK, FINE)
    pool = build_pool(3, BLOCK, FINE)
    blocks = pool.get_new_blocks(2)
    _register_runs(pool, warm, blocks, 1, holes=(0,))
    pool.cache_partial_block(warm, blocks[1], 20, GROUP, BLOCK)
    _release(pool, blocks)

    replay = build_request("replay", range(24), BLOCK, FINE)
    scan = scan_residency(pool, replay, BLOCK, FINE, 24)

    assert scan.flags == (False,)
    assert scan.blocks == 0
    assert scan.tokens == FINE


def test_scan_ignores_tokens_shorter_than_one_hash_unit() -> None:
    warm = build_request("warm", range(32), BLOCK, BLOCK)
    pool = build_pool(3, BLOCK, BLOCK)
    blocks = pool.get_new_blocks(2)
    _register_runs(pool, warm, blocks, 2)
    _release(pool, blocks)

    replay = build_request("replay", range(40), BLOCK, BLOCK)
    scan = scan_residency(pool, replay, BLOCK, BLOCK, 40)

    assert scan.tokens == 32
    assert scan.flags == (True, True)


def test_scan_reports_no_residency_for_an_empty_pool() -> None:
    pool = build_pool(3, BLOCK, BLOCK)
    replay = build_request("replay", range(32), BLOCK, BLOCK)

    scan = scan_residency(pool, replay, BLOCK, BLOCK, 32)

    assert scan.tokens == 0
    assert scan.blocks == 0
    assert scan.flags == (False, False)
    assert scan.block_objects == (None, None)


def test_scan_returns_the_warm_up_block_objects_for_reuse() -> None:
    warm = build_request("warm", range(32), BLOCK, BLOCK)
    pool = build_pool(4, BLOCK, BLOCK)
    blocks = pool.get_new_blocks(3)
    _register_runs(pool, warm, blocks, 2)
    _release(pool, blocks)

    replay = build_request("replay", range(32), BLOCK, BLOCK)
    scan = scan_residency(pool, replay, BLOCK, BLOCK, 32)

    assert [entry[0] for entry in scan.block_objects] == blocks[:2]

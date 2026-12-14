"""Thin wrappers around the vLLM prefix-cache objects used by the measurements.

The measurement needs three things from a serving runtime: the hashes a request
produces at a given granularity, the block pool that stores them, and the
lookup the scheduler runs before it admits a request. Building those objects
here keeps the fixture code readable and keeps the vLLM import in one place.

Two residency readings are produced from the same pool. ``lookup`` asks the
scheduler's own hit routine how many tokens a prefix walk reaches.
``scan_residency`` ignores the walk and reports every block the pool holds, so
the two numbers can be compared.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from vllm import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.request import Request

# One KV cache group: the measurements describe a dense full-attention model.
_KV_CACHE_GROUP_IDS = [0]


@dataclass(frozen=True)
class Lookup:
    """What a scheduler-style prefix lookup reaches."""

    tokens: int
    blocks: int


@dataclass(frozen=True)
class ResidencyScan:
    """What the pool holds, independent of where a prefix walk stops."""

    tokens: int
    blocks: int
    flags: tuple[bool, ...]
    block_objects: tuple[tuple[object, ...], ...]


def _hash_fn():
    return get_hash_fn_by_name("sha256")


def _ensure_none_hash() -> None:
    """Initialize the chain seed once per process.

    Request hashes chain from a process-wide seed. The seed is set by
    ``init_none_hash`` and stays unset until something asks for it.
    """
    if getattr(kv_cache_utils, "NONE_HASH", None) is None:
        init_none_hash(_hash_fn())


def build_request(
    request_id: str,
    token_ids: Sequence[int],
    block_size: int,
    hash_unit: int,
) -> Request:
    """Build a real ``Request`` whose block hashes are computed at ``hash_unit``.

    ``block_size`` is the KV cache block size of the pool the request is looked
    up against; it must be a multiple of ``hash_unit`` so that every block
    boundary is also a hash boundary.
    """
    if hash_unit <= 0 or block_size % hash_unit != 0:
        raise ValueError(
            f"block size {block_size} must be a positive multiple of hash unit {hash_unit}"
        )
    _ensure_none_hash()
    return Request(
        request_id=request_id,
        prompt_token_ids=list(token_ids),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(hash_unit, _hash_fn()),
    )


def build_pool(num_blocks: int, block_size: int, hash_unit: int) -> BlockPool:
    """Build a ``BlockPool`` of ``num_blocks`` slots, one of which is the null block."""
    if hash_unit <= 0 or block_size % hash_unit != 0:
        raise ValueError(
            f"block size {block_size} must be a positive multiple of hash unit {hash_unit}"
        )
    if num_blocks < 2:
        raise ValueError("a block pool needs at least one usable block and the null block")
    _ensure_none_hash()
    return BlockPool(
        num_gpu_blocks=num_blocks,
        enable_caching=True,
        hash_block_size=hash_unit,
    )


def lookup(
    pool: BlockPool,
    request: Request,
    block_size: int,
    alignment_tokens: int,
    num_tokens: int,
) -> Lookup:
    """Run the scheduler's prefix lookup and report the reached prefix.

    ``alignment_tokens`` is the granularity the returned hit is aligned to. It
    equals ``block_size`` for the configuration a serving engine builds, and a
    smaller divisor when the fine-grained probe is invoked directly.
    """
    if alignment_tokens <= 0 or block_size % alignment_tokens != 0:
        raise ValueError(
            f"block size {block_size} must be a positive multiple of "
            f"alignment {alignment_tokens}"
        )
    spec = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.float16,
    )
    computed_blocks, hit_tokens = FullAttentionManager.find_longest_cache_hit(
        request.block_hashes,
        num_tokens,
        _KV_CACHE_GROUP_IDS,
        pool,
        spec,
        False,
        alignment_tokens,
    )
    return Lookup(tokens=hit_tokens, blocks=len(computed_blocks[0]))


def _cached_block(
    pool: BlockPool,
    hashes: Sequence[object],
    first_unit: int,
    last_unit: int,
) -> tuple[object, ...] | None:
    """Return the cached block for the hash units ``[first_unit, last_unit)``.

    Hashes are chained: the hash at a block's last hash unit covers every
    earlier unit of that block, so a pool that registers whole blocks stores
    only that one hash. A block counts as resident when its whole content is
    cached, which the deepest cached unit boundary reports. Probing from the
    deepest unit downwards also catches pools that register interior units, as
    a partial prefix entry does.
    """
    stop = min(last_unit, len(hashes))
    for index in range(stop - 1, first_unit - 1, -1):
        cached = pool.get_cached_block(hashes[index], _KV_CACHE_GROUP_IDS)
        if cached:
            return tuple(cached)
    return None


def scan_residency(
    pool: BlockPool,
    request: Request,
    block_size: int,
    hash_unit: int,
    num_tokens: int,
) -> ResidencyScan:
    """Report every full block the pool holds, plus a cached partial tail.

    The scan does not stop at the first miss, which is what makes it a reuse
    upper bound: it answers how many tokens could be reused if every resident
    block were reachable. Trailing complete hash units past the last full block
    are counted as well, so a cached partial block is included in the token
    count. ``flags`` and ``block_objects`` cover the full blocks only.
    """
    if hash_unit <= 0 or block_size % hash_unit != 0:
        raise ValueError(
            f"block size {block_size} must be a positive multiple of hash unit {hash_unit}"
        )
    units_per_block = block_size // hash_unit
    hashes = request.block_hashes
    full_blocks = num_tokens // block_size

    flags: list[bool] = []
    block_objects: list[tuple[object, ...] | None] = []
    resident_blocks = 0
    for block_index in range(full_blocks):
        first_unit = block_index * units_per_block
        cached = _cached_block(pool, hashes, first_unit, first_unit + units_per_block)
        flags.append(cached is not None)
        block_objects.append(cached)
        if cached is not None:
            resident_blocks += 1

    tokens = resident_blocks * block_size
    partial_units = (num_tokens - full_blocks * block_size) // hash_unit
    for offset in range(partial_units):
        unit = full_blocks * units_per_block + offset
        if _cached_block(pool, hashes, unit, unit + 1) is None:
            break
        tokens += hash_unit

    return ResidencyScan(
        tokens=tokens,
        blocks=resident_blocks,
        flags=tuple(flags),
        block_objects=tuple(block_objects),
    )

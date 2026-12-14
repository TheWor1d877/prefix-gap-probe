"""Per-block residency bitmaps and the reachability analysis over them.

A prefix cache can hold a block without the serving stack ever reaching it: a
lookup walks blocks from the start of the prompt and stops at the first miss,
so anything behind a hole is cached but unusable. This module records which
blocks a cache holds and derives how much of the prompt a prefix walk actually
reaches, so the gap can be counted instead of described.

Layout: byte ``i // 8``, bit ``i % 8``, least significant bit first. Bit 1 means
the block is resident. Bits past ``n_blocks`` are padding and are ignored.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Residency:
    """What a residency bitmap says about a prompt of ``n_blocks`` blocks."""

    n_blocks: int
    block_size: int
    resident_blocks: int
    contiguous_blocks: int
    shadow_blocks: int
    shadow_tokens: int
    missing_runs: tuple[tuple[int, int], ...]


def _bit(bitmap: bytes, index: int) -> bool:
    byte = index // 8
    if byte >= len(bitmap):
        return False
    return bool((bitmap[byte] >> (index % 8)) & 1)


def pack(flags: Sequence[bool]) -> bytes:
    """Pack one flag per block into the bitmap layout."""
    out = bytearray((len(flags) + 7) // 8)
    for index, flag in enumerate(flags):
        if flag:
            out[index // 8] |= 1 << (index % 8)
    return bytes(out)


def analyze(bitmap: bytes, n_blocks: int, block_size: int) -> Residency:
    """Count resident blocks, the contiguous head, and the runs of holes.

    ``contiguous_blocks`` is the length of the prefix a block-by-block walk
    reaches; ``shadow_blocks`` is everything resident behind the first hole.
    Missing runs are reported in blocks and cover the whole prompt, including
    holes after the first one.
    """
    contiguous = 0
    while contiguous < n_blocks and _bit(bitmap, contiguous):
        contiguous += 1

    resident = sum(1 for index in range(n_blocks) if _bit(bitmap, index))

    missing_runs: list[tuple[int, int]] = []
    index = 0
    while index < n_blocks:
        if _bit(bitmap, index):
            index += 1
            continue
        start = index
        while index < n_blocks and not _bit(bitmap, index):
            index += 1
        missing_runs.append((start, index - start))

    shadow = resident - contiguous
    return Residency(
        n_blocks=n_blocks,
        block_size=block_size,
        resident_blocks=resident,
        contiguous_blocks=contiguous,
        shadow_blocks=shadow,
        shadow_tokens=shadow * block_size,
        missing_runs=tuple(missing_runs),
    )


def truncate_to_prefix(bitmap: bytes, n_blocks: int) -> bytes:
    """Keep the bits a prefix walk reaches and clear every bit after them.

    The result is the bitmap a serving stack could actually use: the contiguous
    resident head, with the first hole and everything behind it zeroed.
    """
    length = (n_blocks + 7) // 8
    out = bytearray(length)
    for index in range(n_blocks):
        if not _bit(bitmap, index):
            break
        out[index // 8] |= 1 << (index % 8)
    return bytes(out)

"""Residency bitmap layout and the gap analysis over it."""

from __future__ import annotations

from prefix_gap.bitmap import analyze, pack, truncate_to_prefix

GOLDEN_BLOCKS = 100
GOLDEN_BLOCK_SIZE = 16


def _bitmap_with_missing(*missing: int, n_blocks: int = GOLDEN_BLOCKS) -> bytes:
    return pack([index not in missing for index in range(n_blocks)])


def test_pack_uses_least_significant_bit_first() -> None:
    assert pack([True, False, True, False, False, False, False, False]) == b"\x05"
    assert pack([False] * 8 + [True]) == b"\x00\x01"
    assert pack([]) == b""


def test_pack_pads_the_last_byte_with_zeros() -> None:
    assert pack([True] * 3) == b"\x07"


def test_analyze_golden_single_hole_in_the_middle() -> None:
    bitmap = _bitmap_with_missing(2)

    result = analyze(bitmap, GOLDEN_BLOCKS, GOLDEN_BLOCK_SIZE)

    assert result.n_blocks == GOLDEN_BLOCKS
    assert result.block_size == GOLDEN_BLOCK_SIZE
    assert result.contiguous_blocks == 2
    assert result.resident_blocks == 99
    assert result.shadow_blocks == 97
    assert result.shadow_tokens == 1552
    assert result.missing_runs == ((2, 1),)


def test_analyze_full_residency_has_no_shadow() -> None:
    result = analyze(_bitmap_with_missing(), GOLDEN_BLOCKS, GOLDEN_BLOCK_SIZE)

    assert result.contiguous_blocks == 100
    assert result.resident_blocks == 100
    assert result.shadow_blocks == 0
    assert result.shadow_tokens == 0
    assert result.missing_runs == ()


def test_analyze_empty_residency_reports_one_run() -> None:
    bitmap = pack([False] * GOLDEN_BLOCKS)

    result = analyze(bitmap, GOLDEN_BLOCKS, GOLDEN_BLOCK_SIZE)

    assert result.contiguous_blocks == 0
    assert result.resident_blocks == 0
    assert result.shadow_blocks == 0
    assert result.missing_runs == ((0, 100),)


def test_analyze_multiple_runs_are_reported_in_block_units() -> None:
    bitmap = _bitmap_with_missing(1, 4, 5, 6, 20)

    result = analyze(bitmap, GOLDEN_BLOCKS, GOLDEN_BLOCK_SIZE)

    assert result.contiguous_blocks == 1
    assert result.resident_blocks == 95
    assert result.shadow_blocks == 94
    assert result.shadow_tokens == 1504
    assert result.missing_runs == ((1, 1), (4, 3), (20, 1))


def test_analyze_ignores_padding_bits() -> None:
    bitmap = bytearray(pack([True] * 5))
    bitmap[0] |= 0b1110_0000

    result = analyze(bytes(bitmap), 5, GOLDEN_BLOCK_SIZE)

    assert result.contiguous_blocks == 5
    assert result.resident_blocks == 5
    assert result.missing_runs == ()


def test_analyze_counts_a_single_block_prompt() -> None:
    assert analyze(b"\x01", 1, 32) == analyze(pack([True]), 1, 32)
    assert analyze(pack([True]), 1, 32).shadow_tokens == 0
    assert analyze(pack([False]), 1, 32).missing_runs == ((0, 1),)


def test_truncate_to_prefix_clears_everything_after_the_first_hole() -> None:
    bitmap = _bitmap_with_missing(2)

    truncated = truncate_to_prefix(bitmap, GOLDEN_BLOCKS)
    result = analyze(truncated, GOLDEN_BLOCKS, GOLDEN_BLOCK_SIZE)

    assert truncated == pack([True] * 2 + [False] * 98)
    assert result.contiguous_blocks == 2
    assert result.resident_blocks == 2
    assert result.shadow_blocks == 0
    assert result.missing_runs == ((2, 98),)


def test_truncate_to_prefix_keeps_a_fully_resident_bitmap() -> None:
    bitmap = _bitmap_with_missing()

    assert truncate_to_prefix(bitmap, GOLDEN_BLOCKS) == bitmap


def test_truncate_to_prefix_zeroes_an_empty_bitmap() -> None:
    bitmap = pack([False] * 10)

    truncated = truncate_to_prefix(bitmap, 10)

    assert truncated == b"\x00\x00"
    assert analyze(truncated, 10, 4).resident_blocks == 0


def test_truncate_to_prefix_returns_the_padded_length() -> None:
    assert len(truncate_to_prefix(pack([True] * 100), 100)) == 13

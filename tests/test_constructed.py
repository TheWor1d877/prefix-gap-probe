"""The constructed fixtures reproduce the documented numbers."""

from __future__ import annotations

import json

import pytest

pytest.importorskip(
    "vllm",
    reason="the constructed fixtures build real vLLM block pools",
)

from prefix_gap.constructed import (  # noqa: E402
    BLOCK_SIZE,
    FIXTURES,
    render_document,
    run_all,
    write_results,
)

GOLDEN = {
    "tail": {"replay": 1607, "native": 1600, "fine": 1604, "skip": 1604, "shadow": 4},
    "gap": {"replay": 1600, "native": 16, "fine": 16, "skip": 1584, "shadow": 1568},
    "gap_tail": {"replay": 1607, "native": 16, "fine": 16, "skip": 1588, "shadow": 1572},
}


@pytest.fixture(scope="module")
def results():
    return run_all()


@pytest.mark.parametrize("key", list(GOLDEN))
def test_hit_tokens_match_the_documented_numbers(results, key: str) -> None:
    case = next(result for result in results if result.key == key)

    assert case.replay_tokens == GOLDEN[key]["replay"]
    assert case.native_hit == GOLDEN[key]["native"]
    assert case.fine_hit == GOLDEN[key]["fine"]
    assert case.skip_hit == GOLDEN[key]["skip"]
    assert case.shadow_tokens == GOLDEN[key]["shadow"]


@pytest.mark.parametrize("key", list(GOLDEN))
def test_recompute_is_the_uncovered_part_of_the_replay(results, key: str) -> None:
    case = next(result for result in results if result.key == key)
    replay = GOLDEN[key]["replay"]

    assert case.native_recompute == replay - GOLDEN[key]["native"]
    assert case.fine_recompute == replay - GOLDEN[key]["fine"]
    assert case.skip_recompute == replay - GOLDEN[key]["skip"]


def test_every_fixture_is_measured_in_order(results) -> None:
    assert [result.key for result in results] == [fixture.key for fixture in FIXTURES]
    assert len(results) == len(FIXTURES) == 3


def test_fixture_composition_matches_the_contract() -> None:
    composition = {fixture.key: fixture for fixture in FIXTURES}

    assert composition["tail"].holes == ()
    assert composition["tail"].cached_partial_tokens == 4
    assert composition["tail"].cached_partial_offset == 1600
    assert composition["gap"].holes == (1,)
    assert composition["gap"].cached_partial_tokens == 0
    assert composition["gap_tail"].holes == (1,)
    assert composition["gap_tail"].cached_partial_tokens == 4
    assert {fixture.warmup_tokens // BLOCK_SIZE for fixture in FIXTURES} == {100}


def test_document_reports_the_required_comparison(results) -> None:
    document = render_document(results)

    sentence = (
        "The fine arm equals the native arm for `gap` and `gap_tail` because "
        "the missing block is block 1 (block indices start at zero), so the "
        "contiguous hit is block 0 alone; the fine-grained probe only looks "
        "inside that missing block; the cached tail partial lies behind the "
        "hole and cannot be reached."
    )

    assert sentence in document


def test_document_has_one_row_per_fixture(results) -> None:
    document = render_document(results)

    for key, golden in GOLDEN.items():
        row = (
            f"| `{key}` | {golden['replay']} | {golden['native']} | "
            f"{golden['replay'] - golden['native']} | {golden['fine']} | "
            f"{golden['replay'] - golden['fine']} | {golden['skip']} | "
            f"{golden['replay'] - golden['skip']} | {golden['shadow']} |"
        )
        assert row in document


def test_document_states_the_arm_caveats(results) -> None:
    document = render_document(results)

    assert "not an engine configuration" in document
    assert "offline reuse upper bound" in document
    assert "pool hash unit 4" in document


def test_write_results_emits_both_documents(tmp_path) -> None:
    markdown_path, json_path = write_results(tmp_path)

    assert markdown_path == tmp_path / "constructed.md"
    assert json_path == tmp_path / "constructed.json"
    assert markdown_path.read_text(encoding="utf-8") == render_document(run_all())

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["block_size"] == BLOCK_SIZE
    assert payload["arms"]["fine"] == {"hash_unit": 4, "alignment_tokens": 4}
    assert payload["arms"]["native"] == {"hash_unit": 16, "alignment_tokens": 16}

    by_fixture = {case["fixture"]: case for case in payload["cases"]}
    for key, golden in GOLDEN.items():
        case = by_fixture[key]
        assert case["native"]["hit_tokens"] == golden["native"]
        assert case["fine"]["hit_tokens"] == golden["fine"]
        assert case["skip"]["hit_tokens"] == golden["skip"]
        assert case["shadow_tokens"] == golden["shadow"]

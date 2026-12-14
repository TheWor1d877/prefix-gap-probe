"""The replay reads a hand-built trace exactly and reports it as aggregates."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("vllm", reason="the replay drives a real vLLM block pool")

from prefix_gap.replay import (
    ARMS,
    CATEGORIES,
    RequestReading,
    _classify,
    _payload,
    capacity_sizes,
    render_document,
    run_replay,
    simulate,
    summarize,
    trace_profile,
)
from prefix_gap.trace import Trace, TraceRequest

WORDS_PER_TURN = 24
ROUNDS = 4
SESSIONS = ("session-alpha", "session-bravo", "session-charlie")
# A prompt of this many blocks fills an independent cache of the same size exactly.
PROMPT_BLOCKS = 10
WORDS_PER_BLOCK = 16


class WordTokenizer:
    """One token per whitespace-separated word, so a prompt's length is its word count."""

    name_or_path = "word-tokenizer"

    def __init__(self, texts: list[str]) -> None:
        words = dict.fromkeys(word for text in texts for word in text.split())
        self.vocab = {word: index for index, word in enumerate(words)}

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return [self.vocab[word] for word in text.split()]


POOL_REUSE = (
    "Capacity blocks Ratio Arm Native hit tokens Shadow hit tokens "
    "Wasted tokens Wasted share Native recompute Skip recompute"
)
POOL_CATEGORIES = "Capacity blocks Arm Category Requests Wasted tokens"
POOL_RUNS = "Capacity blocks Arm Missing run length Runs Blocks"
INDEPENDENT_REUSE = (
    "Capacity blocks Ratio Native hit tokens Skip hit tokens "
    "Wasted tokens Wasted share Native recompute Skip recompute"
)
INDEPENDENT_CATEGORIES = "Capacity blocks Category Requests Wasted tokens"
INDEPENDENT_RUNS = "Capacity blocks Missing run length Runs Blocks"


def _prompts(session: str, turns: int = ROUNDS) -> list[str]:
    """Prompt of each round: the conversation so far, so round k prefixes round k+1."""
    words: list[str] = []
    prompts: list[str] = []
    for round_index in range(turns):
        words.extend(f"{session}-r{round_index}-w{index}" for index in range(WORDS_PER_TURN))
        prompts.append(" ".join(words))
    return prompts


def _conversation_trace() -> Trace:
    """Three conversations replayed round by round, the way a served trace arrives."""
    conversations = {session: _prompts(session) for session in SESSIONS}
    requests: list[TraceRequest] = []
    for round_index in range(ROUNDS):
        for session in SESSIONS:
            text = conversations[session][round_index]
            requests.append(
                TraceRequest(
                    t_ms=len(requests) * 1000.0,
                    n_input=len(text.split()),
                    session=session,
                    text=text,
                )
            )
    return Trace(meta={"requests": len(requests)}, requests=tuple(requests))


def _tokenizer(trace: Trace) -> WordTokenizer:
    return WordTokenizer([request.text for request in trace.requests])


def _block_text(tag: str) -> str:
    """One prompt of ``PROMPT_BLOCKS`` blocks, one block per ``WORDS_PER_BLOCK`` words."""
    words = [
        f"{tag}-b{block}-w{word}"
        for block in range(PROMPT_BLOCKS)
        for word in range(WORDS_PER_BLOCK)
    ]
    return " ".join(words)


def _repeated_prompt_trace() -> Trace:
    """Two conversations that resend one ten-block prompt four times each.

    A cache of ten blocks holds exactly one of these prompts, so the other
    conversation's blocks are under eviction pressure from the moment the
    second request arrives.
    """
    prompts = {"session-x": _block_text("x"), "session-y": _block_text("y")}
    requests: list[TraceRequest] = []
    for _ in range(ROUNDS):
        for session, text in prompts.items():
            requests.append(
                TraceRequest(
                    t_ms=len(requests) * 1000.0,
                    n_input=len(text.split()),
                    session=session,
                    text=text,
                )
            )
    return Trace(meta={"requests": len(requests)}, requests=tuple(requests))


@pytest.fixture(scope="module")
def conversation() -> tuple[Trace, WordTokenizer]:
    trace = _conversation_trace()
    return trace, _tokenizer(trace)


@pytest.fixture(scope="module")
def repeated() -> tuple[Trace, WordTokenizer]:
    trace = _repeated_prompt_trace()
    return trace, _tokenizer(trace)


def _readings(
    trace: Trace,
    tokenizer: WordTokenizer,
    capacity: int,
    arm: str,
    *,
    cache_model: str = "prefix_pool",
    seed: int = 0,
):
    return simulate(
        trace.requests,
        tokenizer,
        capacity_blocks=capacity,
        arm=arm,
        cache_model=cache_model,
        seed=seed,
    )


def _independent(trace: Trace, tokenizer: WordTokenizer, capacity: int, seed: int = 0):
    return _readings(
        trace,
        tokenizer,
        capacity,
        "native",
        cache_model="independent",
        seed=seed,
    )


def test_each_prompt_is_a_prefix_of_the_next(conversation):
    trace, tokenizer = conversation
    profile = trace_profile(trace.requests, tokenizer)
    assert profile.requests == 12
    assert profile.sessions == 3
    assert profile.input_tokens == 3 * (24 + 48 + 72 + 96)
    # The rounds nest, so a conversation's working set is its longest prompt: six blocks.
    assert profile.working_set_blocks == 3 * 6
    assert profile.max_request_blocks == 6


def test_categories_follow_the_resident_blocks(conversation):
    trace, tokenizer = conversation
    readings = _readings(trace, tokenizer, 16, "native")
    assert [reading.category for reading in readings] == ["head"] * 3 + ["tail"] * 9


def test_hit_tokens_follow_the_previous_round(conversation):
    trace, tokenizer = conversation
    readings = _readings(trace, tokenizer, 16, "native")
    # Round one starts from an empty pool. Each later round hits the full blocks the
    # previous round of the same conversation registered, and no more.
    assert [reading.native_hit for reading in readings] == [
        0, 0, 0,
        16, 16, 16,
        48, 48, 48,
        64, 64, 64,
    ]


def test_a_resident_prompt_is_always_a_prefix(conversation):
    trace, tokenizer = conversation
    for arm in ("native", "skip"):
        readings = _readings(trace, tokenizer, 16, arm)
        # Blocks are released in reverse order and evicted oldest first, so a prompt's
        # resident blocks form a prefix and the walk returns exactly what the pool holds.
        for reading in readings:
            assert reading.native_hit == reading.shadow_hit
            assert reading.category in {"full", "head", "tail", "short"}


def test_the_skip_arm_matches_the_native_arm_when_nothing_sits_behind_a_missing_block(
    conversation,
):
    trace, tokenizer = conversation
    native = _readings(trace, tokenizer, 16, "native")
    skip = _readings(trace, tokenizer, 16, "skip")
    assert native == skip


def test_the_classifier_names_where_the_first_missing_block_sits():
    assert _classify(()) == "short"
    assert _classify((True, True, True)) == "full"
    assert _classify((False, True, True)) == "head"
    assert _classify((True, True, False)) == "tail"
    assert _classify((True, False, True)) == "middle"
    assert _classify((True, False, False, True)) == "middle"
    # A truncated end wastes nothing, however many blocks it drops; a hole does
    # waste what stays resident behind it.
    assert _classify((True, False, False)) == "tail"
    assert _classify((True, True, False, False)) == "tail"


def test_a_smaller_capacity_evicts_and_hits_less(conversation):
    trace, tokenizer = conversation
    roomy = summarize(_readings(trace, tokenizer, 16, "native"))
    tight = summarize(_readings(trace, tokenizer, 8, "native"))
    assert tight["native_hit_tokens"] < roomy["native_hit_tokens"]
    assert tight["native_hit_tokens"] == 80
    assert tight["categories"]["head"]["requests"] == 8
    assert tight["categories"]["tail"]["requests"] == 4


def test_summary_adds_the_readings_up(conversation):
    trace, tokenizer = conversation
    readings = _readings(trace, tokenizer, 16, "native")
    summary = summarize(readings)

    assert summary["requests"] == 12
    assert summary["input_tokens"] == 720
    assert summary["native_hit_tokens"] == 384
    assert summary["shadow_hit_tokens"] == 384
    assert summary["wasted_tokens"] == 0
    assert summary["wasted_share"] == 0.0
    assert summary["native_recompute_tokens"] == 336
    assert summary["skip_recompute_tokens"] == 336
    assert {
        category: summary["categories"][category]["requests"]
        for category in summary["categories"]
    } == {"full": 0, "head": 3, "middle": 0, "tail": 9, "short": 0}
    assert all(
        summary["categories"][category]["wasted_tokens"] == 0
        for category in summary["categories"]
    )
    assert summary["missing_runs"] == {
        "1": {"runs": 6, "blocks": 6},
        "2-4": {"runs": 6, "blocks": 12},
        "5+": {"runs": 0, "blocks": 0},
    }


def test_summary_of_no_readings_is_zeroed():
    summary = summarize([])
    assert summary["requests"] == 0
    assert summary["input_tokens"] == 0
    assert summary["wasted_share"] == 0.0
    assert summary["native_recompute_tokens"] == 0
    assert summary["missing_runs"] == {
        "1": {"runs": 0, "blocks": 0},
        "2-4": {"runs": 0, "blocks": 0},
        "5+": {"runs": 0, "blocks": 0},
    }


def test_an_empty_trace_replays_to_nothing():
    assert simulate([], WordTokenizer([]), capacity_blocks=4, arm="native") == []
    assert simulate([], WordTokenizer([]), capacity_blocks=4, arm="skip") == []


def test_a_prompt_shorter_than_a_block_has_no_full_block(conversation):
    trace, tokenizer = conversation
    text = " ".join(f"{SESSIONS[0]}-r0-w{index}" for index in range(5))
    short = TraceRequest(t_ms=0.0, n_input=5, session="session-delta", text=text)
    readings = simulate([short], tokenizer, capacity_blocks=8, arm="native")
    assert readings == [
        RequestReading(category="short", n_input=5, native_hit=0, shadow_hit=0, missing_runs=())
    ]


def test_an_unknown_arm_is_rejected(conversation):
    trace, tokenizer = conversation
    with pytest.raises(ValueError, match="unknown arm"):
        simulate(trace.requests, tokenizer, capacity_blocks=16, arm="shortcut")


def test_a_capacity_below_one_request_is_rejected(conversation):
    trace, tokenizer = conversation
    with pytest.raises(ValueError, match="below the minimum"):
        capacity_sizes(working_set_blocks=20, max_request_blocks=6, ratios=(0.25,))
    with pytest.raises(ValueError, match="below the minimum"):
        run_replay(trace, tokenizer, ratios=(0.1,))


def test_an_empty_trace_is_rejected(conversation):
    _, tokenizer = conversation
    with pytest.raises(ValueError, match="no requests"):
        run_replay(Trace(meta={}, requests=()), tokenizer)


def _tables(document: str) -> dict[str, list[list[str]]]:
    """Group the document's tables by their header line."""
    tables: dict[str, list[list[str]]] = {}
    header = ""
    for line in document.splitlines():
        if not line.startswith("|"):
            header = ""
            continue
        if set(line) <= set("|-: "):
            continue
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        if not header:
            header = " ".join(cells)
            tables[header] = []
        else:
            tables[header].append(cells)
    return tables


def test_the_documents_hold_aggregates_only(conversation):
    trace, tokenizer = conversation
    result = run_replay(trace, tokenizer)
    document = render_document(result)
    payload = json.loads(json.dumps(_payload(result)))

    assert list(payload["cache_models"]) == ["prefix_pool", "independent"]
    pool_capacities = payload["cache_models"]["prefix_pool"]["capacities"]
    assert [entry["capacity_blocks"] for entry in pool_capacities] == [9, 14, 17]

    for request in trace.requests:
        assert request.text not in document
        assert request.session not in document
    assert "word-tokenizer" not in document

    for model in ("prefix_pool", "independent"):
        for entry in payload["cache_models"][model]["capacities"]:
            assert set(entry) == {"ratio", "capacity_blocks", "native", "skip"}
            for arm in ARMS:
                assert set(entry[arm]) == {
                    "requests",
                    "input_tokens",
                    "native_hit_tokens",
                    "shadow_hit_tokens",
                    "wasted_tokens",
                    "wasted_share",
                    "native_recompute_tokens",
                    "skip_recompute_tokens",
                    "categories",
                    "missing_runs",
                }

    assert payload["cache_models"]["independent"]["parameters"]["seed"] == 0

    tables = _tables(document)
    capacities = 3
    assert len(tables["Quantity Value"]) == 7
    # The pool keeps one row per capacity and arm, because its arms are separate
    # simulations.
    assert len(tables[POOL_REUSE]) == capacities * len(ARMS)
    assert len(tables[POOL_CATEGORIES]) == capacities * len(ARMS) * len(CATEGORIES)
    assert len(tables[POOL_RUNS]) == capacities * len(ARMS) * 3
    # The independent cache reads one state per capacity, so each table holds one
    # row per capacity and no arm column.
    assert len(tables[INDEPENDENT_REUSE]) == capacities
    assert len(tables[INDEPENDENT_CATEGORIES]) == capacities * len(CATEGORIES)
    assert len(tables[INDEPENDENT_RUNS]) == capacities * 3

    shared = payload["cache_models"]["independent"]["capacities"]
    assert [row[0] for row in tables[INDEPENDENT_REUSE]] == [
        str(entry["capacity_blocks"]) for entry in shared
    ]
    native_column = [row[2] for row in tables[INDEPENDENT_REUSE]]
    skip_column = [row[3] for row in tables[INDEPENDENT_REUSE]]
    assert native_column == [
        str(entry["native"]["native_hit_tokens"]) for entry in shared
    ]
    # The skip reading is the resident total of that state, not the native hit.
    assert skip_column == [
        str(entry["skip"]["shadow_hit_tokens"]) for entry in shared
    ]
    assert all(
        int(skip) >= int(native) for native, skip in zip(native_column, skip_column)
    )
    # A capacity whose cache keeps a block behind a gap reads two different numbers.
    assert any(
        int(skip) > int(native) for native, skip in zip(native_column, skip_column)
    )


def test_the_document_states_how_the_two_arms_relate(conversation):
    trace, tokenizer = conversation
    document = render_document(run_replay(trace, tokenizer))
    assert "measurement simulation that reuses every resident block" in document
    assert "The cache state a finishing request leaves behind" in document
    assert "cache-state evolution of each arm is simulated separately" in document


def test_an_independent_cache_that_never_evicts_keeps_every_block(repeated):
    trace, tokenizer = repeated
    whole = ("full", PROMPT_BLOCKS * WORDS_PER_BLOCK, PROMPT_BLOCKS * WORDS_PER_BLOCK)
    for seed in (0, 1, 7):
        roomy = _independent(trace, tokenizer, 2 * PROMPT_BLOCKS, seed=seed)
        # Nothing is evicted at this capacity, so the seed cannot matter and every
        # repeat of a prompt finds all of its blocks.
        readings = [
            (reading.category, reading.native_hit, reading.shadow_hit)
            for reading in roomy
        ]
        assert readings == [("head", 0, 0), ("head", 0, 0)] + [whole] * 6


def test_an_independent_cache_small_enough_to_evict_leaves_a_middle_hole(repeated):
    trace, tokenizer = repeated
    readings = _independent(trace, tokenizer, PROMPT_BLOCKS)

    assert [reading.category for reading in readings] == [
        "head", "head", "middle", "tail", "middle", "head", "head", "head",
    ]
    assert [reading.native_hit for reading in readings] == [0, 0, 16, 32, 16, 0, 0, 0]
    assert [reading.shadow_hit for reading in readings] == [0, 0, 64, 32, 64, 48, 64, 64]


def test_the_independent_model_reads_one_state_for_both_arms(repeated):
    trace, tokenizer = repeated
    native = _readings(
        trace, tokenizer, PROMPT_BLOCKS, "native", cache_model="independent"
    )
    skip = _readings(
        trace, tokenizer, PROMPT_BLOCKS, "skip", cache_model="independent"
    )
    # Both arms insert the same blocks, so the lookup and its upper bound are read
    # off one cache state and the arm label changes nothing.
    assert native == skip
    assert all(reading.native_hit <= reading.shadow_hit for reading in native)


def test_the_independent_model_repeats_itself_for_a_seed(repeated):
    trace, tokenizer = repeated
    first = _independent(trace, tokenizer, PROMPT_BLOCKS, seed=3)
    second = _independent(trace, tokenizer, PROMPT_BLOCKS, seed=3)
    assert first == second

    other = _independent(trace, tokenizer, PROMPT_BLOCKS, seed=4)
    assert other != first
    for reading in other:
        assert reading.category in CATEGORIES
        assert reading.native_hit % 16 == 0
        assert reading.shadow_hit % 16 == 0
        assert reading.native_hit <= reading.shadow_hit


def test_the_independent_summary_adds_the_readings_up(repeated):
    trace, tokenizer = repeated
    summary = summarize(_independent(trace, tokenizer, PROMPT_BLOCKS))

    assert summary["requests"] == 8
    assert summary["input_tokens"] == 8 * PROMPT_BLOCKS * WORDS_PER_BLOCK
    assert summary["native_hit_tokens"] == 64
    assert summary["shadow_hit_tokens"] == 336
    assert summary["wasted_tokens"] == 272
    assert summary["wasted_share"] == pytest.approx(272 / 336)
    assert summary["native_recompute_tokens"] == 1216
    assert summary["skip_recompute_tokens"] == 944
    assert {
        category: summary["categories"][category]["requests"]
        for category in CATEGORIES
    } == {"full": 0, "head": 5, "middle": 2, "tail": 1, "short": 0}
    assert {
        category: summary["categories"][category]["wasted_tokens"]
        for category in CATEGORIES
    } == {"full": 0, "head": 176, "middle": 96, "tail": 0, "short": 0}
    assert sum(cell["blocks"] for cell in summary["missing_runs"].values()) == 59


def test_an_empty_trace_replays_to_nothing_under_either_model():
    empty = WordTokenizer([])
    for cache_model in ("prefix_pool", "independent"):
        assert (
            simulate(
                [], empty, capacity_blocks=4, arm="native", cache_model=cache_model
            )
            == []
        )


def test_an_unknown_cache_model_is_rejected(conversation):
    trace, tokenizer = conversation
    with pytest.raises(ValueError, match="unknown cache model"):
        simulate(
            trace.requests,
            tokenizer,
            capacity_blocks=16,
            arm="native",
            cache_model="lru",
        )


def test_the_document_labels_the_two_cache_models(conversation):
    trace, tokenizer = conversation
    result = run_replay(trace, tokenizer)
    document = render_document(result)

    assert [model.cache_model for model in result.models] == [
        "prefix_pool",
        "independent",
    ]
    assert document.index("## Prefix-preserving pool") < document.index(
        "## Independent block cache"
    )
    assert document.count("| Capacity blocks | Ratio | Arm |") == 1
    assert document.count("| Capacity blocks | Ratio | Native hit tokens |") == 1
    assert "not evidence that the workload costs nothing" in document
    assert "not a description of the replacement policy" in document
    assert "Every reading below uses seed 0" in document
    assert "The `skip hit` column reports every resident block of that state" in (
        document
    )
    assert "A capacity is one row with two hit readings on that one state" in document
    assert "the difference between the two hit columns" in document

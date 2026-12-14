# Cache lookup stops at the first missing block

## Motivation

### Problem

A prefix cache stores KV per block. A block hash is computed from the parent hash and the tokens inside the block, and the lookup walks from block 0 until it meets a missing block. The comment on `find_longest_cache_hit` (`vllm/v1/core/kv_cache_utils.py`) states the rule: `longest run of cached full blocks from the start. A missing block implies every later block misses too (chained hashes).`

```mermaid
flowchart LR
    subgraph A["original: stops at the first missing block, 16 tokens hit"]
        direction LR
        a0["block 0<br/>hit"] --> a1["block 1<br/>missing"]
        a1 -.->|lookup stops| a2["block 2<br/>hit"] --> a3["block 3<br/>hit"] --> a4["blocks 4–99<br/>resident, never read"]
    end
    subgraph B["skips the hole: 1584 tokens hit"]
        direction LR
        b0["block 0<br/>hit"] --> b1["block 1<br/>computed locally"] --> b2["block 2<br/>hit"] --> b3["block 3<br/>hit"] --> b4["blocks 4–99<br/>hit"]
    end
```

Block 2 keeps a valid hash while block 1 is missing, and it can still be registered in the index, but the lookup stops at the first miss. The original lookup recomputes 1584 tokens; a lookup that skips the hole computes block 1 and then reads blocks 2 to 99, leaving 16 tokens recomputed.

External caches, tiered caches, and CPU offload evict blocks as independent objects, eviction order has nothing to do with request order, and holes stay behind. Multi-turn conversations take this shape: the head is reused every turn and stays hot, the middle turns are left alone and evicted first, the tail was just written and is still hot, so the next turn finds head and tail with nothing in between. Requests arrive in order in a pure HBM deployment and LRU can only shorten the prefix, so the HBM block pool produces no such hole on this trace and the problem never showed up there.

Three upstream threads are related. [#69082](https://github.com/vllm-project/vllm/issues/69082) covers partial blocks at the tail and keeps the stop at the first miss, [#64401](https://github.com/vllm-project/vllm/issues/64401) changes reuse granularity in the allocator, and [#60814](https://github.com/vllm-project/vllm/pull/60814) reuses hits behind a gap inside the local block pool by pinning the later blocks and grafting them, in the core lookup and scheduler. None of them touches the connector's contiguous-prefix contract, and blocks held in an external tier are not in the block pool, so the `#60814` lookup never sees them. This proposal covers that layer.

### Numbers

Constructed scenario, block size 16, a prefix of 100 blocks with block 1 missing and the other 99 resident:

| Lookup | Tokens hit | Tokens recomputed |
| --- | ---: | ---: |
| original, stops at the first missing block | 16 | 1584 |
| 4-token granularity | 16 | 1584 |
| skips missing blocks | 1584 | 16 |

The fine-grained row stays at the original value because it extends only inside the first missing block after a contiguous run, and a fully missing block leaves no boundary to extend into, so it handles a partial block at the tail and cannot handle a hole in the middle.

The real workload is 200 sessions and 950 requests from LMSYS-Chat-1M, 587924 prompt tokens, replayed into a capacity-limited cache:

![](prefix-gap-replay-en.svg)

Grey is the original lookup and green skips missing blocks; as capacity drops from 0.9 to 0.5 of the working set, the original hit share falls from 68.5% to 28.1% and the skipping lookup stays between 75.8% and 80.6%. At 0.9 of the working set, 15.08% of prompt tokens are recomputed while their blocks remain in the cache; at 0.5 the share is 62.85%.

Waste is classified by whether resident blocks remain behind the first missing block. All of it falls on holes in the middle, and requests truncated only at the tail have nothing to lose and contribute zero. On this trace at all three capacities, waste is zero for the native vLLM block pool. Chained hashing requires every preceding block to be registered and LRU only shortens the prefix, so no hole formed.

## Proposed Change

### Change

Interface: the return value of `get_num_new_matched_tokens` changes from "the longest contiguous prefix from position 0" to "the token count of all reachable blocks", and the documentation drops the contiguous-prefix requirement. It is defined in `vllm/distributed/kv_transfer/kv_connector/v1/base.py`; the value stays an integer, and the connector supplies segment boundaries.

Scheduler: `num_computed_tokens` advances by segment, a hit segment jumps to its end, a missing segment is computed locally, and scheduling continues with the next segment on the path in `vllm/v1/core/sched/scheduler.py`. With the interface change alone the engine counts missing segments as computed, their KV is empty, and the result is wrong. When the connector supplies no segments, the version check fails, or a query fails, the engine falls back to contiguous-prefix semantics, which is what it does today.

Resident segments are fetched one by one, each fetch pays transfer and index overhead, and the gain is counted in tokens. Existing connectors stay valid: one contiguous run is the degenerate case of a segment list, so returning the current prefix count keeps working unchanged.

### Measurement

The numbers below come from scripts I wrote. The repository is [prefix-gap-probe](https://github.com/TheWor1d877/prefix-gap-probe), with the parameters, raw readings, and full tables. vLLM 0.34.0 on CPU; the constructed scenario places the block pool in the state where block 1 is missing, and the replay uses two cache models, the real block pool and a fixed-capacity block set that evicts a uniformly random block when full.

Hits from skipping a hole are measured with a verification harness. It replaces a few scheduler functions in memory at import time and leaves files on disk untouched, checks `vllm.__version__` at startup and refuses to start on a mismatch, and reads only the block bitmap, falling back to contiguous semantics when the bitmap is absent. It bounds the gain; it is not an implementation of this proposal.

Limitations: uniform random eviction is a stand-in for a real eviction policy and absolute values move with the policy; only cache-reachable tokens are counted and latency against a real external tier is not measured; per-segment transfer overhead is not folded into the gain.

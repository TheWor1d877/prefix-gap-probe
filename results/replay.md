# Capacity-limited prefix-cache replay

950 requests from 200 conversations are replayed against a cache of a fixed size. Each round of a conversation resends the conversation so far, so round k's prompt is a literal prefix of round k+1's prompt and the shared part is text the dataset itself repeats. The trace is built from a public conversation log and stays outside this repository.

Every request is tokenized with the same tokenizer used to build the trace and replayed at block size 16 and hash unit 16, at capacities of 0.5, 0.75, 0.9 times the working set. The working set counts the distinct full-block hashes the trace produces, so a ratio describes a cache smaller than the trace rather than a fixed machine size. Both arms start from an empty cache at the same capacity and run to the end of the trace.

Two cache models replay the same requests at the same capacities. The first is a real vLLM block pool. The second is a fixed-capacity block cache that evicts uniformly at random, standing in for a KV layer whose eviction is not prefix-preserving. They share the trace, the tokenizer, the capacities, the categories, and the summary.

## Cache composition

| Quantity | Value |
| --- | ---: |
| Requests | 950 |
| Conversations | 200 |
| Input tokens | 587924 |
| Working set blocks | 6573 |
| Largest request blocks | 335 |
| Block size | 16 |
| Hash unit | 16 |

Each capacity is `ceil(working set * ratio)` blocks. The pool holds one slot beyond that number for the null block; the independent cache holds exactly the capacity.

## Prefix-preserving pool

The pool stores one chained hash per full block, and a block's hash covers every token before it, so a block is only found when every earlier block is registered as well. A finishing request releases its blocks in reverse order and the free queue hands the oldest free block to the next allocation, so eviction removes the end of a prompt: the resident blocks of a prompt form a prefix of that prompt, and the walk that stops at the first missing block stops where the residency stops.

Middle gaps and shadow waste are therefore structurally absent under this model. That is the control result, not evidence that the workload costs nothing: it says the block pool used here preserves prefixes, so the pool itself cannot put a resident block behind a missing one. A cache whose eviction ignores the shape of a prompt can drop a block in the middle and keep the blocks behind it, which the next section measures.

| Capacity blocks | Ratio | Arm | Native hit tokens | Shadow hit tokens | Wasted tokens | Wasted share | Native recompute | Skip recompute |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3287 | 0.5 | `native` | 475664 | 475664 | 0 | 0.00% | 112260 | 112260 |
| 3287 | 0.5 | `skip` | 475664 | 475664 | 0 | 0.00% | 112260 | 112260 |
| 4930 | 0.75 | `native` | 475664 | 475664 | 0 | 0.00% | 112260 | 112260 |
| 4930 | 0.75 | `skip` | 475664 | 475664 | 0 | 0.00% | 112260 | 112260 |
| 5916 | 0.9 | `native` | 475664 | 475664 | 0 | 0.00% | 112260 | 112260 |
| 5916 | 0.9 | `skip` | 475664 | 475664 | 0 | 0.00% | 112260 | 112260 |

The wasted column carries no tokens in any row, and no request falls in the `middle` category: what the pool keeps is always the front of a prompt, so the walk and the residency stop at the same block.

### Request categories

| Capacity blocks | Arm | Category | Requests | Wasted tokens |
| ---: | --- | --- | ---: | ---: |
| 3287 | `native` | `full` | 78 | 0 |
| 3287 | `native` | `head` | 184 | 0 |
| 3287 | `native` | `middle` | 0 | 0 |
| 3287 | `native` | `tail` | 626 | 0 |
| 3287 | `native` | `short` | 62 | 0 |
| 3287 | `skip` | `full` | 78 | 0 |
| 3287 | `skip` | `head` | 184 | 0 |
| 3287 | `skip` | `middle` | 0 | 0 |
| 3287 | `skip` | `tail` | 626 | 0 |
| 3287 | `skip` | `short` | 62 | 0 |
| 4930 | `native` | `full` | 78 | 0 |
| 4930 | `native` | `head` | 184 | 0 |
| 4930 | `native` | `middle` | 0 | 0 |
| 4930 | `native` | `tail` | 626 | 0 |
| 4930 | `native` | `short` | 62 | 0 |
| 4930 | `skip` | `full` | 78 | 0 |
| 4930 | `skip` | `head` | 184 | 0 |
| 4930 | `skip` | `middle` | 0 | 0 |
| 4930 | `skip` | `tail` | 626 | 0 |
| 4930 | `skip` | `short` | 62 | 0 |
| 5916 | `native` | `full` | 78 | 0 |
| 5916 | `native` | `head` | 184 | 0 |
| 5916 | `native` | `middle` | 0 | 0 |
| 5916 | `native` | `tail` | 626 | 0 |
| 5916 | `native` | `short` | 62 | 0 |
| 5916 | `skip` | `full` | 78 | 0 |
| 5916 | `skip` | `head` | 184 | 0 |
| 5916 | `skip` | `middle` | 0 | 0 |
| 5916 | `skip` | `tail` | 626 | 0 |
| 5916 | `skip` | `short` | 62 | 0 |

### Missing runs

| Capacity blocks | Arm | Missing run length | Runs | Blocks |
| ---: | --- | --- | ---: | ---: |
| 3287 | `native` | 1 | 239 | 239 |
| 3287 | `native` | 2-4 | 194 | 508 |
| 3287 | `native` | 5+ | 377 | 5826 |
| 3287 | `skip` | 1 | 239 | 239 |
| 3287 | `skip` | 2-4 | 194 | 508 |
| 3287 | `skip` | 5+ | 377 | 5826 |
| 4930 | `native` | 1 | 239 | 239 |
| 4930 | `native` | 2-4 | 194 | 508 |
| 4930 | `native` | 5+ | 377 | 5826 |
| 4930 | `skip` | 1 | 239 | 239 |
| 4930 | `skip` | 2-4 | 194 | 508 |
| 4930 | `skip` | 5+ | 377 | 5826 |
| 5916 | `native` | 1 | 239 | 239 |
| 5916 | `native` | 2-4 | 194 | 508 |
| 5916 | `native` | 5+ | 377 | 5826 |
| 5916 | `skip` | 1 | 239 | 239 |
| 5916 | `skip` | 2-4 | 194 | 508 |
| 5916 | `skip` | 5+ | 377 | 5826 |

## Independent block cache

The second model holds the same chained full-block hashes at a fixed number of slots. Before each request it reads which of the request's full blocks are present: `native hit` is the longest run of resident blocks from the start of the prompt, and `skip hit` is the total resident full-block tokens. After the request it inserts every full-block hash of that request and drops a uniformly chosen resident block until the set fits again. A block behind a gap can therefore outlive the request that left the gap, and the walk then stops before tokens the cache still holds.

Insertion is identical in both arms, so there is one cache state per capacity and one row per capacity. The `skip hit` column reports every resident block of that state, which makes it the lookup upper bound at that capacity, and the difference between the two hit columns is exactly the part of a prompt the cache holds behind a missing block.

Eviction draws a slot without regard to a block's position in a prompt, to when it was last read, or to what it prefixes: nothing is touched, protected, or refreshed. This is a neutral stand-in for an external KV layer that evicts blocks independently, not a description of the replacement policy of any particular product. Every reading below uses seed 0.

| Capacity blocks | Ratio | Native hit tokens | Skip hit tokens | Wasted tokens | Wasted share | Native recompute | Skip recompute |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3287 | 0.5 | 165488 | 445456 | 279968 | 62.85% | 422436 | 142468 |
| 4930 | 0.75 | 284064 | 467072 | 183008 | 39.18% | 303860 | 120852 |
| 5916 | 0.9 | 402592 | 474080 | 71488 | 15.08% | 185332 | 113844 |

A capacity is one row with two hit readings on that one state: `native hit tokens` is what the walk reaches, and `skip hit tokens` is what a lookup that reused every resident block would reach. `wasted tokens` is the difference between them, and `skip recompute` is what remains once that upper bound is served.

### Position distribution

Each request is named by where its first missing full block sits: `full` when none is missing, `head` when the prompt starts with one, `middle` when the walk stops at a hole and blocks behind that hole stay resident, `tail` when only the end of the prompt is missing, and `short` when the prompt has no full block at all.

| Capacity blocks | Category | Requests | Wasted tokens |
| ---: | --- | ---: | ---: |
| 3287 | `full` | 40 | 0 |
| 3287 | `head` | 220 | 23456 |
| 3287 | `middle` | 324 | 256512 |
| 3287 | `tail` | 304 | 0 |
| 3287 | `short` | 62 | 0 |
| 4930 | `full` | 59 | 0 |
| 4930 | `head` | 194 | 8720 |
| 4930 | `middle` | 154 | 174288 |
| 4930 | `tail` | 481 | 0 |
| 4930 | `short` | 62 | 0 |
| 5916 | `full` | 71 | 0 |
| 5916 | `head` | 184 | 0 |
| 5916 | `middle` | 48 | 71488 |
| 5916 | `tail` | 585 | 0 |
| 5916 | `short` | 62 | 0 |

### Missing runs

| Capacity blocks | Missing run length | Runs | Blocks |
| ---: | --- | ---: | ---: |
| 3287 | 1 | 1685 | 1685 |
| 3287 | 2-4 | 378 | 912 |
| 3287 | 5+ | 380 | 5864 |
| 4930 | 1 | 729 | 729 |
| 4930 | 2-4 | 213 | 547 |
| 4930 | 5+ | 378 | 5834 |
| 5916 | 1 | 335 | 335 |
| 5916 | 2-4 | 195 | 510 |
| 5916 | 5+ | 377 | 5827 |

## Metrics

- `native hit`: prompt tokens the scheduler-style walk reports as cached. The walk returns the blocks before the first missing one. In the independent cache this is the longest run of resident blocks from the start of the prompt.
- `skip hit`: prompt tokens the cache holds for the same request, counting every resident full block. The pool table labels this column `shadow hit`. The independent cache stores whole blocks only, so no partial block is counted there.
- `wasted`: `skip hit - native hit`, the tokens the cache holds that the walk does not return.
- `wasted share`: `wasted / skip hit`.
- `native recompute`: `input tokens - native hit`.
- `skip recompute`: `input tokens - skip hit`.
- `category`: `short` when the prompt has no full block, `full` when every full block is resident, `head` when block 0 is missing, `middle` when a missing block has resident blocks behind it, and `tail` when every missing block sits behind the last resident one.
- `missing run`: a run of consecutive missing full blocks, counted in the buckets 1, 2-4, and 5 or more.

## Arms

- `native`: the baseline. The arm touches the contiguous hit, allocates the blocks the walk did not return, registers every full block behind the hit in one call, and releases the request's blocks in reverse order. The cache state a finishing request leaves behind is the state this arm produces, so each native row is read against the state a scheduler builds.
- `skip`: a measurement simulation that reuses every resident block at its own index, allocates only the blocks the cache does not hold, and registers each missing block on its own. It answers how much of a prompt a cache could serve if a missing block did not stop reuse. It is not a serving configuration.

In the pool model the cache-state evolution of each arm is simulated separately: each arm owns its pool, so an allocation, a registration, or an eviction in one arm never reaches the other. Comparing a skip row with a native row of the same capacity therefore compares two cache states, not one state read twice. In the independent model both arms insert the same blocks, so that model reports one row per capacity: `native hit` is the lookup bound and `skip hit` the resident total of that one state.

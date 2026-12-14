# Constructed prefix-gap measurements

Three fixtures build a 100-block warm-up prefix in a real vLLM block pool of block size 16 and then replay a request against it. Prompt token ids are `0..N-1` in every fixture, so each block hashes over distinct content. The `native` arm reads the pool the way a serving engine does, the `fine` arm invokes the same lookup with a four-token hash unit and a four-token alignment, and the `skip` arm scans the fine pool without stopping at the first miss.

| Fixture | Replay tokens | Native hit | Native recompute | Fine hit | Fine recompute | Skip hit | Skip recompute | Shadow tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tail` | 1607 | 1600 | 7 | 1604 | 3 | 1604 | 3 | 4 |
| `gap` | 1600 | 16 | 1584 | 16 | 1584 | 1584 | 16 | 1568 |
| `gap_tail` | 1607 | 16 | 1591 | 16 | 1591 | 1588 | 19 | 1572 |

## Fixtures

| Fixture | Warm-up tokens | Hole blocks | Cached partial | Replay tokens |
| --- | ---: | --- | --- | ---: |
| `tail` | 1604 | none | 4 tokens at offset 1600 | 1607 |
| `gap` | 1600 | 1 | none | 1600 |
| `gap_tail` | 1604 | 1 | 4 tokens at offset 1600 | 1607 |

The warm-up request allocates `ceil(warm-up tokens / 16)` blocks, registers the full-block runs `[0, hole)` and `[hole + 1, 100)` with `cache_full_blocks`, registers the partial tail on the fine pool, and then releases its blocks in reverse order. A replay request is one token longer than the cached prefix when the fixture carries a cached partial, because a request reserves at least one token for its own output and a lookup never reports that token as cached.

`gap` and `gap_tail` leave block 1 uncached, so the native lookup stops after block 0 and the other 98 full blocks of the prefix stay resident while contributing nothing to the hit.

## Metrics

- `hit`: prompt tokens the lookup reports as already cached and therefore not recomputed.
- `recompute`: `replay tokens - hit`.
- `shadow tokens`: `skip hit - native hit`, the tokens the pool holds but the native lookup cannot reach.

## Arms

- `native`: pool hash unit 16, lookup alignment 16. This is the configuration a serving engine builds for block size 16.
- `fine`: pool hash unit 4, lookup alignment 4. The pool and the lookup are constructed directly; an engine rejects a KV cache group whose prefix match unit differs from its block size, so this arm is not an engine configuration. It reports what the fine-grained probe reaches when the cache is indexed at four tokens.
- `skip`: the same fine pool, scanned without stopping at the first miss. This is an offline reuse upper bound, not a re-simulation of cache state: it counts every resident full block plus a cached four-token partial tail, whether or not a prefix walk can reach them.

The fine arm equals the native arm for `gap` and `gap_tail` because the missing block is block 1 (block indices start at zero), so the contiguous hit is block 0 alone; the fine-grained probe only looks inside that missing block; the cached tail partial lies behind the hole and cannot be reached.

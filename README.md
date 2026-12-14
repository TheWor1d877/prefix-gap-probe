# prefix-gap-probe

English | [中文](README.zh-CN.md)

Measure how much of a cached prefix a serving stack leaves unused when the cache is missing a block in the middle.

## What this measures

Prefix caches store KV in blocks. A request walks the contiguous prefix from block 0 and stops at the first missing block. If the cache holds blocks behind that hole, the walk cannot reach them and the server recomputes them. A constructed scenario places the cache in exactly that state. Whether a real workload produces it depends on how the cache evicts.

The repository holds three measurements:

- Constructed prefixes, comparing an original lookup, a 4-token fine-grained lookup, and a scan that skips missing blocks, by matched tokens. Runs on CPU.
- A public multi-turn trace replayed into a capacity-limited cache, counting contiguous hits, resident hits, the wasted share, and where the misses sit. Runs on CPU.
- The same trace replayed against an OpenAI-compatible server, measuring time to first token and cached tokens. Needs a GPU server.

The repository does not contain the verification piece, the dataset, or per-request raw readings. The verification piece is a scheduler change and lives elsewhere; this repository holds only the measurement code needed to reproduce the phenomenon on its own.

## Environment

Python 3.12, vLLM 0.34.0. The constructed scenario and the trace replay run on CPU; end to end needs a GPU.

```bash
python -m pip install -e ".[vllm,transformers,requests,modelscope,test]"
```

If vLLM 0.34.0 is already installed, `.[transformers,requests,modelscope,test]` is enough. vLLM's internal APIs move between releases, and a mismatched version makes the measurement code fail outright.

## Fetching data and building the trace

```bash
python tools/fetch_lmsys.py
python -m prefix_gap.trace --model Qwen/Qwen3-4B --out traces/trace.jsonl
```

`fetch_lmsys.py` pulls the public LMSYS-Chat-1M from ModelScope into `~/.cache/prefix-gap-probe/lmsys-chat-1m/`. The data stays out of the repository and is subject to its own terms.

`trace.py` treats one conversation as one session, sends one request per turn, and uses the whole conversation up to that turn as the prompt. `n_input` is measured with the same tokenizer and `add_special_tokens=False`. Requests interleave by turn: every session's first turn first, then every second turn. The data has no timestamps, so `t_ms` is a fixed step rather than a real arrival time.

The committed results use these arguments:

```bash
python -m prefix_gap.trace \
  --model Qwen/Qwen3-4B \
  --scan-lines 3000 \
  --sessions 200 \
  --max-prompt-tokens 8192 \
  --step-ms 1000 \
  --seed 42 \
  --out traces/trace.jsonl
```

That yields 200 sessions, 950 requests, and 587924 input tokens. `--scan-lines` limits how many cached lines are sampled from; `--sessions` is how many conversations get picked. Other arguments produce a different trace, and results are not comparable across them. The trace carries the dataset text, so `.gitignore` excludes `traces/`.

The results come from the Qwen3-4B tokenizer. A different tokenizer changes `n_input`, and replay numbers stop being comparable. Offline, point `--model` and the end-to-end `--tokenizer` at a local tokenizer directory.

## Constructed prefixes

```bash
python -m prefix_gap.constructed --out results
```

Block size 16, prefix 100 blocks. Three fixtures:

- `tail`: warms 1604 tokens, caches 100 full blocks plus a trailing 4-token partial block, and replays 1607 tokens. Only the end is under a block.
- `gap`: warms 1600 tokens, caches 99 of the 100 blocks, leaving block 1 (counting from 0) out, and replays 1600 tokens. One block missing in the middle.
- `gap_tail`: warms 1604 tokens, caches the same blocks as `gap` plus a trailing 4-token partial block, and replays 1607 tokens. A hole in the middle and an under-filled block at the end.

Results:

| fixture | original hit | fine-grained hit | skip-miss hit | original recompute | fine-grained recompute | skip-miss recompute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tail` | 1600 | 1604 | 1604 | 7 | 3 | 3 |
| `gap` | 16 | 16 | 1584 | 1584 | 1584 | 16 |
| `gap_tail` | 16 | 16 | 1588 | 1591 | 1591 | 19 |

The full table, the fixtures, and the metric definitions are in [results/constructed.md](results/constructed.md).

The missing block in `gap` and `gap_tail` is block 1, so the original lookup matches block 0 only and the other 98 resident blocks go unused. The fine-grained hit equalling the original on those two rows is not a broken run. The fine-grained lookup only refines inside the first missing block after a contiguous hit. Block 1 is missing as a whole, so there is no boundary inside it to refine, and the trailing 4 tokens sit behind the hole and stay out of reach. The skip-miss scan is what recovers them.

The fine-grained arm calls upstream's `find_longest_cache_hit` directly, with a pool whose hash unit is 4 and alignment 4. A single-KV-group engine requires the hash unit to equal the block size, so this is not a usable engine flag, and the table must not present it as one.

## Trace replay

```bash
python -m prefix_gap.replay \
  --trace traces/trace.jsonl \
  --model Qwen/Qwen3-4B \
  --out results
```

The replay sends the trace in order with block size 16 and hash unit 16. Capacity is set to 0.5, 0.75, and 0.9 of the working set. The working set is the number of distinct full-block hashes the trace touches, so capacity is relative, not a block count from any particular GPU.

Two cache models:

- `prefix_pool`: the real vLLM block pool, evicting through vLLM's release order and free queue. This is the control.
- `independent`: a fixed set of blocks that, when full, evicts one block chosen uniformly at random. This stands in for an external KV tier.

Results:

| capacity vs working set | original hit | skip hit | wasted share | requests with a middle hole |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 165488 | 445456 | 62.85% | 324 |
| 0.75 | 284064 | 467072 | 39.18% | 154 |
| 0.9 | 402592 | 474080 | 15.08% | 48 |

`prefix_pool` reports no middle hole and no waste at any capacity. The reason is the chained hash: a block is only found once every block before it has been registered. Requests arrive in order, and LRU eviction can only shorten the prefix, never leave a hole with resident blocks behind it. The zero is a control result, not a claim that this workload costs nothing. It shows that an ordinary HBM block pool does not produce the hole by itself.

`independent` evicts blocks as separate objects, so a hole can stay in the middle while the blocks behind it remain resident. Uniform random eviction is a neutral assumption: it favours neither head, middle, nor tail, and it does not model any particular product. A real external tier evicts differently, and the absolute share would move; what this column answers is how much the original lookup loses once a hole sits in the middle. A request counts as having a middle hole when the first missing block still has resident blocks behind it. A request whose only miss is a truncated end does not count, because the original lookup loses nothing usable there.

At 0.9 of the working set the wasted share is 15.08%. Whether that is enough to justify a proposal is for the RFC to argue; the repository sets no threshold. The full table, the position distribution, and the run-length distribution are in [results/replay.md](results/replay.md).

## End to end

End to end needs an OpenAI-compatible server. Start the native arm like this:

```bash
vllm serve Qwen/Qwen3-4B \
  --served-model-name qwen3-4b \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --block-size 16 \
  --max-model-len 8192 \
  --port 8000
```

Then run the preflight:

```bash
python -m prefix_gap.e2e \
  --base-url http://127.0.0.1:8000 \
  --model qwen3-4b \
  --tokenizer Qwen/Qwen3-4B \
  --preflight
```

The preflight reads `/v1/models`, sends the same roughly 1600-token prompt twice, and requires the second response to report more than zero cached tokens; it also checks `prompt_tokens` against the local tokenizer. Prefix caching off, prompt token details off, a wrong model name, or a mismatched tokenizer each get an explicit message.

To check the trace without a network:

```bash
python -m prefix_gap.e2e \
  --trace traces/trace.jsonl \
  --tokenizer Qwen/Qwen3-4B \
  --dry-run
```

To replay the native arm:

```bash
python -m prefix_gap.e2e \
  --trace traces/trace.jsonl \
  --model qwen3-4b \
  --tokenizer Qwen/Qwen3-4B \
  --label native \
  --out results/native
```

Point the same command at a server that runs the verification piece, changing only `--label patched --out results/patched`. `--label` writes into the output and never selects a code path; the server decides which arm is active.

Aggregates land in `<out>/e2e.md` and `<out>/e2e.json`, and per-request lines in `runs/e2e-<label>.jsonl`, which stays out of version control. Compare the two arms on the cached-token share, prefill tokens, and the p50/p90 of TTFT.

Middle holes are measured offline. The native vLLM block pool evicts by truncating the prefix, so a request stream cannot hold a stable middle hole; the end-to-end layer measures the holes an external layer actually produces. Keep the two out of one table.

Current status: the native arm has run over the full trace on A100 40G (950 requests, 587924 prompt tokens) and reported 98.6% cached tokens, 7988 prefill tokens, and TTFT p50/p90 of 15.2 and 19.1 ms. The whole working set fits in 40G, so that server leaves no middle holes, and a patched arm on the same server would report the same numbers. The patched arm needs an external tier capped below the working set; that tier is not part of this repository, and no patched end-to-end numbers exist yet. The hole precondition is verified on its own: at a 100-segment tier capacity, a 100-block request produced a hit bitmap of ten hits, ten misses, then eighty hits.

A100 40G is enough for Qwen3-4B at 8192 context. `--max-model-len` must be at least the largest prompt in the trace plus one, so a request can emit a token; this trace's largest prompt is 5354 tokens, so 8192 fits. A larger model or a longer context requires raising `--max-model-len` while keeping the trace's largest prompt under it. The replay is serial, and TTFT includes queueing on the server; it is not a concurrency benchmark.

## Layout

```
prefix_gap/bitmap.py       block bitmap statistics
prefix_gap/pool.py         vLLM block pool and lookup wrapper
prefix_gap/constructed.py  constructed prefix measurement
prefix_gap/trace.py        conversations to trace
prefix_gap/replay.py       capacity-limited replay
prefix_gap/e2e.py          HTTP replay and preflight
tools/fetch_lmsys.py       dataset download
results/                   aggregate results
tests/                     tests
```

The README ships in English and Chinese; code, comments, tests, and result documents are English.

## Tests

```bash
python -m pytest -q
```

The real-tokenizer test is gated by `PREFIX_GAP_TOKENIZER`: skipped when unset, run when set:

```bash
PREFIX_GAP_TOKENIZER=Qwen/Qwen3-4B python -m pytest -q
```

## Limits

- The trace is a sample of 200 conversations, not the full dataset; another sample gives another number.
- The data has no timestamps and the request spacing is fixed. The replay is serial and contains no concurrency or batching.
- `independent` evicts uniformly at random. A real external tier's policy is unknown and the absolute share depends on it; the zero from `prefix_pool` is a structural property, not another reading of the same thing.
- The constructed fixtures use consecutive integer tokens with no real tokenizer, isolating the lookup behaviour.
- The offline replay counts cache-reachable tokens, not GPU time; time is measured only in the end-to-end layer.
- A skipped segment is fetched as its own segment, and each segment carries its own transfer and index cost. The repository counts tokens only and does not fold segment cost into the gain.

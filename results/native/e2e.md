# End-to-end replay readings

Replayed 950 requests from a trace against an OpenAI-compatible server at `http://127.0.0.1:8000` serving `qwen3-4b`. The label `native` names the run; the server decides which code path answers, so the label describes the output rather than the request handling.

| Metric | Value |
| --- | ---: |
| Requests | 950 |
| Sessions | 200 |
| Prompt tokens | 587924 |
| Cached tokens | 579936 |
| Cached share | 98.6% |
| Prefill tokens | 7988 |
| TTFT p50 (ms) | 15.2 |
| TTFT p90 (ms) | 19.1 |
| Label | native |
| Model | `qwen3-4b` |
| Base URL | `http://127.0.0.1:8000` |
| Measured at | 2026-12-14T11:59:13+00:00 |

## Metrics

- `prompt tokens`: `usage.prompt_tokens` summed over the responses.
- `cached tokens`: `usage.prompt_tokens_details.cached_tokens` summed over the responses. A cached token is one the server did not recompute.
- `cached share`: `cached tokens / prompt tokens`.
- `prefill tokens`: `prompt tokens - cached tokens`, the tokens the server computed before the first output token.
- `TTFT`: milliseconds from sending a request to the first streamed chunk that carries text. `p50` and `p90` interpolate between the closest measured values.

The client writes one row per request under `runs/`, which is not version controlled. This document holds totals only.

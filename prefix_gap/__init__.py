"""Measurement code for prefix-cache residency gaps.

`bitmap` works on plain bytes and imports nothing outside the standard library.
`pool` wraps the derived vLLM objects, and `constructed` builds fixtures on top
of it. Keeping the bitmap free of those dependencies lets the bookkeeping be
tested without a GPU runtime.
"""

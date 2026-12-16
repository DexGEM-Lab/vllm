# Experimental strictly-appending sessions

`--enable-session-state-reuse` enables `POST /v1/skydive/append`. It is off by
default. Keep the model's normal serving arguments; sessions support both
`--async-scheduling` and `--no-async-scheduling`, including MTP verification.

Each SSE request uses the normal streaming chat body plus `session_id` and
`append`. Open with `append: false`; continue with `append: true` and the complete
conversation, including accepted assistant output and the new user input. Close
with `DELETE /v1/skydive/sessions/{session_id}`. One writer per session is allowed.
The rendered token IDs must strictly extend the complete accepted prefix;
retained multimodal identity, offsets and embedding masks must also agree.
Edited history fails explicitly rather than silently starting a fresh request.

The scheduler retains physical cache ownership when a turn ends, while the
worker releases its bounded request row. Parked sessions expire after 300 seconds
or are evicted oldest-first above 16 parked entries. They do not consume active
runner slots, but their blocks remain charged to the cache. Usage reports newly
appended prompt tokens and the scheduler-observed `reused_session_tokens`
separately from ordinary APC hits; persistent requests do not read APC.
Preemption can require recomputation and resets the actual reuse counter to zero.

## MTP and async state boundary

- Retained pages contain speculative target states and the drafter's shifted
  prefix. Parking saves the device-local accepted-token selector and live Mamba
  block column; re-admission restores them at whichever worker row is assigned.
  It does not replay the full prefix to warm the drafter.
- GDN/convolution prefill reads a neutral state slot, not the speculative offset.
  Before a decode-to-prefill transition, fused state migration materializes the
  selected state at the neutral slot, including same-block transitions. Ordinary
  decode keeps its offset and does not perform this extra state copy.
- Terminal acceptance is clipped on the GPU at EOS, explicit stop IDs and the
  output/context budget **before** recurrent postprocessing. The terminal draft
  step materializes the accepted shifted prefix, then retires the row. Already
  queued later steps receive null block tables/PAD slots, publish no tokens, and
  cannot update retained recurrent selectors. CPU stale outputs drain normally;
  stream-ordered row removal precedes re-admission clearing retirement.
- Fence kernels run only for batches containing persistent rows. The feature
  does not force synchronous scheduling for other requests, or serialize every
  session decode step. Legacy streaming updates retain their old lifecycle.

## Supported configuration and limits

TP=PP=DP=1; no KV/encoder connectors, ReplaySSM, offload or repetition detection.
A **hybrid model with speculative decoding and session reuse requires prefix
caching**. Startup rejects this combination when prefix caching is disabled:
accepted-slot-to-neutral normalization relies on the aligned hybrid prefix-cache
state-copy context. No-prefix-cache support is a follow-up and needs a neutral
state path that does not borrow that context.

The HTTP adapter is SSE-only, single API-server process / engine lifetime, without
stop strings, beam search, tools, logprobs or echo. Disconnect and close abort the
session. Rollback/barge-in snapshots, automatic compaction, reconnect across
restart, distributed registries and concurrency-under-load qualification remain
follow-ups.

GPU qualification uses Qwen4-35B-A3B FP8 with nvfp4 KV and MTP-3 on one RTX PRO
5000. An uncached prefill forced to the same 128+13 execution split is the
bitwise top-5-logprob oracle; monolithic prefill is not, because execution
partition changes numerical results on this layout. Additional controls compare
row-released/retained MTP streams and exact accepted-slot state copies. These do
not establish bitwise equality for every multimodal or block-boundary case.

Measurements and raw-artifact locations are in the
[OmniDive T1 report](https://github.com/DexGEM-Lab/omnidive/blob/main/docs/reports/52-phase2-T1-PR1-persistent-session.md).

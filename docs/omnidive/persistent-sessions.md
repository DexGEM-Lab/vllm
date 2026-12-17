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

## Interrupt an append and roll back

On the CUDA Qwen4 hybrid configuration (prefix caching enabled, with or without
MTP), `POST /v1/skydive/session/{session_id}/rollback` discards the current
append and restores the latest completed turn. Send it on a separate HTTP
request while the append SSE stream is still open. A successful rollback returns
`{"status":"rolled_back"}` and ends the interrupted SSE with
`finish_reason: "rollback"` and `[DONE]`, without committed usage. Discard all
text from that SSE, including text received before the interrupt. Then append
against the complete history through the last completed turn, **without** the
interrupted user input or assistant output. No `<|im_end|>` is synthesized.

The scheduler serializes normal completion and rollback: if the append has
already completed, it is the new committed boundary and rollback returns
`{"status":"noop"}`. Repeating a rollback while parked is also a no-op and does
not refresh the idle lease. Unknown/expired sessions return `404`; interrupting
an initial turn with no completed boundary or an unsupported layout returns
`409`. A bare SSE disconnect still closes an active session; use the rollback
endpoint before disconnecting if the session must survive.

At worker-row retirement the checkpoint copies the acceptance-selected GDN
recurrent state and convolution window, PLE convolution and target/draft QSA
raw-key rings. The scheduler pins the per-group tables and records the token,
multimodal and computed frontiers. Target/draft attention and completed QSA
compressed keys before the frontier are not duplicated: append does not write
those rows. Private session pages are not published to APC. The last sampled
but unmaterialized token stays in the accepted history and is fed first on the
next append, as for a normal parked session.

Rollback stops scheduling new work, drains and ignores already submitted output
for that turn, restores the copied state and block tables, and frees discarded
suffix pages before admitting another append. It does not re-prefill old input.
The snapshot consumes about 63 MiB per Qwen4-35B session; the KV memory planner
reserves the bounded snapshot budget separately from the pinned cache pages.

## Supported configuration and limits

TP=PP=DP=1; no KV/encoder connectors, ReplaySSM, offload or repetition detection.
A **hybrid model with speculative decoding and session reuse requires prefix
caching**. Startup rejects this combination when prefix caching is disabled:
accepted-slot-to-neutral normalization relies on the aligned hybrid prefix-cache
state-copy context. No-prefix-cache support is a follow-up and needs a neutral
state path that does not borrow that context.

The HTTP adapter is SSE-only, single API-server process / engine lifetime, without
stop strings, beam search, tools, logprobs or echo. Disconnect and close abort the
session. Rollback-enabled sessions also reject structured output and require the
Qwen4 CUDA cache layouts with automatic KV sizing (no fixed block-count override).
Arbitrary rewind, automatic compaction, reconnect across restart, distributed
registries and concurrency-under-load qualification remain follow-ups.

GPU qualification uses Qwen4-35B-A3B FP8 with nvfp4 KV and MTP-3 on one RTX PRO
5000. An uncached prefill forced to the same 128+13 execution split is the
bitwise top-5-logprob oracle; monolithic prefill is not, because execution
partition changes numerical results on this layout. Additional controls compare
row-released/retained MTP streams and exact accepted-slot state copies. These do
not establish bitwise equality for every multimodal or block-boundary case.

Measurements and raw-artifact locations are in the
[OmniDive T1 report](https://github.com/DexGEM-Lab/omnidive/blob/main/docs/reports/52-phase2-T1-PR1-persistent-session.md).

## Debugging the append critical path

Set `VLLM_SESSION_PROFILE=/writable/path/trace` before starting the server. The
opt-in timeline writes `trace-<pid>.jsonl` for frontend rendering/tokenization,
multimodal processing, strict delta validation, scheduler admission/scheduling,
ViT, embedding merge, model execution and sampling/MTP. CUDA spans use events
polled on later calls, never a per-stage device synchronization. CPU endpoints
use host monotonic seconds; a loopback driver on the same machine can join them.
The final few GPU spans need another request to flush. Disable for production;
when unset the decorated functions are returned unchanged. Worker spans describe
whole batches: only attribute them to individual turns in single-request runs.
`execute` includes ViT and embedding merge; subtract nested GPU spans instead of
adding them twice. Prefill includes state normalization and launch/setup gaps,
not just GDN kernels. First-token sampling/drafting is distinct from a later
MTP verification step. This tracing does not enable the stock multimodal timing
option, whose encoder collector synchronizes around each operation.

## Replace an in-flight append with a new frame

`POST /v1/skydive/append` also accepts `"append": true, "preempt": true`.
Send the complete history through the last **completed** turn plus the new input,
omitting the abandoned input/output. The adapter sends PR3's scheduler interrupt
before rendering the new frame, waits for the bounded in-flight drain and exact
boundary restore, then admits the replacement through the same strict-append
path. It never waits for the old burst's token budget. No second block owner,
state snapshot mechanism, or per-step synchronization is introduced.
The old SSE terminates with `finish_reason: "rollback"`; discard its output.
The replacement SSE has `X-SkyDive-Preempt: rolled_back` (or `noop` if the old
turn had already committed). A completion race does not rewind a completed turn:
if the supplied history omits that newly committed boundary it is rejected by
the existing strict-prefix check. A rejected replacement does not undo a
successful rollback. Initial turns without a checkpoint return `409`.

This is a scheduling primitive, not a change detector. Calling it on every
camera frame can make action age worse: restoration and replacement prefill
must be paid before another action can execute. Gate on material changes in the
application; exact image-hash equality only detects exact duplicates, not
semantic immateriality. Event-to-action-completion timing must include the
rollback ACK, not restart its clock at replacement admission.

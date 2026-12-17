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

## Cover the resume delta with prefill CUDA graphs

The tested SM120 configuration defaults to a prefill graph grid ending at 128
tokens. A 220-visual-token frame produces about 242 newly scheduled tokens, so
its prefill misses that grid and dispatches `NONE`, even though its decode steps
use `FULL`. For this small-frame workload, add:

```sh
--compilation-config '{"prefill_cudagraph_capture_token_sizes":[256,512]}'
```

This captures resume deltas at 256 and initial prompts at 512. On the Round 1
30-append loop (three independent 11-turn sessions, 12 output tokens), dispatch
changed to `PIECEWISE`, merge/delta-prefill fell 61.9→40.5 ms p50, TTFT 99.1→66.0
ms and total 132.1→109.3 ms. An independent first graph run measured 68.4/112.7 ms
TTFT/total. ViT was only 8.5–9.0 ms: a separate perception stream cannot remove
more than that term. No new vision cache is needed for exact repeats: the existing
hash-keyed encoder LRU already skips their ViT. Any nonzero hash-changing edit,
even one pixel, still runs the dense encoder at the full grid cost.

The grid does not remove hybrid block-alignment boundaries: one 242-token append
split 106+136 at the 2176 frontier and must be timed as two prefills. Full 720p
frames exceed this recommended grid and were not benchmarked in Round 1. Wider
graphs consume startup time and memory; choose sizes from the observed token
delta, not camera dimensions alone.

For the debug waterfall, `sample_mtp` is a **worker cost**, not an additive TTFT
stage. Async output copy starts before the draft proposal and can deliver the
first token while the proposal tail is still running. Sum every prefill chunk,
then measure the critical sampling/output-ready wall interval; otherwise the
overlapping draft tail produces an impossible negative handoff residual.

State reuse does not make the HTTP adapter history-free. It still sends,
decodes/hashes, and natively renders the full history on every request. Across
the measured 2→11-image histories, frontend time grew 10.8→18.8 ms after the graph
change. A token-native delta adapter would address both that remaining history
term and the native-text round-trip limitation above.

## Token-native suffixes and accepted-frontier receipts

Open a normal chat session with `"token_native": true`. Its SSE chunks additionally
contain `choices[].token_ids`; completed-turn usage contains `session_frontier`
(an opaque64-character SHA-256 receipt) and `accepted_frontier_tokens`. Treat the
IDs, not the decoded text, as authoritative. The next append can send:

```json
{"session_id":"s1","append":true,"stream":true,"model":"qwen4-35b-a3b",
 "frontier":"<receipt from the last completed turn>",
 "delta_token_ids":[248046,198,248045,846,198],"max_tokens":12}
```

The delta contains only new native-tokenizer IDs, including the model's message
separators. For a new image, include only its media carrier in `messages` (user
`image_url` parts, without text); the text and message framing belong in the IDs.
Image placeholders in the submitted suffix are **pre-processor**, unexpanded
native IDs. Only new media are decoded and processed; the server expands those
placeholders and rebases their feature positions onto the retained frontier.
`usage.prompt_tokens` and `accepted_frontier_tokens` count the processed tokens,
so a22-ID suffix containing one image marker can add241 processed tokens.
Do not regenerate the historical text prefix merely to construct this suffix.

The scheduler hashes newly accepted token IDs and new multimodal identities into
a domain-separated boundary hash chain. Initial open hashes its initial prefix;
later commits touch only the delta. The API checks the receipt before rendering
or interruption, and the scheduler checks it again before mutation. Stale,
replayed, cross-session or expired receipts reject rather than silently opening
a new session. A stale receipt returns409 without closing an otherwise live
session. Model/LoRA/cache-salt identity, full context length and cumulative media
limits still apply. The hash is a boundary identity, not an authentication token
or a checksum of physical GPU memory.

This path skips chat template rendering, historical tokenization and historical
multimodal identity comparison. The ordinary full-history path remains available.
It also avoids the native-text/special-token round-trip limitation: the client can
continue after accepted special or whitespace tokens without reconstructing them
through text. Rollback retains the last completed receipt; abandoned suffixes
never advance it. `preempt:true` works with a native suffix under the same
completed-frontier rule, and a completion race still cannot rewind a committed
turn. Frontend/core validation is delta-sized; existing worker-row restoration
and hybrid alignment costs are not claimed to disappear.

## Preemption admission rule

Admit an interrupt only when the visual change is **material** and estimated
remaining decode is **greater than about55 ms**. Estimate actual remaining work
from recent accepted-token throughput and stop/EOS behavior, not the configured
maximum output budget. The measured controller-age law is:69.8 ms remaining saves
22.9 ms;34.7 ms remaining is break-even; interrupting an unchanged observation
adds73.4 ms versus ignoring it. Both policies must suppress obsolete commands at
execution. This is an application admission rule, not a claim that an image hash
can classify materiality.

## Boundary-aware private resume prefill (P6)

The Round1 aligned-split timings above describe the prior path. Retained
rollback-enabled sessions now run one query across a hybrid boundary when the
Mamba live table advances by at most one column. The existing fused pre-copy
places the accepted recurrence at the query-end page before prefill. Those pages
remain private/unhashed, so no intermediate canonical APC checkpoint is needed.
Opens, recomputation without retained state, public/shared requests and larger
multi-column advances keep the canonical splitter.

The602-token position sweep had~92 ms medians before a crossing and108–127 ms in
the crossing band; private coalescing keeps~92 ms medians at every position.
The bitwise prediction is not claimed: long-prefix aligned baseline repeats are
themselves non-bitwise. Exact captured mutable-state restoration, identical
greedy IDs and baseline-calibrated within-method variation gate the isolated
canary. See report52 Round2 for calibration bounds and per-layer determinism
follow-ups. Its live crossingp95 fell155→94 ms, but epoch opens and total-median
regression still prevent public cut-over under the fresh stock comparison.

### Terminal frontier delivery
The scheduler attaches the committed receipt to the terminal EngineCoreOutput;
OutputProcessor forwards it to the native HTTP session. No utility RPC is needed
on the ordinary completion path. Async worker retirement remains stream-ordered;
receipt delivery changes neither accepted token selection nor checkpoint ownership.
For same-build timing controls, `token_native_receipt: "rpc"` on session open
retains the former RPC delivery path; default is `"inline"`.

### Qwen4 retained QSA pages (experimental)

Set `retention_pages: 4` on session open; omit it for the original full-history
policy. It cannot be changed on append. For native appends, `usage.qsa_start_tokens`
reports the first absolute position of the retained tail (2,176-token pages on fk1).
At admission the core releases complete non-head QSA pages before `frontier − R`,
with `R = retention_pages × page_size`. The partially overlapping page and the
entire new turn stay visible; this is not a per-token exact sliding mask.
Target and draft main KV and compressed indexer keys share the new origin;
raw keys, PLE, GDN/conv, RoPE and the accepted-token receipt do not. Rollback
restores the last completed turn with its retained window. If memory pressure
requires recomputing an already trimmed session, the engine evicts it rather
than silently replaying full attention into the recurrent state. This bounds
retained QSA **device pages**, not token history, MM quotas or `max_model_len`.

Set `retention_head_pages: H` alongside `retention_pages: R` on open to
reserve a prefix as well as the sliding tail. With retention enabled, H defaults
to **one page**; set H to zero for tail-only. Omitting `retention_pages` still
keeps full history. Both counts are in manager pages. The union is contiguous
until the tail passes the head. Afterwards the visible columns are `[0,H)` and
`[qsa_start_tokens/page_size, frontier]`. The receipt reports `qsa_head_pages`
as the configured H; `qsa_start_tokens` is zero until the first gap opens.

### Repeatable NVIDIA QSA index selection

For repeatability tests use `--kernel-config '{"sparse_indexer_topk_backend":"qsa_stable"}'`.
The default is unchanged. QSA computes scores for compressed four-token groups.
On SM120 the default selector emits visible groups in logical order until
more than 512 are visible; after that its atomic slot allocation permits
multiple orderings of the same winners. Sparse attention reduces in traversal
order. Changing that order can change BF16 results despite identical input
scores, token IDs, and restored recurrent state.

The opt-in kernel breaks score ties by lower logical column and traverses the
winners in chronological order. It uses bounded per-row scratch and leaves
the attention, cache dtype, MTP and rollback paths unchanged. Repeatability
here means the same model, input, device, execution partition and batch; this
does not make differently partitioned prefills bitwise equivalent or promise
cross-device determinism. The selector can be slower at long contexts. Run
`VLLM_TEST_QWEN4_MODEL=/path/to/checkpoint pytest tests/v1/streaming_input/test_qwen4_qsa_repeat.py`
on a sufficiently large CUDA GPU for the n=2500 full-logit rollback regression.

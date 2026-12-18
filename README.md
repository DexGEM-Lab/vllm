# vLLM (DexGEM Lab OmniDive Fork)

This repository is the **DexGEM Lab fork of [vLLM](https://github.com/vllm-project/vllm)** (based on upstream commit `5807f69`) adding opt-in **persistent strictly-appending sessions** for full-duplex vision-language streaming in [OmniDive](https://github.com/DexGEM-Lab/OmniDive) ([project page](https://dex-gem.ai/omnidive/), [mirror](https://dex-gem.com/omnidive/)).

All fork behavior is **disabled by default**; without `--enable-session-state-reuse`, vLLM behaves identically to upstream.

- **Project page:** https://dex-gem.ai/omnidive/ (mirror: https://dex-gem.com/omnidive/)
- **Fork design & implementation guide:** [docs/omnidive/persistent-sessions.md](docs/omnidive/persistent-sessions.md)
- **OmniDive architecture & benchmarks:** [OmniDive](https://github.com/DexGEM-Lab/OmniDive) (`docs/DESIGN.md`, `docs/BENCHMARKS.md`)
- **Upstream vLLM documentation:** https://docs.vllm.ai/

## 1-Minute Mental Model

Standard OpenAI chat serving re-matches and re-prefills hybrid recurrent/sparse states across turns when an agent streams new frames at 2–10 Hz. With `--enable-session-state-reuse`:

1. **Scheduler-owned persistent frontier:** Each session keeps a private sequence frontier (KV blocks + hybrid GDN/PLE/QSA recurrent state) across strictly-appending turns via `POST /v1/skydive/append`, with scheduler-owned token-native frontier hash receipts.
2. **Async scheduling + MTP verification:** Persistent appends run under async scheduling and preserve Multi-Token Prediction (MTP) speculative draft verification.
3. **Committed boundary rollback:** On visual barge-in, the engine restores the committed GDN/PLE/QSA boundary and reclaims the interrupted suffix without re-prefilling the prefix.
4. **Opt-in QSA retention & deterministic sparse selection:** Page-aligned head-and-tail QSA retention keeps bounded parked footprints, and deterministic sparse winner ordering stabilizes long-prefix rollback logits.

## Quickstart

### Build / install from source

Requires Linux, CUDA 12+, and an NVIDIA GPU.

```bash
git clone https://github.com/DexGEM-Lab/vllm.git
cd vllm
pip install -e .
```

### Serve with persistent sessions enabled

Requires Linux, CUDA 12+, an NVIDIA GPU, and a local Qwen4 checkpoint.

```bash
vllm serve /path/to/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen4-35b-a3b \
  --enable-session-state-reuse \
  --host 127.0.0.1 --port 8000
```

### Run fork regression tests

Requires a vLLM Python test environment for CPU unit tests covering strict append, frontier receipts, rollback, lifecycle, and retention:

```bash
pytest -q \
  tests/v1/streaming_input/test_strict_append.py \
  tests/v1/streaming_input/test_session_frontier.py \
  tests/v1/streaming_input/test_persistent_lifecycle.py \
  tests/v1/streaming_input/test_persistent_rollback.py \
  tests/v1/streaming_input/test_session_retention.py
```

Requires Linux, CUDA 12+, an NVIDIA GPU, and a local Qwen4 checkpoint for the GPU determinism regression:

```bash
VLLM_TEST_QWEN4_MODEL=/path/to/checkpoint \
  pytest tests/v1/streaming_input/test_qwen4_qsa_repeat.py
```

## Model-Weight Licenses

This fork contains inference-engine code only and distributes no model weights. Qwen4 checkpoints remain governed by their upstream Qwen model license.

## Upstream Attribution & License

This fork preserves upstream **vLLM** under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE). All upstream vLLM copyrights and contributor attributions remain intact.

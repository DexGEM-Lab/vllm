# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU regression for QSA selection order, including a real 2,500-token park."""

import asyncio
import hashlib
import os

import pytest
import torch


class TargetLogitAudit:
    """Test worker extension: hash the first four full target logit matrices."""

    def begin_logit_audit(self):
        state = self.model_runner.model_state
        self._audit_rows = []
        if getattr(self, "_audit_installed", False):
            return
        compute = state.compute_sample_logits

        def audited(hidden):
            logits = compute(hidden)
            if len(self._audit_rows) < 4 and logits.numel():
                raw = logits.detach().contiguous().view(torch.uint8).cpu().numpy()
                self._audit_rows.append(
                    (list(logits.shape), hashlib.sha256(raw).hexdigest())
                )
            return logits

        state.compute_sample_logits = audited
        self._audit_installed = True

    def read_logit_audit(self):
        return list(self._audit_rows)


@pytest.mark.parametrize("width,k", [(496, 512), (768, 512), (2157, 511), (8600, 512)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_stable_qsa_ties_strides_and_short_rows(width, k):
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _topk

    generator = torch.Generator(device="cuda").manual_seed(12)
    scores = torch.randint(
        0, 16, (6, width + 16), generator=generator, device="cuda"
    ).float()[:, :width]
    lengths = torch.tensor(
        [0, 2, k, k + 1, width // 2, width], device="cuda", dtype=torch.int32
    ).clamp_max_(width)
    out = torch.empty((6, k + 8), device="cuda", dtype=torch.int32)[:, :k]
    expected = []
    for row, length in zip(scores, lengths.tolist()):
        cols = row[:length].argsort(descending=True, stable=True)[:k].sort().values
        expected.append(torch.nn.functional.pad(cols, (0, k - cols.numel()), value=-1))
    reference = torch.stack(expected).to(torch.int32)
    for _ in range(4):
        _topk(scores, lengths, k, 1, out, out.new_empty(0), "qsa_stable", True)
        assert torch.equal(out, reference)


@pytest.mark.skipif(
    not os.getenv("VLLM_TEST_QWEN4_MODEL"),
    reason="set VLLM_TEST_QWEN4_MODEL to the Qwen4 checkpoint",
)
def test_qwen4_nvfp4_repeat_after_2500_token_rollback(monkeypatch):
    # CUDA availability was queried during collection. Never fork that context.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    from transformers import AutoTokenizer

    from vllm.config import AttentionConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.protocol import StreamingInput
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM

    async def run():
        path = os.environ["VLLM_TEST_QWEN4_MODEL"]
        engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                model=path,
                trust_remote_code=True,
                max_model_len=8192,
                enable_prefix_caching=True,
                enable_session_state_reuse=True,
                async_scheduling=False,
                kv_cache_dtype="nvfp4",
                max_num_seqs=16,
                max_num_batched_tokens=4096,
                attention_config=AttentionConfig(
                    indexer_kv_dtype="fp8", trtllm_ragged_backend="trtllm-gen"
                ),
                speculative_config={
                    "method": "mtp",
                    "num_speculative_tokens": 3,
                    "index_share_for_mtp_iteration": True,
                },
                kernel_config={"sparse_indexer_topk_backend": "qsa_stable"},
                compilation_config={
                    "prefill_cudagraph_capture_token_sizes": [256, 512]
                },
                worker_extension_cls=f"{__name__}.TargetLogitAudit",
            )
        )
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        sid = "qsa-repeat"
        ins, outs = asyncio.Queue(), asyncio.Queue()

        def params(n):
            return SamplingParams(
                temperature=0,
                ignore_eos=True,
                max_tokens=n,
                output_kind=RequestOutputKind.DELTA,
            )

        async def inputs():
            while True:
                ids, n = await ins.get()
                yield StreamingInput(
                    prompt={"prompt_token_ids": ids}, sampling_params=params(n)
                )

        async def consume():
            try:
                async for result in engine.generate(
                    inputs(), params(1), sid, session_id=sid, persistent_session=True
                ):
                    for choice in result.outputs:
                        outs.put_nowait(choice)
            except Exception as error:
                outs.put_nowait(error)

        async def receive():
            c = await asyncio.wait_for(outs.get(), 120)
            if isinstance(c, Exception):
                raise c
            return c

        task = asyncio.create_task(consume())
        try:
            prefix = tokenizer.encode(
                "Case 2: water, sky, earth and trees. " * 800, add_special_tokens=False
            )[:2500]
            suffix = tokenizer.encode(
                "\nExplain cloud formation from water vapor. " * 200,
                add_special_tokens=False,
            )[:601]
            await ins.put((prefix, 1))
            accepted = []
            while True:
                c = await receive()
                accepted.extend(c.token_ids)
                if c.finish_reason:
                    break
            assert len(accepted) == 1
            history = prefix + accepted + suffix
            baseline = None
            for _ in range(4):
                await engine.collective_rpc("begin_logit_audit")
                await ins.put((history, 192))
                ids = []
                while len(ids) < 16:
                    ids.extend((await receive()).token_ids)
                assert await engine.rollback_session(sid) == "rolled_back"
                while not (c := await receive()).finish_reason:
                    pass
                assert c.finish_reason == "rollback"
                logits = (await engine.collective_rpc("read_logit_audit"))[0]
                assert len(logits) == 4 and all(
                    shape[-1] >= tokenizer.vocab_size for shape, _ in logits
                )
                signature = (ids[:16], logits)
                if baseline is None:
                    baseline = signature
                else:
                    assert signature == baseline
        finally:
            await engine.abort(sid)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            engine.shutdown()

    asyncio.run(run())

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private QSA window ownership and logical/physical address invariants."""

import asyncio
import os
import subprocess
import sys

import httpx
import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from tests.v1.streaming_input.test_persistent_http import _app, _body, _events
from tests.v1.streaming_input.test_persistent_lifecycle import _park, create_scheduler
from tests.v1.streaming_input.test_persistent_rollback import _append, _request
from tests.v1.streaming_input.test_scheduler_streaming import STOP_TOKEN
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.session_boundary import SessionBoundary
from vllm.v1.core.sched.session_frontier import HEAD_ARG, RETENTION_ARG
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus


def _stop(scheduler, scheduled):
    return scheduler.update_from_output(
        scheduled,
        ModelRunnerOutput(
            req_ids=["session"],
            sampled_token_ids=[[STOP_TOKEN]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


@pytest.mark.parametrize("tokens,drop", [(47, 0), (48, 1), (49, 1), (81, 3)])
@pytest.mark.parametrize("head", [0, 1, 2])
def test_evict_rollback_and_expire(tokens, drop, head):
    scheduler = create_scheduler()
    scheduler._session_rollback_supported = True
    cache = scheduler.kv_cache_manager
    pool = cache.block_pool
    free_before = pool.get_num_free_blocks()
    history = list(range(tokens))
    req = _request(history)
    req.sampling_params.extra_args = {RETENTION_ARG: 2, HEAD_ARG: head}
    original = _park(scheduler, req)[0]
    free_parked = pool.get_num_free_blocks()
    accepted = history + [STOP_TOKEN]
    # Stop between scheduler admission and execution: no suffix allocations yet.
    scheduler.add_request(_request(accepted + [77] * 32, append=True))
    start = min(head, drop)
    freed = drop - start
    kept = original[:start] + [0] * freed + original[drop:]
    assert cache.get_block_ids("session")[0] == kept
    assert pool.get_num_free_blocks() == free_parked + freed
    assert all(pool.blocks[i].ref_cnt == 0 for i in original[start:drop])
    assert all(pool.blocks[i].session_pin for i in kept if i)
    assert req.num_computed_tokens == tokens
    scheduled = scheduler.schedule()
    assert scheduled.scheduled_new_reqs[0].block_ids[0][: len(kept)] == kept
    assert scheduler.begin_session_rollback("session") == "rollback"
    _stop(scheduler, scheduled)
    scheduler.restore_session_boundary("session")
    assert cache.get_block_ids("session")[0] == kept
    assert list(req.all_token_ids) == accepted
    assert req.session_qsa_start_page == (drop if freed else 0)
    assert pool.get_num_free_blocks() == free_parked + freed
    # An alternate append must not drop the same pages twice.
    out = _stop(scheduler, _append(scheduler, accepted + [99]))
    assert (
        out[req.client_index].outputs[-1].session_frontier["qsa_start_tokens"]
        == (drop if freed else 0) * 16
    )
    assert req.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    scheduler._session_parked_deadlines["session"] = 0
    scheduler.expire_parked_sessions()
    assert pool.get_num_free_blocks() == free_before


@pytest.mark.parametrize("retention_enabled", [False, True])
def test_head_default_changes_only_opt_in_sessions(retention_enabled):
    scheduler = create_scheduler()
    scheduler._session_rollback_supported = True
    history = list(range(81))
    req = _request(history)
    if retention_enabled:
        req.sampling_params.extra_args = {RETENTION_ARG: 2}
    original = _park(scheduler, req)[0]
    out = _stop(scheduler, _append(scheduler, history + [STOP_TOKEN, 99]))
    receipt = out[req.client_index].outputs[-1].session_frontier
    ids = scheduler.kv_cache_manager.get_block_ids("session")[0]
    if retention_enabled:
        assert ids == [original[0], 0, 0, *original[3:]]
        assert receipt["qsa_head_pages"] == 1 and receipt["qsa_start_tokens"] == 48
    else:
        assert ids == original
        assert "qsa_head_pages" not in receipt and "qsa_start_tokens" not in receipt


def test_recycling_qsa_pages_cannot_overwrite_gdn_conv_or_raw_ring():
    # Real block allocator, with CPU byte backing in place of device pages.
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32
    )
    configs = [
        FullAttentionManager.layer_config(spec),
        FullAttentionManager.layer_config(spec),
        MambaManager.layer_config(
            MambaSpec(
                block_size=16,
                shapes=((8,), (4, 4)),
                dtypes=(torch.float32, torch.float32),
            ),
            enable_prefix_caching=True,
        ),
        CircularBufferManager.layer_config(spec),
    ]
    cache = KVCacheManager(
        KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group([str(i)], c) for i, c in enumerate(configs)
            ],
        ),
        256,
        16,
        16,
    )
    pool = cache.block_pool
    req = _request(list(range(80)))
    req.num_computed_tokens = 80
    req.session_retention_pages = 2
    managers = cache.coordinator.single_type_managers
    for m, count in zip(managers, [5, 5, 2, 1]):
        m.req_to_blocks["session"] = pool.get_new_blocks(count)
    gdn = managers[2].req_to_blocks["session"]
    ring = managers[3].req_to_blocks["session"]
    ids = [b.block_id for b in gdn + ring]
    storage = torch.arange(64 * 64).reshape(64, 64).byte()
    before = storage[ids].clone()
    boundary = SessionBoundary.capture(req, cache)
    released = boundary.evict_before_append(req, cache, 16)
    cache.free_blocks(released)
    assert len(released) == 2 * 2 * 3
    reused = pool.get_new_blocks(6)
    assert {b.block_id for b in reused} == {b.block_id for b in released}
    storage[[b.block_id for b in reused]] = 0xFF
    assert managers[2].req_to_blocks["session"] is gdn
    assert managers[3].req_to_blocks["session"] is ring
    assert all(b.ref_cnt == 2 and b.session_pin for b in gdn + ring)
    assert torch.equal(before, storage[ids])


def test_graph_window_kernel_mixed_rows_and_mtp_length_advance():
    # Exercise the production Triton program in the CPU interpreter, not a
    # Python mock of the page permutation. No accelerator context required.
    code = """import torch
from vllm.models.qwen4_exp.common.session_window import QSAWindow
w=QSAWindow(4,5,2176,"cpu")
t=torch.tensor([[0,0,21,8,17],[4,2,11,3,0],[0,0,0,0,0],[31,0,0,11,8]],dtype=torch.int32)
absolute=torch.tensor([8709,4400,0,10001],dtype=torch.int32)
assert w.compact(t).tolist()==[[21,8,17,0,0],[4,2,11,3,0],[0,0,0,0,0],[31,11,8,0,0]]
assert w.update_lengths(absolute).tolist()==[4357,4400,0,5649]
absolute[0]+=1
assert w.update_lengths().tolist()==[4358,4400,0,5649]
assert absolute.tolist()==[8710,4400,0,10001]
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "TRITON_INTERPRET": "1"},
        check=True,
    )


@pytest.mark.parametrize("value", [0, -1, True, "2", 2.5, None])
def test_invalid_http_retention(value):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_app()), base_url="http://test"
        ) as c:
            resp = await c.post(
                "/v1/skydive/append", json={**_body("1,2"), "retention_pages": value}
            )
            assert resp.status_code == 400
            assert "retention_pages" in resp.text

    asyncio.run(run())


@pytest.mark.parametrize(
    "opts",
    [
        {"retention_head_pages": 1},
        {"retention_pages": 2, "retention_head_pages": -1},
        {"retention_pages": 2, "retention_head_pages": True},
        {"retention_pages": 2, "retention_head_pages": 0, "append": True},
    ],
)
def test_invalid_http_head_retention(opts):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_app()), base_url="http://test"
        ) as c:
            response = await c.post("/v1/skydive/append", json={**_body("1,2"), **opts})
            assert response.status_code == 400
            assert "retention_head_pages" in response.text

    asyncio.run(run())


def test_http_policy_is_open_only():
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_app()), base_url="http://test"
        ) as c:
            opened = await c.post(
                "/v1/skydive/append", json={**_body("1,2"), "retention_pages": 2}
            )
            assert _events(opened)[-1]["usage"]["prompt_tokens"] == 2
            resp = await c.post(
                "/v1/skydive/append",
                json={**_body("1,2,42,3", True), "retention_pages": 4},
            )
            assert resp.status_code == 400 and "session open" in resp.text
            assert (await c.delete("/v1/skydive/sessions/s1")).status_code == 200

    asyncio.run(run())

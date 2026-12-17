# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from tests.v1.streaming_input.test_persistent_http import _app, _body, _events
from tests.v1.streaming_input.test_persistent_lifecycle import _park, create_scheduler
from tests.v1.streaming_input.test_scheduler_streaming import STOP_TOKEN, DummyRequest
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus


def _request(ids, *, append=False):
    req = DummyRequest("session", prompt_token_ids=ids)
    req.persistent_session = True
    req.session_append = append
    return req


def _append(scheduler, ids):
    scheduler.add_request(_request(ids, append=True))
    return scheduler.schedule()


def test_rollback_drains_result_and_reclaims_suffix():
    scheduler = create_scheduler()
    scheduler._session_rollback_supported = True
    req = _request([1, 2, 3])
    assert scheduler.begin_session_rollback("missing") == "not_found"
    scheduler.add_request(req)
    assert scheduler.begin_session_rollback("session") == "no_boundary"
    scheduler.finish_requests("session", RequestStatus.FINISHED_ABORTED)
    scheduler.schedule()
    req = _request([1, 2, 3])
    boundary = _park(scheduler, req)
    assert scheduler.begin_session_rollback("session") == "noop"
    pool = scheduler.kv_cache_manager.block_pool
    free_at_boundary = pool.get_num_free_blocks()
    out = _append(scheduler, [1, 2, 3, STOP_TOKEN, *range(4, 90)])
    assert out.session_snapshot_req_ids == {"session"}
    assert pool.get_num_free_blocks() < free_at_boundary
    assert scheduler.begin_session_rollback("session") == "rollback"
    assert (
        not scheduler.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=["session"],
                sampled_token_ids=[[STOP_TOKEN]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        .get(req.client_index, SimpleNamespace(outputs=[]))
        .outputs
    )
    assert scheduler.restore_session_boundary("session") == (req.client_index, True)
    assert list(req.all_token_ids) == [1, 2, 3, STOP_TOKEN]
    assert list(req.output_token_ids) == [STOP_TOKEN]
    assert list(req.prompt_token_ids or []) == [1, 2, 3]
    assert req.num_computed_tokens == 3
    assert scheduler.kv_cache_manager.get_blocks("session").get_block_ids() == boundary
    assert pool.get_num_free_blocks() == free_at_boundary
    assert scheduler.begin_session_rollback("session") == "noop"
    with pytest.raises(ValueError, match="strict extension"):
        scheduler.add_request(_request([1, 2, 3, 89, 90], append=True))
    alt = _append(scheduler, [1, 2, 3, STOP_TOKEN, 505])
    assert alt.num_scheduled_tokens["session"] == 2
    scheduler.finish_requests("session", RequestStatus.FINISHED_ABORTED)
    assert not scheduler._session_boundaries
    assert not scheduler._rollback_sessions


def test_rollback_before_park_delivery_then_expiry():
    scheduler = create_scheduler()
    scheduler._session_rollback_supported = True
    req = _request([1, 2, 3])
    _park(scheduler, req)
    scheduler.add_request(_request([1, 2, 3, STOP_TOKEN, 4], append=True))
    assert scheduler.begin_session_rollback("session") == "rollback"
    assert scheduler.restore_session_boundary("session") == (req.client_index, False)
    assert scheduler.schedule().session_snapshot_req_ids == {"session"}
    scheduler._session_parked_deadlines["session"] = 0
    assert scheduler.begin_session_rollback("session") == "not_found"
    assert not scheduler._session_boundaries
    assert not scheduler._rollback_sessions


@pytest.mark.parametrize("inline_preempt", [False, True])
def test_http_rollback_finishes_only_the_interrupted_sse(inline_preempt):
    async def run():
        app = _app()
        engine = app.state.openai_serving_chat.engine_client
        decoding = asyncio.Event()
        interrupt = asyncio.Event()
        prefix = []

        def output(token_ids, reason):
            return SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        index=0,
                        token_ids=token_ids,
                        text="part" if reason is None else "",
                        finish_reason=reason,
                    )
                ],
                num_session_reused_tokens=len(prefix),
            )

        async def generate(inputs, *args, **kwargs):
            # Model the independent input pump while decode streams outputs.
            incoming = asyncio.Queue()

            async def pump():
                async for item in inputs:
                    incoming.put_nowait(item.prompt["prompt_token_ids"])

            input_task = asyncio.create_task(pump())
            try:
                while True:
                    ids = await incoming.get()
                    assert ids[: len(prefix)] == prefix
                    if ids[-1] == 90:
                        decoding.set()
                        yield output([800], None)
                        await interrupt.wait()
                        yield output([], "rollback")
                    else:
                        yield output([42], "length")
                        prefix[:] = ids + [42]
            finally:
                input_task.cancel()
                await asyncio.gather(input_task, return_exceptions=True)

        async def rollback(request_id):
            if decoding.is_set() and not interrupt.is_set():
                interrupt.set()
                return "rolled_back"
            return "noop"

        engine.generate = generate
        engine.rollback_session = rollback
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            url = "/v1/skydive/session/s1/rollback"
            assert (await c.post(url)).status_code == 404
            assert (
                await c.post("/v1/skydive/append", json=_body("1,2"))
            ).status_code == 200
            assert (await c.post(url)).json() == {"status": "noop"}
            old = asyncio.create_task(
                c.post("/v1/skydive/append", json=_body("1,2,42,90", True))
            )
            await asyncio.wait_for(decoding.wait(), 1)
            if inline_preempt:
                body = {**_body("1,2,42,11", True), "preempt": True}
                new = await asyncio.wait_for(c.post("/v1/skydive/append", json=body), 2)
                assert new.headers["X-SkyDive-Preempt"] == "rolled_back"
            else:
                assert (await asyncio.wait_for(c.post(url), 2)).json() == {
                    "status": "rolled_back"
                }
                new = await c.post("/v1/skydive/append", json=_body("1,2,42,11", True))
            assert _events(await old)[-1]["choices"][0]["finish_reason"] == "rollback"
            assert (await c.post(url)).json() == {"status": "noop"}
            assert _events(new)[-1]["usage"]["prompt_tokens"] == 1
            assert (await c.delete("/v1/skydive/sessions/s1")).status_code == 200

    asyncio.run(run())

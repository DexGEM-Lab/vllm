# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import hashlib

import httpx
import pytest

from tests.v1.streaming_input.test_persistent_http import _app, _body, _events
from tests.v1.streaming_input.test_scheduler_streaming import (
    DummyRequest,
    create_scheduler,
)
from tests.v1.streaming_input.test_strict_append import _image
from vllm.v1.core.sched.session_frontier import FRONTIER_ARG, commit_frontier
from vllm.v1.core.sched.strict_append import make_strict_append_update
from vllm.v1.request import RequestStatus


def test_native_delta_is_suffix_only_and_keeps_pending_token():
    scheduler = create_scheduler()
    session = DummyRequest(
        "session", prompt_token_ids=[1, 2, 3], mm_features=[_image("old", 1)]
    )
    session.persistent_session = True
    session.append_output_token_ids(10)
    session.num_computed_tokens = 3
    commit_frontier(session)
    old = session.session_frontier
    assert session.session_mm_counts == {"image": 1}
    continuation = DummyRequest(
        "session", prompt_token_ids=[4, 2, 2, 5], mm_features=[_image("new", 1)]
    )
    continuation.sampling_params.extra_args = {FRONTIER_ARG: old}
    update = make_strict_append_update(session, continuation)
    assert update.prompt_token_ids == [4, 2, 2, 5]
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    scheduler.num_waiting_for_streaming_input = 1
    scheduler._update_request_as_session(session, update)
    assert session.all_token_ids[:] == [1, 2, 3, 10, 4, 2, 2, 5]
    assert session.num_computed_tokens == 3
    assert session.mm_features[-1].mm_position.offset == 5
    session.append_output_token_ids(11)
    commit_frontier(session)
    assert session.session_frontier != old
    assert session.session_frontier_len == 9
    assert session.session_mm_counts == {"image": 2}
    with pytest.raises(ValueError, match="frontier"):
        make_strict_append_update(session, continuation)


def test_frontier_binds_session_tokens_and_multimodal_identity():
    values = []
    for request_id, token, image in [
        ("a", 3, "one"),
        ("b", 3, "one"),
        ("a", 4, "one"),
        ("a", 3, "two"),
    ]:
        r = DummyRequest(
            request_id, prompt_token_ids=[1, 2, token], mm_features=[_image(image, 1)]
        )
        commit_frontier(r)
        values.append(r.session_frontier)
    assert len(set(values)) == 4


def test_native_rejects_empty_or_overlapping_mm_suffix():
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    commit_frontier(session)
    for ids, features in [([], []), ([7], [_image("bad", 0)])]:
        new = DummyRequest("session", prompt_token_ids=ids, mm_features=features)
        new.sampling_params.extra_args = {FRONTIER_ARG: session.session_frontier}
        with pytest.raises(ValueError):
            make_strict_append_update(session, new)
    assert session.all_token_ids[:] == [1, 2, 3]


def test_http_native_skips_rerender_rejects_replay_and_exposes_ids():
    async def run():
        from types import SimpleNamespace

        app = _app()
        handler = app.state.openai_serving_chat
        engine = handler.engine_client
        prefix = []
        renders = 0
        old_render = handler.render_chat_request

        async def render(request):
            nonlocal renders
            renders += 1
            return await old_render(request)

        def digest():
            return hashlib.sha256(str(prefix).encode()).hexdigest()

        async def generate(inputs, *args, **kwargs):
            async for item in inputs:
                ids = item.prompt["prompt_token_ids"]
                if (item.sampling_params.extra_args or {}).get(FRONTIER_ARG):
                    assert item.sampling_params.extra_args[FRONTIER_ARG] == digest()
                    prefix.extend(ids)
                else:
                    prefix[:] = ids
                prefix.append(42)
                yield SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            index=0,
                            token_ids=[42],
                            text="</think> ",
                            finish_reason="length",
                        )
                    ],
                    num_session_reused_tokens=len(prefix) - 2,
                    session_frontier={
                        "id": digest(),
                        "tokens": len(prefix),
                        "mm_counts": {},
                    },
                )

        async def get_frontier(request_id):
            raise AssertionError("inline receipt must not call the utility RPC")

        async def check_model(request):
            return None

        async def process(prompt, arrival_time):
            return {"type": "token", "prompt_token_ids": prompt["prompt_token_ids"]}

        engine.generate = generate
        engine.get_session_frontier = get_frontier
        handler.render_chat_request = render
        handler._check_model = check_model
        handler.renderer = SimpleNamespace(process_for_engine_async=process)
        handler.model_config.get_vocab_size = lambda: 1000
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as c:
            opened = await c.post(
                "/v1/skydive/append", json={**_body("1,2,3"), "token_native": True}
            )
            assert _events(opened)[0]["choices"][0]["token_ids"] == [42]
            frontier = _events(opened)[-1]["usage"]["session_frontier"]
            body = {
                "model": "test",
                "session_id": "s1",
                "append": True,
                "stream": True,
                "max_tokens": 1,
                "delta_token_ids": [7, 8],
                "frontier": frontier,
            }
            appended = await c.post("/v1/skydive/append", json=body)
            assert appended.status_code == 200
            usage = _events(appended)[-1]["usage"]
            assert usage["prompt_tokens"] == 2
            assert usage["accepted_frontier_tokens"] == 7
            assert usage["session_frontier"] != frontier
            assert (await c.post("/v1/skydive/append", json=body)).status_code == 409
            assert renders == 1
            body["frontier"] = usage["session_frontier"]
            assert (await c.post("/v1/skydive/append", json=body)).status_code == 200
            assert renders == 1
            await c.delete("/v1/skydive/sessions/s1")

    asyncio.run(run())


def test_native_context_and_cumulative_image_limits_do_not_mutate_session():
    from vllm.config import MultiModalConfig

    scheduler = create_scheduler()
    scheduler.scheduler_config.enable_session_state_reuse = True
    scheduler.vllm_config.model_config.is_multimodal_model = True
    scheduler.vllm_config.model_config.multimodal_config = MultiModalConfig(
        limit_per_prompt={"image": 2}
    )
    session = DummyRequest(
        "session", prompt_token_ids=[1, 2, 3], mm_features=[_image("old", 1)]
    )
    session.persistent_session = True
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    commit_frontier(session)
    scheduler.requests["session"] = session
    for ids, features, message in [
        ([2, 2, 3, 3], [_image("a", 0), _image("b", 2)], "multimodal item limit"),
        ([4] * 1024, [], "max_model_len"),
    ]:
        new = DummyRequest("session", prompt_token_ids=ids, mm_features=features)
        new.persistent_session = new.session_append = True
        new.sampling_params.extra_args = {FRONTIER_ARG: session.session_frontier}
        with pytest.raises(ValueError, match=message):
            scheduler.add_request(new)
        assert session.all_token_ids[:] == [1, 2, 3]
        assert session.session_mm_counts == {"image": 1}


def test_native_frontier_survives_discarded_turn_rollback():
    from tests.v1.streaming_input.test_persistent_lifecycle import _park
    from tests.v1.streaming_input.test_persistent_lifecycle import (
        create_scheduler as create_persistent,
    )
    from tests.v1.streaming_input.test_scheduler_streaming import STOP_TOKEN
    from vllm.v1.outputs import ModelRunnerOutput

    scheduler = create_persistent()
    scheduler._session_rollback_supported = True
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.persistent_session = True
    _park(scheduler, session)
    frontier = session.session_frontier
    count = session.session_frontier_len
    new = DummyRequest("session", prompt_token_ids=list(range(4, 90)))
    new.persistent_session = new.session_append = True
    new.sampling_params.extra_args = {FRONTIER_ARG: frontier}
    scheduler.add_request(new)
    scheduled = scheduler.schedule()
    assert scheduler.begin_session_rollback("session") == "rollback"
    scheduler.update_from_output(
        scheduled,
        ModelRunnerOutput(
            req_ids=["session"],
            sampled_token_ids=[[STOP_TOKEN]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    scheduler.restore_session_boundary("session")
    assert session.session_frontier == frontier
    assert session.session_frontier_len == count
    assert session.all_token_ids[:] == [1, 2, 3, STOP_TOKEN]
    scheduler.finish_requests("session", RequestStatus.FINISHED_ABORTED)


@pytest.mark.parametrize("bad", ["é" * 64, "0" * 63, 123, "z" * 64])
def test_core_rejects_malformed_frontier_without_mutation(bad):
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    commit_frontier(session)
    new = DummyRequest("session", prompt_token_ids=[4])
    new.sampling_params.extra_args = {FRONTIER_ARG: bad}
    with pytest.raises(ValueError, match="frontier"):
        make_strict_append_update(session, new)
    assert session.all_token_ids[:] == [1, 2, 3]

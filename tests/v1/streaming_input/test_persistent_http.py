# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json
from types import SimpleNamespace

import httpx
from fastapi import FastAPI

from vllm.entrypoints.openai.chat_completion.session_router import router


class FakeEngine:
    def __init__(self, enabled=True):
        self.vllm_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(enable_session_state_reuse=enabled)
        )

    async def generate(self, inputs, params, request_id, **kwargs):
        assert kwargs["persistent_session"]
        prefix = []
        async for item in inputs:
            prompt = item.prompt["prompt_token_ids"]
            if prompt[: len(prefix)] != prefix or len(prompt) <= len(prefix):
                raise ValueError("not a strict extension")
            choice = SimpleNamespace(
                index=0, token_ids=[42], text="a", finish_reason="length"
            )
            reused = max(0, len(prefix) - 1)
            prefix = prompt + [42]
            yield SimpleNamespace(outputs=[choice], num_session_reused_tokens=reused)


def _app(enabled=True):
    app = FastAPI()
    app.include_router(router)
    engine = FakeEngine(enabled)

    async def render(request):
        ids = [int(part) for part in request.messages[-1]["content"].split(",")]
        return [], [{"prompt_token_ids": ids}]

    app.state.openai_serving_chat = SimpleNamespace(
        engine_client=engine,
        render_chat_request=render,
        _extract_prompt_len=lambda p: len(p["prompt_token_ids"]),
        _maybe_get_adapters=lambda *args, **kwargs: None,
        model_config=SimpleNamespace(max_model_len=100),
        default_sampling_params={},
        override_max_tokens=None,
    )
    return app


def _body(content, append=False):
    return {
        "model": "test",
        "session_id": "s1",
        "append": append,
        "stream": True,
        "max_tokens": 1,
        "messages": [{"role": "user", "content": content}],
    }


def _events(response):
    return [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]


def test_open_append_usage_and_close():
    async def run():
        app = _app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            first = await client.post("/v1/skydive/append", json=_body("1,2,3"))
            assert first.status_code == 200
            assert _events(first)[-1]["usage"]["prompt_tokens"] == 3
            second = await client.post(
                "/v1/skydive/append", json=_body("1,2,3,42,4,5", True)
            )
            assert second.status_code == 200
            usage = _events(second)[-1]["usage"]
            assert usage["prompt_tokens"] == 2
            assert usage["reused_session_tokens"] == 3
            assert usage["prompt_tokens_details"]["cached_tokens"] == 0
            close = await client.delete("/v1/skydive/sessions/s1")
            assert close.status_code == 200
            expired = await client.post(
                "/v1/skydive/append", json=_body("1,2,3,42,4,5", True)
            )
            assert expired.status_code == 404

    asyncio.run(run())


def test_bad_prefix_returns_stream_error_and_closes_session():
    async def run():
        app = _app()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            await client.post("/v1/skydive/append", json=_body("1,2,3"))
            result = await client.post(
                "/v1/skydive/append", json=_body("1,2,9,42,4", True)
            )
            assert "not a strict extension" in _events(result)[0]["error"]["message"]
            assert "s1" not in app.state.skydive_sessions

    asyncio.run(run())


def test_gate_off_hides_route():
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=_app(False)), base_url="http://test"
        ) as client:
            result = await client.post("/v1/skydive/append", json=_body("1,2,3"))
            assert result.status_code == 404

    asyncio.run(run())


def test_inline_preempt_validation_and_parked_noop():
    async def run():
        app = _app()

        async def rollback(request_id):
            return "noop"

        app.state.openai_serving_chat.engine_client.rollback_session = rollback
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            bad = {**_body("1,2,3"), "preempt": True}
            assert (
                await client.post("/v1/skydive/append", json=bad)
            ).status_code == 400
            bad = {**_body("1,2,3", True), "preempt": "true"}
            assert (
                await client.post("/v1/skydive/append", json=bad)
            ).status_code == 400
            missing = {**_body("1,2,3", True), "preempt": True}
            assert (
                await client.post("/v1/skydive/append", json=missing)
            ).status_code == 404
            await client.post("/v1/skydive/append", json=_body("1,2,3"))
            body = {**_body("1,2,3,42,4", True), "preempt": True}
            result = await client.post("/v1/skydive/append", json=body)
            assert result.status_code == 200
            assert result.headers["X-SkyDive-Preempt"] == "noop"
            assert _events(result)[-1]["usage"]["prompt_tokens"] == 1
            await client.delete("/v1/skydive/sessions/s1")

    asyncio.run(run())

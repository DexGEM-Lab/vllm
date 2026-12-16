# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental single-process HTTP adapter for strictly appending sessions."""

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from vllm.engine.protocol import StreamingInput
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.api_utils import get_max_tokens
from vllm.outputs import RequestOutput
from vllm.sampling_params import SamplingParams

router = APIRouter()


class _Session:
    def __init__(
        self,
        engine: Any,
        session_id: str,
        sampling_params: SamplingParams,
        lora_request: Any,
        registry: dict[str, "_Session"],
    ) -> None:
        self.engine = engine
        self.session_id = session_id
        self.request_id = f"skydive-session-{uuid.uuid4().hex}"
        self.lora_request = lora_request
        self.registry = registry
        self.inputs: asyncio.Queue[StreamingInput | None] = asyncio.Queue()
        self.outputs: asyncio.Queue[RequestOutput | Exception | None] = asyncio.Queue()
        self.lock = asyncio.Lock()
        self.accepted_tokens = 0
        self.task = asyncio.create_task(self._run(sampling_params))

    async def _input_stream(self) -> AsyncGenerator[StreamingInput, None]:
        while (item := await self.inputs.get()) is not None:
            yield item

    async def _run(self, sampling_params: SamplingParams) -> None:
        try:
            async for output in self.engine.generate(
                self._input_stream(),
                sampling_params,
                self.request_id,
                lora_request=self.lora_request,
                session_id=self.session_id,
                persistent_session=True,
            ):
                await self.outputs.put(output)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            await self.outputs.put(error)
        finally:
            if self.registry.get(self.session_id) is self:
                self.registry.pop(self.session_id)
            await self.outputs.put(None)

    async def close(self) -> None:
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)


def _event(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/v1/skydive/append")
async def append(raw_request: Request) -> StreamingResponse:
    handler = raw_request.app.state.openai_serving_chat
    if handler is None:
        raise HTTPException(404, "chat completions are unavailable")
    engine = handler.engine_client
    if not engine.vllm_config.scheduler_config.enable_session_state_reuse:
        raise HTTPException(404, "session state reuse is disabled")
    try:
        body = await raw_request.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be an object")
        session_id = body.pop("session_id", None)
        append_requested = body.pop("append", False)
        if not isinstance(session_id, str) or not session_id or len(session_id) > 256:
            raise ValueError(
                "session_id must be a nonempty string of at most 256 chars"
            )
        if not isinstance(append_requested, bool):
            raise ValueError("append must be a boolean")
        request = ChatCompletionRequest.model_validate(body)
        if not request.stream or not request.messages:
            raise ValueError("stream=true and nonempty messages are required")
        if request.n not in (None, 1) or request.use_beam_search or request.stop:
            raise ValueError("n=1, no beam search and no stop strings are required")
        if request.tools or request.logprobs or request.echo:
            raise ValueError("tools, logprobs and echo are not supported")
    except (ValidationError, ValueError) as error:
        raise HTTPException(400, str(error)) from error

    rendered = await handler.render_chat_request(request)
    if isinstance(rendered, ErrorResponse):
        raise HTTPException(rendered.error.code, rendered.error.message)
    _, engine_inputs = rendered
    if len(engine_inputs) != 1:
        raise HTTPException(400, "exactly one rendered prompt is required")
    engine_input = engine_inputs[0]
    prompt_len = handler._extract_prompt_len(engine_input)
    max_tokens = get_max_tokens(
        handler.model_config.max_model_len,
        request.max_completion_tokens
        if request.max_completion_tokens is not None
        else request.max_tokens,
        prompt_len,
        handler.default_sampling_params,
        handler.override_max_tokens,
        truncate_prompt_tokens=request.truncate_prompt_tokens,
    )
    sampling_params = request.to_sampling_params(
        max_tokens, handler.default_sampling_params
    )
    lora_request = handler._maybe_get_adapters(request, supports_default_mm_loras=True)
    registry = getattr(raw_request.app.state, "skydive_sessions", None)
    if registry is None:
        registry = {}
        raw_request.app.state.skydive_sessions = registry
    session = registry.get(session_id)
    if append_requested:
        if session is None or session.task.done():
            raise HTTPException(404, "session expired or not found")
        if session.lora_request != lora_request:
            raise HTTPException(400, "session adapter changed")
    else:
        if session is not None:
            raise HTTPException(409, "session already exists")
        session = _Session(engine, session_id, sampling_params, lora_request, registry)
        registry[session_id] = session
    if session.lock.locked():
        raise HTTPException(409, "session has a request in progress")
    await session.lock.acquire()
    previous_tokens = session.accepted_tokens
    if append_requested and prompt_len <= previous_tokens:
        session.lock.release()
        raise HTTPException(400, "prompt is not a strict extension")

    async def generate() -> AsyncGenerator[str, None]:
        completed = False
        output_tokens = 0
        reused_tokens: int | None = None
        try:
            await session.inputs.put(
                StreamingInput(prompt=engine_input, sampling_params=sampling_params)
            )
            while True:
                result = await session.outputs.get()
                if result is None:
                    raise RuntimeError("persistent session closed")
                if isinstance(result, Exception):
                    raise result
                if result.num_session_reused_tokens is not None:
                    reused_tokens = result.num_session_reused_tokens
                for choice in result.outputs:
                    output_tokens += len(choice.token_ids)
                    chunk = {
                        "id": session.request_id,
                        "object": "chat.completion.chunk",
                        "model": request.model,
                        "choices": [
                            {
                                "index": choice.index,
                                "delta": {"content": choice.text},
                                "finish_reason": choice.finish_reason,
                            }
                        ],
                    }
                    yield _event(chunk)
                    if choice.finish_reason is not None:
                        if reused_tokens is None:
                            raise RuntimeError(
                                "engine omitted session reuse accounting"
                            )
                        session.accepted_tokens = prompt_len + output_tokens
                        new_prompt_tokens = prompt_len - previous_tokens
                        yield _event(
                            {
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": new_prompt_tokens,
                                    "completion_tokens": output_tokens,
                                    "total_tokens": new_prompt_tokens + output_tokens,
                                    "prompt_tokens_details": {"cached_tokens": 0},
                                    "reused_session_tokens": reused_tokens,
                                },
                            }
                        )
                        completed = True
                        yield "data: [DONE]\n\n"
                        return
        except asyncio.CancelledError:
            raise
        except Exception as error:
            yield _event({"error": {"message": str(error), "type": "session_error"}})
            yield "data: [DONE]\n\n"
        finally:
            if not completed:
                await session.close()
            session.lock.release()

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.delete("/v1/skydive/sessions/{session_id}")
async def close_session(session_id: str, request: Request) -> dict[str, str]:
    registry = getattr(request.app.state, "skydive_sessions", {})
    session = registry.get(session_id)
    if session is None:
        raise HTTPException(404, "session expired or not found")
    if session.lock.locked():
        raise HTTPException(409, "session has a request in progress")
    await session.close()
    return {"status": "closed"}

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
from vllm.v1.session_profile import mark, profile

router = APIRouter()


class _Turn:
    def __init__(self, item: StreamingInput, prompt_len: int):
        self.item = item
        self.prompt_len = prompt_len
        self.output_tokens = 0
        self.outputs: asyncio.Queue[RequestOutput | Exception | None] = asyncio.Queue()
        self.submitted = asyncio.Event()
        self.done = asyncio.Event()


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
        self.inputs: asyncio.Queue[_Turn] = asyncio.Queue()
        self.turn: _Turn | None = None
        self.rollback_lock = asyncio.Lock()
        self.accepted_tokens = 0
        self.task = asyncio.create_task(self._run(sampling_params))

    async def _input_stream(self) -> AsyncGenerator[StreamingInput, None]:
        while True:
            turn = await self.inputs.get()
            yield turn.item
            # AsyncLLM has sent ADD before requesting the next input chunk.
            turn.submitted.set()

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
                mark("engine_output", request=self.request_id)
                turn = self.turn
                if turn is None:
                    continue
                for choice in output.outputs:
                    turn.output_tokens += len(choice.token_ids)
                    if choice.finish_reason is not None:
                        if choice.finish_reason != "rollback":
                            self.accepted_tokens = turn.prompt_len + turn.output_tokens
                        self.turn = None
                        turn.done.set()
                turn.outputs.put_nowait(output)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if self.turn is not None:
                self.turn.outputs.put_nowait(error)
        finally:
            if self.registry.get(self.session_id) is self:
                self.registry.pop(self.session_id)
            if self.turn is not None:
                self.turn.outputs.put_nowait(None)
                self.turn.submitted.set()
                self.turn.done.set()
                self.turn = None

    async def close(self) -> None:
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)


def _event(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/v1/skydive/append")
@profile("http_append")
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
        preempt_requested = body.pop("preempt", False)
        if not isinstance(session_id, str) or not session_id or len(session_id) > 256:
            raise ValueError(
                "session_id must be a nonempty string of at most 256 chars"
            )
        if not isinstance(append_requested, bool):
            raise ValueError("append must be a boolean")
        if not isinstance(preempt_requested, bool):
            raise ValueError("preempt must be a boolean")
        if preempt_requested and not append_requested:
            raise ValueError("preempt requires append=true")
        request = ChatCompletionRequest.model_validate(body)
        if not request.stream or not request.messages:
            raise ValueError("stream=true and nonempty messages are required")
        if request.n not in (None, 1) or request.use_beam_search or request.stop:
            raise ValueError("n=1, no beam search and no stop strings are required")
        if request.tools or request.logprobs or request.echo:
            raise ValueError("tools, logprobs and echo are not supported")
    except (ValidationError, ValueError) as error:
        raise HTTPException(400, str(error)) from error

    preempt_status = None
    if preempt_requested:
        sessions = getattr(raw_request.app.state, "skydive_sessions", {})
        active_session = sessions.get(session_id)
        if active_session is None or active_session.task.done():
            raise HTTPException(404, "session expired or not found")
        if active_session.rollback_lock.locked():
            raise HTTPException(409, "session has an interrupt in progress")
        # Send the scheduler interrupt before rendering the incoming frame.
        # Rendering first would allow an entire short burst to finish meanwhile.
        async with active_session.rollback_lock:
            preempt_status = await _rollback(active_session)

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
    if session.rollback_lock.locked() or session.turn is not None:
        raise HTTPException(409, "session has a request in progress")
    previous_tokens = session.accepted_tokens
    if append_requested and prompt_len <= previous_tokens:
        raise HTTPException(400, "prompt is not a strict extension")
    turn = _Turn(
        StreamingInput(prompt=engine_input, sampling_params=sampling_params),
        prompt_len,
    )
    session.turn = turn
    session.inputs.put_nowait(turn)
    mark("http_submit", request=session.request_id, session=session_id)

    async def generate() -> AsyncGenerator[str, None]:
        output_tokens = 0
        reused_tokens: int | None = None
        try:
            while True:
                result = await turn.outputs.get()
                if result is None:
                    raise RuntimeError("persistent session closed")
                if isinstance(result, Exception):
                    raise result
                if result.num_session_reused_tokens is not None:
                    reused_tokens = result.num_session_reused_tokens
                for choice in result.outputs:
                    interrupted = choice.finish_reason == "rollback"
                    output_tokens += len(choice.token_ids)
                    chunk = {
                        "id": session.request_id,
                        "object": "chat.completion.chunk",
                        "model": request.model,
                        "choices": [
                            {
                                "index": choice.index,
                                "delta": {}
                                if interrupted
                                else {"content": choice.text},
                                "finish_reason": choice.finish_reason,
                            }
                        ],
                    }
                    yield _event(chunk)
                    if interrupted:
                        yield "data: [DONE]\n\n"
                        return
                    if choice.finish_reason is not None:
                        if reused_tokens is None:
                            raise RuntimeError(
                                "engine omitted session reuse accounting"
                            )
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
                        yield "data: [DONE]\n\n"
                        return
        except asyncio.CancelledError:
            raise
        except Exception as error:
            yield _event({"error": {"message": str(error), "type": "session_error"}})
            yield "data: [DONE]\n\n"
        finally:
            # A disconnected active append hard-closes unless a rollback
            # already ended its turn. A retired SSE cannot close a later turn.
            async with session.rollback_lock:
                if session.turn is turn:
                    await session.close()

    headers = (
        {"X-SkyDive-Preempt": preempt_status} if preempt_status is not None else None
    )
    return StreamingResponse(
        generate(), media_type="text/event-stream", headers=headers
    )


@router.delete("/v1/skydive/sessions/{session_id}")
async def close_session(session_id: str, request: Request) -> dict[str, str]:
    registry = getattr(request.app.state, "skydive_sessions", {})
    session = registry.get(session_id)
    if session is None:
        raise HTTPException(404, "session expired or not found")
    if session.rollback_lock.locked() or session.turn is not None:
        raise HTTPException(409, "session has a request in progress")
    async with session.rollback_lock:
        await session.close()
    return {"status": "closed"}


@router.post("/v1/skydive/session/{session_id}/rollback")
async def rollback_session(session_id: str, request: Request) -> dict[str, str]:
    registry = getattr(request.app.state, "skydive_sessions", {})
    session = registry.get(session_id)
    if session is None:
        raise HTTPException(404, "session expired or not found")
    async with session.rollback_lock:
        return {"status": await _rollback(session)}


async def _rollback(session: _Session) -> str:
    """One scheduler transition for explicit rollback and preempting append."""
    turn = session.turn
    if turn is not None:
        await turn.submitted.wait()
    status = await session.engine.rollback_session(session.request_id)
    if status == "not_found":
        raise HTTPException(404, "session expired or not found")
    if status == "no_boundary":
        raise HTTPException(409, "session has no completed turn to restore")
    if status == "unsupported":
        raise HTTPException(409, "rollback is unavailable for this model/cache")
    if turn is not None and status == "rolled_back":
        # Retire the old output turn before admitting the replacement, without
        # waiting for the old SSE reader. Its finally block is identity-checked.
        await turn.done.wait()
    return status

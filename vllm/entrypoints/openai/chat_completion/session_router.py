# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental single-process HTTP adapter for strictly appending sessions."""

import asyncio
import hmac
import json
import time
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
from vllm.renderers.chat_utils import parse_chat_messages_async
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.session_frontier import (
    FRONTIER_ARG,
    HEAD_ARG,
    RETENTION_ARG,
    validate_head_pages,
    validate_retention_pages,
)
from vllm.v1.session_profile import mark, profile

router = APIRouter()


class _Turn:
    def __init__(self, item: StreamingInput, prompt_len: int):
        self.item = item
        self.prompt_len = prompt_len
        self.output_tokens = 0
        self.diagnostics: dict[str, Any] = {}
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
        native: bool = False,
        cache_salt: str | None = None,
        receipt_mode: str = "inline",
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
        self.native = native
        self.cache_salt = cache_salt
        self.receipt_mode = receipt_mode
        self.frontier: dict | None = None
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
                        stats = getattr(output, "metrics", None)
                        if stats is not None and stats.first_token_ts > 0:
                            self.turn.diagnostics["server_decode_ms"] = 1000 * (
                                stats.last_token_ts - stats.first_token_ts
                            )
                        self.turn.diagnostics["receipt_rpc_ms"] = 0.0
                        if choice.finish_reason != "rollback":
                            self.accepted_tokens = turn.prompt_len + turn.output_tokens
                            if self.native:
                                if self.receipt_mode == "rpc":
                                    rpc_start = time.perf_counter()
                                    self.frontier = (
                                        await self.engine.get_session_frontier(
                                            self.request_id
                                        )
                                    )
                                    turn.diagnostics["receipt_rpc_ms"] = 1000 * (
                                        time.perf_counter() - rpc_start
                                    )
                                else:
                                    self.frontier = output.session_frontier
                                if (
                                    self.frontier is None
                                    or self.frontier["tokens"] != self.accepted_tokens
                                ):
                                    raise RuntimeError(
                                        "engine omitted accepted frontier"
                                    )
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
        head_pages = None
        if "retention_head_pages" in body:
            if append_requested or "retention_pages" not in body:
                raise ValueError(
                    "select retention_head_pages with retention_pages on session open"
                )
            head_pages = validate_head_pages(body.pop("retention_head_pages"))
        retention_pages = None
        if "retention_pages" in body:
            if append_requested:
                raise ValueError("select retention_pages on session open")
            retention_pages = validate_retention_pages(body.pop("retention_pages"))
        preempt_requested = body.pop("preempt", False)
        native_requested = body.pop("token_native", False)
        receipt_mode = body.pop("token_native_receipt", "inline")
        if receipt_mode not in ("inline", "rpc"):
            raise ValueError("token_native_receipt must be inline or rpc")
        delta_ids = body.pop("delta_token_ids", None)
        frontier = body.pop("frontier", None)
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
        if not isinstance(native_requested, bool):
            raise ValueError("token_native must be a boolean")
        if delta_ids is not None:
            if (
                not append_requested
                or not isinstance(frontier, str)
                or len(frontier) != 64
                or any(c not in "0123456789abcdef" for c in frontier)
            ):
                raise ValueError("token delta requires append=true and frontier")
            if (
                not isinstance(delta_ids, list)
                or not delta_ids
                or any(
                    not isinstance(i, int) or isinstance(i, bool) or i < 0
                    for i in delta_ids
                )
            ):
                raise ValueError(
                    "delta_token_ids must be nonempty nonnegative integers"
                )
            if (
                len(delta_ids) > handler.model_config.max_model_len
                or max(delta_ids) >= handler.model_config.get_vocab_size()
            ):
                raise ValueError("token delta exceeds model limits")
            body.setdefault("messages", [])
        elif frontier is not None:
            raise ValueError("frontier requires delta_token_ids")
        request = ChatCompletionRequest.model_validate(body)
        if not request.stream or (not request.messages and delta_ids is None):
            raise ValueError("stream=true and nonempty messages are required")
        if request.n not in (None, 1) or request.use_beam_search or request.stop:
            raise ValueError("n=1, no beam search and no stop strings are required")
        if request.tools or request.logprobs or request.echo:
            raise ValueError("tools, logprobs and echo are not supported")
    except (ValidationError, ValueError) as error:
        raise HTTPException(400, str(error)) from error

    if delta_ids is not None:
        # Reject stale/cross-session frontiers before an interrupt can mutate
        # even the active turn; re-check after the async rollback/render gap.
        _check_frontier(
            getattr(raw_request.app.state, "skydive_sessions", {}).get(session_id),
            frontier,
        )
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

    native_session = None
    if delta_ids is not None:
        sessions = getattr(raw_request.app.state, "skydive_sessions", {})
        native_session = _check_frontier(sessions.get(session_id), frontier)
        error = await handler._check_model(request)
        if isinstance(error, ErrorResponse):
            raise HTTPException(error.error.code, error.error.message)
        if request.truncate_prompt_tokens is not None:
            raise HTTPException(400, "token-native delta cannot be truncated")
        if (
            request.cache_salt is not None
            and request.cache_salt != native_session.cache_salt
        ):
            raise HTTPException(400, "session cache salt changed")
        prompt = {"prompt_token_ids": delta_ids}
        if native_session.cache_salt is not None:
            prompt["cache_salt"] = native_session.cache_salt
        if request.messages:
            for message in request.messages:
                content = message.get("content")
                if (
                    message.get("role") != "user"
                    or isinstance(content, str)
                    and content
                ):
                    raise HTTPException(
                        400,
                        "native messages carry only new user media; "
                        "text belongs in delta_token_ids",
                    )
                if isinstance(content, list) and any(
                    part.get("type") == "text" and part.get("text") for part in content
                ):
                    raise HTTPException(
                        400, "native message text belongs in delta_token_ids"
                    )
            _, mm_data, mm_uuids = await profile("media_parse")(
                parse_chat_messages_async
            )(
                request.messages,
                handler.model_config,
                content_format="openai",
                mm_processor_kwargs=request.mm_processor_kwargs,
                media_io_kwargs=request.media_io_kwargs,
                normalize_for_jinja=False,
            )
            if mm_data is not None:
                prompt["multi_modal_data"] = mm_data
            if mm_uuids is not None:
                prompt["multi_modal_uuids"] = mm_uuids
        if request.mm_processor_kwargs:
            prompt["mm_processor_kwargs"] = request.mm_processor_kwargs
        engine_input = await handler.renderer.process_for_engine_async(
            prompt, time.time()
        )
        if engine_input["type"] == "multimodal":
            mm_config = handler.model_config.multimodal_config
            counts = native_session.frontier["mm_counts"]
            for modality, positions in engine_input["mm_placeholders"].items():
                if counts.get(modality, 0) + len(
                    positions
                ) > mm_config.get_limit_per_prompt(modality):
                    raise HTTPException(400, "session multimodal item limit exceeded")
        prompt_len = native_session.accepted_tokens + handler._extract_prompt_len(
            engine_input
        )
    else:
        rendered = await handler.render_chat_request(request)
        if isinstance(rendered, ErrorResponse):
            raise HTTPException(rendered.error.code, rendered.error.message)
        _, engine_inputs = rendered
        if len(engine_inputs) != 1:
            raise HTTPException(400, "exactly one rendered prompt is required")
        engine_input = engine_inputs[0]
        prompt_len = handler._extract_prompt_len(engine_input)
    if prompt_len + 1 > handler.model_config.max_model_len:
        raise HTTPException(400, "session continuation exceeds max_model_len")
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
    if {RETENTION_ARG, HEAD_ARG}.intersection(sampling_params.extra_args or {}):
        raise HTTPException(400, "retention marker is reserved; use retention_pages")
    if retention_pages is not None:
        sampling_params.extra_args = {
            **(sampling_params.extra_args or {}),
            RETENTION_ARG: retention_pages,
            **({HEAD_ARG: head_pages} if head_pages is not None else {}),
        }
    if FRONTIER_ARG in (sampling_params.extra_args or {}):
        raise HTTPException(400, "frontier marker is reserved; use delta_token_ids")
    if delta_ids is not None:
        sampling_params.extra_args = {
            **(sampling_params.extra_args or {}),
            FRONTIER_ARG: frontier,
        }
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
        session = _Session(
            engine,
            session_id,
            sampling_params,
            lora_request,
            registry,
            native=native_requested,
            cache_salt=engine_input.get("cache_salt"),
            receipt_mode=receipt_mode,
        )
        registry[session_id] = session
    if native_requested and not session.native:
        raise HTTPException(409, "select token_native on session open")
    if session.rollback_lock.locked() or session.turn is not None:
        raise HTTPException(409, "session has a request in progress")
    previous_tokens = session.accepted_tokens
    if append_requested and prompt_len <= previous_tokens:
        raise HTTPException(400, "prompt is not a strict extension")
    turn = _Turn(
        StreamingInput(prompt=engine_input, sampling_params=sampling_params),
        prompt_len,
    )
    turn.diagnostics["visual_tokens"] = sum(
        p.length for p in engine_input.get("mm_placeholders", {}).get("image", [])
    )
    session.turn = turn
    session.inputs.put_nowait(turn)
    mark(
        "http_submit",
        request=session.request_id,
        session=session_id,
        previous_tokens=previous_tokens,
        prompt_tokens=prompt_len,
        delta_tokens=prompt_len - previous_tokens,
        visual_tokens=sum(
            p.length
            for ps in engine_input.get("mm_placeholders", {}).values()
            for p in ps
        ),
        native=delta_ids is not None,
    )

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
                    if session.native:
                        chunk["choices"][0]["token_ids"] = list(choice.token_ids)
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
                        receipt = session.frontier if session.native else None
                        yield _event(
                            {
                                "choices": [],
                                "usage": {
                                    **turn.diagnostics,
                                    "prompt_tokens": new_prompt_tokens,
                                    "completion_tokens": output_tokens,
                                    "total_tokens": new_prompt_tokens + output_tokens,
                                    "prompt_tokens_details": {"cached_tokens": 0},
                                    "reused_session_tokens": reused_tokens,
                                    **(
                                        {
                                            **(
                                                {
                                                    key: receipt[key]
                                                    for key in (
                                                        "qsa_start_tokens",
                                                        "qsa_head_pages",
                                                    )
                                                    if key in receipt
                                                }
                                                if "qsa_start_tokens" in receipt
                                                else {}
                                            ),
                                            "session_frontier": receipt["id"],
                                            "accepted_frontier_tokens": receipt[
                                                "tokens"
                                            ],
                                        }
                                        if receipt is not None
                                        else {}
                                    ),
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


@profile("frontier_validation")
def _check_frontier(session: _Session | None, frontier: str) -> _Session:
    if session is None or session.task.done():
        raise HTTPException(404, "session expired or not found")
    if not session.native or session.frontier is None:
        raise HTTPException(409, "open session with token_native=true first")
    if not hmac.compare_digest(frontier, session.frontier["id"]):
        raise HTTPException(409, "stale or mismatched session frontier")
    return session

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import torch

from tests.v1.core.utils import create_scheduler
from tests.v1.streaming_input.test_scheduler_streaming import (
    STOP_TOKEN,
    DummyRequest,
    _model_output,
)
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState


def test_persistent_session_verifies_drafts_and_respects_budget():
    scheduler = create_scheduler(num_speculative_tokens=3, async_scheduling=False)
    scheduler.scheduler_config.enable_session_state_reuse = True
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3], max_tokens=4)
    session.persistent_session = True
    scheduler.add_request(session)
    scheduler.update_from_output(scheduler.schedule(), _model_output("session", [10]))
    scheduler.update_draft_token_ids(DraftTokenIds(["session"], [[11, 12, 13]]))
    assert session.spec_token_ids == [11, 12]
    second = scheduler.schedule()
    assert second.num_scheduled_tokens["session"] == 3
    assert second.scheduled_spec_decode_tokens["session"] == [11, 12]
    scheduler.update_from_output(second, _model_output("session", [11, 12, 13]))
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session.num_computed_tokens == 6
    assert session.all_token_ids[:] == [1, 2, 3, 10, 11, 12, 13]


def test_persistent_stop_token_is_left_to_bonus_sample():
    scheduler = create_scheduler(num_speculative_tokens=3, async_scheduling=False)
    scheduler.scheduler_config.enable_session_state_reuse = True
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3], max_tokens=16)
    session.persistent_session = True
    scheduler.add_request(session)
    scheduler.update_from_output(scheduler.schedule(), _model_output("session", [10]))
    scheduler.update_draft_token_ids(DraftTokenIds(["session"], [[11, STOP_TOKEN, 13]]))
    assert session.spec_token_ids == [11]
    out = scheduler.schedule()
    scheduler.update_from_output(out, _model_output("session", [11, STOP_TOKEN]))
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session.num_computed_tokens == 5


def test_legacy_session_still_accepts_speculative_tokens():
    scheduler = create_scheduler(num_speculative_tokens=3, async_scheduling=False)
    session = DummyRequest("legacy", prompt_token_ids=[1, 2, 3], max_tokens=16)
    scheduler.add_request(session)
    scheduler.update_from_output(scheduler.schedule(), _model_output("legacy", [10]))
    scheduler.update_draft_token_ids(DraftTokenIds(["legacy"], [[11, 12, 13]]))
    assert session.spec_token_ids == [11, 12, 13]


def test_hybrid_park_preserves_selector_without_retaining_row():
    state = object.__new__(MambaHybridModelState)
    state.prefix_caching = True
    state._parked_states = {}
    state.num_accepted_tokens_gpu = torch.tensor([4, 1], dtype=torch.int32)
    state._mamba_state_idx_gpu = torch.tensor([7, 0], dtype=torch.int32)
    with patch.object(DefaultModelState, "remove_request"):
        state.park_request("session", 0)
        state.num_accepted_tokens_gpu[0] = 2  # another request uses the slot
        state._mamba_state_idx_gpu[0] = 99
        accepted, column = state._parked_states["session"]
        assert accepted.item() == 4
        assert column.item() == 7
        state.cache_config = SimpleNamespace(mamba_block_size=16)
        data = SimpleNamespace(req_id="session", num_computed_tokens=125)
        with patch.object(DefaultModelState, "add_request"):
            state.add_request(1, data)
        assert state.num_accepted_tokens_gpu.tolist() == [2, 4]
        assert state._mamba_state_idx_gpu.tolist() == [99, 7]
        assert not state._parked_states
        state.park_request("session", 1)
        state.remove_request("session")
        assert not state._parked_states


def test_persistent_session_accepts_async_scheduling():
    scheduler = create_scheduler(async_scheduling=True)
    scheduler.scheduler_config.enable_session_state_reuse = True
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.persistent_session = True
    scheduler.add_request(session)
    first = scheduler.schedule()
    assert first.num_scheduled_tokens["session"] >= 3
    assert session.num_in_flight_tokens > 0


def test_async_terminal_lookahead_drains_after_resume():
    scheduler = create_scheduler(num_speculative_tokens=3, async_scheduling=True)
    scheduler.scheduler_config.enable_session_state_reuse = True
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.persistent_session = True
    scheduler.add_request(session)
    first = scheduler.schedule()
    ahead = scheduler.schedule()
    assert ahead.num_scheduled_tokens["session"] > 0
    scheduler.update_from_output(first, _model_output("session", [STOP_TOKEN]))
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session.num_computed_tokens == 3
    assert session.num_stale_output_tokens > 0
    continuation = DummyRequest("session", prompt_token_ids=[1, 2, 3, STOP_TOKEN, 4])
    continuation.persistent_session = True
    continuation.session_append = True
    scheduler.add_request(continuation)
    resumed = scheduler.schedule()
    assert resumed.parked_req_ids == {"session"}
    frontier = session.num_computed_tokens
    tokens = list(session.all_token_ids)
    scheduler.update_from_output(ahead, _model_output("session", []))
    assert session.num_computed_tokens == frontier
    assert list(session.all_token_ids) == tokens
    assert session.num_stale_output_tokens == 0


def test_speculative_hybrid_sessions_reject_missing_prefix_cache():
    import pytest

    from vllm.engine.arg_utils import EngineArgs

    args = EngineArgs(
        model="unused", enable_session_state_reuse=True, enable_prefix_caching=False
    )
    with pytest.raises(ValueError, match="accepted-slot to neutral-state"):
        args._validate_session_state_reuse(
            SimpleNamespace(is_hybrid=True),
            SimpleNamespace(num_speculative_tokens=3),
        )


def test_speculative_hybrid_sessions_accept_aligned_cache_and_async():
    from vllm.engine.arg_utils import EngineArgs

    args = EngineArgs(
        model="unused",
        enable_session_state_reuse=True,
        enable_prefix_caching=True,
        async_scheduling=True,
    )
    args._validate_session_state_reuse(
        SimpleNamespace(is_hybrid=True),
        SimpleNamespace(num_speculative_tokens=3),
    )
    assert args.async_scheduling is True


def test_worker_stream_update_preserves_selectors_only_for_persistent_requests():
    from unittest.mock import MagicMock

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    for persistent in (False, True):
        worker = MagicMock()
        worker.req_states.req_id_to_index = {"stream": 0}
        worker.pooling_runner = None
        worker.encoder_cache = None
        worker.adaptive_verification = None
        worker.speculator = None
        worker.session_state = None
        worker.sampler = None
        worker.model_state.get_mrope_position_delta.return_value = None
        data = SimpleNamespace(
            req_id="stream",
            prompt_len=3,
            sampling_params=None,
            prefill_token_ids=[1, 2, 3],
            num_computed_tokens=2,
            mm_features=[],
            block_ids=([1],),
            lora_request=None,
            persistent_session=persistent,
        )
        GPUModelRunner.add_requests(worker, SimpleNamespace(scheduled_new_reqs=[data]))
        worker._remove_request.assert_called_once_with("stream", park=persistent)


def test_session_terminal_limit_tracks_model_length_autofit():
    from unittest.mock import MagicMock

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    worker = MagicMock()
    GPUModelRunner.update_max_model_len(worker, 4096)
    assert worker.max_model_len == 4096
    assert worker.req_states.max_model_len == 4096
    assert worker.session_state.max_model_len == 4096
    worker.speculator.update_max_model_len.assert_called_once_with(4096)

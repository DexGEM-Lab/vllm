# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.v1.core.utils import create_scheduler
from tests.v1.streaming_input.test_scheduler_streaming import (
    STOP_TOKEN,
    DummyRequest,
    _model_output,
)
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from unittest.mock import patch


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
        state.remove_request("session")
        assert not state._parked_states


def test_persistent_session_rejects_async_scheduling():
    scheduler = create_scheduler(async_scheduling=True)
    scheduler.scheduler_config.enable_session_state_reuse = True
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.persistent_session = True
    with pytest.raises(ValueError, match="synchronous scheduling"):
        scheduler.add_request(session)

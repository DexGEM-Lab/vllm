# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.v1.core.utils import create_scheduler
from tests.v1.streaming_input.test_scheduler_streaming import (
    DummyRequest,
    _model_output,
)
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.request import RequestStatus


def test_persistent_session_never_verifies_drafts():
    scheduler = create_scheduler(num_speculative_tokens=3, async_scheduling=False)
    scheduler.scheduler_config.enable_session_state_reuse = True
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3], max_tokens=2)
    session.persistent_session = True
    scheduler.add_request(session)
    first = scheduler.schedule()
    scheduler.update_from_output(first, _model_output("session", [10]))
    scheduler.update_draft_token_ids(DraftTokenIds(["session"], [[11, 12, 13]]))
    assert session.spec_token_ids == []
    second = scheduler.schedule()
    assert second.num_scheduled_tokens["session"] == 1
    assert "session" not in second.scheduled_spec_decode_tokens
    scheduler.update_from_output(second, _model_output("session", [11]))
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session.num_computed_tokens == 4
    assert session.all_token_ids[:] == [1, 2, 3, 10, 11]


def test_legacy_session_still_accepts_speculative_tokens():
    scheduler = create_scheduler(num_speculative_tokens=3, async_scheduling=False)
    session = DummyRequest("legacy", prompt_token_ids=[1, 2, 3], max_tokens=16)
    scheduler.add_request(session)
    scheduler.update_from_output(scheduler.schedule(), _model_output("legacy", [10]))
    scheduler.update_draft_token_ids(DraftTokenIds(["legacy"], [[11, 12, 13]]))
    assert session.spec_token_ids == [11, 12, 13]


def test_persistent_session_rejects_async_scheduling():
    scheduler = create_scheduler(async_scheduling=True)
    scheduler.scheduler_config.enable_session_state_reuse = True
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.persistent_session = True
    with pytest.raises(ValueError, match="synchronous scheduling"):
        scheduler.add_request(session)

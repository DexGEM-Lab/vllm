# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque
from contextlib import nullcontext
from queue import Queue
from unittest.mock import MagicMock, patch

import pytest

from tests.v1.streaming_input.test_scheduler_streaming import (
    STOP_TOKEN,
    DummyRequest,
)
from tests.v1.streaming_input.test_scheduler_streaming import (
    create_scheduler as create_mock_scheduler,
)
from vllm.v1.core.sched.strict_append import make_strict_append_update
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def create_scheduler():
    scheduler = create_mock_scheduler()
    scheduler.scheduler_config.async_scheduling = False
    scheduler.scheduler_config.enable_session_state_reuse = True
    return scheduler


def _park(scheduler, request):
    scheduler.add_request(request)
    scheduled = scheduler.schedule()
    blocks = scheduler.kv_cache_manager.get_blocks(request.request_id).get_block_ids()
    assert any(blocks)
    scheduler.update_from_output(
        scheduled,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            sampled_token_ids=[[STOP_TOKEN]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    return blocks


def test_park_releases_row_not_blocks_and_admits_other_request():
    scheduler = create_scheduler()
    scheduler.max_num_active_reqs = 1
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.persistent_session = True
    blocks = _park(scheduler, session)
    assert session.prefix_cache_hit_limit == 0
    assert scheduler.kv_cache_manager.get_blocks("session").get_block_ids() == blocks
    assert scheduler.session_expiry_delay() is not None

    other = DummyRequest("other", resumable=False, prompt_token_ids=[4, 5, 6])
    scheduler.add_request(other)
    out = scheduler.schedule()
    assert out.parked_req_ids == {"session"}
    assert "other" in out.num_scheduled_tokens
    assert scheduler.kv_cache_manager.get_blocks("session").get_block_ids() == blocks

    worker = MagicMock()
    worker.pooling_runner = None
    worker.speculator = None
    GPUModelRunner.finish_requests(worker, out)
    worker._remove_request.assert_called_once_with("session", park=True)


def test_expiration_hard_closes_and_frees_blocks():
    scheduler = create_scheduler()
    scheduler._session_idle_ttl = 0
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.persistent_session = True
    _park(scheduler, session)
    assert scheduler.session_expiry_delay() == 0
    scheduler.expire_parked_sessions()
    assert "session" not in scheduler.requests
    assert not scheduler.kv_cache_manager.get_blocks("session").get_block_ids()[0]
    assert scheduler.session_expiry_delay() is None
    assert scheduler._session_evicted[0].status == RequestStatus.FINISHED_ERROR
    stale = DummyRequest("session", prompt_token_ids=[1, 2, 3, STOP_TOKEN, 4])
    stale.persistent_session = True
    stale.session_append = True
    with pytest.raises(ValueError, match="expired or not found"):
        scheduler.add_request(stale)


def test_append_after_deadline_expires_before_lookup():
    scheduler = create_scheduler()
    scheduler._session_idle_ttl = 0
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.persistent_session = True
    _park(scheduler, session)
    stale = DummyRequest("session", prompt_token_ids=[1, 2, 3, STOP_TOKEN, 4])
    stale.persistent_session = True
    stale.session_append = True
    with pytest.raises(ValueError, match="expired or not found"):
        scheduler.add_request(stale)
    assert "session" not in scheduler.requests
    assert not scheduler.kv_cache_manager.get_blocks("session").get_block_ids()[0]


def test_resume_before_worker_park_delivery():
    scheduler = create_scheduler()
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.persistent_session = True
    blocks = _park(scheduler, session)
    continuation = DummyRequest("session", prompt_token_ids=[1, 2, 3, STOP_TOKEN, 4])
    update = make_strict_append_update(session, continuation)
    assert scheduler._update_request_as_session(session, update)
    out = scheduler.schedule()
    assert out.parked_req_ids == {"session"}
    assert out.num_scheduled_tokens["session"] == 2
    assert scheduler.kv_cache_manager.get_blocks("session").get_block_ids() == blocks
    assert scheduler.session_expiry_delay() is None


def test_engine_append_requires_exact_full_prefix():
    scheduler = create_scheduler()
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.persistent_session = True
    blocks = _park(scheduler, session)
    duplicate = DummyRequest("session", prompt_token_ids=[1, 2, 3, STOP_TOKEN, 4])
    duplicate.persistent_session = True
    with pytest.raises(ValueError, match="already exists"):
        scheduler.add_request(duplicate)
    bad = DummyRequest("session", prompt_token_ids=[1, 2, 99, STOP_TOKEN, 4])
    bad.persistent_session = True
    bad.session_append = True
    with pytest.raises(ValueError, match="strict extension"):
        scheduler.add_request(bad)
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert scheduler.kv_cache_manager.get_blocks("session").get_block_ids() == blocks
    good = DummyRequest("session", prompt_token_ids=[1, 2, 3, STOP_TOKEN, 4])
    good.persistent_session = True
    good.session_append = True
    scheduler.add_request(good)
    assert session.prefix_cache_hit_limit == 0
    out = scheduler.schedule()
    assert out.num_scheduled_tokens["session"] == 2
    assert session.num_computed_tokens == 5
    outputs = scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=["session"],
            sampled_token_ids=[[5]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    assert outputs[session.client_index].outputs[0].session_reused_tokens == 3
    scheduler.running.remove(session)
    scheduler._preempt_request(session, timestamp=0.0)
    assert session.session_reused_tokens == 0


def test_persistent_request_id_cannot_adopt_legacy_request():
    scheduler = create_scheduler()
    scheduler.add_request(DummyRequest("shared", prompt_token_ids=[1, 2, 3]))
    duplicate = DummyRequest("shared", prompt_token_ids=[1, 2, 3, 4])
    duplicate.persistent_session = True
    with pytest.raises(ValueError, match="non-session"):
        scheduler.add_request(duplicate)


def test_gate_off_rejects_persistent_request():
    scheduler = create_scheduler()
    scheduler.scheduler_config.enable_session_state_reuse = False
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.persistent_session = True
    with pytest.raises(ValueError, match="disabled"):
        scheduler.add_request(session)


def test_parked_budget_evicts_oldest():
    scheduler = create_scheduler()
    scheduler._session_max_parked = 1
    first = DummyRequest("first", prompt_token_ids=[1, 2, 3])
    first.persistent_session = True
    _park(scheduler, first)
    second = DummyRequest("second", prompt_token_ids=[4, 5, 6])
    second.persistent_session = True
    _park(scheduler, second)
    assert "first" not in scheduler.requests
    assert "second" in scheduler.requests
    assert first.status == RequestStatus.FINISHED_ERROR
    assert not scheduler.kv_cache_manager.get_blocks("first").get_block_ids()[0]


def test_idle_engine_wakes_for_parked_expiry():
    core = MagicMock()
    core._deferred_inputs = deque()
    core.input_queue = Queue()
    core.aborts_queue = Queue()
    core.process_input_queue_block = True
    core._reported_idle = False
    core.is_running.return_value = True
    due = False

    def expire():
        nonlocal due
        # The first two calls enter the timed wait; the third handles expiry.
        if core.scheduler.expire_parked_sessions.call_count >= 3:
            due = True

    core.scheduler.expire_parked_sessions.side_effect = expire
    core.scheduler.session_expiry_delay.return_value = 0.001
    core.has_work.side_effect = lambda: due
    watchdog = MagicMock()
    watchdog.disable.return_value = nullcontext()
    with patch("vllm.v1.engine.core.get_watch_dog", return_value=watchdog):
        EngineCoreProc._process_input_queue(core)
    assert due
    assert core.scheduler.expire_parked_sessions.call_count >= 3


def test_busy_engine_checks_parked_expiry():
    core = MagicMock()
    core._deferred_inputs = deque()
    core.input_queue = Queue()
    core._reported_idle = False
    core.has_work.return_value = True
    EngineCoreProc._process_input_queue(core)
    core.scheduler.expire_parked_sessions.assert_called_once()


def test_legacy_park_still_counts_as_active():
    scheduler = create_scheduler()
    scheduler.max_num_active_reqs = 1
    session = DummyRequest("legacy", prompt_token_ids=[1, 2, 3])
    _park(scheduler, session)
    scheduler.add_request(DummyRequest("other", resumable=False, prompt_token_ids=[4]))
    out = scheduler.schedule()
    assert not out.parked_req_ids
    assert "other" not in out.num_scheduled_tokens

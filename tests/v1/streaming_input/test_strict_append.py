# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.v1.streaming_input.test_scheduler_streaming import (
    STOP_TOKEN,
    DummyRequest,
    create_scheduler,
)
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.v1.core.sched.strict_append import make_strict_append_update
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus, StreamingUpdate


def _image(identifier: str, offset: int, mask=None) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=2, is_embed=mask),
    )


def test_park_and_append_retains_uncomputed_stop_token():
    scheduler = create_scheduler()
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    scheduler.add_request(session)
    first = scheduler.schedule()
    scheduler.update_from_output(
        first,
        ModelRunnerOutput(
            req_ids=["session"],
            sampled_token_ids=[[STOP_TOKEN]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session.num_computed_tokens == 3
    continuation = DummyRequest("session", prompt_token_ids=[1, 2, 3, STOP_TOKEN, 4, 5])
    update = make_strict_append_update(session, continuation)
    assert update.prompt_token_ids == [4, 5]
    assert scheduler._update_request_as_session(session, update)
    assert session.prompt_token_ids == [1, 2, 3, STOP_TOKEN, 4, 5]
    assert session.num_computed_tokens == 3
    scheduled = scheduler.schedule()
    assert scheduled.num_scheduled_tokens["session"] == 3  # pending stop + two new


def test_changed_or_nonappending_tokens_are_rejected_without_mutation():
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.append_output_token_ids(10)
    session.num_computed_tokens = 3
    for prompt in ([1, 2, 3], [1, 2, 3, 10], [1, 2, 4, 10, 11], [1, 2, 3, 11, 12]):
        with pytest.raises(ValueError, match="strict extension"):
            make_strict_append_update(
                session, DummyRequest("session", prompt_token_ids=prompt)
            )
    assert session.all_token_ids[:] == [1, 2, 3, 10]
    assert session.num_computed_tokens == 3


def test_changed_session_identity_is_rejected():
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.session_id = "original"
    continuation = DummyRequest("session", prompt_token_ids=[1, 2, 3, 4])
    continuation.session_id = "other"
    with pytest.raises(ValueError, match="identity changed"):
        make_strict_append_update(session, continuation)


def test_multimodal_prefix_identity_and_suffix_offsets():
    mask = torch.tensor([True, False])
    old = _image("image-a", 1, mask)
    session = DummyRequest("session", prompt_token_ids=[1, 2, 2, 3], mm_features=[old])
    session.append_output_token_ids(10)
    session.num_computed_tokens = 4
    prompt = [1, 2, 2, 3, 10, 4, 2, 2, 5]
    changed = DummyRequest(
        "session", prompt_token_ids=prompt, mm_features=[_image("image-b", 1, mask)]
    )
    with pytest.raises(ValueError, match="multimodal"):
        make_strict_append_update(session, changed)
    changed_mask = DummyRequest(
        "session",
        prompt_token_ids=prompt,
        mm_features=[_image("image-a", 1, torch.tensor([False, True]))],
    )
    with pytest.raises(ValueError, match="multimodal"):
        make_strict_append_update(session, changed_mask)
    suffix = _image("image-b", 6)
    full = DummyRequest("session", prompt_token_ids=prompt, mm_features=[old, suffix])
    update = make_strict_append_update(session, full)
    assert update.mm_features[0].mm_position.offset == 1
    assert suffix.mm_position.offset == 6  # incoming request was not modified


def test_existing_streaming_still_discards_final_output_token():
    scheduler = create_scheduler()
    session = DummyRequest("session", prompt_token_ids=[1, 2, 3])
    session.append_output_token_ids([10, 11])
    session.num_computed_tokens = 4
    update = StreamingUpdate.from_request(
        DummyRequest("session", prompt_token_ids=[4, 5])
    )
    assert scheduler._update_request_as_session(session, update)
    assert session.all_token_ids[:] == [1, 2, 3, 10, 4, 5]
    assert session.num_computed_tokens == 4

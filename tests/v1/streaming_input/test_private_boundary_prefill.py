# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private retained state need not materialize an intermediate APC checkpoint."""

from types import SimpleNamespace

import pytest

from tests.v1.streaming_input.test_scheduler_streaming import DummyRequest
from vllm.v1.core.sched.scheduler import Scheduler


def split(p, *, private=True, retained=True, persistent=True, delta=602):
    start = 4352 + p
    req = DummyRequest("private", prompt_token_ids=[1] * (start + delta))
    req.num_computed_tokens = start
    req.persistent_session = persistent
    req.session_rollback_enabled = private
    req.session_reused_tokens = start if retained else 0
    stub = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=2176),
        block_size=2176,
        hash_block_size=16,
        num_hash_lookahead_tokens=0,
        max_num_scheduled_tokens=4096,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        mamba_partial_cache_hit=False,
        mamba_shared_prefix_checkpoint=False,
        mamba_has_prefill_checkpoint_blocks=False,
        mamba_prefill_checkpoint_alignment=None,
    )
    return Scheduler._mamba_block_aligned_split(stub, req, delta)


@pytest.mark.parametrize("p", [0, 512, 1574, 1575, 1664, 1800, 2000, 2175])
def test_private_resume_crosses_in_one_query(p):
    assert split(p) == 602


@pytest.mark.parametrize(
    "kwargs", [dict(private=False), dict(retained=False), dict(persistent=False)]
)
def test_shareable_or_recomputed_state_keeps_canonical_split(kwargs):
    assert split(1821, **kwargs) == 355


def test_noncanonical_private_pages_are_never_shared_through_apc():
    from tests.v1.core.test_mamba_align_chunk_split import (
        ATTN_BLOCK_SIZE,
        _make_hybrid_kv_cache_manager,
    )
    from tests.v1.core.test_prefix_caching import make_request
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash

    init_none_hash(sha256)
    manager = _make_hybrid_kv_cache_manager()
    ids = list(range(3602))
    private = make_request("private", ids, ATTN_BLOCK_SIZE, sha256)
    private.persistent_session = private.session_rollback_enabled = True
    private.prefix_cache_hit_limit = 0
    manager.new_step_starts()
    assert manager.allocate_slots(private, 3602) is not None
    private.num_computed_tokens = 3602
    manager.cache_blocks(private, 3602)
    blocks = manager.get_blocks("private").blocks
    assert all(b.block_hash is None for group in blocks for b in group if not b.is_null)
    observer = make_request("observer", ids, ATTN_BLOCK_SIZE, sha256)
    _, hit, _ = manager.get_computed_blocks(observer)
    assert hit == 0
    # Even a later free may not publish the partial/end-state page.
    manager.free(private)
    _, hit, _ = manager.get_computed_blocks(observer)
    assert hit == 0
    # Public canonical pages remain cacheable: this is not global APC disable.
    public = make_request("public", ids, ATTN_BLOCK_SIZE, sha256)
    for _ in range(2):
        manager.new_step_starts()
        assert manager.allocate_slots(public, 1600) is not None
        public.num_computed_tokens += 1600
        manager.cache_blocks(public, public.num_computed_tokens)
    _, hit, _ = manager.get_computed_blocks(observer)
    assert hit >= 1600
    manager.free(public)


def test_multi_page_resume_keeps_allocator_canonical_advance():
    assert split(1821, delta=4096) == 355

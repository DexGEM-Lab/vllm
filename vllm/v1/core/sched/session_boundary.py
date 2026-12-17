# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-owned block references and request frontier of a parked turn."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.platforms import current_platform
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheGroup

SESSION_MAX_PARKED = 16


def supports_session_rollback(
    config: "VllmConfig", groups: Sequence["KVCacheGroup"]
) -> bool:
    """Only Qwen4's CUDA GDN/PLE/QSA layouts with ordinary (optional MTP) append."""
    return bool(
        config.scheduler_config.enable_session_state_reuse
        and current_platform.is_cuda()
        and config.cache_config.enable_prefix_caching
        and config.cache_config.num_gpu_blocks_override is None
        and (
            config.speculative_config is None
            or config.speculative_config.method == "mtp"
        )
        and {
            "Qwen4ExpForConditionalGeneration",
            "Qwen4MoeForConditionalGeneration",
            "Qwen4ExpForCausalLM",
        }.intersection(config.model_config.architectures)
        and any(group.manager_cls is MambaManager for group in groups)
        and all(
            group.manager_cls
            in (FullAttentionManager, MambaManager, CircularBufferManager)
            and not group.host_resident
            for group in groups
        )
    )


def session_snapshot_reserve(
    config: "VllmConfig", groups: Sequence["KVCacheGroup"]
) -> int:
    if not supports_session_rollback(config, groups):
        return 0
    # One selected page per recurrent layer plus one ring page/layer. The
    # padded sizes are conservative. Allow one extra snapshot during replacement.
    return (config.scheduler_config.max_num_seqs + SESSION_MAX_PARKED + 1) * sum(
        group.page_size_bytes
        for group in groups
        if group.manager_cls in (MambaManager, CircularBufferManager)
    )


@dataclass(slots=True)
class BlockFrontier:
    blocks: list[KVCacheBlock]
    cached: int | None
    mamba_allocated: bool = False
    mamba_last: int | None = None
    mamba_retired: int | None = None
    mamba_resume: int | None = None


@dataclass(slots=True)
class SessionBoundary:
    num_tokens: int
    num_prompt_tokens: int
    num_computed_tokens: int
    output_ids: list[int]
    num_mm_features: int
    num_hashes: int
    num_preemptions: int
    groups: list[BlockFrontier]

    @classmethod
    def capture(cls, request: Request, cache: KVCacheManager) -> "SessionBoundary":
        rid = request.request_id
        groups = []
        for manager in cache.coordinator.single_type_managers:
            blocks = list(manager.req_to_blocks.get(rid, ()))
            manager.block_pool.touch(blocks)
            for block in blocks:
                if not block.is_null:
                    assert not block.session_pin and block.block_hash is None
                    block.session_pin = True
            group = BlockFrontier(blocks, manager.num_cached_block.get(rid))
            if isinstance(manager, MambaManager) and manager.prefix_caching:
                group.mamba_allocated = rid in manager._allocated_block_reqs
                group.mamba_last = manager.last_state_block_idx.get(rid)
                group.mamba_retired = manager._num_retired_blocks.get(rid)
                group.mamba_resume = manager._decode_resume_blocks.get(rid)
            groups.append(group)
        return cls(
            request.num_tokens,
            request.num_prompt_tokens,
            request.num_computed_tokens,
            list(request.output_token_ids),
            len(request.mm_features),
            len(request.block_hashes),
            request.num_preemptions,
            groups,
        )

    def evict_before_append(
        self, request: Request, cache: KVCacheManager, page_size: int
    ) -> list[KVCacheBlock]:
        """Detach both owners' references. The caller fences pool reuse.

        Keep at least R historical tokens, including the page straddling
        the cutoff. Ignore uncomputed accepted tokens and speculative slots.
        """
        pages = request.session_retention_pages
        assert pages is not None
        frontier = min(request.num_computed_tokens, self.num_computed_tokens)
        stop = frontier // page_size - pages
        start = max(
            request.session_qsa_start_page, request.session_retention_head_pages
        )
        if stop <= start:
            return []
        released = []
        for manager, group in zip(cache.coordinator.single_type_managers, self.groups):
            if type(manager) is not FullAttentionManager:
                continue
            assert manager.block_size == page_size
            live = manager.req_to_blocks[request.request_id]
            for i in range(start, stop):
                block = live[i]
                assert block is group.blocks[i] and block.session_pin
                assert not block.is_null and block.block_hash is None
                block.session_pin = False
                live[i] = group.blocks[i] = manager.block_pool.null_block
                released.extend((block, block))
        request.session_qsa_start_page = stop
        return released

    def release(self, cache: KVCacheManager) -> None:
        for manager, group in zip(cache.coordinator.single_type_managers, self.groups):
            for block in group.blocks:
                if not block.is_null:
                    block.session_pin = False
            manager.block_pool.free_blocks(reversed(group.blocks))

    def restore(self, request: Request, cache: KVCacheManager) -> None:
        rid = request.request_id
        for manager, group in zip(cache.coordinator.single_type_managers, self.groups):
            # The checkpoint keeps old pages live even if preemption or a
            # sliding/relocating manager detached them from the active table.
            manager.free(rid)
            manager.block_pool.touch(group.blocks)
            manager.req_to_blocks[rid] = group.blocks.copy()
            if group.cached is not None:
                manager.num_cached_block[rid] = group.cached
            if isinstance(manager, MambaManager) and manager.prefix_caching:
                if group.mamba_allocated:
                    manager._allocated_block_reqs.add(rid)
                if group.mamba_last is not None:
                    manager.last_state_block_idx[rid] = group.mamba_last
                if group.mamba_retired is not None:
                    manager._num_retired_blocks[rid] = group.mamba_retired
                if group.mamba_resume is not None:
                    manager._decode_resume_blocks[rid] = group.mamba_resume

        assert request.prompt_token_ids is not None
        del request.prompt_token_ids[self.num_prompt_tokens :]
        del request._all_token_ids[self.num_tokens :]
        request._output_token_ids.clear()
        request._output_token_ids.extend(self.output_ids)
        del request.mm_features[self.num_mm_features :]
        del request.block_hashes[self.num_hashes :]
        request.num_prompt_tokens = self.num_prompt_tokens
        request.num_computed_tokens = self.num_computed_tokens
        request.num_preemptions = self.num_preemptions
        request.num_output_placeholders = 0
        request.num_output_placeholder_steps = 0
        request.num_stale_output_tokens = 0
        request.spec_token_ids = []
        request.stop_reason = None
        request.session_reused_tokens = self.num_computed_tokens

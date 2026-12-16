# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.worker.gpu.session_state import PersistentSessionState


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_terminal_acceptance_and_queued_step_fence():
    state = PersistentSessionState(3, 100, 128, torch.device("cuda"))
    state.enabled[:2] = True
    state.max_len[:] = 20
    state.stop_mask[0, 9] = True
    mapping = torch.tensor([0, 1, 2], device="cuda")
    total = torch.tensor([10, 18, 1], device="cuda")
    sampled = torch.tensor([[1, 9, 2, 3], [4, 5, 6, 7], [8, 9, 3, 4]], device="cuda")
    counts = torch.tensor([4, 4, 4], dtype=torch.int32, device="cuda")
    rejected = torch.zeros_like(counts)
    terminal = state.clamp_samples(mapping, sampled, counts, rejected, total)
    assert counts.tolist() == [2, 2, 4]  # EOS, budget, ordinary request
    assert rejected.tolist() == [2, 2, 0]
    assert terminal.tolist() == [True, True, False]
    assert not state.retired.any().item()  # terminal drafter must run first
    state.commit_terminal(mapping, terminal)
    counts[:] = 4
    rejected[:] = 0
    terminal = state.clamp_samples(mapping, sampled, counts, rejected, total)
    assert counts.tolist() == [0, 0, 4]
    assert rejected.tolist() == [4, 4, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bias", [1, 2, 3])
@pytest.mark.parametrize("dim_first", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_prefill_materializes_selected_state_inside_same_block(
    bias, dim_first, normalize
):
    from tests.kernels.mamba.test_precopy_mamba_align import (
        CONV_WIDTH,
        MAX_COLS,
        NUM_LAYERS,
        _build_meta,
        _build_state,
    )
    from vllm.v1.worker.mamba_utils import (
        precopy_mamba_align_fused_kernel,
        preprocess_mamba_align_fused_kernel,
    )

    device = torch.device("cuda")
    bt = torch.arange(1, MAX_COLS + 1, dtype=torch.int32, device=device)[None, :]
    state_idx = torch.tensor([1], dtype=torch.int32, device=device)
    accepted = torch.tensor([bias + 1], dtype=torch.int32, device=device)
    computed = torch.tensor([40], dtype=torch.int32, device=device)
    query = torch.tensor([0, 13], dtype=torch.int32, device=device)
    mapping = torch.tensor([0], dtype=torch.int32, device=device)
    src = torch.tensor([-1], dtype=torch.int32, device=device)
    offset = torch.zeros_like(src)
    prefill = torch.tensor([normalize], dtype=torch.bool, device=device)
    preprocess_mamba_align_fused_kernel[(1,)](
        mapping,
        state_idx,
        computed,
        query,
        accepted,
        src,
        offset,
        1,
        BLOCK_SIZE=256,
        MAMBA_BLOCK_SIZE=32,
        normalize_prefill_ptr=prefill,
    )
    assert state_idx.item() == 1
    assert accepted.item() == (1 if normalize else bias + 1)
    assert src.item() == 1 and offset.item() == bias
    convs, ssms = _build_state(MAX_COLS + 1, device, dim_first)
    conv_before = [x.clone() for x in convs]
    ssm_before = [x.clone() for x in ssms]
    meta = _build_meta(convs, ssms, device, dim_first)
    ptrs = torch.tensor([bt.data_ptr()], dtype=torch.int64, device=device)
    precopy_mamba_align_fused_kernel[(1, NUM_LAYERS * 2, 1)](
        state_idx,
        src,
        offset,
        ptrs,
        bt.stride(0),
        *meta,
        mapping,
        1,
        COPY_BLOCK_SIZE=1024,
        CONV_STATE_DIM_FIRST=dim_first,
        normalize_prefill_ptr=prefill,
    )
    for layer in range(NUM_LAYERS):
        expected_conv = conv_before[layer].clone()
        expected_ssm = ssm_before[layer].clone()
        if normalize:
            if dim_first:
                expected_conv[2, :, : CONV_WIDTH - bias] = conv_before[layer][
                    2, :, bias:
                ]
            else:
                expected_conv[2, : CONV_WIDTH - bias] = conv_before[layer][2, bias:]
            expected_ssm[2] = ssm_before[layer][2 + bias]
        assert torch.equal(convs[layer], expected_conv)
        assert torch.equal(ssms[layer], expected_ssm)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_retired_row_addresses_null_pages_without_changing_owned_blocks():
    from vllm.v1.worker.gpu.block_table import BlockTables

    tables = BlockTables([16], 2, 4, [8], torch.device("cuda"))
    tables.append_block_ids(0, ([1, 2, 3, 4],), overwrite=True)
    tables.append_block_ids(1, ([5, 6, 7, 8],), overwrite=True)
    tables.apply_staged_writes()
    owned = tables.block_tables[0].gpu.clone()
    tables.retired_request_mask = torch.tensor([True, False], device="cuda")
    mapping = torch.tensor([0, 1], device="cuda")
    gathered = tables.gather_block_tables(mapping, num_reqs_padded=2)[0]
    assert not gathered[0].any().item()
    assert gathered[1, :4].tolist() == [5, 6, 7, 8]
    query = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    positions = torch.tensor([0, 1, 2, 3], device="cuda")
    slots = tables.compute_slot_mappings(mapping, query, positions, 4)
    assert slots[0].tolist() == [-1, -1, 82, 83]
    assert torch.equal(tables.block_tables[0].gpu, owned)
    tables.retired_request_mask[0] = False
    gathered = tables.gather_block_tables(mapping, num_reqs_padded=2)[0]
    assert gathered[0, :4].tolist() == [1, 2, 3, 4]

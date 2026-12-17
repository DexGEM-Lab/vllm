# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batched hybrid verification must behave like separate rows, even at EOS."""

import pytest
import torch

from vllm.v1.worker.gpu.session_state import PersistentSessionState


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_batched_budget_matches_independent_rows(width):
    device = torch.device("cuda")
    state = PersistentSessionState(width, 100, 128, device)
    state.enabled[:] = True
    state.max_len[:] = 20
    mapping = torch.arange(width, device=device)
    counts = torch.full((width,), 4, dtype=torch.int32, device=device)
    rejected = torch.zeros_like(counts)
    sampled = torch.full((width, 4), 7, dtype=torch.int64, device=device)
    remaining = 1 + torch.arange(width, device=device) % 5
    terminal = state.clamp_samples(mapping, sampled, counts, rejected, 20 - remaining)
    assert counts.tolist() == remaining.clamp_max(4).tolist()
    assert rejected.tolist() == (4 - remaining).clamp_min(0).tolist()
    assert terminal.tolist() == (remaining <= 4).tolist()

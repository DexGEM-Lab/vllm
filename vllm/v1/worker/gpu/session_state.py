# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU terminal fence for strictly-appending sessions under async lookahead.

A terminal sample is clipped before recurrent-state acceptance is published.
After its drafter has consumed the accepted prefix, later queued steps address
only null KV/state pages and publish no output. The CPU can then drain those
steps and recycle the row without advancing the retained sequence.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.core.sched.output import NewRequestData


class PersistentSessionState:
    def __init__(
        self, max_reqs: int, vocab_size: int, max_model_len: int, device: torch.device
    ) -> None:
        self.request_ids: set[str] = set()
        self.vocab_size = vocab_size
        self.max_model_len = max_model_len
        self.enabled = torch.zeros(max_reqs, dtype=torch.bool, device=device)
        self.retired = torch.zeros_like(self.enabled)
        self.max_len = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self.stop_mask = torch.zeros(
            (max_reqs, vocab_size), dtype=torch.bool, device=device
        )

    def add_request(self, index: int, data: NewRequestData) -> None:
        self.enabled[index] = data.persistent_session
        self.retired[index] = False
        if not data.persistent_session:
            self.request_ids.discard(data.req_id)
            return
        self.request_ids.add(data.req_id)
        params = data.sampling_params
        assert params is not None and params.max_tokens is not None
        self.max_len[index] = min(
            data.prompt_len + params.max_tokens, self.max_model_len
        )
        self.stop_mask[index].zero_()
        stops = set(params.stop_token_ids_set)
        if params.eos_token_id is not None:
            stops.add(params.eos_token_id)
        if stops:
            self.stop_mask[index, list(stops)] = True

    def clamp_samples(
        self,
        idx_mapping: torch.Tensor,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        total_len: torch.Tensor,
    ) -> torch.Tensor:
        terminal = torch.empty_like(num_sampled, dtype=torch.bool)
        _clamp_session_samples[(idx_mapping.numel(),)](
            idx_mapping,
            sampled,
            sampled.stride(0),
            num_sampled,
            num_rejected,
            total_len,
            self.enabled,
            self.retired,
            self.max_len,
            self.stop_mask,
            terminal,
            VOCAB_SIZE=self.vocab_size,
            BLOCK=triton.next_power_of_2(sampled.shape[1]),
        )
        return terminal

    def commit_terminal(
        self, idx_mapping: torch.Tensor, terminal: torch.Tensor
    ) -> None:
        # Called after drafting, so that the MTP shifted prefix is materialized
        # by the terminal step itself, but never by a later lookahead step.
        _commit_terminal[(triton.cdiv(idx_mapping.numel(), 256),)](
            idx_mapping, terminal, self.retired, idx_mapping.numel(), BLOCK=256
        )


@triton.jit
def _clamp_session_samples(
    idx_mapping,
    sampled,
    sampled_stride,
    num_sampled,
    num_rejected,
    total_len,
    enabled,
    retired,
    max_len,
    stop_mask,
    terminal,
    VOCAB_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(idx_mapping + row)
    tl.store(terminal + row, False)
    if slot < 0 or not tl.load(enabled + slot):
        return
    count = tl.load(num_sampled + row)
    offsets = tl.arange(0, BLOCK)
    tokens = tl.load(
        sampled + row * sampled_stride + offsets, mask=offsets < count, other=0
    )
    is_stop = tl.load(
        stop_mask + slot * VOCAB_SIZE + tokens,
        mask=(offsets < count) & (tokens >= 0) & (tokens < VOCAB_SIZE),
        other=False,
    )
    first_stop = tl.min(tl.where(is_stop, offsets + 1, count))
    remaining = tl.maximum(tl.load(max_len + slot) - tl.load(total_len + slot), 0)
    accepted = tl.minimum(tl.minimum(count, first_stop), remaining)
    already_retired = tl.load(retired + slot)
    accepted = tl.where(already_retired, 0, accepted)
    rejected = tl.load(num_rejected + row)
    tl.store(num_rejected + row, rejected + count - accepted)
    tl.store(num_sampled + row, accepted)
    has_stop = tl.sum(is_stop.to(tl.int32), 0) > 0
    ended = already_retired | ((count > 0) & (has_stop | (count >= remaining)))
    tl.store(terminal + row, ended)


@triton.jit(do_not_specialize=["num_reqs"])
def _commit_terminal(mapping, terminal, retired, num_reqs, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slots = tl.load(mapping + rows, mask=rows < num_reqs, other=-1)
    ended = tl.load(terminal + rows, mask=rows < num_reqs, other=False)
    tl.store(retired + slots, True, mask=(rows < num_reqs) & (slots >= 0) & ended)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA-only attention address space for private sessions (one view per ubatch)."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _compact_rows(
    table,
    out,
    bases,
    stride,
    out_stride,
    width: tl.constexpr,
    page_size: tl.constexpr,
    TILE: tl.constexpr,
):
    r = tl.program_id(0)
    cols = tl.arange(0, TILE)
    ids = tl.load(table + r * stride + cols, cols < width, other=0)
    first = tl.min(tl.where(ids != 0, cols, TILE), axis=0)
    # Retired and graph-padding rows have no pages.
    first = tl.where(first == TILE, 0, first)
    ids = tl.load(table + r * stride + first + cols, first + cols < width, other=0)
    tl.store(out + r * out_stride + cols, ids, cols < width)
    tl.store(bases + r, first * page_size)


class QSAWindow:
    """Stable CUDA graph inputs. Absolute slot mappings and RoPE stay untouched."""

    def __init__(self, rows, width, page_size, device):
        self.table = torch.empty((rows, width), dtype=torch.int32, device=device)
        self.bases = torch.empty(rows, dtype=torch.int32, device=device)
        self.lengths = torch.empty_like(self.bases)
        self.absolute_lengths: torch.Tensor | None = None
        self.page_size = page_size

    def compact(self, table: torch.Tensor) -> torch.Tensor:
        n, w = table.shape
        out = self.table[:n, :w]
        _compact_rows[(n,)](
            table,
            out,
            self.bases,
            table.stride(0),
            out.stride(0),
            w,
            self.page_size,
            TILE=triton.next_power_of_2(w),
        )
        return out

    def update_lengths(self, absolute: torch.Tensor | None = None) -> torch.Tensor:
        if absolute is not None:
            self.absolute_lengths = absolute
        absolute = self.absolute_lengths
        assert absolute is not None
        n = absolute.shape[0]
        return torch.sub(absolute, self.bases[:n], out=self.lengths[:n])

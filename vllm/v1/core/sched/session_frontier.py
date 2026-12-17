# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Incremental scheduler-owned digest of accepted session boundaries."""

import hashlib
import json
import struct
from typing import TYPE_CHECKING

from vllm.v1.session_profile import profile

if TYPE_CHECKING:
    from vllm.v1.request import Request

FRONTIER_ARG = "skydive_session_frontier"


@profile("frontier_commit")
def commit_frontier(request: "Request") -> None:
    """Hash only newly accepted IDs/features; opening hashes its initial prefix."""
    previous = request.session_frontier
    seed = (
        bytes.fromhex(previous)
        if previous
        else hashlib.sha256(request.request_id.encode()).digest()
    )
    h = hashlib.sha256(b"skydive-session-frontier\x01" + seed)
    ids = request.all_token_ids[request.session_frontier_len :]
    features = request.mm_features[request.session_frontier_mm :]
    h.update(struct.pack("<QQQ", request.session_frontier_len, len(ids), len(features)))
    h.update(struct.pack(f"<{len(ids)}I", *ids))
    for feature in features:
        request.session_mm_counts[feature.modality] = (
            request.session_mm_counts.get(feature.modality, 0) + 1
        )
        p = feature.mm_position
        data = json.dumps(
            [feature.modality, feature.identifier, p.offset, p.length],
            separators=(",", ":"),
        ).encode()
        h.update(struct.pack("<I", len(data)))
        h.update(data)
    request.session_frontier = h.hexdigest()
    request.session_frontier_len = request.num_tokens
    request.session_frontier_mm = len(request.mm_features)

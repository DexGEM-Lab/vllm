# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validation and suffix construction for strictly appending sessions."""

from dataclasses import replace

import torch

from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.v1.request import Request, StreamingUpdate
from vllm.v1.session_profile import profile


def _same_feature(a: MultiModalFeatureSpec, b: MultiModalFeatureSpec) -> bool:
    x, y = a.mm_position, b.mm_position
    if (
        a.modality != b.modality
        or a.identifier != b.identifier
        or not a.identifier
        or x.offset != y.offset
        or x.length != y.length
    ):
        return False
    if x.is_embed is None or y.is_embed is None:
        return x.is_embed is None and y.is_embed is None
    return torch.equal(x.is_embed, y.is_embed)


@profile("strict_delta")
def make_strict_append_update(
    session: Request, continuation: Request
) -> StreamingUpdate:
    """Validate the complete new prompt and return a delta-only stream update.

    No request is mutated on validation failure. All accepted output IDs,
    including the final sampled-but-uncomputed token, belong to the prefix.
    Processor feature identifiers and placement are checked because equal image
    placeholder token IDs alone do not imply identical multimodal input.
    """
    if session.request_id != continuation.request_id:
        raise ValueError("request id does not match session")
    if session.session_id != continuation.session_id:
        raise ValueError("session identity changed")
    if (
        session.prompt_embeds is not None
        or continuation.prompt_embeds is not None
        or session.prompt_is_token_ids is not None
        or continuation.prompt_is_token_ids is not None
        or continuation.prompt_token_ids is None
    ):
        raise ValueError("strict append requires token-id prompts")
    if session.lora_request != continuation.lora_request or (
        session.cache_salt != continuation.cache_salt
    ):
        raise ValueError("session model context changed")
    prefix_len = session.num_tokens
    prompt = continuation.prompt_token_ids
    if len(prompt) <= prefix_len or prompt[:prefix_len] != session.all_token_ids[:]:
        raise ValueError("new prompt is not a strict extension of the session")
    old_features = session.mm_features
    full_features = continuation.mm_features
    if len(full_features) < len(old_features) or any(
        not _same_feature(a, b) for a, b in zip(old_features, full_features)
    ):
        raise ValueError("retained multimodal features changed")
    suffix_features = []
    for feature in full_features[len(old_features) :]:
        pos = feature.mm_position
        if pos.offset < prefix_len:
            raise ValueError("new multimodal feature overlaps retained prefix")
        suffix_features.append(
            replace(feature, mm_position=replace(pos, offset=pos.offset - prefix_len))
        )
    update = StreamingUpdate.from_request(continuation)
    if update is None:
        raise ValueError("continuation must be resumable")
    update.prompt_token_ids = prompt[prefix_len:]
    update.mm_features = suffix_features
    update.preserve_final_output_token = True
    return update

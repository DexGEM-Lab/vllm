# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in append timeline; CUDA events are polled, never synchronized.

VLLM_SESSION_PROFILE=/path/prefix writes one JSONL file per process. Times use
system monotonic seconds, permitting a loopback client on the same host to join
frontend, scheduler and worker spans. Intended for single-request experiments,
not attribution in mixed batches. No wrappers are installed when disabled.
"""

import functools
import inspect
import json
import os
import time
from threading import RLock

_PREFIX = os.environ.get("VLLM_SESSION_PROFILE")
_pending = []
_file = None
_lock = RLock()


def _write(row):
    global _file
    with _lock:
        if _file is None:
            _file = open(f"{_PREFIX}-{os.getpid()}.jsonl", "a", buffering=1)  # noqa: SIM115
        _file.write(json.dumps(row) + "\n")


def _drain():
    # UniProcExecutor may execute the worker while the scheduler consumes an
    # older output on another thread. Keep query+pop atomic across both.
    with _lock:
        while _pending and _pending[0][2].query():
            row, start, end = _pending.pop(0)
            row["cuda_ms"] = start.elapsed_time(end)
            _write(row)


def enqueue_events(row, start, end):
    with _lock:
        _pending.append((row, start, end))


def profile(stage, *, cuda=False):
    def decorate(fn):
        if not _PREFIX:
            return fn

        def begin(args, kwargs):
            _drain()
            row = {"stage": stage, "start": time.monotonic()}
            for arg in args:
                if hasattr(arg, "num_scheduled_tokens"):
                    row["step"] = arg.profile_step
                    row["request_tokens"] = dict(arg.num_scheduled_tokens)
                    row["requests"] = list(arg.num_scheduled_tokens)
                    row["tokens"] = arg.total_num_scheduled_tokens
                    break
            events = None
            if cuda:
                import torch

                events = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                events[0].record()
            return row, events

        def end(row, events):
            if events:
                events[1].record()
            row["end"] = time.monotonic()
            if events:
                with _lock:
                    _pending.append((row, *events))
            else:
                _write(row)

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrap(*args, **kwargs):
                row, events = begin(args, kwargs)
                try:
                    return await fn(*args, **kwargs)
                finally:
                    end(row, events)

            return async_wrap

        @functools.wraps(fn)
        def wrap(*args, **kwargs):
            if kwargs.get("dummy_run", False):
                return fn(*args, **kwargs)
            if cuda:
                import torch

                if torch.cuda.is_current_stream_capturing():
                    return fn(*args, **kwargs)
            row, events = begin(args, kwargs)
            try:
                return fn(*args, **kwargs)
            finally:
                end(row, events)

        return wrap

    return decorate


def mark(stage, **metadata):
    if _PREFIX:
        _drain()
        _write({"stage": stage, "start": time.monotonic(), **metadata})

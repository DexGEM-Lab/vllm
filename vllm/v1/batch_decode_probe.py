# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU verification probe. No synchronization during latency runs.

Writing N to `<dir>/sample-width` enables Kineto on the next 20 pure decode
forwards of actual width N. Captures do not include the subsequent drafter;
step CUDA timing does, and uses deferred events during the latency experiment.
"""

import gzip
import json
import os
import time
from collections import Counter
from pathlib import Path

DIRECTORY = os.getenv("VLLM_BATCH_DECODE_PROBE")
_counts = Counter()
_profiler = None
_width = 0
_next_check = 0.0
_current = None


def start(step):
    global _current
    import torch

    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    _current = (step, ev, time.monotonic())


def end():
    global _current
    if _current is None:
        return
    import torch

    from vllm.v1.session_profile import enqueue_events

    step, ev, ts = _current
    _current = None
    done = torch.cuda.Event(enable_timing=True)
    done.record()
    enqueue_events(
        dict(stage="decode_step", step=step, start=ts, end=time.monotonic()), ev, done
    )


def profile_forward(batch, step, mode):
    global _profiler, _width, _next_check
    if time.monotonic() >= _next_check:
        _next_check = time.monotonic() + 0.25
        try:
            _width = int((Path(DIRECTORY) / "sample-width").read_text())
        except FileNotFoundError:
            _width = 0
    if batch.has_prefill or batch.num_reqs != _width or _counts[_width] >= 20:
        return False
    import torch

    prof = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    )
    prof.start()
    _profiler = prof, step, mode
    return True


def finish_forward():
    global _profiler
    prof, step, mode = _profiler
    _profiler = None
    prof.stop()
    # Inspect GPU kernel events, not inclusive operator CPU or device totals.
    directory = Path(DIRECTORY)
    path = directory / f"trace-{_width}-{step}.json"
    prof.export_chrome_trace(str(path))
    data = path.read_bytes()
    kernels = Counter()
    for event in json.loads(data)["traceEvents"]:
        if event.get("cat", "").lower() == "kernel" and event.get("ph") == "X":
            kernels[event["name"]] += event["dur"]
    if not kernels:
        raise RuntimeError(f"Kineto returned no CUDA kernels: {path}")
    if _counts[_width] == 0:
        path.with_suffix(".json.gz").write_bytes(gzip.compress(data, compresslevel=1))
    path.unlink()
    with (directory / "kernels.jsonl").open("a") as f:
        print(
            json.dumps(dict(n=_width, step=step, mode=mode, kernel_us=kernels)), file=f
        )
    _counts[_width] += 1

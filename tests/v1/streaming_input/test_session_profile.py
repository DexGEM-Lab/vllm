# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The debug timeline must not add a device synchronization to the hot path."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace


def load(monkeypatch, tmp_path, enabled=True):
    monkeypatch.delenv("VLLM_SESSION_PROFILE", raising=False)
    if enabled:
        monkeypatch.setenv("VLLM_SESSION_PROFILE", str(tmp_path / "trace"))
    path = Path(__file__).parents[3] / "vllm/v1/session_profile.py"
    spec = importlib.util.spec_from_file_location("session_profile_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_disabled_returns_original(monkeypatch, tmp_path):
    p = load(monkeypatch, tmp_path, False)

    def f():
        return 3

    assert p.profile("test", cuda=True)(f) is f
    assert not list(tmp_path.iterdir())


def test_cpu_and_async_spans(monkeypatch, tmp_path):
    import asyncio

    p = load(monkeypatch, tmp_path)

    @p.profile("sync")
    def f():
        return 3

    @p.profile("async")
    async def g():
        return 4

    assert f() == 3
    assert asyncio.run(g()) == 4
    rows = [
        json.loads(line)
        for line in next(tmp_path.glob("trace-*")).read_text().splitlines()
    ]
    assert [r["stage"] for r in rows] == ["sync", "async"]
    assert all(r["end"] >= r["start"] for r in rows)


def test_cuda_events_are_only_polled(monkeypatch, tmp_path):
    import sys

    p = load(monkeypatch, tmp_path)

    class Event:
        ready = False

        def __init__(self, **kwargs):
            pass

        def record(self):
            pass

        def query(self):
            return self.ready

        def elapsed_time(self, other):
            return 2.5

        # No synchronize method: calling it is a test failure.

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(Event=Event, is_current_stream_capturing=lambda: False)
        ),
    )

    @p.profile("gpu", cuda=True)
    def f():
        return 3

    assert f() == 3
    assert len(p._pending) == 1
    assert not list(tmp_path.iterdir())
    Event.ready = True
    p.mark("flush")
    rows = [
        json.loads(line)
        for line in next(tmp_path.glob("trace-*")).read_text().splitlines()
    ]
    assert rows[0]["cuda_ms"] == 2.5


def test_worker_and_scheduler_can_drain_concurrently(monkeypatch, tmp_path):
    import time
    from concurrent.futures import ThreadPoolExecutor

    p = load(monkeypatch, tmp_path)

    class Ready:
        def query(self):
            time.sleep(0.01)  # Driver calls may release the GIL.
            return True

        def elapsed_time(self, other):
            return 1.0

    p._pending.append(({"stage": "one"}, Ready(), Ready()))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda _: p._drain(), range(2)))
    rows = next(tmp_path.glob("trace-*")).read_text().splitlines()
    assert len(rows) == 1
    assert not p._pending

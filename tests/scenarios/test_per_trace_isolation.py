"""
Regression tests for cross-talk ("串图") between concurrent requests.

Repro of the bug: every traced call is emitted to one global logger handled by a
single *stateful* ``MermaidFormatter`` that buffers/collapses events keyed only
by ``(source, target, action, is_return)`` -- it does not look at ``trace_id``.
Under concurrency the events of different requests (and their background tasks /
errors) interleave through that one formatter into one file, so user A's steps
leak into user B's diagram.

The fix: ``configure_flow(per_trace=True)`` routes each event into a bucket keyed
by ``event.trace_id`` and atomically rewrites that trace's own complete
``<trace_id>.mmd`` after every event. These tests run two requests concurrently
(interleaved on purpose) and assert each diagram contains only its own events.
"""

import asyncio
import logging
import threading
import time
from pathlib import Path

import pytest

from mermaid_trace import configure_flow, trace, trace_registry
from mermaid_trace.core.context import LogContext


@pytest.fixture(autouse=True)
def _reset_isolation_state() -> None:
    """Isolate the module-level registry and flow logger between tests."""
    trace_registry.reset()
    yield
    trace_registry.reset()
    # Drop any per-trace handler we attached so it cannot affect other tests.
    logging.getLogger("mermaid_trace.flow").handlers.clear()


# --- Functions under trace. The decorator reads trace_registry.enabled lazily
# --- at call time, so defining them at import time (registry disabled) is fine.
@trace
def leaf_ok(x: int) -> int:
    return x * 2


@trace
def leaf_boom() -> None:
    raise ValueError("boom-in-A")


@trace
def request_a() -> str:
    leaf_ok(1)
    time.sleep(0.01)  # widen the interleaving window with request_b
    try:
        leaf_boom()  # error must land in A's diagram, never B's
    except ValueError:
        pass
    return "result-A-done"


@trace
def request_b() -> str:
    leaf_ok(2)
    time.sleep(0.01)
    leaf_ok(3)
    return "result-B-done"


def _run_in_request(fn, trace_id: str, sink: dict, key: str) -> None:
    # Each thread gets its own context; the outer scope fixes the request's
    # trace_id (as an HTTP middleware would from a header).
    with LogContext.scope({"trace_id": trace_id}):
        sink[key] = fn()


def test_concurrent_requests_do_not_cross_talk(tmp_path: Path) -> None:
    configure_flow(
        str(tmp_path / "overview.mmd"),
        per_trace=True,
        per_trace_dir=str(tmp_path),
        async_mode=False,
    )

    results: dict = {}
    threads = [
        threading.Thread(target=_run_in_request, args=(request_a, "A", results, "a")),
        threading.Thread(target=_run_in_request, args=(request_b, "B", results, "b")),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results["a"] == "result-A-done"
    assert results["b"] == "result-B-done"

    a = (tmp_path / "A.mmd").read_text(encoding="utf-8")
    b = (tmp_path / "B.mmd").read_text(encoding="utf-8")

    # Each file is a self-contained, complete diagram.
    for content in (a, b):
        assert content.startswith("sequenceDiagram")
        assert content.endswith("\n")

    # A's unique markers appear only in A; B's only in B. This is the core
    # anti-cross-talk assertion.
    assert "result-A-done" in a and "result-A-done" not in b
    assert "boom-in-A" in a and "boom-in-A" not in b
    assert "result-B-done" in b and "result-B-done" not in a


def test_async_mode_isolation(tmp_path: Path) -> None:
    """Same isolation guarantee when events flow through the async queue and are
    written from the QueueListener thread (cross-thread bucketing by trace_id).
    This is the case where a naive 'flush on refcount==0' would drop trailing
    events; rewriting on every event keeps each file complete and isolated."""
    from mermaid_trace.handlers.async_handler import AsyncMermaidHandler

    logger = configure_flow(
        str(tmp_path / "overview.mmd"),
        per_trace=True,
        per_trace_dir=str(tmp_path),
        async_mode=True,
    )

    results: dict = {}
    threads = [
        threading.Thread(target=_run_in_request, args=(request_a, "A", results, "a")),
        threading.Thread(target=_run_in_request, args=(request_b, "B", results, "b")),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Drain the async queue and flush all buckets to disk.
    for h in list(logger.handlers):
        if isinstance(h, AsyncMermaidHandler):
            h.stop()

    a = (tmp_path / "A.mmd").read_text(encoding="utf-8")
    b = (tmp_path / "B.mmd").read_text(encoding="utf-8")
    assert "result-A-done" in a and "result-A-done" not in b
    assert "boom-in-A" in a and "boom-in-A" not in b
    assert "result-B-done" in b and "result-B-done" not in a


def test_default_mode_is_unaffected(tmp_path: Path) -> None:
    """With per_trace defaulting to False, no per-trace files are written and
    the single-file overview behaves exactly as before."""
    configure_flow(str(tmp_path / "flow.mmd"))  # per_trace defaults to False

    assert trace_registry.enabled is False

    with LogContext.scope({"trace_id": "Z"}):
        leaf_ok(5)

    assert not (tmp_path / "Z.mmd").exists()
    assert (tmp_path / "flow.mmd").exists()  # overview still produced


@pytest.mark.asyncio
async def test_fire_and_forget_task_joins_originating_trace(tmp_path: Path) -> None:
    """A background task started but NOT awaited by the request must end up in
    the originating request's diagram (not lost, not in another trace)."""
    configure_flow(
        str(tmp_path / "overview.mmd"),
        per_trace=True,
        per_trace_dir=str(tmp_path),
        async_mode=False,
    )

    @trace
    async def background_step() -> str:
        await asyncio.sleep(0.02)
        return "bg-step-done"

    @trace
    async def main_request():
        # Fire-and-forget: create the task but return before it finishes. The
        # task inherits the request's trace_id via the copied context.
        task = asyncio.create_task(background_step())
        return "main-done", task

    async with LogContext.ascope({"trace_id": "FF"}):
        result, task = await main_request()
    assert result == "main-done"

    # The request has returned; the background task is still running.
    await task

    ff = (tmp_path / "FF.mmd").read_text(encoding="utf-8")
    assert ff.startswith("sequenceDiagram") and ff.endswith("\n")
    assert "main-done" in ff
    assert "bg-step-done" in ff  # background events joined the SAME diagram

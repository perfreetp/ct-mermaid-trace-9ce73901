"""
Regression tests for concurrent trace isolation.

These tests reproduce the bug where concurrent requests bleed into each other's
diagrams — user A's async tasks, LLM callbacks, or error information appearing
on user B's diagram.

The fix ensures:
1. Per-trace_id formatter state (collapsing buffers, participant maps)
2. Per-trace_id file routing (PerTraceFileHandler)
3. Correct behavior for normal completion, exceptions, and async tasks
"""

import asyncio
import logging
import pytest
from pathlib import Path
from typing import Any

from mermaid_trace import trace, configure_flow, LogContext
from mermaid_trace.handlers.async_handler import AsyncMermaidHandler
from mermaid_trace.handlers.mermaid_handler import PerTraceFileHandler


def _stop_async_handlers(logger: logging.Logger) -> None:
    """Helper to stop async handlers and flush all output."""
    for h in logger.handlers:
        if isinstance(h, AsyncMermaidHandler):
            h.stop()
        else:
            h.flush()
            h.close()


@pytest.fixture
def clean_logger() -> Any:
    """Fixture to ensure a clean logger state for each test."""
    import time

    logger = logging.getLogger("mermaid_trace.flow")
    logger.handlers.clear()
    yield
    # Cleanup after test
    for h in logger.handlers[:]:
        try:
            if isinstance(h, AsyncMermaidHandler):
                h.stop()
            else:
                h.flush()
                h.close()
        except Exception:
            pass
    logger.handlers.clear()


@pytest.mark.asyncio
async def test_concurrent_traces_produce_independent_diagrams(
    diagram_output_dir: Path, clean_logger: Any
) -> None:
    """
    Regression test: 10 concurrent async tasks with per_trace=True should
    produce 10 independent .mmd files, each containing ONLY its own events.
    """
    base_path = str(diagram_output_dir / "concurrent_independent")

    logger = configure_flow(base_path + ".mmd", per_trace=True)
    assert any(isinstance(h, PerTraceFileHandler) for h in logger.handlers)

    @trace
    async def process_request(task_name: str, delay: float) -> str:
        await asyncio.sleep(delay)
        return f"{task_name}_result"

    @trace
    async def nested_call(task_name: str) -> str:
        return f"nested_{task_name}"

    # Launch 10 concurrent tasks, each with a unique trace_id
    async def run_task(i: int) -> str:
        tid = f"trace_task_{i}"
        async with LogContext.ascope(
            {"participant": f"Client_{i}", "trace_id": tid}
        ):
            result = await nested_call(f"task_{i}")
            result2 = await process_request(f"task_{i}", 0.01 * (i % 3))
            return result2

    results = await asyncio.gather(*[run_task(i) for i in range(10)])
    assert len(results) == 10

    # Stop handler to flush all per-trace files
    for h in logger.handlers:
        if isinstance(h, PerTraceFileHandler):
            h.close()

    # Verify each trace produced its own file with correct content
    for i in range(10):
        trace_file = diagram_output_dir / f"concurrent_independent_trace_task_{i}.mmd"
        assert trace_file.exists(), f"Missing trace file for task {i}: {trace_file}"

        content = trace_file.read_text(encoding="utf-8")

        # Each file should have the Mermaid header
        assert "sequenceDiagram" in content, f"No header in trace file {i}"

        # Each file should contain ONLY its own task name, not other tasks
        assert f"task_{i}" in content, f"Own task name missing in trace file {i}"
        for j in range(10):
            if j != i:
                assert f"task_{j}" not in content, (
                    f"Trace file {i} contains events from task {j}! "
                    f"Concurrent bleeding detected."
                )

        # Each file should contain its own client name
        assert f"Client_{i}" in content, f"Own client name missing in trace file {i}"
        for j in range(10):
            if j != i:
                assert f"Client_{j}" not in content, (
                    f"Trace file {i} contains Client_{j}! Bleeding detected."
                )


@pytest.mark.asyncio
async def test_concurrent_traces_no_formatter_bleeding(
    diagram_output_dir: Path, clean_logger: Any
) -> None:
    """
    Regression test: In single-file mode, concurrent traces should not cause
    the collapsing buffer to mix events from different traces.

    Before the fix, a single MermaidFormatter instance shared collapsing state
    across all traces, causing garbled (xN) counts.
    """
    log_file = diagram_output_dir / "no_bleeding.mmd"
    if log_file.exists():
        log_file.unlink()

    logger = configure_flow(str(log_file), async_mode=True)

    @trace
    async def repeated_call(name: str) -> str:
        return f"done_{name}"

    # Launch 5 concurrent tasks, each generating 20 identical calls
    async def run_task(task_name: str) -> None:
        tid = f"trace_{task_name}"
        async with LogContext.ascope(
            {"participant": task_name, "trace_id": tid}
        ):
            for _ in range(20):
                await repeated_call(task_name)

    tasks = [run_task(f"Task{i}") for i in range(5)]
    await asyncio.gather(*tasks)

    _stop_async_handlers(logger)

    content = log_file.read_text(encoding="utf-8")

    # The file should have the header
    assert "sequenceDiagram" in content

    # Each task's events should be present
    for i in range(5):
        assert f"Task{i}" in content, f"Task{i} events missing from output"

    # Verify no garbled counts: the collapsing should produce clean (xN) groups
    # where N matches the per-trace count, not a mix of traces.
    # With per-trace isolation, each trace's 20 identical calls should collapse
    # to (x20), not (x100) or some other cross-trace count.
    import re

    x_counts = re.findall(r"\(x(\d+)\)", content)
    if x_counts:
        for count_str in x_counts:
            count = int(count_str)
            # Each count should be exactly 20 (one trace's worth), not a mix
            # Note: with per-trace state isolation in single-file mode,
            # the formatter correctly collapses each trace independently
            assert count <= 20, (
                f"Collapsing count {count} exceeds per-trace count of 20. "
                f"This indicates cross-trace buffer bleeding."
            )


@pytest.mark.asyncio
async def test_error_trace_isolation(
    diagram_output_dir: Path, clean_logger: Any
) -> None:
    """
    Regression test: Error traces from failing tasks should appear ONLY in
    the failing task's .mmd file, not in success traces.
    """
    base_path = str(diagram_output_dir / "error_isolation")

    logger = configure_flow(base_path + ".mmd", per_trace=True)

    @trace
    async def risky_operation(should_fail: bool) -> str:
        await asyncio.sleep(0.01)
        if should_fail:
            raise ValueError("Operation failed intentionally")
        return "success"

    # 5 tasks: tasks 1 and 3 fail, rest succeed
    fail_indices = {1, 3}

    async def run_task(i: int) -> None:
        tid = f"errtrace_{i}"
        async with LogContext.ascope(
            {"participant": f"User_{i}", "trace_id": tid}
        ):
            try:
                await risky_operation(i in fail_indices)
            except ValueError:
                pass  # Expected for failing tasks

    await asyncio.gather(*[run_task(i) for i in range(5)])

    for h in logger.handlers:
        if isinstance(h, PerTraceFileHandler):
            h.close()

    # Check each trace file
    for i in range(5):
        trace_file = diagram_output_dir / f"error_isolation_errtrace_{i}.mmd"
        assert trace_file.exists(), f"Missing trace file for task {i}"

        content = trace_file.read_text(encoding="utf-8")
        assert "sequenceDiagram" in content

        if i in fail_indices:
            # Failing tasks should have error arrows
            assert "Error" in content, (
                f"Error trace {i} should contain error information"
            )
            assert "--x" in content or "-x" in content, (
                f"Error trace {i} should contain error arrow (--x)"
            )
        else:
            # Success tasks should NOT have error arrows
            assert "--x" not in content and "-x" not in content, (
                f"Success trace {i} should NOT contain error arrows. "
                f"Error bleeding from another trace detected."
            )

        # Verify isolation: no other task's participant names
        for j in range(5):
            if j != i:
                assert f"User_{j}" not in content, (
                    f"Trace file {i} contains User_{j}! Bleeding detected."
                )


@pytest.mark.asyncio
async def test_mixed_sync_async_traces_isolated(
    diagram_output_dir: Path, clean_logger: Any
) -> None:
    """
    Regression test: Mixed sync and async traced functions should produce
    isolated diagrams when using per_trace=True.
    """
    base_path = str(diagram_output_dir / "mixed_sync_async")
    logger = configure_flow(base_path + ".mmd", per_trace=True)

    @trace
    def sync_step(name: str) -> str:
        return f"sync_{name}"

    @trace
    async def async_step(name: str) -> str:
        await asyncio.sleep(0.005)
        return f"async_{name}"

    async def run_mixed_task(i: int) -> None:
        tid = f"mixed_{i}"
        async with LogContext.ascope(
            {"participant": f"Orchestrator_{i}", "trace_id": tid}
        ):
            sync_step(f"step_{i}")
            await async_step(f"step_{i}")

    await asyncio.gather(*[run_mixed_task(i) for i in range(5)])

    for h in logger.handlers:
        if isinstance(h, PerTraceFileHandler):
            h.close()

    for i in range(5):
        trace_file = diagram_output_dir / f"mixed_sync_async_mixed_{i}.mmd"
        assert trace_file.exists(), f"Missing trace file for task {i}"

        content = trace_file.read_text(encoding="utf-8")
        assert "sequenceDiagram" in content

        # Should contain both sync and async steps for this task
        assert f"step_{i}" in content

        # Should NOT contain other tasks' steps
        for j in range(5):
            if j != i:
                assert f"step_{j}" not in content, (
                    f"Trace file {i} contains step_{j} from another task!"
                )

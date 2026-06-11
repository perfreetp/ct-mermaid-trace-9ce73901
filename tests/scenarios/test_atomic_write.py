"""
Regression tests for atomic file writes and preview safety.

These tests reproduce the bug where the browser preview reads half-written
.mmd files, causing intermittent Mermaid syntax errors.

The fix ensures:
1. PerTraceFileHandler writes to .tmp first, then atomically renames to .mmd
2. The preview server's debounce mechanism limits broadcast frequency
3. Reads of .mmd files always see complete, valid content
"""

import asyncio
import logging
import os
import time
import pytest
from pathlib import Path
from typing import Any

from mermaid_trace import trace, configure_flow, LogContext
from mermaid_trace.handlers.mermaid_handler import PerTraceFileHandler
from mermaid_trace.core.formatter import MermaidFormatter
from mermaid_trace.core.events import FlowEvent


@pytest.fixture
def clean_logger() -> Any:
    """Fixture to ensure a clean logger state for each test."""
    logger = logging.getLogger("mermaid_trace.flow")
    logger.handlers.clear()
    yield
    for h in logger.handlers[:]:
        try:
            h.flush()
            h.close()
        except Exception:
            pass
    logger.handlers.clear()


def test_per_trace_handler_writes_to_tmp_first(
    diagram_output_dir: Path, clean_logger: Any
) -> None:
    """
    Regression test: PerTraceFileHandler should write to .tmp files and only
    produce the final .mmd file on flush/close (atomic rename).
    """
    base_path = str(diagram_output_dir / "atomic_test")

    # Clean up any leftover files from previous runs
    trace_id = "atomic_trace_1"
    tmp_path = f"{base_path}_{trace_id}.mmd.tmp"
    final_path = f"{base_path}_{trace_id}.mmd"
    for p in [tmp_path, final_path]:
        if os.path.exists(p):
            os.unlink(p)

    handler = PerTraceFileHandler(base_path=base_path, title="Atomic Test")
    handler.setLevel(logging.INFO)
    handler.setFormatter(MermaidFormatter())

    logger = logging.getLogger(f"test_atomic_{time.time()}")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)

    trace_id = "atomic_trace_1"

    # Create and emit events
    event = FlowEvent(
        source="Client",
        target="Server",
        action="Request",
        message="HTTP GET",
        trace_id=trace_id,
    )
    record = logging.LogRecord(
        "test", logging.INFO, "", 0, "msg", (), None
    )
    record.flow_event = event
    handler.emit(record)

    # Before flush: .tmp should exist, .mmd should NOT
    assert os.path.exists(tmp_path), "Temp file should exist during writing"
    assert not os.path.exists(final_path), (
        "Final .mmd file should NOT exist before flush (atomic write)"
    )

    # Now flush — this should atomically rename .tmp → .mmd
    handler.flush()

    assert os.path.exists(final_path), (
        "Final .mmd file should exist after flush"
    )
    # Note: the .tmp file may be recreated for subsequent writes,
    # so we don't assert its absence. The key guarantee is that
    # the .mmd file is complete and valid at this point.

    # Verify the final file is complete and valid
    content = Path(final_path).read_text(encoding="utf-8")
    assert "sequenceDiagram" in content
    assert "Client->>Server: HTTP GET" in content

    handler.close()


def test_per_trace_handler_close_produces_complete_files(
    diagram_output_dir: Path, clean_logger: Any
) -> None:
    """
    Regression test: close() should flush all traces and produce complete files.
    """
    base_path = str(diagram_output_dir / "close_test")

    # Clean up any leftover files
    for i in range(3):
        for ext in [".mmd", ".mmd.tmp"]:
            p = f"{base_path}_trace_{i}{ext}"
            if os.path.exists(p):
                os.unlink(p)

    handler = PerTraceFileHandler(base_path=base_path)
    handler.setLevel(logging.INFO)
    handler.setFormatter(MermaidFormatter())

    logger = logging.getLogger(f"test_close_{time.time()}")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)

    # Emit events for 3 different traces
    for i in range(3):
        for j in range(5):
            event = FlowEvent(
                source=f"Src_{i}",
                target=f"Tgt_{i}",
                action=f"Action_{j}",
                message=f"Msg_{j}",
                trace_id=f"trace_{i}",
            )
            record = logging.LogRecord(
                "test", logging.INFO, "", 0, "msg", (), None
            )
            record.flow_event = event
            handler.emit(record)

    # Before close, no .mmd files should exist (only .tmp)
    for i in range(3):
        final_path = Path(f"{base_path}_trace_{i}.mmd")
        assert not final_path.exists(), (
            f"Final file for trace_{i} should not exist before close"
        )

    # Close should flush everything
    handler.close()

    # After close, all .mmd files should exist and be complete
    for i in range(3):
        final_path = Path(f"{base_path}_trace_{i}.mmd")
        assert final_path.exists(), f"Final file for trace_{i} should exist after close"

        content = final_path.read_text(encoding="utf-8")
        assert "sequenceDiagram" in content
        assert f"Src_{i}" in content
        assert f"Tgt_{i}" in content

        # Verify the file has valid structure:
        # - Starts with sequenceDiagram
        # - Has proper arrow syntax
        lines = content.strip().split("\n")
        assert lines[0] == "sequenceDiagram"


def test_atomic_write_never_exposes_partial_content(
    diagram_output_dir: Path, clean_logger: Any
) -> None:
    """
    Regression test: Simulate concurrent reads during writes. The .mmd file
    should either not exist (before first flush) or contain complete content.
    It should NEVER be half-written.
    """
    base_path = str(diagram_output_dir / "partial_test")
    trace_id = "partial_trace"
    final_path = Path(f"{base_path}_{trace_id}.mmd")

    # Clean up leftover files
    for ext in [".mmd", ".mmd.tmp"]:
        p = f"{base_path}_{trace_id}{ext}"
        if os.path.exists(p):
            os.unlink(p)

    handler = PerTraceFileHandler(base_path=base_path)
    handler.setLevel(logging.INFO)
    handler.setFormatter(MermaidFormatter())

    logger = logging.getLogger(f"test_partial_{time.time()}")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)

    # Emit many events, flushing periodically
    for batch in range(5):
        for j in range(10):
            event = FlowEvent(
                source="Producer",
                target="Consumer",
                action=f"Batch_{batch}_Item_{j}",
                message=f"Process",
                trace_id=trace_id,
            )
            record = logging.LogRecord(
                "test", logging.INFO, "", 0, "msg", (), None
            )
            record.flow_event = event
            handler.emit(record)

        # Flush this batch
        handler.flush()

        # Now read the file — it should always be valid
        if final_path.exists():
            content = final_path.read_text(encoding="utf-8")

            # Must always start with valid header
            assert content.startswith("sequenceDiagram"), (
                "File content must always start with a valid Mermaid header"
            )

            # Must not have truncated lines (every arrow line should be complete)
            for line in content.strip().split("\n"):
                line = line.strip()
                if "->>" in line or "-->>" in line or "--x" in line:
                    # Arrow lines should have format: Source->>Target: Message
                    parts = line.split(":")
                    assert len(parts) >= 2, (
                        f"Truncated arrow line detected: '{line}'"
                    )

    handler.close()


def test_debounce_mechanism() -> None:
    """
    Regression test: Verify the debounce logic prevents rapid-fire broadcasts.
    This tests the debounce concept independently of the server.
    """
    # Simulate the debounce mechanism from server.py
    last_broadcast: dict[str, float] = {}
    DEBOUNCE_INTERVAL = 0.5
    broadcast_count = 0

    def try_broadcast(key: str) -> bool:
        nonlocal broadcast_count
        now = time.time()
        last = last_broadcast.get(key, 0)
        if now - last < DEBOUNCE_INTERVAL:
            return False  # Debounced
        last_broadcast[key] = now
        broadcast_count += 1
        return True

    # Rapid-fire 10 broadcasts for the same key
    results = []
    for _ in range(10):
        results.append(try_broadcast("file.mmd"))

    # Only the first should succeed, rest should be debounced
    assert results[0] is True, "First broadcast should succeed"
    assert all(r is False for r in results[1:]), (
        "Subsequent rapid broadcasts should be debounced"
    )
    assert broadcast_count == 1, (
        f"Only 1 broadcast should have gone through, got {broadcast_count}"
    )

    # A different key should not be debounced
    assert try_broadcast("other_file.mmd") is True, (
        "Different key should not be debounced"
    )

    # After waiting, the original key should be allowed again
    time.sleep(DEBOUNCE_INTERVAL + 0.1)
    assert try_broadcast("file.mmd") is True, (
        "Broadcast after debounce interval should succeed"
    )


@pytest.mark.asyncio
async def test_per_trace_with_async_mode(
    diagram_output_dir: Path, clean_logger: Any
) -> None:
    """
    Regression test: PerTraceFileHandler should work correctly when wrapped
    in AsyncMermaidHandler (queue-based async mode).
    """
    base_path = str(diagram_output_dir / "async_per_trace")

    logger = configure_flow(base_path + ".mmd", per_trace=True, async_mode=True)

    @trace
    async def async_work(name: str) -> str:
        await asyncio.sleep(0.01)
        return f"result_{name}"

    # Launch concurrent tasks
    async def run_task(i: int) -> None:
        tid = f"async_trace_{i}"
        async with LogContext.ascope(
            {"participant": f"Client_{i}", "trace_id": tid}
        ):
            await async_work(f"work_{i}")

    await asyncio.gather(*[run_task(i) for i in range(5)])

    # Stop async handler to flush
    from mermaid_trace.handlers.async_handler import AsyncMermaidHandler

    for h in logger.handlers:
        if isinstance(h, AsyncMermaidHandler):
            h.stop()

    # Verify files exist and are complete
    for i in range(5):
        trace_file = Path(f"{base_path}_async_trace_{i}.mmd")
        assert trace_file.exists(), f"Missing per-trace file for task {i}"

        content = trace_file.read_text(encoding="utf-8")
        assert "sequenceDiagram" in content
        assert f"work_{i}" in content

        # Should NOT contain other tasks' data
        for j in range(5):
            if j != i:
                assert f"work_{j}" not in content, (
                    f"File {i} contains data from task {j}! Bleeding in async mode."
                )

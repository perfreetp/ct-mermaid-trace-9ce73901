"""
Per-Trace Mermaid Handler Module
================================

This module provides *physical isolation* of sequence diagrams by ``trace_id``.

Why this exists
---------------
The default pipeline routes **every** request through a single stateful
``MermaidFormatter`` attached to one global handler/file. That design is
intentional for single-flow demos (see ``tests/scenarios/test_concurrency.py``
which relies on collapsing many workers into one ``(xN)`` diagram), but under
real high concurrency it causes two problems:

1.  **Cross-talk ("串图")** — events from different concurrent requests (and
    their background tasks / LLM callbacks / errors) interleave into the same
    file, so user A's steps appear in user B's diagram.
2.  **Half-written previews** — the file is appended to incrementally and never
    represents a complete diagram between writes, so the live preview can read a
    partial, syntactically-broken document.

This module solves both by bucketing :class:`~mermaid_trace.core.events.FlowEvent`
objects **by their ``trace_id``** and, after every event, **atomically rewriting
the whole diagram** for that trace to its own ``<trace_id>.mmd`` file. Each trace
therefore gets its own physically-separate, always-complete diagram.

Design notes
------------
*   **Bucketing key is ``event.trace_id``** (fixed at event-creation time), not
    a context variable. This is robust across threads: events emitted from the
    async ``QueueListener`` thread or from an LLM SDK's worker thread still land
    in the correct bucket as long as they carry the right ``trace_id``.
*   **Write trigger is "every event", not "reference-count reaches zero".** In
    async mode the span ``exit()`` runs synchronously on the business thread
    while the trailing return/error events are still queued; rewriting on every
    event makes the on-disk file *always* a complete, valid diagram and removes
    that race entirely. The reference count is kept only to mark a trace's
    lifecycle and to bound memory.
*   **Atomic write** = write a sibling temp file, ``fsync`` it, then
    ``os.replace`` onto the target (atomic on the same volume, including NTFS).
    The replace is retried briefly because on Windows a concurrent reader (the
    preview server) may hold the target open without ``FILE_SHARE_DELETE``.

Known limitation (out of scope, see plan): a background task running on a *new
thread* loses the ``trace_id`` (contextvars do not propagate across threads), so
its events form their own trace file instead of joining the originating request.
This still guarantees "no cross-talk into another request".
"""

import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from ..core.events import FlowEvent
from ..core.formatter import MermaidFormatter

# Upper bound on how many *completed* (reference-count == 0) trace buckets we
# retain in memory. Completed buckets are kept (not dropped) so that a late
# fire-and-forget background task carrying the same trace_id can still append to
# and re-render its diagram. When the limit is exceeded we evict the oldest
# completed buckets FIFO. Active buckets are never evicted.
DEFAULT_MAX_COMPLETED_TRACES = 1024


@dataclass
class _TraceAggregate:
    """
    In-memory state for a single trace's diagram.

    Attributes:
        events: Ordered list of FlowEvents collected for this trace.
        active: Reference count of currently-active spans for this trace.
                Incremented on span enter, decremented on span exit. Reaching 0
                marks the trace as complete (but its events are retained).
        lock:   Guards ``events`` and the file write for this single trace.
    """

    events: List[FlowEvent] = field(default_factory=list)
    active: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class TraceFileRegistry:
    """
    Process-wide registry that buckets FlowEvents by ``trace_id`` and renders
    each trace to its own ``.mmd`` file with atomic, always-complete writes.

    Thread-safety / lock ordering:
        Two lock levels are used. ``self._lock`` (registry level) protects the
        ``_buckets`` dict structure and the eviction bookkeeping. Each
        ``_TraceAggregate.lock`` (bucket level) protects that bucket's event
        list and its file write. The strict ordering is **registry lock first,
        bucket lock second**; we never acquire the registry lock while holding a
        bucket lock, which makes deadlock impossible.
    """

    def __init__(self) -> None:
        # Disabled by default: the default pipeline must be 100% unaffected
        # unless the user explicitly opts in via ``configure_flow(per_trace=True)``.
        self.enabled: bool = False
        self.output_dir: Optional[Path] = None
        self.naming: Callable[[str], str] = lambda tid: f"{tid}.mmd"
        self.max_completed_traces: int = DEFAULT_MAX_COMPLETED_TRACES

        self._buckets: Dict[str, _TraceAggregate] = {}
        # FIFO order of trace_ids whose reference count has reached 0, used to
        # bound memory by evicting the oldest completed buckets.
        self._completed_order: List[str] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Configuration / lifecycle
    # ------------------------------------------------------------------
    def configure(
        self,
        output_dir: str,
        naming: Optional[Callable[[str], str]] = None,
        max_completed_traces: Optional[int] = None,
    ) -> None:
        """
        Enable per-trace output and set the destination directory.

        Args:
            output_dir: Directory where ``<trace_id>.mmd`` files are written.
                        Created if missing.
            naming: Optional override for the per-trace filename, given the
                    trace_id. Defaults to ``"<trace_id>.mmd"``.
            max_completed_traces: Optional override for the in-memory bucket cap.
        """
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.output_dir = path
        if naming is not None:
            self.naming = naming
        if max_completed_traces is not None:
            self.max_completed_traces = max_completed_traces
        self.enabled = True

    def reset(self) -> None:
        """
        Clear all in-memory state and disable the registry.

        Primarily for test isolation, since this is a module-level singleton.
        Does not delete any files already written to disk.
        """
        with self._lock:
            self._buckets.clear()
            self._completed_order.clear()
            self.enabled = False
            self.output_dir = None
            self.naming = lambda tid: f"{tid}.mmd"
            self.max_completed_traces = DEFAULT_MAX_COMPLETED_TRACES

    # ------------------------------------------------------------------
    # Reference counting (span lifecycle)
    # ------------------------------------------------------------------
    def enter(self, trace_id: str) -> None:
        """Mark a span of ``trace_id`` as started (creates the bucket if new)."""
        with self._lock:
            agg = self._buckets.get(trace_id)
            if agg is None:
                agg = _TraceAggregate()
                self._buckets[trace_id] = agg
            agg.active += 1

    def exit(self, trace_id: str) -> None:
        """
        Mark a span of ``trace_id`` as finished.

        When the last active span exits (count reaches 0) we do one final
        rewrite (a cheap safety net; events are normally already on disk via
        :meth:`add_event`) and record the bucket as completed for FIFO eviction.
        The bucket and its events are intentionally **retained** so a late
        background task with the same trace_id can still extend the diagram.
        """
        agg: Optional[_TraceAggregate] = None
        do_final = False
        with self._lock:
            agg = self._buckets.get(trace_id)
            if agg is not None:
                agg.active -= 1
                if agg.active <= 0:
                    agg.active = 0
                    do_final = True
                    self._completed_order.append(trace_id)
            evictable = self._collect_evictions_locked()

        if do_final and agg is not None:
            with agg.lock:
                self._write_locked(trace_id, agg)

        # Evict outside the registry lock; each eviction takes its own bucket
        # lock to avoid racing an in-flight write.
        self._evict(evictable)

    # ------------------------------------------------------------------
    # Event ingestion
    # ------------------------------------------------------------------
    def add_event(self, event: FlowEvent) -> None:
        """
        Add an event to its trace bucket and atomically rewrite that trace's
        diagram so the on-disk file is always a complete, valid document.
        """
        if self.output_dir is None:
            # Not configured (defensive): the handler is only attached when
            # per-trace mode is enabled, so this should not normally happen.
            return

        trace_id = event.trace_id or "unknown"

        with self._lock:
            agg = self._buckets.get(trace_id)
            if agg is None:
                # Event arrived without a matching enter() (e.g. a logged event
                # outside any traced span). Create a bucket so it is still
                # isolated and rendered; it will be eligible for eviction once
                # marked complete via exit(), or remain until reset().
                agg = _TraceAggregate()
                self._buckets[trace_id] = agg

        with agg.lock:
            agg.events.append(event)
            self._write_locked(trace_id, agg)

    # ------------------------------------------------------------------
    # Flush / shutdown
    # ------------------------------------------------------------------
    def flush_all(self) -> None:
        """
        Force-write every known bucket. Safety net for shutdown paths
        (e.g. ``AsyncMermaidHandler.stop`` calls handler ``flush``); under
        normal operation every event is already persisted by :meth:`add_event`.
        """
        with self._lock:
            items = list(self._buckets.items())
        for trace_id, agg in items:
            with agg.lock:
                self._write_locked(trace_id, agg)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _collect_evictions_locked(self) -> List[str]:
        """
        Determine which completed buckets to drop to honor the memory cap.
        Caller must hold ``self._lock``. Returns trace_ids to evict; the actual
        removal happens in :meth:`_evict` (which re-validates under the lock).
        """
        to_evict: List[str] = []
        while len(self._completed_order) > self.max_completed_traces:
            tid = self._completed_order.pop(0)
            to_evict.append(tid)
        return to_evict

    def _evict(self, trace_ids: List[str]) -> None:
        """Remove completed, inactive buckets from memory (files are kept)."""
        if not trace_ids:
            return
        with self._lock:
            for tid in trace_ids:
                agg = self._buckets.get(tid)
                # Only drop if it is still completed (no new active spans appeared).
                if agg is not None and agg.active == 0:
                    del self._buckets[tid]

    def _write_locked(self, trace_id: str, agg: _TraceAggregate) -> None:
        """
        Render the full diagram for ``trace_id`` and write it atomically.
        Caller must hold ``agg.lock``. Never raises into the caller: any I/O
        failure is reported via the logging error mechanism and skipped (the
        next event will rewrite, so the file is eventually consistent).
        """
        if self.output_dir is None:
            return
        try:
            content = _format_full_diagram(agg.events, title=f"Trace {trace_id}")
            target = self.output_dir / self.naming(trace_id)
            _atomic_write(target, content)
        except Exception:  # pragma: no cover - defensive, must not break callers
            # Mirror logging.Handler.handleError semantics: never propagate.
            if logging.raiseExceptions:
                import sys
                import traceback

                traceback.print_exc(file=sys.stderr)


# ----------------------------------------------------------------------
# Module-level helpers
# ----------------------------------------------------------------------
def _format_full_diagram(events: List[FlowEvent], title: str) -> str:
    """
    Build a complete Mermaid sequence diagram string from ``events``.

    A **fresh** ``MermaidFormatter`` is used on every call so that:
    *   intelligent collapsing applies only within this single trace, and
    *   the participant-id namespace (``_used_ids``) never bleeds across traces.

    The existing collapsing/escaping/sanitizing logic is reused exactly by
    feeding each event through ``formatter.format(record)`` (which buffers for
    pattern collapsing) and finally ``formatter.flush()`` for the tail.
    """
    formatter = MermaidFormatter()
    body_lines: List[str] = []

    for event in events:
        record = logging.makeLogRecord({"flow_event": event})
        line = formatter.format(record)
        if line:
            body_lines.append(line)

    tail = formatter.flush()
    if tail:
        body_lines.append(tail)

    header = formatter.get_header(title)
    body = "\n".join(body_lines)
    # Always end with a trailing newline so the preview server's "truncate to
    # last newline" safeguard treats the whole document as complete.
    if body:
        return f"{header}{body}\n"
    return header


def _atomic_write(target: Path, content: str, *, retries: int = 5, delay: float = 0.005) -> None:
    """
    Atomically write ``content`` to ``target``.

    Strategy: write to a uniquely-named sibling temp file (same directory ->
    same volume, required for an atomic rename), flush + fsync, then
    ``os.replace`` onto the target.

    On Windows a concurrent reader holding the target open (the preview server's
    ``read_text``) can make ``os.replace`` raise ``PermissionError``
    (ERROR_SHARING_VIOLATION). We retry briefly; if it still fails we drop this
    write — the next event will rewrite the full diagram, so on-disk state is
    eventually consistent.
    """
    tmp = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())

    last_err: Optional[OSError] = None
    for attempt in range(retries):
        try:
            os.replace(tmp, target)
            return
        except PermissionError as e:  # Windows sharing violation, transient
            last_err = e
            if attempt < retries - 1:
                time.sleep(delay)

    # Give up on the replace: clean up the temp file and surface the error to
    # the caller (_write_locked), which swallows it. Next write will retry.
    try:
        os.remove(tmp)
    except OSError:
        pass
    if last_err is not None:
        raise last_err


# Process-wide singleton used by the decorators, middleware and handler.
trace_registry = TraceFileRegistry()


class PerTraceMermaidHandler(logging.Handler):
    """
    Logging handler that forwards each FlowEvent record to the
    :data:`trace_registry`, which renders one complete ``.mmd`` per trace.

    Attach this (instead of / in addition to a single-file handler) when you
    want each concurrent request to produce its own isolated diagram. It works
    both synchronously and behind :class:`~mermaid_trace.handlers.async_handler.AsyncMermaidHandler`
    (the registry is fully thread-safe).
    """

    def __init__(self, registry: TraceFileRegistry = trace_registry) -> None:
        super().__init__()
        self.registry = registry

    def emit(self, record: logging.LogRecord) -> None:
        """Route a FlowEvent-bearing record into its per-trace bucket."""
        event = getattr(record, "flow_event", None)
        if not isinstance(event, FlowEvent):
            return
        try:
            self.registry.add_event(event)
        except Exception:  # pragma: no cover - defensive
            self.handleError(record)

    def flush(self) -> None:
        """Force all buckets to disk (used by shutdown/stop paths)."""
        self.registry.flush_all()

    def close(self) -> None:
        self.flush()
        super().close()

"""
Mermaid File Handler Module

This module provides custom logging handlers that write FlowEvent objects to
Mermaid (.mmd) files. It handles the Mermaid syntax formatting, file headers,
and ensures thread-safe file writing.

Handlers:
- MermaidFileHandler: Standard single-file handler
- RotatingMermaidFileHandler: Size-based rotation
- TimedRotatingMermaidFileHandler: Time-based rotation
- PerTraceFileHandler: Per-trace_id file routing with atomic writes
"""

import logging
import logging.handlers
import os
import tempfile
from typing import Any, Dict, IO, Optional, TYPE_CHECKING

from ..core.formatter import MermaidFormatter

if TYPE_CHECKING:
    pass


class MermaidHandlerMixin:
    """
    Mixin to provide Mermaid-specific logic to logging handlers.
    """

    title: str
    terminator: str
    # These are provided by logging.Handler or its subclasses
    formatter: Optional[logging.Formatter]
    stream: Any

    def _write_header(self) -> None:
        """
        Writes the initial mermaid syntax lines to the file.
        """
        # Default header if no formatter is available
        header = f"sequenceDiagram\n    title {self.title}\n    autonumber\n\n"

        if self.formatter and hasattr(self.formatter, "get_header"):
            try:
                # Use formatter's header if it provides one
                header = getattr(self.formatter, "get_header")(self.title)
                # Ensure it ends with at least one newline for safety
                if not header.endswith("\n"):
                    header += "\n"
            except Exception:
                # Fallback if formatter fails
                pass

        if self.stream:
            self.stream.write(header)
            # Ensure it's physically on disk before any logs follow
            self.stream.flush()

    def emit(self, record: logging.LogRecord) -> None:
        """
        Process a log record and write it to the Mermaid file.
        Handles rotation if the parent class supports it.
        """
        # Only process records that contain our structured FlowEvent data
        if not hasattr(record, "flow_event"):
            return

        try:
            # 1. Handle Rotation (for RotatingFileHandler and TimedRotatingFileHandler)
            if hasattr(self, "shouldRollover") and getattr(self, "shouldRollover")(
                record
            ):
                getattr(self, "doRollover")()

            # 2. Ensure stream is open (handles delay=True)
            if self.stream is None:
                if hasattr(self, "_open"):
                    self.stream = getattr(self, "_open")()

            # 3. Check if we need to write the header.
            # If the file is empty (position 0), it's either a new file,
            # an empty existing file, or a freshly rotated file.
            if self.stream and hasattr(self.stream, "tell") and self.stream.tell() == 0:
                self._write_header()

            # 4. Format the record.
            # Our custom MermaidFormatter might return an empty string
            # if it's currently collapsing/buffering repetitive calls.
            if hasattr(self, "format"):
                msg = getattr(self, "format")(record)
                if msg and self.stream:
                    self.stream.write(msg + self.terminator)
                    # Note: We do NOT call self.flush() here to allow
                    # the formatter's collapsing buffer to work correctly.
        except Exception:
            if hasattr(self, "handleError"):
                getattr(self, "handleError")(record)

    def flush(self) -> None:
        """
        Flushes both the underlying file stream and any buffered events in the formatter.
        """
        if self.formatter and hasattr(self.formatter, "flush"):
            try:
                msg = getattr(self.formatter, "flush")()
                if msg and self.stream:
                    self.stream.write(msg + self.terminator)
            except Exception:
                pass

        # Use hasattr to avoid Mypy errors with mixins
        super_flush = getattr(super(), "flush", None)
        if callable(super_flush):
            super_flush()

    def close(self) -> None:
        """
        Ensures all buffered events are written before closing the file.
        """
        self.flush()
        super_close = getattr(super(), "close", None)
        if callable(super_close):
            super_close()


class MermaidFileHandler(MermaidHandlerMixin, logging.FileHandler):
    """
    A custom logging handler that writes `FlowEvent` objects to a Mermaid (.mmd) file.
    """

    def __init__(
        self,
        filename: str,
        title: str = "Log Flow",
        mode: str = "a",
        encoding: str = "utf-8",
        delay: bool = False,
    ):
        os.makedirs(os.path.dirname(os.path.abspath(filename)) or ".", exist_ok=True)
        super().__init__(filename, mode, encoding, delay)
        self.title = title
        self.terminator = "\n"


class RotatingMermaidFileHandler(
    MermaidHandlerMixin, logging.handlers.RotatingFileHandler
):
    """
    Rotating version of the MermaidFileHandler.
    """

    def __init__(
        self,
        filename: str,
        title: str = "Log Flow",
        mode: str = "a",
        maxBytes: int = 0,
        backupCount: int = 0,
        encoding: str = "utf-8",
        delay: bool = False,
    ):  # noqa: PLR0913
        os.makedirs(os.path.dirname(os.path.abspath(filename)) or ".", exist_ok=True)
        super().__init__(filename, mode, maxBytes, backupCount, encoding, delay)
        self.title = title
        self.terminator = "\n"


class TimedRotatingMermaidFileHandler(
    MermaidHandlerMixin, logging.handlers.TimedRotatingFileHandler
):
    """
    Timed rotating version of the MermaidFileHandler.
    """

    def __init__(
        self,
        filename: str,
        title: str = "Log Flow",
        when: str = "h",
        interval: int = 1,
        backupCount: int = 0,
        encoding: str = "utf-8",
        delay: bool = False,
        utc: bool = False,
        atTime: Any = None,
    ):  # noqa: PLR0913
        os.makedirs(os.path.dirname(os.path.abspath(filename)) or ".", exist_ok=True)
        super().__init__(
            filename, when, interval, backupCount, encoding, delay, utc, atTime
        )
        self.title = title
        self.terminator = "\n"


class PerTraceFileHandler(logging.Handler):
    """
    A logging handler that routes events to separate .mmd files per trace_id.

    Each unique trace_id gets its own complete Mermaid diagram file, ensuring
    that concurrent requests produce fully independent diagrams. Files are
    written atomically: content goes to a .tmp file first, then is renamed
    to the final .mmd path on flush/close, preventing the preview server
    from reading half-written files.

    File naming: ``<base_path>_<trace_id>.mmd``
    Temp files:  ``<base_path>_<trace_id>.mmd.tmp``
    """

    def __init__(
        self,
        base_path: str,
        title: str = "Log Flow",
        encoding: str = "utf-8",
    ):
        """
        Initialize the per-trace file handler.

        Args:
            base_path: Base file path (without .mmd extension). Each trace
                       produces ``<base_path>_<trace_id>.mmd``.
            title: Title for the Mermaid diagram header.
            encoding: File encoding. Defaults to "utf-8".
        """
        super().__init__()
        # Strip .mmd extension if present
        if base_path.endswith(".mmd"):
            base_path = base_path[:-4]
        self._base_path = os.path.abspath(base_path)
        self._title = title
        self._encoding = encoding
        self._terminator = "\n"

        # Ensure output directory exists
        output_dir = os.path.dirname(self._base_path) or "."
        os.makedirs(output_dir, exist_ok=True)

        # Per-trace resources
        self._streams: Dict[str, IO[str]] = {}
        self._formatters_map: Dict[str, MermaidFormatter] = {}
        self._tmp_paths: Dict[str, str] = {}
        self._final_paths: Dict[str, str] = {}

    def _get_trace_path(self, trace_id: str) -> str:
        """Generate the final .mmd file path for a trace_id."""
        # Sanitize trace_id for filesystem safety
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in trace_id)
        return f"{self._base_path}_{safe_id}.mmd"

    def _get_tmp_path(self, trace_id: str) -> str:
        """Generate the temporary file path for atomic writes."""
        return self._get_trace_path(trace_id) + ".tmp"

    def _get_or_create_stream(self, trace_id: str) -> IO[str]:
        """
        Get or create a file stream for the given trace_id.

        New streams get a Mermaid header written immediately.
        """
        if trace_id in self._streams:
            return self._streams[trace_id]

        tmp_path = self._get_tmp_path(trace_id)
        final_path = self._get_trace_path(trace_id)
        self._tmp_paths[trace_id] = tmp_path
        self._final_paths[trace_id] = final_path

        # Open the temp file for writing
        stream = open(tmp_path, "w", encoding=self._encoding)
        self._streams[trace_id] = stream

        # Create a dedicated formatter for this trace
        formatter = MermaidFormatter()
        self._formatters_map[trace_id] = formatter

        # Write the header
        header = formatter.get_header(self._title)
        if not header.endswith("\n"):
            header += "\n"
        stream.write(header)
        stream.flush()

        return stream

    def emit(self, record: logging.LogRecord) -> None:
        """
        Process a log record and route it to the correct per-trace file.
        """
        event = getattr(record, "flow_event", None)
        if event is None:
            return

        try:
            trace_id = getattr(event, "trace_id", None) or "__default__"
            stream = self._get_or_create_stream(trace_id)
            formatter = self._formatters_map[trace_id]

            # Format using this trace's dedicated formatter
            msg = formatter.format(record)
            if msg:
                stream.write(msg + self._terminator)
                # Don't flush here — let collapsing buffer work
        except Exception:
            self.handleError(record)

    def flush(self) -> None:
        """
        Flush all per-trace streams with atomic rename.

        For each open trace:
        1. Flush the formatter's collapsing buffer
        2. Write remaining output to the temp file
        3. Flush the temp file to disk
        4. Atomically rename .tmp → .mmd
        """
        for trace_id in list(self._streams.keys()):
            self._flush_trace(trace_id)

    def _flush_trace(self, trace_id: str) -> None:
        """
        Flush and atomically publish a single trace's output.

        The stream is closed before the atomic rename to avoid file-locking
        issues on Windows, then reopened for any subsequent writes.
        """
        stream = self._streams.get(trace_id)
        formatter = self._formatters_map.get(trace_id)
        if stream is None:
            return

        try:
            # Flush formatter's collapsing buffer
            if formatter and hasattr(formatter, "flush"):
                remaining = formatter.flush()
                if remaining:
                    stream.write(remaining + self._terminator)

            # Flush file to disk
            stream.flush()

            # Atomic rename: tmp → final
            tmp_path = self._tmp_paths.get(trace_id)
            final_path = self._final_paths.get(trace_id)
            if tmp_path and final_path and os.path.exists(tmp_path):
                # Close the stream before renaming (required on Windows
                # where open files cannot be renamed/replaced)
                stream.close()
                os.replace(tmp_path, final_path)

                # Reopen a new temp file for any subsequent writes.
                # The next write will go to a fresh .tmp, which will be
                # renamed on the next flush.
                new_stream = open(tmp_path, "w", encoding=self._encoding)
                self._streams[trace_id] = new_stream

                # Rewrite the header for the new temp file
                if formatter:
                    header = formatter.get_header(self._title)
                    if not header.endswith("\n"):
                        header += "\n"
                    new_stream.write(header)
                    new_stream.flush()
        except Exception:
            # If reopen fails, try to create a fresh stream
            try:
                tmp_path = self._tmp_paths.get(trace_id)
                if tmp_path:
                    self._streams[trace_id] = open(
                        tmp_path, "w", encoding=self._encoding
                    )
            except Exception:
                pass

    def close(self) -> None:
        """
        Flush all traces and close all streams.
        """
        for trace_id in list(self._streams.keys()):
            stream = self._streams.get(trace_id)
            formatter = self._formatters_map.get(trace_id)

            try:
                # Flush formatter's collapsing buffer
                if formatter and hasattr(formatter, "flush"):
                    remaining = formatter.flush()
                    if remaining and stream:
                        stream.write(remaining + self._terminator)

                # Flush and close the stream
                if stream:
                    stream.flush()
                    stream.close()

                # Atomic rename: tmp → final
                tmp_path = self._tmp_paths.get(trace_id)
                final_path = self._final_paths.get(trace_id)
                if tmp_path and final_path and os.path.exists(tmp_path):
                    os.replace(tmp_path, final_path)
            except Exception:
                pass

        # Clean up all state
        self._streams.clear()
        self._formatters_map.clear()
        self._tmp_paths.clear()
        self._final_paths.clear()

        super().close()

    def get_trace_files(self) -> Dict[str, str]:
        """
        Return a mapping of trace_id → final .mmd file path for all
        traces that have been published (flushed at least once).
        """
        result = {}
        for trace_id, final_path in self._final_paths.items():
            if os.path.exists(final_path):
                result[trace_id] = final_path
        return result

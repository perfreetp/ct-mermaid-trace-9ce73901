"""
Event Formatting Module

This module provides formatters to convert Event objects into various output formats.
Currently, it supports Mermaid sequence diagram syntax formatting, but can be extended
with additional formatters for other diagram types or logging formats.

The MermaidFormatter supports per-trace_id state isolation to prevent concurrent
requests from bleeding into each other's collapsing buffers and participant maps.
"""

import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Set, Any, List, Tuple
from .events import Event, FlowEvent

# Maximum number of trace states to keep in memory before auto-eviction.
# This prevents unbounded memory growth in long-running services.
_MAX_TRACE_STATES = 200


@dataclass
class _TraceState:
    """
    Per-trace_id state for the collapsing formatter.

    Each concurrent request (identified by trace_id) gets its own instance,
    ensuring that collapsing buffers, participant maps, and pattern detection
    are completely isolated between requests.
    """

    # Map raw participant names to sanitized Mermaid IDs (per-trace)
    participant_map: Dict[str, str] = field(default_factory=dict)
    # Set of already used Mermaid IDs to prevent collisions (per-trace)
    used_ids: Set[str] = field(default_factory=set)
    # Buffer for intelligent collapsing
    event_buffer: List[FlowEvent] = field(default_factory=list)
    # Current pattern being detected
    current_pattern: List[Tuple[str, str, str, bool]] = field(default_factory=list)
    # Number of times the current pattern has repeated
    pattern_count: int = 0
    # Timestamp of last access for LRU eviction
    last_accessed: float = field(default_factory=time.time)


class BaseFormatter(ABC, logging.Formatter):
    """
    Abstract base class for all event formatters.

    This provides a common interface for different formatters, allowing
    for extensibility and supporting multiple output formats.

    Subclasses must implement the format_event method to convert Event objects
    into the desired output string format.
    """

    @abstractmethod
    def format_event(self, event: Event) -> str:
        """
        Format an Event into the desired output string.

        Args:
            event: The Event object to format

        Returns:
            str: Formatted string representation of the event
        """
        pass

    @abstractmethod
    def get_header(self, title: str) -> str:
        """
        Get the file header for the diagram format.

        Args:
            title: The title of the diagram

        Returns:
            str: Header string
        """
        pass

    def format(self, record: logging.LogRecord) -> str:
        """
        Format a logging record containing an event.

        This method overrides the standard logging.Formatter.format method to
        extract and format Event objects from log records.

        Args:
            record: The logging record to format. Must contain a 'flow_event' attribute
                   if it represents a tracing event.

        Returns:
            str: Formatted string representation of the record
        """
        # Retrieve the Event object from the log record
        event: Optional[Event] = getattr(record, "flow_event", None)

        if not event:
            # Fallback for standard logs if they accidentally reach this handler
            return super().format(record)

        # Convert event to the desired format using the subclass's format_event method
        return self.format_event(event)


class MermaidFormatter(BaseFormatter):
    """
    Custom formatter to convert Events into Mermaid sequence diagram syntax.

    This formatter transforms FlowEvent objects into lines of Mermaid syntax that
    can be directly written to a .mmd file. Each event becomes a single line in the
    sequence diagram.

    Supports per-trace_id state isolation: when multiple concurrent requests are being
    traced, each request's events are processed with independent collapsing buffers
    and participant maps, preventing data bleeding between traces.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Per-trace_id state dictionary: each trace gets its own collapsing
        # buffer, participant map, and pattern detection state.
        self._trace_states: Dict[str, _TraceState] = {}
        # Fallback state for events without a trace_id (backward compatibility)
        self._default_trace_id = "__default__"

    def _get_state(self, trace_id: str) -> _TraceState:
        """
        Get or create the state for a given trace_id.

        Implements LRU eviction when the number of trace states exceeds
        the maximum threshold to prevent unbounded memory growth.

        Args:
            trace_id: The trace identifier

        Returns:
            _TraceState: The state object for this trace
        """
        if trace_id not in self._trace_states:
            # Evict oldest states if we're at capacity
            if len(self._trace_states) >= _MAX_TRACE_STATES:
                self._evict_oldest()
            self._trace_states[trace_id] = _TraceState()

        state = self._trace_states[trace_id]
        state.last_accessed = time.time()
        return state

    def _evict_oldest(self) -> None:
        """
        Evict the oldest (least recently accessed) trace state to free memory.

        The evicted state's buffered events are silently discarded since the
        trace is presumably complete or stale.
        """
        if not self._trace_states:
            return
        oldest_key = min(
            self._trace_states, key=lambda k: self._trace_states[k].last_accessed
        )
        del self._trace_states[oldest_key]

    def format(self, record: logging.LogRecord) -> str:
        """
        Format a logging record containing an event.

        If the record contains a FlowEvent, it will be buffered for pattern-based
        collapsing, using per-trace_id state to prevent bleeding between concurrent
        requests.

        To get immediate output for tests, you can call flush() after format().
        """
        event: Optional[Event] = getattr(record, "flow_event", None)

        if not event or not isinstance(event, FlowEvent):
            return super().format(record)

        # Extract trace_id for per-trace state isolation
        trace_id = event.trace_id or self._default_trace_id
        state = self._get_state(trace_id)

        return self._process_event(event, state)

    def _process_event(self, event: FlowEvent, state: _TraceState) -> str:
        """
        Process a single event against the given trace state.

        This implements the intelligent collapsing logic: buffering events to
        detect repeating patterns (length 1 or 2) and collapsing them into
        a single line with a count suffix.

        Args:
            event: The FlowEvent to process
            state: The per-trace state to use

        Returns:
            str: Formatted Mermaid output, or empty string if buffering
        """
        # Create a key for this event type
        event_key = (event.source, event.target, event.action, event.is_return)

        # Case 1: Already in a pattern
        if state.current_pattern:
            pattern_len = len(state.current_pattern)
            match_idx = len(state.event_buffer) % pattern_len

            if event_key == state.current_pattern[match_idx]:
                # It matches!
                state.event_buffer.append(event)
                if match_idx == pattern_len - 1:
                    state.pattern_count += 1
                return ""
            else:
                # Pattern broken! Flush and continue to find new pattern
                output = self._flush_state(state)
                prefix = output + "\n" if output else ""

                state.event_buffer = [event]
                return prefix.strip()

        # Case 2: Not in a pattern yet, but have one event buffered
        if state.event_buffer:
            first = state.event_buffer[0]
            first_key = (first.source, first.target, first.action, first.is_return)

            if event_key == first_key:
                # Pattern length 1 detected (A, A)
                state.current_pattern = [first_key]
                state.event_buffer.append(event)
                state.pattern_count = 2
                return ""
            elif (
                event.is_return
                and event.source == first.target
                and event.target == first.source
                and event.action == first.action
            ):
                # Pattern length 2 detected (Call, Return)
                state.current_pattern = [first_key, event_key]
                state.event_buffer.append(event)
                state.pattern_count = 1
                return ""
            else:
                # No pattern, flush first event and keep current as new potential start
                output = self.format_event(first, 1, state)
                state.event_buffer = [event]
                return output.strip()

        # Case 3: Completely idle — buffer the event
        state.event_buffer = [event]
        return ""

    def flush(self, trace_id: Optional[str] = None) -> str:
        """
        Flushes the current collapsed pattern and returns its Mermaid representation.

        Args:
            trace_id: If provided, flush only that trace's state.
                      If None, flush ALL trace states (used during shutdown).

        Returns:
            str: The flushed Mermaid output lines joined by newlines.
        """
        if trace_id is not None:
            state = self._trace_states.get(trace_id)
            if state:
                return self._flush_state(state)
            return ""

        # Flush all trace states
        all_output = []
        for tid in list(self._trace_states.keys()):
            output = self._flush_state(self._trace_states[tid])
            if output:
                all_output.append(output)
        return "\n".join(all_output)

    def _flush_state(self, state: _TraceState) -> str:
        """
        Flush a single trace state's buffer and return the formatted output.

        Args:
            state: The trace state to flush

        Returns:
            str: Formatted Mermaid output, or empty string if nothing buffered
        """
        if not state.event_buffer:
            return ""

        output_lines = []

        if state.current_pattern:
            pattern_len = len(state.current_pattern)
            # Only output one instance of the pattern, but with the total count
            for i in range(pattern_len):
                event = state.event_buffer[i]
                line = self.format_event(event, state.pattern_count, state)
                output_lines.append(line)
        else:
            # Just some buffered events that didn't form a pattern
            for event in state.event_buffer:
                output_lines.append(self.format_event(event, 1, state))

        # Reset state
        state.event_buffer = []
        state.current_pattern = []
        state.pattern_count = 0

        return "\n".join(output_lines)

    def cleanup_trace(self, trace_id: str) -> str:
        """
        Flush and remove the state for a specific trace.

        Call this when a trace is known to be complete (e.g., the request
        has finished) to free memory immediately rather than waiting for
        LRU eviction.

        Args:
            trace_id: The trace identifier to clean up

        Returns:
            str: Any remaining flushed output for this trace
        """
        state = self._trace_states.pop(trace_id, None)
        if state:
            return self._flush_state(state)
        return ""

    def get_header(self, title: str = "Log Flow") -> str:
        """
        Returns the Mermaid sequence diagram header.
        """
        return f"sequenceDiagram\n    title {title}\n    autonumber\n\n"

    def format_event(
        self, event: Event, count: int = 1, state: Optional[_TraceState] = None
    ) -> str:
        """
        Converts an Event into a Mermaid syntax string.

        Args:
            event: The Event object to format
            count: Number of times this event was repeated (for collapsing)
            state: Per-trace state for participant name sanitization.
                   If None, a temporary state is used (backward compatibility).

        Returns:
            str: Mermaid syntax string representation of the event
        """
        if not isinstance(event, FlowEvent):
            # Fallback format for non-FlowEvent types
            return f"{event.source}->>{event.target}: {event.message}"

        # Use provided state or create a temporary one
        if state is None:
            trace_id = event.trace_id or self._default_trace_id
            state = self._get_state(trace_id)

        # Sanitize participant names to be valid Mermaid identifiers
        src = self._sanitize(event.source, state)
        tgt = self._sanitize(event.target, state)

        # Determine arrow type
        arrow = "-->>" if event.is_return else "->>"

        # Construct message text
        msg = ""
        if event.is_error:
            arrow = "--x"
            msg = f"Error: {event.error_message}"
        elif event.is_return:
            msg = f"Return: {event.result}" if event.result else "Return"
        else:
            msg = f"{event.message}({event.params})" if event.params else event.message

        # Append count if collapsed
        if count > 1:
            msg += f" (x{count})"

        # Escape message for Mermaid safety
        msg = self._escape_message(msg)

        # Return the complete Mermaid syntax line
        line = f"{src}{arrow}{tgt}: {msg}"

        # Add Notes for Errors (Stack Trace)
        if event.is_error and event.stack_trace:
            short_stack = self._escape_message(event.stack_trace[:300] + "...")
            note = f"note right of {tgt}: {short_stack}"
            return f"{line}\n{note}"

        # Handle manually marked collapsed events (if any)
        if event.collapsed and count == 1:
            note = f"note right of {src}: ( Sampled / Collapsed Interaction )"
            return f"{line}\n{note}"

        return line

    def _sanitize(self, name: str, state: Optional[_TraceState] = None) -> str:
        """
        Sanitizes participant names to be valid Mermaid identifiers.
        Handles naming collisions by ensuring unique IDs within the trace.

        Args:
            name: Original participant name
            state: Per-trace state for name mapping. If None, uses default state.

        Returns:
            str: Sanitized participant name (unique within the trace)
        """
        if state is None:
            state = self._get_state(self._default_trace_id)

        if name in state.participant_map:
            return state.participant_map[name]

        # Replace any non-alphanumeric character (except underscore) with underscore
        clean_name = re.sub(r"[^a-zA-Z0-9_]", "_", name)
        # Ensure it doesn't start with a digit (Mermaid doesn't like that sometimes)
        if clean_name and clean_name[0].isdigit():
            clean_name = "_" + clean_name

        if not clean_name:
            clean_name = "Unknown"

        # Check for collisions
        if clean_name in state.used_ids:
            original_clean = clean_name
            counter = 1
            while clean_name in state.used_ids:
                clean_name = f"{original_clean}_{counter}"
                counter += 1

        state.participant_map[name] = clean_name
        state.used_ids.add(clean_name)
        return clean_name

    def _escape_message(self, msg: str) -> str:
        """
        Escapes special characters in the message text for safe Mermaid rendering.

        Mermaid sequence diagrams are sensitive to certain characters like <, >, ;, #, etc.
        We escape them using HTML numeric entities to ensure robustness.

        Args:
            msg: Original message text

        Returns:
            str: Escaped message text
        """
        if not msg:
            return ""

        # 1. Replace newlines with <br/> for proper display in Mermaid diagrams
        # We do this first so we don't double-escape the <br/> later
        msg = msg.replace("\n", "<br/>")

        # 2. Escape other special characters to HTML numeric entities
        # Note: we use numeric entities (e.g., #60;) because they are safer across different
        # Mermaid renderers than named entities (&lt;) or raw characters.
        # However, we must be careful NOT to escape the <br/> tags we just added!

        # Strategy: Split by <br/>, escape each part, then rejoin.
        parts = msg.split("<br/>")
        escaped_parts = []

        for part in parts:
            # Escape critical characters
            # < -> #60;
            # > -> #62;
            # # -> #35;
            # ; -> #59;
            # " -> #34; (optional, but good for consistency)
            part = part.replace("#", "#35;")
            part = part.replace(";", "#59;")
            part = part.replace("<", "#60;")
            part = part.replace(">", "#62;")
            part = part.replace('"', "#34;")
            escaped_parts.append(part)

        return "<br/>".join(escaped_parts)

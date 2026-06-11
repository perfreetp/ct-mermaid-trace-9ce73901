"""
Regression tests for the preview server reading a half-written diagram file.

Repro of the bug: the .mmd file is appended to line-by-line and is *not* flushed
on every write (the formatter buffers for collapsing). When the live-preview
browser auto-refreshes while a write is in progress, it could read a file whose
last line is truncated mid-syntax, so Mermaid reports a parse error
("图语法不对") and "refreshing a few times" appears to fix it.

The fix makes ``server.get_file_content`` return content only up to the last
newline, dropping any trailing partial line. These tests exercise that
safeguard directly (no FastAPI/uvicorn required: when those optional deps are
absent, the route decorator returns the plain async function unchanged).
"""

import asyncio
from pathlib import Path
from typing import Any

from mermaid_trace import server


def _read(name: str) -> str:
    """Call the async route synchronously and return its content field."""
    result = asyncio.run(server.get_file_content(name))
    return result["content"]


def test_partial_trailing_line_is_dropped(tmp_path: Path, monkeypatch: Any) -> None:
    """A file whose last line lacks the terminating newline must not leak that
    half-written line to the preview."""
    f = tmp_path / "flow.mmd"
    # Valid header + complete (\n-terminated) lines + a half-written trailing line.
    f.write_text(
        "sequenceDiagram\n    title T\n    autonumber\n\n"
        "User->>API: GET /x\n"
        "API-->>User: Return: 200\n"
        "Worker->>DB: half-writt",  # mid-write: NO trailing newline
        encoding="utf-8",
    )
    monkeypatch.setattr(server, "watch_dir", tmp_path)

    content = _read("flow.mmd")

    assert content.endswith("\n"), "returned content must end on a complete line"
    assert "User->>API: GET /x" in content
    assert "API-->>User: Return: 200" in content
    assert "half-writt" not in content, "the partial trailing line must be dropped"


def test_complete_content_is_unchanged(tmp_path: Path, monkeypatch: Any) -> None:
    """Fully-written content (every line newline-terminated) is returned intact."""
    full = (
        "sequenceDiagram\n    title T\n    autonumber\n\n"
        "User->>API: GET /x\n"
        "API-->>User: Return: 200\n"
    )
    f = tmp_path / "flow.mmd"
    f.write_text(full, encoding="utf-8")
    monkeypatch.setattr(server, "watch_dir", tmp_path)

    assert _read("flow.mmd") == full


def test_only_header_is_returned(tmp_path: Path, monkeypatch: Any) -> None:
    """A freshly-created file containing only the header (newline-terminated)
    is returned as-is."""
    header = "sequenceDiagram\n    title T\n    autonumber\n\n"
    f = tmp_path / "flow.mmd"
    f.write_text(header, encoding="utf-8")
    monkeypatch.setattr(server, "watch_dir", tmp_path)

    assert _read("flow.mmd") == header


def test_empty_file_returns_empty(tmp_path: Path, monkeypatch: Any) -> None:
    """An empty file (or a file with only a partial first line) yields an empty
    string rather than raising or returning broken syntax."""
    f = tmp_path / "flow.mmd"
    f.write_text("", encoding="utf-8")
    monkeypatch.setattr(server, "watch_dir", tmp_path)

    assert _read("flow.mmd") == ""


def test_single_partial_line_returns_empty(tmp_path: Path, monkeypatch: Any) -> None:
    """If the only content so far is a single not-yet-terminated line, return
    empty (the preview shows 'waiting for data' instead of a parse error)."""
    f = tmp_path / "flow.mmd"
    f.write_text("sequenceDiagra", encoding="utf-8")  # no newline at all
    monkeypatch.setattr(server, "watch_dir", tmp_path)

    assert _read("flow.mmd") == ""

"""Session log parsers for thin-orch telemetry, Claude Code, Antigravity, and Codex."""
from __future__ import annotations

import time
from pathlib import Path

from thin_orch.audit.replay import SessionTrace


def filter_recent_paths(paths: list[Path], since_seconds: float | None = None) -> list[Path]:
    """Keep only paths modified within `since_seconds` (if specified)."""
    if since_seconds is None:
        return paths
    cutoff = time.time() - since_seconds
    kept: list[Path] = []
    for p in paths:
        try:
            if p.stat().st_mtime >= cutoff:
                kept.append(p)
        except OSError:
            continue
    return kept


def load_sessions(
    source: str = "auto",
    paths: list[Path] | None = None,
    since_seconds: float | None = None,
) -> list[SessionTrace]:
    """Load SessionTrace objects from one or all supported log sources."""
    from thin_orch.audit.parsers.antigravity_logs import parse_antigravity_logs
    from thin_orch.audit.parsers.claude_logs import parse_claude_logs
    from thin_orch.audit.parsers.codex_logs import parse_codex_logs
    from thin_orch.audit.parsers.telemetry_log import parse_telemetry_logs

    src = (source or "auto").strip().lower().replace("-", "_")
    if src == "telemetry":
        return parse_telemetry_logs(paths, since_seconds=since_seconds)
    if src in ("claude", "claude_code"):
        return parse_claude_logs(paths, since_seconds=since_seconds)
    if src == "antigravity":
        return parse_antigravity_logs(paths, since_seconds=since_seconds)
    if src == "codex":
        return parse_codex_logs(paths, since_seconds=since_seconds)
    if src == "auto":
        sessions: list[SessionTrace] = []
        sessions.extend(parse_telemetry_logs(paths, since_seconds=since_seconds))
        sessions.extend(parse_claude_logs(paths, since_seconds=since_seconds))
        sessions.extend(parse_antigravity_logs(paths, since_seconds=since_seconds))
        sessions.extend(parse_codex_logs(paths, since_seconds=since_seconds))
        return sessions
    raise ValueError(f"Unknown audit source: {source}")

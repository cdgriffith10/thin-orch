"""Parser for Claude Code session logs (~/.claude/projects/**/*.jsonl)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from thin_orch.audit.parsers import filter_recent_paths
from thin_orch.audit.replay import InlineRun, SessionTrace, is_read_only_tool_set
from thin_orch.core.config import home_dir
from thin_orch.core.estimator import estimate_tokens
from thin_orch.core.models import MAIN_AVG_CONTEXT_TOKENS


def _parse_iso_ts(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def parse_claude_file(path: Path) -> SessionTrace | None:
    """Parse one Claude Code JSONL transcript into a SessionTrace."""
    if not path.is_file():
        return None
    session_id = path.stem
    model = "opus"
    runs: list[InlineRun] = []
    subagents = 0

    cur_k = 0
    cur_tokens = 0
    cur_tools: list[str] = []
    cur_ctx = MAIN_AVG_CONTEXT_TOKENS
    cur_gaps = 0
    last_ts: float | None = None

    def _flush() -> None:
        nonlocal cur_k, cur_tokens, cur_tools, cur_gaps
        if cur_k > 0:
            runs.append(
                InlineRun(
                    session_id=session_id,
                    runtime="claude_code",
                    model=model,
                    k=cur_k,
                    tokens=cur_tokens,
                    is_read_only=is_read_only_tool_set(cur_tools),
                    context_tokens=cur_ctx,
                    ttl_gaps=cur_gaps,
                )
            )
        cur_k = 0
        cur_tokens = 0
        cur_tools = []
        cur_gaps = 0

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue

            if row.get("isSidechain"):
                subagents += 1
                continue

            ts = _parse_iso_ts(row.get("timestamp"))
            if ts is not None and last_ts is not None and (ts - last_ts) > 3600.0:
                if cur_k > 0:
                    cur_gaps += 1
            if ts is not None:
                last_ts = ts

            rtype = str(row.get("type") or "").lower()
            msg = row.get("message") if isinstance(row.get("message"), dict) else {}

            if rtype == "assistant":
                if msg.get("model"):
                    model = str(msg["model"])
                usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
                ctx = (
                    int(usage.get("input_tokens") or 0)
                    + int(usage.get("cache_read_input_tokens") or 0)
                    + int(usage.get("cache_creation_input_tokens") or 0)
                )
                if ctx > 0:
                    cur_ctx = ctx
                content = msg.get("content")
                if isinstance(content, list):
                    tool_uses = [
                        b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"
                    ]
                    if tool_uses:
                        dispatched_subagent = any(
                            str(b.get("name") or "") in ("Agent", "Task") for b in tool_uses
                        )
                        if dispatched_subagent:
                            subagents += 1
                            _flush()
                        else:
                            for b in tool_uses:
                                cur_k += 1
                                cur_tools.append(str(b.get("name") or ""))
            elif rtype == "user":
                content = msg.get("content")
                if isinstance(content, list):
                    tool_results = [
                        b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"
                    ]
                    if tool_results:
                        for tr in tool_results:
                            est = estimate_tokens(tr.get("content"))
                            cur_tokens += est.tokens
                        continue
                # Non-tool user prompt starts a new run.
                _flush()

    _flush()
    if not runs and not subagents:
        return None
    return SessionTrace(
        session_id=session_id,
        runtime="claude_code",
        model=model,
        runs=runs,
        subagent_count=subagents,
    )


def parse_claude_logs(
    paths: list[Path] | None = None,
    *,
    since_seconds: float | None = None,
) -> list[SessionTrace]:
    """Discover and parse Claude Code JSONL transcripts."""
    targets: list[Path] = []
    if paths:
        for p in paths:
            if p.is_dir():
                targets.extend(sorted(p.rglob("*.jsonl")))
            elif p.is_file():
                targets.append(p)
    else:
        root = home_dir() / ".claude" / "projects"
        if root.is_dir():
            targets.extend(sorted(root.rglob("*.jsonl")))

    targets = filter_recent_paths(targets, since_seconds)
    traces: list[SessionTrace] = []
    for t in targets:
        trace = parse_claude_file(t)
        if trace is not None:
            traces.append(trace)
    return traces

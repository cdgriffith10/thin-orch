"""Parser for Antigravity conversation logs (transcript*.jsonl)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from thin_orch.audit.parsers import filter_recent_paths
from thin_orch.audit.replay import InlineRun, SessionTrace, is_read_only_tool_set
from thin_orch.core.config import home_dir
from thin_orch.core.estimator import estimate_tokens
from thin_orch.core.models import MAIN_AVG_CONTEXT_TOKENS


def _is_subagent_rows(rows: list[dict[str, Any]]) -> bool:
    for row in rows[:12]:
        src = str(row.get("source") or "").upper()
        typ = str(row.get("type") or "").upper()
        if src == "SYSTEM_SDK":
            continue
        if src == "USER_EXPLICIT" or typ == "USER_INPUT":
            return False
        if src == "SYSTEM" and typ == "SYSTEM_MESSAGE":
            return True
    return False


def parse_antigravity_file(path: Path) -> SessionTrace | None:
    """Parse one Antigravity transcript*.jsonl into a SessionTrace."""
    if not path.is_file():
        return None
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                continue
    if not rows or _is_subagent_rows(rows):
        return None

    session_id = path.parent.parent.parent.name if path.parent.name == "logs" else path.stem
    model = "opus"
    runs: list[InlineRun] = []
    subagents = 0

    cur_k = 0
    cur_tokens = 0
    cur_tools: list[str] = []
    cur_ctx = MAIN_AVG_CONTEXT_TOKENS

    def _flush() -> None:
        nonlocal cur_k, cur_tokens, cur_tools
        if cur_k > 0:
            runs.append(
                InlineRun(
                    session_id=session_id,
                    runtime="antigravity",
                    model=model,
                    k=cur_k,
                    tokens=cur_tokens,
                    is_read_only=is_read_only_tool_set(cur_tools),
                    context_tokens=cur_ctx,
                )
            )
        cur_k = 0
        cur_tokens = 0
        cur_tools = []

    for row in rows:
        typ = str(row.get("type") or "").upper()
        src = str(row.get("source") or "").upper()
        if typ == "USER_INPUT" or src == "USER_EXPLICIT":
            _flush()
            continue

        if typ == "PLANNER_RESPONSE":
            if row.get("model"):
                model = str(row["model"])
            ctx = int(row.get("input_tokens") or 0) + int(row.get("cache_read_tokens") or 0)
            if ctx > 0:
                cur_ctx = ctx
            tool_calls = row.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                names = [str(tc.get("name") or tc.get("tool_name") or "") for tc in tool_calls if isinstance(tc, dict)]
                if any(n == "invoke_subagent" for n in names):
                    subagents += 1
                    _flush()
                else:
                    for n in names:
                        cur_k += 1
                        cur_tools.append(n)
            continue

        if src == "MODEL" and typ in ("GENERIC", "TOOL_RESULT", "TOOL_RESPONSE"):
            if cur_k > 0 and "content" in row:
                cur_tokens += estimate_tokens(row.get("content")).tokens

    _flush()
    if not runs and not subagents:
        return None
    return SessionTrace(
        session_id=session_id,
        runtime="antigravity",
        model=model,
        runs=runs,
        subagent_count=subagents,
    )


def parse_antigravity_logs(
    paths: list[Path] | None = None,
    *,
    since_seconds: float | None = None,
) -> list[SessionTrace]:
    """Discover and parse Antigravity transcript logs (preferring transcript_full.jsonl)."""
    candidates: list[Path] = []
    if paths:
        for p in paths:
            if p.is_dir():
                candidates.extend(sorted(p.rglob("transcript*.jsonl")))
            elif p.is_file():
                candidates.append(p)
    else:
        root = home_dir() / ".gemini" / "antigravity" / "brain"
        if root.is_dir():
            candidates.extend(sorted(root.glob("*/.system_generated/logs/transcript*.jsonl")))

    candidates = filter_recent_paths(candidates, since_seconds)
    # Prefer transcript_full.jsonl over transcript.jsonl in the same directory.
    by_dir: dict[Path, Path] = {}
    for c in candidates:
        cur = by_dir.get(c.parent)
        if cur is None or c.name == "transcript_full.jsonl":
            by_dir[c.parent] = c

    traces: list[SessionTrace] = []
    for fpath in by_dir.values():
        trace = parse_antigravity_file(fpath)
        if trace is not None:
            traces.append(trace)
    return traces

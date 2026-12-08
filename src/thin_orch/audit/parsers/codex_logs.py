"""Parser for OpenAI Codex session logs (~/.codex/sessions/**/*.jsonl)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from thin_orch.audit.parsers import filter_recent_paths
from thin_orch.audit.replay import InlineRun, SessionTrace, is_read_only_tool_set
from thin_orch.core.config import home_dir
from thin_orch.core.estimator import estimate_tokens
from thin_orch.core.models import MAIN_AVG_CONTEXT_TOKENS


def parse_codex_file(path: Path) -> SessionTrace | None:
    """Parse one Codex rollout JSONL file into a SessionTrace."""
    if not path.is_file():
        return None

    session_id = path.stem
    model = "gpt-5.6-terra"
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
                    runtime="codex",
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

            rtype = str(row.get("type") or "")
            payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}

            if rtype == "session_meta":
                if payload.get("parent_thread_id"):
                    return None  # Subagent rollout; don't double-count as Main.
                if payload.get("session_id"):
                    session_id = str(payload["session_id"])
                continue

            if rtype == "event_msg":
                ptype = str(payload.get("type") or "")
                if ptype == "user_message":
                    _flush()
                elif ptype == "token_count":
                    info = payload.get("info") if isinstance(payload.get("info"), dict) else {}
                    last_usage = info.get("last_token_usage") if isinstance(info.get("last_token_usage"), dict) else {}
                    inp = int(last_usage.get("input_tokens") or 0) + int(last_usage.get("cached_input_tokens") or 0)
                    if inp > 0:
                        cur_ctx = inp
                continue

            if rtype == "response_item":
                ptype = str(payload.get("type") or "")
                if ptype in ("function_call", "custom_tool_call"):
                    tname = str(payload.get("name") or "")
                    if tname in ("spawn_agent", "agent"):
                        subagents += 1
                        _flush()
                    else:
                        cur_k += 1
                        cur_tools.append(tname)
                elif ptype in ("function_call_output", "custom_tool_call_output"):
                    out_val = payload.get("output")
                    cur_tokens += estimate_tokens(out_val).tokens

    _flush()
    if not runs and not subagents:
        return None
    return SessionTrace(
        session_id=session_id,
        runtime="codex",
        model=model,
        runs=runs,
        subagent_count=subagents,
    )


def parse_codex_logs(
    paths: list[Path] | None = None,
    *,
    since_seconds: float | None = None,
) -> list[SessionTrace]:
    """Discover and parse Codex session JSONL logs."""
    targets: list[Path] = []
    if paths:
        for p in paths:
            if p.is_dir():
                targets.extend(sorted(p.rglob("*.jsonl")))
            elif p.is_file():
                targets.append(p)
    else:
        root = home_dir() / ".codex" / "sessions"
        if root.is_dir():
            targets.extend(sorted(root.rglob("*.jsonl")))

    targets = filter_recent_paths(targets, since_seconds)
    traces: list[SessionTrace] = []
    for t in targets:
        trace = parse_codex_file(t)
        if trace is not None:
            traces.append(trace)
    return traces

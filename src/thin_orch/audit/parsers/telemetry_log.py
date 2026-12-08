"""Parser for thin-orch live telemetry JSONL logs."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from thin_orch.audit.parsers import filter_recent_paths
from thin_orch.audit.replay import InlineRun, SessionTrace, is_read_only_tool_set
from thin_orch.core.telemetry import telemetry_path


def parse_telemetry_file(path: Path) -> list[SessionTrace]:
    """Parse one telemetry.jsonl file into SessionTrace records."""
    if not path.is_file():
        return []

    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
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
            sid = str(row.get("session_id") or "unknown")
            by_session[sid].append(row)

    traces: list[SessionTrace] = []
    for sid, events in by_session.items():
        if "__agent_" in sid:
            continue
        events.sort(key=lambda e: float(e.get("ts") or 0.0))
        runtime = str(events[0].get("runtime") or "unknown")
        model = "opus"
        runs: list[InlineRun] = []
        subagents = 0
        cur_k = 0
        cur_tokens = 0
        cur_tools: list[str] = []

        def _flush() -> None:
            nonlocal cur_k, cur_tokens, cur_tools
            if cur_k > 0:
                runs.append(
                    InlineRun(
                        session_id=sid,
                        runtime=runtime,
                        model=model,
                        k=cur_k,
                        tokens=cur_tokens,
                        is_read_only=is_read_only_tool_set(cur_tools),
                    )
                )
            cur_k = 0
            cur_tokens = 0
            cur_tools = []

        for ev in events:
            et = str(ev.get("event") or "")
            if ev.get("model"):
                model = str(ev["model"])
            if et == "subagent_dispatch":
                subagents += 1
                _flush()
            elif et == "user_prompt_submit":
                _flush()
            elif et == "post_tool_use":
                if ev.get("is_subagent"):
                    continue
                cur_k += 1
                cur_tokens += int(ev.get("est_tokens") or 0)
                cur_tools.append(str(ev.get("tool_name") or ""))
        _flush()
        if runs or subagents:
            traces.append(
                SessionTrace(
                    session_id=sid,
                    runtime=runtime,
                    model=model,
                    runs=runs,
                    subagent_count=subagents,
                )
            )
    return traces


def parse_telemetry_logs(
    paths: list[Path] | None = None,
    *,
    since_seconds: float | None = None,
) -> list[SessionTrace]:
    """Parse default or explicit telemetry.jsonl files."""
    if paths:
        targets: list[Path] = []
        for p in paths:
            if p.is_dir():
                for f in sorted(p.rglob("*.jsonl")):
                    if f.name == "telemetry.jsonl":
                        targets.append(f)
            elif p.is_file():
                targets.append(p)
        out: list[SessionTrace] = []
        for t in filter_recent_paths(targets, since_seconds):
            out.extend(parse_telemetry_file(t))
        return out
    tpath = telemetry_path()
    if not filter_recent_paths([tpath], since_seconds):
        return []
    return parse_telemetry_file(tpath)

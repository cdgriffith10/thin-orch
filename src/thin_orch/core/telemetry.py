"""Secret-scrubbed append-only JSONL telemetry for thin-orch."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from thin_orch.core.config import ThinOrchConfig, data_dir

SECRET_PATTERNS = (
    re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
        r"xox[baprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16})\b"
    ),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9_\-./+=]{16,}"),
    re.compile(
        r"(?i)(?:api[_-]?key|token|secret|password|authorization)\s*[:=]\s*"
        r"['\"]?[A-Za-z0-9_\-./+=]{12,}['\"]?"
    ),
)


def scrub_secrets(text: str) -> str:
    """Redact common API keys, bearer tokens, and secret assignments."""
    out = text
    for rx in SECRET_PATTERNS:
        out = rx.sub("[REDACTED]", out)
    return out


def scrub_obj(val: Any) -> Any:
    """Recursively scrub secret strings inside telemetry payloads."""
    if isinstance(val, str):
        return scrub_secrets(val)
    if isinstance(val, list):
        return [scrub_obj(v) for v in val]
    if isinstance(val, dict):
        return {str(k): scrub_obj(v) for k, v in val.items()}
    return val


def telemetry_path() -> Path:
    """Return path to the unified telemetry JSONL log."""
    return data_dir() / "telemetry.jsonl"


def emit_event(
    event_type: str,
    *,
    runtime: str,
    session_id: str,
    data: dict[str, Any] | None = None,
    cfg: ThinOrchConfig | None = None,
) -> None:
    """Append a secret-scrubbed telemetry record to telemetry.jsonl (never raises)."""
    if cfg is not None and not cfg.telemetry_enabled:
        return
    try:
        path = telemetry_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "event": event_type,
            "runtime": runtime,
            "session_id": session_id or "unknown",
        }
        if data:
            record.update(scrub_obj(data))
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")
    except Exception:
        pass

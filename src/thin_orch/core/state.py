"""Atomic per-session state persistence and PostToolUse output spilling."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]

from thin_orch.core.config import data_dir

T = TypeVar("T")


def safe_id(raw: str) -> str:
    """Sanitize a session/conversation/tool identifier for safe filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", raw or "unknown")
    return cleaned[:96] or "unknown"


def state_dir() -> Path:
    d = data_dir() / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def spill_root() -> Path:
    d = data_dir() / "spill"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _default_state() -> dict[str, Any]:
    return {
        "inline_calls": 0,
        "inline_tokens": 0,
        "denied_hashes": [],
        "last_user_prompt": "",
        "last_user_turn_prompt_hash": "",
        "is_subagent": False,
        "agent_role": "",
        "last_reset_at": 0.0,
        "total_spills": 0,
        "total_denies": 0,
        "warn_nudged_this_turn": False,
    }


def read_state(session_id: str) -> dict[str, Any]:
    """Read session state without mutating it."""
    path = state_dir() / f"{safe_id(session_id)}.json"
    st = _default_state()
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                st.update(loaded)
        except Exception:
            pass
    return st


def _lock_file(fh: Any) -> None:
    """Acquire an exclusive advisory lock cross-platform (POSIX flock, Windows msvcrt, or no-op)."""
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        return
    if msvcrt is not None:  # pragma: no cover - Windows fallback
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        except OSError:
            pass


def _unlock_file(fh: Any) -> None:
    """Release an exclusive advisory lock cross-platform."""
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return
    if msvcrt is not None:  # pragma: no cover - Windows fallback
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass


def update_state(session_id: str, fn: Callable[[dict[str, Any]], T]) -> T:
    """Atomically read-modify-write per-session state under a cross-platform advisory lock."""
    root = state_dir()
    key = safe_id(session_id)
    st_path = root / f"{key}.json"
    lock_path = root / f"{key}.lock"
    with open(lock_path, "a+", encoding="utf-8") as lf:
        _lock_file(lf)
        try:
            st = _default_state()
            if st_path.is_file():
                try:
                    loaded = json.loads(st_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        st.update(loaded)
                except Exception:
                    pass
            result = fn(st)
            tmp = st_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(st, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, st_path)
            return result
        finally:
            _unlock_file(lf)


def reset_inline_counters(st: dict[str, Any]) -> None:
    """Reset bounded-inline counters and denied retry hashes."""
    st["inline_calls"] = 0
    st["inline_tokens"] = 0
    st["denied_hashes"] = []
    st["last_reset_at"] = round(time.time(), 3)


def reserve_inline_call(st: dict[str, Any]) -> int:
    """Atomically reserve one inline call slot in PreToolUse and return the new count."""
    calls = int(st.get("inline_calls") or 0) + 1
    st["inline_calls"] = calls
    return calls


def accumulate_inline_tokens(st: dict[str, Any], est_tokens: int) -> tuple[int, int]:
    """Accumulate PostToolUse token footprint without double-counting inline_calls."""
    calls = int(st.get("inline_calls") or 0)
    tokens = int(st.get("inline_tokens") or 0) + max(0, int(est_tokens))
    st["inline_tokens"] = tokens
    return calls, tokens


def record_denied_hash(st: dict[str, Any], arg_hash: str) -> None:
    hashes = st.setdefault("denied_hashes", [])
    if isinstance(hashes, list):
        if arg_hash not in hashes:
            hashes.append(arg_hash)
        if len(hashes) > 64:
            del hashes[: len(hashes) - 64]
    st["total_denies"] = int(st.get("total_denies") or 0) + 1


@dataclass(frozen=True)
class SpillResult:
    """Result of archiving an oversized tool output to disk."""

    spill_path: Path
    preview_text: str
    notice: str
    raw_chars: int
    est_tokens: int


def spill_tool_output(
    session_id: str,
    tool_name: str,
    text: str,
    *,
    est_tokens: int,
    preview_chars: int = 1200,
    recommended_model: str = "fast",
) -> SpillResult:
    """Write full oversized tool output to <state_dir>/spill/<session_id>/<ts>-<tool>.txt."""
    s_dir = spill_root() / safe_id(session_id)
    s_dir.mkdir(parents=True, exist_ok=True)
    ts_ms = int(time.time() * 1000)
    t_name = safe_id(tool_name)
    out_path = s_dir / f"{ts_ms}-{t_name}.txt"
    counter = 0
    while out_path.exists():
        counter += 1
        out_path = s_dir / f"{ts_ms}-{counter}-{t_name}.txt"
    out_path.write_text(text, encoding="utf-8")

    preview = text[:preview_chars]
    omitted = max(0, len(text) - len(preview))
    notice = (
        f"[thin-orch spill] Output ({est_tokens} est tokens, {len(text)} chars) archived to "
        f"{out_path} ({omitted} chars omitted).\n"
        f"Preview (first {len(preview)} chars):\n"
        f"{preview}\n"
        f"---\n"
        f"Delegate reading/analyzing `{out_path}` to a `{recommended_model}`-tier subagent "
        f"(do NOT re-read the full spill file inline)."
    )
    return SpillResult(
        spill_path=out_path,
        preview_text=preview,
        notice=notice,
        raw_chars=len(text),
        est_tokens=est_tokens,
    )

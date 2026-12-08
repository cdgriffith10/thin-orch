"""Claude Code hook adapter (Read pre-flight guard, updatedInput model routing, agent_id isolation)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from thin_orch.adapters.base import BaseAdapter
from thin_orch.core.config import ThinOrchConfig
from thin_orch.core.policy import (
    canonical_args_hash,
    is_control_plane_exempt,
)
from thin_orch.core.state import record_denied_hash, update_state
from thin_orch.core.telemetry import emit_event

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".svg", ".tiff", ".tif"}
)


class ClaudeCodeAdapter(BaseAdapter):
    """Adapter for Claude Code PreToolUse, PostToolUse, and UserPromptSubmit hooks."""

    runtime = "claude_code"

    def state_key(self, payload: dict[str, Any]) -> str:
        sid = self.extract_session_id(payload)
        agent_id = str(payload.get("agent_id") or "").strip()
        if agent_id:
            return f"{sid}__agent_{agent_id}"
        return sid

    def detect_subagent(self, payload: dict[str, Any], st: dict[str, Any]) -> tuple[bool, str]:
        agent_id = str(payload.get("agent_id") or "").strip()
        agent_type = str(payload.get("agent_type") or payload.get("subagent_type") or "").strip()
        if agent_id or payload.get("is_sidechain") or payload.get("isSidechain"):
            return True, agent_type or str(st.get("agent_role") or "")
        return super().detect_subagent(payload, st)

    def pre_tool_extra(
        self,
        payload: dict[str, Any],
        session_key: str,
        is_subagent: bool,
        tool_name: str,
        tool_input: Any,
        st: dict[str, Any],
        cfg: ThinOrchConfig,
    ) -> dict[str, Any] | None:
        """Pre-flight Read file-size guard on Main before a large non-image file enters context."""
        if is_subagent and cfg.subagent_bypass:
            return None
        if tool_name.strip() != "Read" or not isinstance(tool_input, dict):
            return None
        if is_control_plane_exempt(tool_name, tool_input, cfg):
            return None

        raw_path = str(tool_input.get("file_path") or "").strip()
        if not raw_path:
            return None
        path = Path(os.path.expanduser(raw_path))
        if not path.is_file():
            return None
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            return None

        # Check explicit small slice `limit`
        limit = tool_input.get("limit")
        offset = int(tool_input.get("offset") or 1)
        if limit is not None:
            try:
                lim_int = int(limit)
            except (TypeError, ValueError):
                lim_int = 0
            if 0 < lim_int <= cfg.read_preflight_small_limit:
                # Measure exact byte length of the requested slice to confirm <= max_inline_tokens
                try:
                    with open(path, "r", encoding="utf-8", errors="replace") as fh:
                        start_idx = max(0, offset - 1)
                        slice_chars = 0
                        for idx, line in enumerate(fh):
                            if idx < start_idx:
                                continue
                            if idx >= start_idx + lim_int:
                                break
                            slice_chars += len(line)
                    slice_toks = round(slice_chars / cfg.chars_per_token)
                    if slice_toks <= cfg.read_preflight_max_tokens:
                        return None
                except Exception:
                    return None

        try:
            size_bytes = path.stat().st_size
        except OSError:
            return None
        est_tokens = round(size_bytes / cfg.chars_per_token)
        if est_tokens <= cfg.read_preflight_max_tokens:
            return None

        arg_hash = canonical_args_hash(tool_name, tool_input)
        denied_hashes = list(st.get("denied_hashes") or [])
        if arg_hash in denied_hashes:
            return None

        fast_model = cfg.model_for_tier(self.runtime, "fast")
        reason = (
            f"[thin-orch/read-preflight] `{path.name}` is ~{est_tokens:,} tokens "
            f"({size_bytes:,} bytes > {cfg.read_preflight_max_tokens:,} tok inline budget). "
            f"Delegate reading it to `{fast_model}` (`recon`) or pass a small `limit` "
            f"(<= {cfg.read_preflight_small_limit} lines), or retry the exact Read to override."
        )
        emit_event(
            "pre_tool_use",
            runtime=self.runtime,
            session_id=session_key,
            data={
                "tool_name": tool_name,
                "is_subagent": is_subagent,
                "decision": "deny" if cfg.mode == "enforce" else cfg.mode,
                "reason_code": "read_preflight_oversized",
                "est_tokens": est_tokens,
            },
            cfg=cfg,
        )
        if cfg.mode == "enforce":
            update_state(session_key, lambda s: record_denied_hash(s, arg_hash))
            return self.format_pre_deny(reason)
        if cfg.mode == "warn":
            return self.format_pre_warn(reason)
        return None

    def format_pre_allow(self) -> dict[str, Any]:
        return {}

    def format_pre_deny(self, reason: str) -> dict[str, Any]:
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }

    def format_pre_warn(self, reason: str) -> dict[str, Any]:
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "allow",
                "additionalContext": reason,
            }
        }

    def format_pre_rewrite(
        self, tool_input: dict[str, Any], recommended_model: str, reason: str
    ) -> dict[str, Any]:
        updated = dict(tool_input)
        updated["model"] = recommended_model
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "allow",
                "updatedInput": updated,
                "additionalContext": f"[thin-orch] {reason}",
            }
        }

    def format_post_spill(self, tool_name: str, notice: str) -> dict[str, Any]:
        out: dict[str, Any] = {
            "hookEventName": "PostToolUse",
            "additionalContext": notice,
        }
        if tool_name.startswith("mcp__"):
            out["updatedMCPToolOutput"] = notice
        return {"hookSpecificOutput": out}

    def format_post_warn(self, notice: str) -> dict[str, Any]:
        return {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": notice,
            }
        }

    def format_user_prompt_context(self, context: str) -> dict[str, Any]:
        return {
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": context,
            }
        }

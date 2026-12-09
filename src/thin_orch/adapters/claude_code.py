"""Claude Code hook adapter (Read pre-flight guard, updatedInput model routing, agent_id isolation)."""
from __future__ import annotations

import hashlib
from typing import Any

from thin_orch.adapters.base import BaseAdapter


def _non_empty_str(val: Any) -> str:
    return val.strip() if isinstance(val, str) else ""


def _distinct_agent_transcript_path(payload: dict[str, Any]) -> str:
    atp = _non_empty_str(payload.get("agent_transcript_path"))
    if not atp:
        return ""
    tp = _non_empty_str(payload.get("transcript_path"))
    if tp and atp == tp:
        return ""
    return atp


class ClaudeCodeAdapter(BaseAdapter):
    """Adapter for Claude Code PreToolUse, PostToolUse, UserPromptSubmit, and Stop hooks."""

    runtime = "claude_code"

    def state_key(self, payload: dict[str, Any]) -> str:
        sid = self.extract_session_id(payload)
        agent_id = _non_empty_str(payload.get("agent_id"))
        if agent_id:
            return f"{sid}__agent_{agent_id}"
        atp = _distinct_agent_transcript_path(payload)
        if atp:
            digest = hashlib.sha256(atp.encode("utf-8")).hexdigest()[:12]
            return f"{sid}:sub:atp-{digest}"
        return sid

    def detect_subagent(self, payload: dict[str, Any], st: dict[str, Any]) -> tuple[bool, str]:
        agent_id = _non_empty_str(payload.get("agent_id"))
        atp = _distinct_agent_transcript_path(payload)
        agent_type = _non_empty_str(payload.get("agent_type")) or _non_empty_str(
            payload.get("subagent_type")
        )
        if (
            agent_id
            or atp
            or payload.get("is_sidechain")
            or payload.get("isSidechain")
        ):
            return True, agent_type or _non_empty_str(st.get("agent_role"))
        return super().detect_subagent(payload, st)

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
        # Omit permissionDecision so Claude Code's normal allow/ask prompt flow is preserved.
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "additionalContext": reason,
            }
        }

    def format_pre_rewrite(
        self, tool_input: dict[str, Any], recommended_model: str, reason: str
    ) -> dict[str, Any]:
        updated = dict(tool_input)
        updated["model"] = recommended_model
        # Omit permissionDecision so updatedInput applies without bypassing user ask prompts.
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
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

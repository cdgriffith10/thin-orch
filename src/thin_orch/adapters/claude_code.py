"""Claude Code hook adapter (Read pre-flight guard, updatedInput model routing, agent_id isolation)."""
from __future__ import annotations

from typing import Any

from thin_orch.adapters.base import BaseAdapter


class ClaudeCodeAdapter(BaseAdapter):
    """Adapter for Claude Code PreToolUse, PostToolUse, UserPromptSubmit, and Stop hooks."""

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

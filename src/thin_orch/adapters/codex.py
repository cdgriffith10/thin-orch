"""OpenAI Codex hook adapter (PreToolUse permissionDecision, PostToolUse decision=block spill feedback)."""
from __future__ import annotations

from typing import Any

from thin_orch.adapters.base import BaseAdapter


class CodexAdapter(BaseAdapter):
    """Adapter for OpenAI Codex CLI hooks."""

    runtime = "codex"

    def state_key(self, payload: dict[str, Any]) -> str:
        sid = self.extract_session_id(payload)
        agent_id = str(payload.get("agent_id") or payload.get("subagent_id") or "").strip()
        if agent_id:
            return f"{sid}__agent_{agent_id}"
        return sid

    def detect_subagent(self, payload: dict[str, Any], st: dict[str, Any]) -> tuple[bool, str]:
        if payload.get("parent_thread_id") or payload.get("agent_id"):
            role = str(payload.get("agent_type") or payload.get("role") or st.get("agent_role") or "")
            return True, role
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

    def format_post_spill(self, tool_name: str, notice: str) -> dict[str, Any]:
        return {"decision": "block", "reason": notice}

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

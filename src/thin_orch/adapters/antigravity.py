"""Antigravity hook adapter (PreToolUse, PostToolUse with overwriteResult, UserPromptSubmit)."""
from __future__ import annotations

import json
import os
import re
from typing import Any

from thin_orch.adapters.base import BaseAdapter

ROLE_FROM_SYSTEM_RX = re.compile(r"\[jev-routed:\s*([a-zA-Z0-9_-]+)", re.IGNORECASE)


class AntigravityAdapter(BaseAdapter):
    """Adapter for Google Antigravity hook payloads."""

    runtime = "antigravity"

    def detect_subagent(self, payload: dict[str, Any], st: dict[str, Any]) -> tuple[bool, str]:
        if payload.get("is_subagent"):
            role = str(payload.get("agent_role") or payload.get("role") or st.get("agent_role") or "")
            return True, role

        last_user = str(payload.get("last_user_input") or payload.get("lastUserInput") or "").lstrip()
        if last_user.startswith("[Message]") or "[Message] timestamp=" in last_user[:200]:
            m = ROLE_FROM_SYSTEM_RX.search(last_user)
            return True, (m.group(1).lower() if m else str(st.get("agent_role") or ""))

        tp = str(payload.get("transcriptPath") or payload.get("transcript_path") or "")
        if tp and os.path.isfile(tp):
            try:
                with open(tp, "r", encoding="utf-8", errors="replace") as fh:
                    for _ in range(12):
                        line = fh.readline()
                        if not line:
                            break
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                        except Exception:
                            continue
                        src = str(row.get("source") or "").upper()
                        typ = str(row.get("type") or "").upper()
                        if src == "SYSTEM_SDK":
                            continue
                        if src == "USER_EXPLICIT" or typ == "USER_INPUT":
                            return False, ""
                        if src == "SYSTEM" and typ == "SYSTEM_MESSAGE":
                            content = str(row.get("content") or "")
                            m = ROLE_FROM_SYSTEM_RX.search(content)
                            return True, (m.group(1).lower() if m else "")
            except Exception:
                pass

        if st.get("is_subagent"):
            return True, str(st.get("agent_role") or "")
        return False, ""

    def format_pre_allow(self) -> dict[str, Any]:
        return {"decision": "allow"}

    def format_pre_deny(self, reason: str) -> dict[str, Any]:
        return {"decision": "deny", "reason": reason}

    def format_pre_warn(self, reason: str) -> dict[str, Any]:
        # Antigravity PreToolUse allows execution in warn mode without failing.
        return {"decision": "allow", "systemMessage": reason}

    def format_post_spill(self, tool_name: str, notice: str) -> dict[str, Any]:
        return {"overwriteResult": notice}

    def format_post_warn(self, notice: str) -> dict[str, Any]:
        return {"systemMessage": notice}

    def format_user_prompt_context(self, context: str) -> dict[str, Any]:
        return {"injectSteps": [{"systemMessage": {"systemMessage": context}}]}

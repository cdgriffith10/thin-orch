"""Antigravity hook adapter (PreToolUse, PostToolUse with overwriteResult, UserPromptSubmit)."""
from __future__ import annotations

import json
import os
import re
from typing import Any

from thin_orch.adapters.base import BaseAdapter
from thin_orch.core.config import ThinOrchConfig
from thin_orch.core.dispatcher import compute_prompt_hash
from thin_orch.core.state import read_state, reset_inline_counters, update_state
from thin_orch.core.telemetry import emit_event

ROLE_FROM_SYSTEM_RX = re.compile(
    r"(?:\[jev-routed:\s*|\[role:\s*|\bRole:\s*|TypeName\s*=\s*\"?)([a-zA-Z0-9_-]+)",
    re.IGNORECASE,
)


def _extract_role_hint(text: str) -> str:
    m = ROLE_FROM_SYSTEM_RX.search(text or "")
    if m:
        return m.group(1).strip().lower()
    if re.search(r"\b(finder|web researcher)\b", text or "", re.IGNORECASE):
        return "finder"
    return ""


class AntigravityAdapter(BaseAdapter):
    """Adapter for Google Antigravity hook payloads."""

    runtime = "antigravity"

    def detect_subagent(self, payload: dict[str, Any], st: dict[str, Any]) -> tuple[bool, str]:
        if payload.get("is_subagent") or payload.get("isSidechain"):
            role = str(
                payload.get("agent_role")
                or payload.get("agent_type")
                or payload.get("role")
                or st.get("agent_role")
                or ""
            ).strip().lower()
            return True, role

        last_user = str(payload.get("lastUserInput") or payload.get("last_user_input") or "").lstrip()
        if (
            last_user.startswith("[Message]")
            or "[Message] timestamp=" in last_user[:300]
            or "<subagent_reminder>" in last_user[:500]
        ):
            role = _extract_role_hint(last_user) or str(st.get("agent_role") or "")
            return True, role

        tp = str(payload.get("transcriptPath") or payload.get("transcript_path") or "")
        if tp and os.path.isfile(tp):
            try:
                with open(tp, "r", encoding="utf-8", errors="replace") as fh:
                    for _ in range(16):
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
                        if (src == "SYSTEM" and typ == "SYSTEM_MESSAGE") or typ == "SUBAGENT_REMINDER":
                            content = str(row.get("content") or "")
                            role = _extract_role_hint(content) or str(st.get("agent_role") or "")
                            return True, role
            except Exception:
                pass

        if st.get("is_subagent"):
            return True, str(st.get("agent_role") or "")
        return False, ""

    def handle_user_prompt_submit(
        self, payload: dict[str, Any], cfg: ThinOrchConfig
    ) -> dict[str, Any]:
        """Antigravity UserPromptSubmit resets counters without emitting injectSteps."""
        skey = self.state_key(payload)
        prompt = self.extract_user_prompt(payload)
        st_before = read_state(skey)
        is_sub, _ = self.detect_subagent(payload, st_before)
        if not is_sub:
            prev_calls = int(st_before.get("inline_calls") or 0)
            prev_tokens = int(st_before.get("inline_tokens") or 0)
            new_hash = compute_prompt_hash(prompt) if prompt else ""

            def _mut(st: dict[str, Any]) -> None:
                reset_inline_counters(st)
                st["warn_nudged_this_turn"] = False
                if prompt:
                    st["last_user_prompt"] = prompt[:4000]
                    st["last_user_turn_prompt_hash"] = new_hash
                if new_hash and st.get("last_dispatched_prompt_hash") != new_hash:
                    st["last_dispatched_prompt_hash"] = ""

            update_state(skey, _mut)
            emit_event(
                "user_prompt_submit",
                runtime=self.runtime,
                session_id=skey,
                data={"reset_calls": prev_calls, "reset_tokens": prev_tokens},
                cfg=cfg,
            )
        return {}

    def handle_pre_invocation(
        self, payload: dict[str, Any], cfg: ThinOrchConfig
    ) -> dict[str, Any]:
        return super().handle_user_prompt_submit(
            payload, cfg, only_reset_warn_on_new_prompt=True
        )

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

    def format_stop_block(self, reason: str) -> dict[str, Any]:
        return {"decision": "continue", "reason": reason}

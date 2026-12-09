"""Shared fail-open hook processing pipeline across all runtimes."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from thin_orch.core.config import ThinOrchConfig, load_config
from thin_orch.core.daily_log import maybe_spawn_daily_log_worker
from thin_orch.core.dispatcher import compute_prompt_hash, dispatch_prompt
from thin_orch.core.estimator import estimate_tokens
from thin_orch.core.grill import (
    handle_post_tool_use as grill_post_tool_use,
    handle_pre_tool_use as grill_pre_tool_use,
    handle_stop as grill_stop,
    handle_user_prompt as grill_user_prompt,
)
from thin_orch.core.policy import (
    SUBAGENT_DISPATCH_TOOLS,
    check_web_isolation,
    evaluate_and_reserve_inline_gate,
    evaluate_read_preflight,
    evaluate_subagent_routing,
    is_control_plane_exempt,
)
from thin_orch.core.state import (
    read_state,
    record_denied_hash,
    reset_inline_counters,
    spill_tool_output,
    update_state,
)
from thin_orch.core.telemetry import emit_event


class BaseAdapter:
    """Base fail-open hook adapter implementing P1-P6 across runtimes."""

    runtime: str = "base"

    def extract_event_name(self, payload: dict[str, Any]) -> str:
        raw = str(payload.get("hook_event_name") or payload.get("hookEventName") or "").strip()
        return raw

    def extract_session_id(self, payload: dict[str, Any]) -> str:
        for key in ("session_id", "conversationId", "conversation_id", "thread_id"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return "unknown"

    def state_key(self, payload: dict[str, Any]) -> str:
        """Session state key (subclasses may isolate by agent_id)."""
        return self.extract_session_id(payload)

    def extract_tool_name(self, payload: dict[str, Any]) -> str:
        tc = payload.get("toolCall")
        if isinstance(tc, dict) and tc.get("name"):
            return str(tc.get("name") or "").strip()
        return str(payload.get("tool_name") or payload.get("toolName") or "").strip()

    def extract_tool_input(self, payload: dict[str, Any]) -> Any:
        tc = payload.get("toolCall")
        if isinstance(tc, dict) and "args" in tc and tc["args"] is not None:
            return tc["args"]
        for key in ("tool_input", "toolInput", "input", "arguments"):
            if key in payload and payload[key] is not None:
                return payload[key]
        return {}

    def extract_tool_output(self, payload: dict[str, Any]) -> Any:
        for key in ("toolResult", "tool_response", "toolOutput", "tool_output", "output", "result"):
            if key in payload and payload[key] is not None:
                return payload[key]
        return ""

    def extract_user_prompt(self, payload: dict[str, Any]) -> str:
        for key in ("lastUserInput", "prompt", "user_prompt", "last_user_input", "content"):
            v = payload.get(key)
            if isinstance(v, str) and v.strip():
                return v
        return ""

    def extract_control_dirs(self, payload: dict[str, Any]) -> list[str]:
        dirs: list[str] = []
        art = str(payload.get("artifactDirectoryPath") or payload.get("artifact_directory_path") or "").strip()
        if art:
            dirs.append(art)
            dirs.append(str(Path(art) / "scratch"))
        return dirs

    def detect_subagent(self, payload: dict[str, Any], st: dict[str, Any]) -> tuple[bool, str]:
        if payload.get("is_subagent") or payload.get("isSidechain"):
            role = str(payload.get("agent_type") or payload.get("role") or st.get("agent_role") or "")
            return True, role
        if st.get("is_subagent"):
            return True, str(st.get("agent_role") or "")
        return False, ""

    def extract_subagent_fields(
        self, payload: dict[str, Any], tool_input: Any
    ) -> tuple[str, str, str]:
        """Return (role_or_type, prompt, requested_model) from a subagent dispatch tool call."""
        if not isinstance(tool_input, dict):
            return "", "", ""
        role = str(
            tool_input.get("subagent_type")
            or tool_input.get("TypeName")
            or tool_input.get("agent_type")
            or tool_input.get("Role")
            or tool_input.get("role")
            or ""
        )
        prompt = str(tool_input.get("prompt") or tool_input.get("Prompt") or "")
        model = str(tool_input.get("model") or tool_input.get("Model") or "")
        return role, prompt, model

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
        return None

    # --- Runtime output formatting ---
    def format_pre_allow(self) -> dict[str, Any]:
        return {}

    def format_pre_deny(self, reason: str) -> dict[str, Any]:
        return {"decision": "deny", "reason": reason}

    def format_pre_warn(self, reason: str) -> dict[str, Any]:
        return {}

    def format_pre_rewrite(
        self, tool_input: dict[str, Any], recommended_model: str, reason: str
    ) -> dict[str, Any]:
        return self.format_pre_allow()

    def format_post_spill(self, tool_name: str, notice: str) -> dict[str, Any]:
        return {}

    def format_post_warn(self, notice: str) -> dict[str, Any]:
        return {}

    def format_user_prompt_context(self, context: str) -> dict[str, Any]:
        return {}

    def format_stop_block(self, reason: str) -> dict[str, Any]:
        return {"decision": "block", "reason": reason}

    # --- Event handlers ---
    def handle_user_prompt_submit(
        self,
        payload: dict[str, Any],
        cfg: ThinOrchConfig,
        *,
        only_reset_warn_on_new_prompt: bool = False,
    ) -> dict[str, Any]:
        skey = self.state_key(payload)
        prompt = self.extract_user_prompt(payload)
        st_before = read_state(skey)
        is_sub, _ = self.detect_subagent(payload, st_before)
        if is_sub:
            return {}

        prev_calls = int(st_before.get("inline_calls") or 0)
        prev_tokens = int(st_before.get("inline_tokens") or 0)
        prompt_hash = compute_prompt_hash(prompt) if prompt else ""

        def _mut(st: dict[str, Any]) -> None:
            reset_inline_counters(st)
            if only_reset_warn_on_new_prompt:
                if prompt_hash and prompt_hash != str(st.get("last_user_turn_prompt_hash") or ""):
                    st["warn_nudged_this_turn"] = False
            else:
                st["warn_nudged_this_turn"] = False
            if prompt:
                st["last_user_prompt"] = prompt[:4000]
                st["last_user_turn_prompt_hash"] = prompt_hash

        update_state(skey, _mut)
        emit_event(
            "user_prompt_submit",
            runtime=self.runtime,
            session_id=skey,
            data={"reset_calls": prev_calls, "reset_tokens": prev_tokens},
            cfg=cfg,
        )

        try:
            plan = dispatch_prompt(
                prompt,
                runtime=self.runtime,
                cfg=cfg,
                is_subagent=is_sub,
                last_dispatched_prompt_hash=str(st_before.get("last_dispatched_prompt_hash") or ""),
            )
        except Exception:
            plan = None

        grill_res = grill_user_prompt(
            skey,
            prompt,
            is_subagent=is_sub,
            cfg=cfg,
            jev_intent=(plan.jev_grill_choice if plan is not None else None),
            runtime=self.runtime,
        )

        parts: list[str] = []
        if plan is not None and plan.directive:
            update_state(skey, lambda s: s.__setitem__("last_dispatched_prompt_hash", plan.prompt_hash))
            emit_event(
                "auto_dispatch",
                runtime=self.runtime,
                session_id=skey,
                data={
                    "delegation_level": cfg.delegation_level,
                    "source": plan.source,
                    "latency_ms": plan.latency_ms,
                    "task_count": len(plan.tasks),
                    "roles": [t.role for t in plan.tasks],
                    "grill_intent": plan.grill_intent,
                },
                cfg=cfg,
            )
            parts.append(plan.directive)
            if grill_res.active and grill_res.directive and not plan.grill_intent:
                parts.append(grill_res.directive)
        elif grill_res.active and grill_res.directive:
            parts.append(grill_res.directive)

        if parts:
            return self.format_user_prompt_context("\n\n".join(parts))
        return {}

    def handle_pre_invocation(
        self, payload: dict[str, Any], cfg: ThinOrchConfig
    ) -> dict[str, Any]:
        return self.handle_user_prompt_submit(payload, cfg)

    def _claim_warn_nudge(self, session_key: str) -> bool:
        """Atomically claim the per-turn advisory warn slot; return False if already nudged."""

        def _mutate(st: dict[str, Any]) -> bool:
            if st.get("warn_nudged_this_turn"):
                return False
            st["warn_nudged_this_turn"] = True
            return True

        return bool(update_state(session_key, _mutate))

    def handle_pre_tool_use(
        self, payload: dict[str, Any], cfg: ThinOrchConfig
    ) -> dict[str, Any]:
        skey = self.state_key(payload)
        tool_name = self.extract_tool_name(payload)
        tool_input = self.extract_tool_input(payload)
        control_dirs = self.extract_control_dirs(payload)
        st = read_state(skey)
        is_sub, agent_role = self.detect_subagent(payload, st)

        # P5: Mandatory Web Isolation (Main AND non-finder subagents)
        web_dec = check_web_isolation(
            tool_name,
            tool_input,
            is_subagent=is_sub,
            agent_role=agent_role,
            runtime=self.runtime,
            cfg=cfg,
        )
        if web_dec is not None:
            web_action = web_dec.action
            web_reason_code = web_dec.reason_code
            if web_dec.action == "warn" and not self._claim_warn_nudge(skey):
                web_action = "allow"
                web_reason_code = "warn_already_nudged"
            emit_event(
                "pre_tool_use",
                runtime=self.runtime,
                session_id=skey,
                data={
                    "tool_name": tool_name,
                    "is_subagent": is_sub,
                    "agent_role": agent_role,
                    "decision": web_action,
                    "reason_code": web_reason_code,
                    "inline_calls": int(st.get("inline_calls") or 0),
                    "inline_tokens": int(st.get("inline_tokens") or 0),
                },
                cfg=cfg,
            )
            if web_action == "deny":
                return self.format_pre_deny(web_dec.reason)
            if web_action == "warn":
                return self.format_pre_warn(web_dec.reason)
            return self.format_pre_allow()

        # P4: Subagent dispatch routing, grill seat recording & Main inline reset
        if tool_name.strip().lower() in SUBAGENT_DISPATCH_TOOLS:
            role_or_type, prompt, req_model = self.extract_subagent_fields(payload, tool_input)
            dec, deny_hash = evaluate_subagent_routing(
                role_or_type=role_or_type,
                prompt=prompt,
                requested_model=req_model,
                last_user_prompt=str(st.get("last_user_prompt") or ""),
                runtime=self.runtime,
                cfg=cfg,
                tool_name=tool_name,
                tool_input=tool_input,
                denied_hashes=list(st.get("denied_hashes") or []),
            )
            if deny_hash:
                update_state(skey, lambda s: record_denied_hash(s, deny_hash))

            grill_dec = grill_pre_tool_use(
                skey,
                tool_name,
                tool_input,
                is_subagent=is_sub,
                routing_allowed=(dec.action != "deny"),
                cfg=cfg,
                runtime=self.runtime,
            )

            dispatch_decision = (
                grill_dec.action
                if dec.action != "deny" and grill_dec is not None
                else dec.action
            )
            dispatch_reason_code = (
                grill_dec.reason_code
                if dec.action != "deny" and grill_dec is not None
                else dec.reason_code
            )
            warn_claimed = False
            if dec.action == "warn" and (
                grill_dec is None or grill_dec.action not in ("deny", "warn")
            ):
                warn_claimed = self._claim_warn_nudge(skey)
                if not warn_claimed:
                    dispatch_decision = "allow"
                    dispatch_reason_code = "warn_already_nudged"

            emit_event(
                "subagent_dispatch",
                runtime=self.runtime,
                session_id=skey,
                data={
                    "role": role_or_type,
                    "requested_model": req_model,
                    "routed_model": dec.recommended_model or req_model,
                    "tier": dec.target_tier,
                    "decision": dispatch_decision,
                    "reason_code": dispatch_reason_code,
                },
                cfg=cfg,
            )

            if dec.action == "deny":
                return self.format_pre_deny(dec.reason)
            if grill_dec is not None:
                if grill_dec.action == "deny":
                    return self.format_pre_deny(grill_dec.reason)
                if grill_dec.action == "warn":
                    if not is_sub:
                        update_state(skey, reset_inline_counters)
                    return self.format_pre_warn(grill_dec.reason)

            # Allowed subagent dispatch resets Main's bounded inline counters immediately.
            if not is_sub:
                update_state(skey, reset_inline_counters)

            if dec.action == "rewrite_model" and isinstance(tool_input, dict):
                return self.format_pre_rewrite(tool_input, dec.recommended_model, dec.reason)
            if dec.action == "warn":
                if warn_claimed:
                    return self.format_pre_warn(dec.reason)
                return self.format_pre_allow()
            return self.format_pre_allow()

        # Grill PreToolUse gate (user-question tools require completed high-tier grill seat)
        grill_dec = grill_pre_tool_use(
            skey,
            tool_name,
            tool_input,
            is_subagent=is_sub,
            routing_allowed=True,
            cfg=cfg,
            runtime=self.runtime,
        )
        if grill_dec is not None:
            emit_event(
                "pre_tool_use",
                runtime=self.runtime,
                session_id=skey,
                data={
                    "tool_name": tool_name,
                    "is_subagent": is_sub,
                    "decision": grill_dec.action,
                    "reason_code": grill_dec.reason_code,
                },
                cfg=cfg,
            )
            if grill_dec.action == "deny":
                return self.format_pre_deny(grill_dec.reason)
            if grill_dec.action == "warn":
                return self.format_pre_warn(grill_dec.reason)

        # Runtime-specific pre-flight guards
        extra = self.pre_tool_extra(payload, skey, is_sub, tool_name, tool_input, st, cfg)
        if extra is not None:
            return extra

        # Shared cross-runtime Read preflight guard (text files + oversized vision images)
        pf_dec, pf_hash, pf_tokens = evaluate_read_preflight(
            tool_name=tool_name,
            tool_input=tool_input,
            is_subagent=is_sub,
            denied_hashes=list(st.get("denied_hashes") or []),
            runtime=self.runtime,
            cfg=cfg,
            control_dirs=control_dirs,
        )
        if pf_dec is not None:
            if pf_hash:
                update_state(skey, lambda s: record_denied_hash(s, pf_hash))
            pf_action = pf_dec.action
            pf_reason_code = pf_dec.reason_code
            warn_suppressed = pf_dec.action == "warn" and not self._claim_warn_nudge(skey)
            if warn_suppressed:
                pf_action = "allow"
                pf_reason_code = "warn_already_nudged"
            emit_event(
                "pre_tool_use",
                runtime=self.runtime,
                session_id=skey,
                data={
                    "tool_name": tool_name,
                    "is_subagent": is_sub,
                    "decision": pf_action,
                    "reason_code": pf_reason_code,
                    "est_tokens": pf_tokens,
                },
                cfg=cfg,
            )
            if pf_action == "deny":
                return self.format_pre_deny(pf_dec.reason)
            if pf_action == "warn":
                return self.format_pre_warn(pf_dec.reason)
            if warn_suppressed:
                return self.format_pre_allow()

        # P1: Atomic Bounded Inline Gate (reserves inline_calls in PreToolUse under lock)
        dec, cur_calls, cur_tokens = evaluate_and_reserve_inline_gate(
            session_id=skey,
            tool_name=tool_name,
            tool_input=tool_input,
            is_subagent=is_sub,
            runtime=self.runtime,
            cfg=cfg,
            control_dirs=control_dirs,
        )

        emit_event(
            "pre_tool_use",
            runtime=self.runtime,
            session_id=skey,
            data={
                "tool_name": tool_name,
                "is_subagent": is_sub,
                "decision": dec.action,
                "reason_code": dec.reason_code,
                "inline_calls": cur_calls,
                "inline_tokens": cur_tokens,
            },
            cfg=cfg,
        )
        if dec.action == "deny":
            return self.format_pre_deny(dec.reason)
        if dec.action == "warn":
            return self.format_pre_warn(dec.reason)
        return self.format_pre_allow()

    def handle_post_tool_use(
        self, payload: dict[str, Any], cfg: ThinOrchConfig
    ) -> dict[str, Any]:
        skey = self.state_key(payload)
        tool_name = self.extract_tool_name(payload)
        tool_input = self.extract_tool_input(payload)
        tool_output = self.extract_tool_output(payload)
        control_dirs = self.extract_control_dirs(payload)

        st_before = read_state(skey)
        is_sub, _ = self.detect_subagent(payload, st_before)

        post_notice = grill_post_tool_use(
            skey,
            tool_name,
            tool_input,
            is_subagent=is_sub,
            cfg=cfg,
        )

        # Subagent dispatch resets Main counters on completion too.
        if tool_name.strip().lower() in SUBAGENT_DISPATCH_TOOLS:
            if not is_sub:
                update_state(skey, reset_inline_counters)
            return {}

        if is_sub and cfg.subagent_bypass:
            return {}

        if is_control_plane_exempt(tool_name, tool_input, cfg, control_dirs=control_dirs):
            if post_notice:
                return self.format_post_warn(post_notice)
            return {}

        est = estimate_tokens(
            tool_output,
            chars_per_token=cfg.chars_per_token,
            image_flat_tokens=cfg.image_flat_tokens,
        )

        should_spill = est.tokens > cfg.max_inline_tokens and cfg.mode in ("enforce", "warn")

        # Accumulate inline_tokens only (inline_calls already atomically reserved in PreToolUse).
        def _update(st: dict[str, Any]) -> tuple[int, int, bool]:
            calls = int(st.get("inline_calls") or 0)
            tokens = int(st.get("inline_tokens") or 0) + est.tokens
            st["inline_tokens"] = tokens
            emit_warn_nudge = False
            if (
                not should_spill
                and cfg.mode == "warn"
                and (calls >= cfg.max_inline_calls or tokens > cfg.max_inline_tokens)
                and not st.get("warn_nudged_this_turn")
            ):
                st["warn_nudged_this_turn"] = True
                emit_warn_nudge = True
            return calls, tokens, emit_warn_nudge

        new_calls, new_tokens, emit_warn_nudge = update_state(skey, _update)

        spilled_path = ""
        response: dict[str, Any] = {}

        # P3: PostToolUse output spill when single output exceeds max_inline_tokens
        if should_spill:
            out_text = (
                tool_output
                if isinstance(tool_output, str)
                else json.dumps(tool_output, ensure_ascii=False, default=str)
            )
            spill = spill_tool_output(
                skey,
                tool_name,
                out_text,
                est_tokens=est.tokens,
                preview_chars=cfg.spill_preview_chars,
                recommended_model=cfg.model_for_tier(self.runtime, "fast"),
            )
            spilled_path = str(spill.spill_path)
            update_state(
                skey,
                lambda s: s.__setitem__("total_spills", int(s.get("total_spills") or 0) + 1),
            )
            if cfg.mode == "enforce":
                response = self.format_post_spill(tool_name, spill.notice)
            else:
                response = self.format_post_warn(spill.notice)
        elif emit_warn_nudge:
            nudge = (
                f"[thin-orch warn] Inline budget reached (calls={new_calls}/{cfg.max_inline_calls}, "
                f"tokens={new_tokens}/{cfg.max_inline_tokens}). Delegate next step to a subagent."
            )
            response = self.format_post_warn(nudge)

        emit_event(
            "post_tool_use",
            runtime=self.runtime,
            session_id=skey,
            data={
                "tool_name": tool_name,
                "is_subagent": is_sub,
                "raw_chars": est.raw_chars,
                "text_chars": est.text_chars,
                "est_tokens": est.tokens,
                "image_count": est.image_count,
                "spilled": bool(spilled_path),
                "spill_path": spilled_path,
                "inline_calls": new_calls,
                "inline_tokens": new_tokens,
            },
            cfg=cfg,
        )
        return response

    def handle_stop(
        self, payload: dict[str, Any], cfg: ThinOrchConfig
    ) -> dict[str, Any]:
        skey = self.state_key(payload)
        st_before = read_state(skey)
        is_sub, _ = self.detect_subagent(payload, st_before)
        if not is_sub:
            prev_calls = int(st_before.get("inline_calls") or 0)
            prev_tokens = int(st_before.get("inline_tokens") or 0)
            update_state(skey, reset_inline_counters)
            emit_event(
                "stop",
                runtime=self.runtime,
                session_id=skey,
                data={"reset_calls": prev_calls, "reset_tokens": prev_tokens},
                cfg=cfg,
            )
            stop_dec = grill_stop(
                skey,
                payload,
                is_subagent=is_sub,
                cfg=cfg,
                runtime=self.runtime,
            )
            if stop_dec.block:
                emit_event(
                    "stop_blocked",
                    runtime=self.runtime,
                    session_id=skey,
                    data={"reason": stop_dec.reason},
                    cfg=cfg,
                )
                return self.format_stop_block(stop_dec.reason)
            tp = str(payload.get("transcript_path") or payload.get("transcriptPath") or "").strip()
            maybe_spawn_daily_log_worker(
                skey,
                tp,
                is_subagent=is_sub,
                runtime=self.runtime,
                cfg=cfg,
                payload=payload,
            )
        return {}

    def handle_payload(
        self, payload: dict[str, Any], *, cfg: ThinOrchConfig | None = None
    ) -> dict[str, Any]:
        """Dispatch a single hook payload cleanly; fail-open on any unexpected state."""
        if not isinstance(payload, dict):
            return {}
        config = cfg if cfg is not None else load_config()
        event = self.extract_event_name(payload)
        if event == "PreInvocation":
            return self.handle_pre_invocation(payload, config)
        if event == "UserPromptSubmit":
            return self.handle_user_prompt_submit(payload, config)
        if event == "PreToolUse":
            return self.handle_pre_tool_use(payload, config)
        if event == "PostToolUse":
            return self.handle_post_tool_use(payload, config)
        if event == "Stop":
            return self.handle_stop(payload, config)
        return {}

    def run_stdio(self) -> int:
        """Read JSON from stdin, process fail-open, write JSON to stdout, always exit 0."""
        payload: dict[str, Any] = {}
        try:
            raw = sys.stdin.read()
            if not raw.strip():
                sys.stdout.write("{}")
                return 0
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                sys.stdout.write("{}")
                return 0
            payload = parsed
            out = self.handle_payload(payload)
            sys.stdout.write(json.dumps(out))
            return 0
        except Exception:
            if self.extract_event_name(payload) == "PreToolUse":
                sys.stdout.write(json.dumps(self.format_pre_allow()))
            else:
                sys.stdout.write("{}")
            return 0

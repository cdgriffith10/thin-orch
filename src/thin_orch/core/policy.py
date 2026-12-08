"""Core policy engine encoding Principles P1-P5 (Bounded Inline, Model Routing, Web Isolation)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thin_orch.core.config import ThinOrchConfig
from thin_orch.core.models import TIER_RANK, infer_model_tier

# Control-plane orchestration & UI tools never count toward bounded inline limits.
EXEMPT_ORCHESTRATION_TOOLS: frozenset[str] = frozenset(
    {
        "ask_question",
        "askuserquestion",
        "request_user_input",
        "update_steps",
        "update_focus",
        "send_message",
        "sendmessage",
        "send_input",
        "invoke_subagent",
        "agent",
        "task",
        "spawn_agent",
        "manage_subagents",
        "todowrite",
        "taskcreate",
        "taskupdate",
        "tasklist",
        "taskget",
        "list_resources",
        "wait",
    }
)

SUBAGENT_DISPATCH_TOOLS: frozenset[str] = frozenset(
    {"invoke_subagent", "agent", "task", "spawn_agent"}
)

WEB_TOOLS: frozenset[str] = frozenset(
    {"search_web", "read_url_content", "websearch", "webfetch", "web_search", "fetch_url"}
)

SHELL_TOOLS: frozenset[str] = frozenset(
    {"run_command", "bash", "shell", "exec_command", "shell_command"}
)

FILE_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "view_file",
        "read",
        "write_to_file",
        "write_file",
        "write",
        "edit_file",
        "edit",
        "multiedit",
        "replace_file_content",
        "multi_replace_file_content",
        "apply_patch",
    }
)

FAST_ROLES: frozenset[str] = frozenset(
    {"recon", "scout", "librarian", "explore", "lookup", "search", "grep", "sweep"}
)
MID_ROLES: frozenset[str] = frozenset(
    {"builder", "finder", "scribe", "coder", "implementer", "writer"}
)
HIGH_ROLES: frozenset[str] = frozenset(
    {"verify", "verifier", "reviewer", "analyst", "experimenter", "engineer", "ml", "architect"}
)

GRILL_TAG_RX = re.compile(r"\[grill-(?:questioner|blind):[^\]]*\]", re.IGNORECASE)
USER_MODEL_REQ_RX = re.compile(
    r"(?:\b(?:use|with|on|via|run(?:\s+on)?|model\s*[:=])\s+"
    r"(opus(?:-5\.5)?|sonnet(?:-5\.5)?|haiku(?:-5[-.]5)?|fable(?:-5\.2)?|"
    r"flash_lite|flash-lite|flash|inherit|gpt-5\.4-mini|gpt-5\.6-sol|gpt-5\.6-terra)\b)",
    re.IGNORECASE,
)

# Localhost targets allowed for curl/wget without finder isolation.
LOCALHOST_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})
URL_RX = re.compile(r"https?://(\[::1\]|[^\s/:\"'`]+)", re.IGNORECASE)
CURL_WGET_RX = re.compile(r"(?:^|[;&|\s(])(?:curl|wget)\b", re.IGNORECASE)


def canonical_args_hash(tool_name: str, tool_input: Any) -> str:
    """Deterministic hash of (normalized_tool_name, normalized_args) for retry circuit breaking."""
    try:
        serialized = json.dumps(
            {"tool": tool_name.strip().lower(), "args": tool_input},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
    except Exception:
        serialized = f"{tool_name}:{tool_input!r}"
    return hashlib.sha256(serialized.encode("utf-8", errors="replace")).hexdigest()[:16]


def _extract_command(tool_input: Any) -> str:
    if isinstance(tool_input, str):
        return tool_input
    if isinstance(tool_input, dict):
        for key in ("command", "CommandLine", "cmd", "script"):
            v = tool_input.get(key)
            if isinstance(v, str):
                return v
    return ""


def _extract_file_paths(tool_input: Any) -> list[str]:
    paths: list[str] = []
    if isinstance(tool_input, dict):
        for key in (
            "file_path",
            "path",
            "Path",
            "TargetFile",
            "AbsolutePath",
            "target_file",
        ):
            v = tool_input.get(key)
            if isinstance(v, str) and v.strip():
                paths.append(v.strip())
        patch = tool_input.get("patch") or tool_input.get("input") or ""
        if isinstance(patch, str) and "*** Begin Patch" in patch:
            for line in patch.splitlines():
                for prefix in ("*** Add File: ", "*** Update File: ", "*** Delete File: "):
                    if line.startswith(prefix):
                        paths.append(line[len(prefix) :].strip())
    return paths


def is_exempt_shell_command(cmd: str) -> bool:
    """Return True if shell command is a tiny read-only control-plane command."""
    stripped = (cmd or "").strip()
    if not stripped:
        return False
    # Never exempt compound/piped shell chains that might smuggle heavy work.
    if any(sep in stripped for sep in ("&&", "||", ";", "|", "\n", "`", "$(")):
        return False
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        tokens = stripped.split()
    if not tokens:
        return False

    exe = os.path.basename(tokens[0]).lower()
    if exe == "thin-orch":
        return True
    if exe == "jev-route":
        return True
    if exe == "lab" and len(tokens) >= 2 and tokens[1].lower() in {"next", "spec", "card", "plan", "how"}:
        return True
    if exe == "git":
        # Handle `git status ...` or `git -C <dir> status ...`
        idx = 1
        while idx < len(tokens):
            tok = tokens[idx]
            if tok == "-C" and idx + 1 < len(tokens):
                idx += 2
                continue
            if tok.startswith("-"):
                idx += 1
                continue
            return tok.lower() == "status"
    return False


def is_control_plane_exempt(
    tool_name: str,
    tool_input: Any,
    cfg: ThinOrchConfig,
) -> bool:
    """Return True if the tool invocation belongs to the control plane (exempt from P1 gate)."""
    norm = tool_name.strip().lower()
    if norm in EXEMPT_ORCHESTRATION_TOOLS:
        return True
    if norm in SHELL_TOOLS:
        return is_exempt_shell_command(_extract_command(tool_input))
    if norm in FILE_TOOLS:
        paths = _extract_file_paths(tool_input)
        if paths and all(Path(p).name in cfg.exempt_files for p in paths):
            return True
    return False


def check_web_isolation(
    tool_name: str,
    tool_input: Any,
    *,
    is_subagent: bool,
    agent_role: str,
    runtime: str,
    cfg: ThinOrchConfig,
) -> PolicyDecision | None:
    """P5: Block Main and non-finder subagents from web tools and non-localhost curl/wget."""
    if not cfg.web_isolation:
        return None
    if is_subagent and agent_role.strip().lower() == "finder":
        return None

    norm = tool_name.strip().lower()
    is_web_tool = norm in WEB_TOOLS
    is_external_curl = False

    if norm in SHELL_TOOLS:
        cmd = _extract_command(tool_input)
        if CURL_WGET_RX.search(cmd):
            hosts = [m.group(1).lower() for m in URL_RX.finditer(cmd)]
            if hosts:
                is_external_curl = any(h not in LOCALHOST_HOSTS for h in hosts)
            else:
                # curl/wget with bare hostname (e.g., `curl example.com`) without localhost
                lowered = cmd.lower()
                if not any(lh in lowered for lh in LOCALHOST_HOSTS):
                    is_external_curl = True

    if not (is_web_tool or is_external_curl):
        return None

    finder_model = cfg.model_for_tier(runtime, "mid")
    if runtime == "antigravity":
        template = f'invoke_subagent(TypeName="finder", Role="Web Researcher", Model="{finder_model}", Prompt="...")'
    elif runtime == "codex":
        template = f'spawn_agent(agent_type="finder", model="{finder_model}", prompt="...")'
    else:
        template = f'Agent(subagent_type="finder", model="{finder_model}", prompt="...")'

    reason = (
        f"[thin-orch/web-isolation] Direct web access (`{tool_name}`) is restricted to `finder` "
        f"({finder_model} tier) because WebSearch/WebFetch averages 1,729+ tokens into Main's context.\n"
        f"Dispatch a `finder` subagent instead:\n  {template}"
    )
    if cfg.mode == "enforce":
        return PolicyDecision(action="deny", reason_code="web_isolation", reason=reason)
    if cfg.mode == "warn":
        return PolicyDecision(action="warn", reason_code="web_isolation", reason=reason)
    return PolicyDecision(action="audit", reason_code="web_isolation", reason=reason)


def extract_user_requested_model(last_user_prompt: str) -> str | None:
    """Detect explicit model selection in the latest user prompt."""
    if not last_user_prompt:
        return None
    m = USER_MODEL_REQ_RX.search(last_user_prompt)
    if not m:
        return None
    return m.group(1).lower()


def required_tier_for_subagent(role_or_type: str, prompt: str) -> tuple[str | None, bool]:
    """Return (required_tier, is_grill_locked) for a subagent dispatch."""
    if GRILL_TAG_RX.search(prompt or "") or GRILL_TAG_RX.search(role_or_type or ""):
        return "high", True
    role_norm = (role_or_type or "").strip().lower()
    for token in re.split(r"[^a-z0-9]+", role_norm):
        if token in HIGH_ROLES:
            return "high", False
    for token in re.split(r"[^a-z0-9]+", role_norm):
        if token in MID_ROLES:
            return "mid", False
    for token in re.split(r"[^a-z0-9]+", role_norm):
        if token in FAST_ROLES:
            return "fast", False
    return None, False


@dataclass(frozen=True)
class PolicyDecision:
    """Outcome of a policy check."""

    action: str  # "allow" | "deny" | "warn" | "audit" | "rewrite_model"
    reason_code: str = ""
    reason: str = ""
    recommended_model: str = ""
    target_tier: str = ""


def evaluate_subagent_routing(
    *,
    role_or_type: str,
    prompt: str,
    requested_model: str,
    last_user_prompt: str,
    runtime: str,
    cfg: ThinOrchConfig,
    tool_name: str,
    tool_input: Any,
    denied_hashes: list[str],
) -> tuple[PolicyDecision, str | None]:
    """P4: Evaluate 3-tier subagent model routing. Returns (decision, hash_to_record_if_deny)."""
    rt_norm = (runtime or "").strip().lower()
    disabled = {r.strip().lower() for r in cfg.model_routing_disabled_runtimes}
    if not cfg.model_routing or rt_norm in disabled or (rt_norm == "claude" and "claude_code" in disabled):
        return PolicyDecision(action="allow"), None

    req_tier, grill_locked = required_tier_for_subagent(role_or_type, prompt)
    if req_tier is None:
        return PolicyDecision(action="allow"), None

    user_model = extract_user_requested_model(last_user_prompt)
    if user_model and not grill_locked:
        # Honor explicit user model choice in latest prompt.
        return PolicyDecision(action="allow", reason_code="user_override"), None

    target_model = cfg.model_for_tier(runtime, req_tier)
    cur_tier = infer_model_tier(requested_model)
    # Missing/empty model defaults to Main's high tier ("inherit" / "opus" / "fable").
    effective_tier = cur_tier or "high"

    arg_hash = canonical_args_hash(tool_name, tool_input)

    # Downgrade guard: NEVER downgrade grill tags, high-tier roles, or builder/finder to fast.
    if TIER_RANK[effective_tier] < TIER_RANK[req_tier]:
        reason = (
            f"[thin-orch/model-tier] Refusing to downgrade `{role_or_type or 'subagent'}` "
            f"(requires `{req_tier}` tier -> `{target_model}`, got `{requested_model or effective_tier}`)."
        )
        if cfg.mode == "enforce":
            return (
                PolicyDecision(
                    action="deny",
                    reason_code="model_downgrade_blocked",
                    reason=reason,
                    recommended_model=target_model,
                    target_tier=req_tier,
                ),
                None,  # Hard block downgrades even on retry.
            )
        return (
            PolicyDecision(
                action="warn" if cfg.mode == "warn" else "audit",
                reason_code="model_downgrade_blocked",
                reason=reason,
                recommended_model=target_model,
                target_tier=req_tier,
            ),
            None,
        )

    # Over-provisioned tier (e.g., recon on opus/inherit/sonnet, or builder on opus/inherit).
    if TIER_RANK[effective_tier] > TIER_RANK[req_tier]:
        if runtime == "claude_code" and cfg.mode == "enforce":
            return (
                PolicyDecision(
                    action="rewrite_model",
                    reason_code="model_tier_routed",
                    reason=f"Routed `{role_or_type}` from `{requested_model or effective_tier}` to `{target_model}` ({req_tier} tier).",
                    recommended_model=target_model,
                    target_tier=req_tier,
                ),
                None,
            )
        if arg_hash in denied_hashes:
            return PolicyDecision(action="allow", reason_code="retry_circuit_breaker"), None
        reason = (
            f"[thin-orch/model-tier] `{role_or_type}` belongs on `{req_tier}` tier (`{target_model}`), "
            f"not `{requested_model or effective_tier}`. Re-dispatch with `{target_model}` to save 59-76%."
        )
        if cfg.mode == "enforce":
            return (
                PolicyDecision(
                    action="deny",
                    reason_code="model_tier_downgrade_recommended",
                    reason=reason,
                    recommended_model=target_model,
                    target_tier=req_tier,
                ),
                arg_hash,
            )
        return (
            PolicyDecision(
                action="warn" if cfg.mode == "warn" else "audit",
                reason_code="model_tier_downgrade_recommended",
                reason=reason,
                recommended_model=target_model,
                target_tier=req_tier,
            ),
            None,
        )

    return PolicyDecision(action="allow"), None


def evaluate_inline_gate(
    *,
    tool_name: str,
    tool_input: Any,
    inline_calls: int,
    inline_tokens: int,
    denied_hashes: list[str],
    is_subagent: bool,
    runtime: str,
    cfg: ThinOrchConfig,
) -> tuple[PolicyDecision, str | None]:
    """P1: Enforce bounded inline gate (k <= 2 AND S <= 2,000 tok) with deny-once circuit breaker."""
    if is_subagent and cfg.subagent_bypass:
        return PolicyDecision(action="allow", reason_code="subagent_bypass"), None

    if is_control_plane_exempt(tool_name, tool_input, cfg):
        return PolicyDecision(action="allow", reason_code="control_plane_exempt"), None

    over_calls = inline_calls >= cfg.max_inline_calls
    over_tokens = inline_tokens > cfg.max_inline_tokens
    if not (over_calls or over_tokens):
        return PolicyDecision(action="allow"), None

    arg_hash = canonical_args_hash(tool_name, tool_input)
    if arg_hash in denied_hashes:
        return PolicyDecision(action="allow", reason_code="retry_circuit_breaker"), None

    fast_model = cfg.model_for_tier(runtime, "fast")
    mid_model = cfg.model_for_tier(runtime, "mid")
    reason = (
        f"[thin-orch/bounded-inline] Main inline budget exceeded "
        f"(calls={inline_calls}/{cfg.max_inline_calls}, tokens={inline_tokens}/{cfg.max_inline_tokens}). "
        f"Delegate multi-step lookups to `{fast_model}` (recon/scout) or edits/builds to `{mid_model}` (builder), "
        f"or retry the exact same call if intentionally required."
    )
    if cfg.mode == "enforce":
        return (
            PolicyDecision(action="deny", reason_code="bounded_inline_exceeded", reason=reason),
            arg_hash,
        )
    if cfg.mode == "warn":
        return (
            PolicyDecision(action="warn", reason_code="bounded_inline_exceeded", reason=reason),
            None,
        )
    return (
        PolicyDecision(action="audit", reason_code="bounded_inline_exceeded", reason=reason),
        None,
    )

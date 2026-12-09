"""Core policy engine encoding Principles P1-P5 (Bounded Inline, Model Routing, Web Isolation)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from thin_orch.core.config import ThinOrchConfig, config_path, data_dir
from thin_orch.core.models import TIER_RANK, infer_model_tier
from thin_orch.core.state import record_denied_hash, reserve_inline_call, update_state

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

READ_TOOLS: frozenset[str] = frozenset({"read", "read_file", "view_file"})
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".svg", ".tiff", ".tif"}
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
    r"(opus(?:-[0-9.]+)?|sonnet(?:-[0-9.]+)?|haiku(?:-[0-9.-]+)?|"
    r"claude-(?:opus|sonnet|haiku)-[0-9.-]+|"
    r"fable(?:-5\.2)?|flash_lite|flash-lite|flash|inherit|"
    r"gemini-2\.5-(?:pro|flash-lite|flash)|"
    r"gpt-5(?:\.4-mini|\.3-codex|\.4|-mini)?|gpt-4\.1(?:-mini|-nano)?|gpt-4o(?:-mini)?|"
    r"o3|o4-mini)\b)",
    re.IGNORECASE,
)

# Localhost targets allowed for curl/wget without finder isolation.
LOCALHOST_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
URL_ANY_RX = re.compile(r"https?://[^\s\"'`;|&()<>]+", re.IGNORECASE)
CURL_WGET_RX = re.compile(r"(?:^|[;&|\s(\"'`])(?:curl|wget)\b", re.IGNORECASE)
INTERPRETER_NET_RX = re.compile(
    r"\b(?:python3?|node|deno|bun|ruby|perl|php|bash|sh|zsh|dash)\b"
    r"[\s\S]*?"
    r"(?:\b(?:urllib(?:\.request)?|requests|httpx|aiohttp|http\.client|urlopen|fetch|axios|undici|"
    r"http\.get|https\.get|net::http|lwp|curl|wget)\b)",
    re.IGNORECASE,
)
HEADER_FLAG_RX = re.compile(
    r"(?:\s|^)(?:-H|--header)(?:\s+|\s*=\s*)(?:\"[^\"]*\"|'[^']*'|\S+)",
    re.IGNORECASE,
)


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


def _resolve_control_dirs(extra_dirs: Iterable[str | Path] | None = None) -> list[Path]:
    dirs: list[Path] = [
        data_dir().resolve(strict=False),
        config_path().parent.resolve(strict=False),
    ]
    env_scratch = os.environ.get("THIN_ORCH_SCRATCH_DIR", "").strip()
    if env_scratch:
        dirs.append(Path(env_scratch).expanduser().resolve(strict=False))
    if extra_dirs:
        for d in extra_dirs:
            if d:
                dirs.append(Path(os.path.expanduser(str(d))).resolve(strict=False))
    return dirs


def _is_within_dir(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def is_control_plane_exempt(
    tool_name: str,
    tool_input: Any,
    cfg: ThinOrchConfig,
    *,
    control_dirs: Iterable[str | Path] | None = None,
) -> bool:
    """Return True if the tool invocation belongs to the control plane (exempt from P1 gate)."""
    norm = tool_name.strip().lower()
    if norm in EXEMPT_ORCHESTRATION_TOOLS:
        return True
    if norm in SHELL_TOOLS:
        return is_exempt_shell_command(_extract_command(tool_input))
    if norm in FILE_TOOLS:
        paths = _extract_file_paths(tool_input)
        if not paths:
            return False
        allowed_dirs = _resolve_control_dirs(control_dirs)
        exempt_names = set(cfg.exempt_files)
        for p in paths:
            resolved = Path(os.path.expanduser(p)).resolve(strict=False)
            if resolved.name not in exempt_names:
                return False
            if not any(_is_within_dir(resolved, d) for d in allowed_dirs):
                return False
        return True
    return False


def _is_external_network_command(cmd: str) -> bool:
    """Detect external network access in shell commands, including spoofed Host/userinfo and wrappers."""
    if not cmd:
        return False
    has_curl_wget = bool(CURL_WGET_RX.search(cmd))
    has_interp_net = bool(INTERPRETER_NET_RX.search(cmd))
    if not (has_curl_wget or has_interp_net):
        return False

    urls = URL_ANY_RX.findall(cmd)
    if urls:
        for raw_url in urls:
            cleaned_url = raw_url.rstrip("),.;'\"")
            try:
                parsed = urlparse(cleaned_url)
            except ValueError:
                return True
            host = (parsed.hostname or "").lower()
            if host not in LOCALHOST_HOSTS:
                return True
        return False

    # Strip `-H "Host: localhost"` style headers before checking bare-host targets.
    stripped_headers = HEADER_FLAG_RX.sub(" ", cmd)
    if has_interp_net:
        return not bool(
            re.search(
                r"(?:^|[\s'\"(=])(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:[/\s'\")]|$)",
                stripped_headers,
                re.IGNORECASE,
            )
        )
    try:
        tokens = shlex.split(stripped_headers)
    except ValueError:
        tokens = stripped_headers.split()
    for tok in tokens:
        low_tok = tok.lower()
        if "@" in low_tok:
            return True
        if re.match(r"^(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:/.*)?$", low_tok):
            return False
    return True


def check_web_isolation(
    tool_name: str,
    tool_input: Any,
    *,
    is_subagent: bool,
    agent_role: str,
    runtime: str,
    cfg: ThinOrchConfig,
) -> PolicyDecision | None:
    """P5: Block Main and non-finder subagents from web tools and non-localhost network commands."""
    if not cfg.web_isolation:
        return None
    if is_subagent and agent_role.strip().lower() == "finder":
        return None

    norm = tool_name.strip().lower()
    is_web_tool = norm in WEB_TOOLS
    is_external_cmd = (
        _is_external_network_command(_extract_command(tool_input))
        if norm in SHELL_TOOLS
        else False
    )

    if not (is_web_tool or is_external_cmd):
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
    # Hyphenated subroles like `builder-verify` inherit their top-level role (`builder` -> mid).
    if "-" in role_norm and " " not in role_norm:
        prefix = role_norm.split("-", 1)[0]
        if prefix in MID_ROLES:
            return "mid", False
        if prefix in FAST_ROLES:
            return "fast", False
        if prefix in HIGH_ROLES:
            return "high", False
    tokens = [t for t in re.split(r"[^a-z0-9]+", role_norm) if t]
    for token in tokens:
        if token in HIGH_ROLES:
            return "high", False
    for token in tokens:
        if token in MID_ROLES:
            return "mid", False
    for token in tokens:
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
    control_dirs: Iterable[str | Path] | None = None,
) -> tuple[PolicyDecision, str | None]:
    """P1: Enforce bounded inline gate (k <= 2 AND S <= 2,000 tok) with deny-once circuit breaker."""
    if is_subagent and cfg.subagent_bypass:
        return PolicyDecision(action="allow", reason_code="subagent_bypass"), None

    if is_control_plane_exempt(tool_name, tool_input, cfg, control_dirs=control_dirs):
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
        f"Delegate multi-step lookups to `{fast_model}` (recon) or edits/builds to `{mid_model}` (builder), "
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


def evaluate_and_reserve_inline_gate(
    *,
    session_id: str,
    tool_name: str,
    tool_input: Any,
    is_subagent: bool,
    runtime: str,
    cfg: ThinOrchConfig,
    control_dirs: Iterable[str | Path] | None = None,
) -> tuple[PolicyDecision, int, int]:
    """Atomically evaluate P1 gate and reserve inline_calls in PreToolUse under lock.

    Exempt tools, subagent-bypassed calls, and denied calls never increment inline_calls.
    Returns (decision, inline_calls_after, inline_tokens_current).
    """
    if is_subagent and cfg.subagent_bypass:
        return PolicyDecision(action="allow", reason_code="subagent_bypass"), 0, 0

    if is_control_plane_exempt(tool_name, tool_input, cfg, control_dirs=control_dirs):
        return PolicyDecision(action="allow", reason_code="control_plane_exempt"), 0, 0

    def _mutate(st: dict[str, Any]) -> tuple[PolicyDecision, int, int]:
        cur_calls = int(st.get("inline_calls") or 0)
        cur_tokens = int(st.get("inline_tokens") or 0)
        dec, deny_hash = evaluate_inline_gate(
            tool_name=tool_name,
            tool_input=tool_input,
            inline_calls=cur_calls,
            inline_tokens=cur_tokens,
            denied_hashes=list(st.get("denied_hashes") or []),
            is_subagent=is_subagent,
            runtime=runtime,
            cfg=cfg,
            control_dirs=control_dirs,
        )
        if dec.action == "deny":
            if deny_hash:
                record_denied_hash(st, deny_hash)
            return dec, cur_calls, cur_tokens
        if dec.action == "warn":
            if st.get("warn_nudged_this_turn"):
                dec = PolicyDecision(action="allow", reason_code="warn_already_nudged")
            else:
                st["warn_nudged_this_turn"] = True
        new_calls = reserve_inline_call(st)
        return dec, new_calls, cur_tokens

    return update_state(session_id, _mutate)


def evaluate_read_preflight(
    *,
    tool_name: str,
    tool_input: Any,
    is_subagent: bool,
    denied_hashes: list[str],
    runtime: str,
    cfg: ThinOrchConfig,
    control_dirs: Iterable[str | Path] | None = None,
) -> tuple[PolicyDecision | None, str | None, int]:
    """Pre-flight file/image size guard across all runtimes before reading large files inline.

    Returns (PolicyDecision | None, arg_hash_if_deny, est_tokens).
    """
    if is_subagent and cfg.subagent_bypass:
        return None, None, 0
    if tool_name.strip().lower() not in READ_TOOLS or not isinstance(tool_input, dict):
        return None, None, 0
    if is_control_plane_exempt(tool_name, tool_input, cfg, control_dirs=control_dirs):
        return None, None, 0

    paths = _extract_file_paths(tool_input)
    if not paths:
        return None, None, 0
    path = Path(os.path.expanduser(paths[0]))
    if not path.is_file():
        return None, None, 0

    arg_hash = canonical_args_hash(tool_name, tool_input)
    fast_model = cfg.model_for_tier(runtime, "fast")

    # Image check (e.g. PNG ~1,590 flat vision tokens)
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        est_tokens = int(cfg.image_flat_tokens)
        if est_tokens <= cfg.read_preflight_max_tokens:
            return None, None, est_tokens
        if arg_hash in denied_hashes:
            return None, None, est_tokens
        reason = (
            f"[thin-orch/read-preflight] Image `{path.name}` adds ~{est_tokens:,} vision tokens "
            f"(> {cfg.read_preflight_max_tokens:,} tok inline budget). "
            f"Delegate inspecting it to a subagent or retry the exact read to override."
        )
        if cfg.mode == "enforce":
            return (
                PolicyDecision(
                    action="deny",
                    reason_code="read_preflight_oversized_image",
                    reason=reason,
                ),
                arg_hash,
                est_tokens,
            )
        if cfg.mode == "warn":
            return (
                PolicyDecision(
                    action="warn",
                    reason_code="read_preflight_oversized_image",
                    reason=reason,
                ),
                None,
                est_tokens,
            )
        return (
            PolicyDecision(
                action="audit",
                reason_code="read_preflight_oversized_image",
                reason=reason,
            ),
            None,
            est_tokens,
        )

    # Bounded slice check: Claude/Codex `limit`/`offset` or Antigravity `StartLine`/`EndLine`
    limit = tool_input.get("limit")
    offset = tool_input.get("offset")
    start_line = tool_input.get("StartLine")
    end_line = tool_input.get("EndLine")
    lim_int = 0
    off_int = 1
    if limit is not None:
        try:
            lim_int = int(limit)
            off_int = max(1, int(offset or 1))
        except (TypeError, ValueError):
            lim_int = 0
    elif start_line is not None and end_line is not None:
        try:
            s_l = max(1, int(start_line))
            e_l = int(end_line)
            if e_l >= s_l:
                lim_int = e_l - s_l + 1
                off_int = s_l
        except (TypeError, ValueError):
            lim_int = 0

    if 0 < lim_int <= cfg.read_preflight_small_limit:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                start_idx = max(0, off_int - 1)
                slice_chars = 0
                for idx, line in enumerate(fh):
                    if idx < start_idx:
                        continue
                    if idx >= start_idx + lim_int:
                        break
                    slice_chars += len(line)
            slice_toks = round(slice_chars / cfg.chars_per_token)
            if slice_toks <= cfg.read_preflight_max_tokens:
                return None, None, slice_toks
        except Exception:
            return None, None, 0

    try:
        size_bytes = path.stat().st_size
    except OSError:
        return None, None, 0
    est_tokens = round(size_bytes / cfg.chars_per_token)
    if est_tokens <= cfg.read_preflight_max_tokens:
        return None, None, est_tokens

    if arg_hash in denied_hashes:
        return None, None, est_tokens

    reason = (
        f"[thin-orch/read-preflight] `{path.name}` is ~{est_tokens:,} tokens "
        f"({size_bytes:,} bytes > {cfg.read_preflight_max_tokens:,} tok inline budget). "
        f"Delegate reading it to `{fast_model}` (`recon`) or pass a small `limit` "
        f"(<= {cfg.read_preflight_small_limit} lines), or retry the exact Read to override."
    )
    if cfg.mode == "enforce":
        return (
            PolicyDecision(
                action="deny",
                reason_code="read_preflight_oversized",
                reason=reason,
            ),
            arg_hash,
            est_tokens,
        )
    if cfg.mode == "warn":
        return (
            PolicyDecision(
                action="warn",
                reason_code="read_preflight_oversized",
                reason=reason,
            ),
            None,
            est_tokens,
        )
    return (
        PolicyDecision(
            action="audit",
            reason_code="read_preflight_oversized",
            reason=reason,
        ),
        None,
        est_tokens,
    )

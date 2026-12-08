"""Portable grill-panel protocol core (round tracking, seat enforcement, Stop guard)."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from thin_orch.core.config import ThinOrchConfig, load_config
from thin_orch.core.state import read_state, update_state
from thin_orch.core.telemetry import SECRET_PATTERNS

USER_QUESTION_TOOLS: frozenset[str] = frozenset(
    {"ask_question", "askuserquestion", "request_user_input"}
)
_SUBAGENT_DISPATCH_TOOLS: frozenset[str] = frozenset(
    {"invoke_subagent", "agent", "task", "spawn_agent"}
)

GRILL_QUESTIONER_TAG_RX = re.compile(
    r"\[grill-(?:questioner|blind)\s*:\s*([^\]]*)\]",
    re.IGNORECASE,
)
_ROUND_KV_RX = re.compile(r"\bround\s*=\s*(\d+)\b", re.IGNORECASE)

# Strip non-intent noise before classification so pasted docs/logs never false-trigger.
_USER_REQUEST_TAG_RX = re.compile(r"<USER_REQUEST>\s*([\s\S]*?)\s*</USER_REQUEST>", re.IGNORECASE)
_NOISE_TAG_RX = re.compile(
    r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|task-notification|summary|SYSTEM_MESSAGE)>[\s\S]*?"
    r"</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|task-notification|summary|SYSTEM_MESSAGE)>",
    re.IGNORECASE,
)
_COMPACTION_HEADER_RX = re.compile(
    r"^(?:This session is being continued from a previous conversation[\s\S]*?"
    r"(?:Analysis:|Summary:)[\s\S]*?(?:\n\n|\Z)|Compact summary:[^\n]*)",
    re.IGNORECASE | re.MULTILINE,
)
_SUBGOAL_LINE_RX = re.compile(
    r"^\s*(?:SUB-GOAL\b.*|\[(?:subgoal|thin-orch|jev-routed)[^\]]*\].*)$",
    re.IGNORECASE | re.MULTILINE,
)
_FENCED_CODE_RX = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RX = re.compile(r"`[^`\n]+`")
_URL_RX = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)
_JSON_BLOB_RX = re.compile(r"\{[^{}]*\"[^\"]+\"\s*:[^{}]*\}|\[[^\[\]]*\{[\s\S]*?\}[^\[\]]*\]")

# Tier 0-2 triggers + negation & meta filters (applied to BOTH soft and explicit triggers).
_TIER0_SLASH_RX = re.compile(r"(?:^|\s)/(?:grill-me|grill|interview)\b", re.IGNORECASE)
_TIER1_EXPLICIT_RX = re.compile(
    r"\b(?:"
    r"grill\s+me|"
    r"interview\s+me|"
    r"run\s+(?:an?\s+)?interview|"
    r"ask\s+(?:me\s+)?clarifying\s+questions(?:\s+before\s+(?:coding|building|implementing|starting|writing))?|"
    r"ask\s+(?:me\s+)?questions\s+before\s+(?:coding|building|implementing|starting|writing)|"
    r"poke\s+holes\s+in\s+(?:this|my|our|the)\s+(?:[\w-]+\s+){0,2}(?:spec|plan|design|idea|proposal|architecture)|"
    r"stress[\s-]*test\s+(?:this|my|our|the)\s+(?:[\w-]+\s+){0,2}(?:plan|spec|design|architecture|proposal|idea)|"
    r"play\s+devil['\u2019]?s\s+advocate|"
    r"challenge\s+my\s+assumptions|"
    r"interrogate\s+(?:this|my|our|the)\s+(?:[\w-]+\s+){0,2}(?:plan|spec|design|architecture|proposal)"
    r")\b",
    re.IGNORECASE,
)
_TIER2_SOFT_RX = re.compile(
    r"\b(?:"
    r"red[\s-]*team\s+(?:this|my|our|the)\s+(?:[\w-]+\s+){0,2}(?:plan|spec|design|architecture|proposal)|"
    r"pressure[\s-]*test\s+(?:this|my|our|the)\s+(?:[\w-]+\s+){0,2}(?:plan|spec|design|architecture|proposal|idea)|"
    r"what\s+am\s+i\s+missing\s+in\s+(?:this|my|our|the)\s+(?:[\w-]+\s+){0,2}(?:plan|spec|design|architecture|proposal)|"
    r"let['\u2019]?s\s+align\s+on\s+the\s+(?:[\w-]+\s+){0,2}(?:design|spec|plan|architecture)\s+before"
    r")\b",
    re.IGNORECASE,
)

_NEGATION_RX = re.compile(
    r"\b(?:"
    r"don['\u2019]?t\s+(?:grill|interview)(?:\s+me)?|"
    r"do\s+not\s+(?:grill|interview)(?:\s+me)?|"
    r"(?:don['\u2019]?t|do\s+not)\s+ask(?:\s+me)?(?:\s+any)?(?:\s+clarifying)?\s+questions|"
    r"no\s+(?:grilling|interviewing|questions)|"
    r"skip\s+(?:the\s+)?(?:grill|grilling|interview|questions)|"
    r"without\s+(?:asking\s+)?(?:any\s+)?questions|"
    r"stop\s+(?:grilling|interviewing|asking\s+questions)|"
    r"done\s+(?:grilling|with\s+questions)|"
    r"that['\u2019]?s\s+enough\s+questions|"
    r"no\s+more\s+questions|"
    r"just\s+(?:implement|code|build|ship|do)\s+it|"
    r"proceed\s+without\s+questions"
    r")\b",
    re.IGNORECASE,
)

_META_DISCUSSION_RX = re.compile(
    r"\b(?:"
    r"(?:implement|build|fix|debug|refactor|test|write|update|edit|add|remove|review|explain|describe|document)\s+"
    r"(?:the\s+|a\s+)?(?:grill(?:-me|-panel|-handoff|\.py)?|interview(?:\s+mode)?|clarifying\s+questions)\b|"
    r"how\s+does\s+(?:the\s+)?(?:grill|interview)\s+(?:mode|hook|feature|panel)\s+work|"
    r"what\s+does\s+(?:the\s+)?(?:grill|interview)\s+(?:mode|command|flag)\s+do|"
    r"grill\.py\b"
    r")",
    re.IGNORECASE,
)

_PLAIN_TEXT_QUESTION_RX = re.compile(
    r"(?:\?(?:\s|$)|(?:^|\n)\s*(?:\d+[.)]|[-*])\s+[^\n]*\?)",
    re.MULTILINE,
)

JEV_GRILL_QUESTION: dict[str, Any] = {
    "type": "choice",
    "instructions": (
        "Classify whether the user wants to be interviewed/grilled with clarifying questions "
        "to challenge assumptions or refine a spec BEFORE implementation ('grill'), or wants "
        "direct execution / discussion / meta-work about grilling itself ('not_grill').\n"
        "Examples:\n"
        "1. 'Grill me on this architecture before we code' -> grill\n"
        "2. 'Interview me and ask clarifying questions before implementing' -> grill\n"
        "3. 'Poke holes in this spec and play devil's advocate' -> grill\n"
        "4. 'Stress-test my plan for migrating auth' -> grill\n"
        "5. 'Don't grill me, just implement the login form' -> not_grill\n"
        "6. 'Fix the bug in grill.py and add tests for /grill-me' -> not_grill\n"
        "7. 'Implement feature X and run pytest' -> not_grill\n"
        "8. 'Explain how interview mode works in thin-orch' -> not_grill"
    ),
    "criteria": {
        "grill": "User explicitly asks to be interviewed, grilled, challenged, or asked clarifying questions before coding.",
        "not_grill": "Normal coding/lookup request, negated grilling request, or meta discussion about grill/interview features.",
    },
}


@dataclass(frozen=True)
class GrillCheckResult:
    """Result of classifying whether a user prompt triggers grill mode."""

    is_grill: bool
    tier: str  # "explicit" | "soft" | "jev" | "none"
    reason: str
    source: str  # "offline" | "jev" | "meta_excluded" | "negated" | "deactivated"
    cleaned_text: str


@dataclass(frozen=True)
class GrillPromptResult:
    """Outcome of handling a user prompt turn for grill state."""

    active: bool
    round: int
    directive: str
    event: str  # "activated" | "advanced" | "reminded" | "deactivated" | "noop"
    check: GrillCheckResult


@dataclass(frozen=True)
class GrillToolDecision:
    """PreToolUse enforcement decision for grill protocol."""

    action: str  # "allow" | "deny" | "warn" | "audit"
    reason_code: str
    reason: str


@dataclass(frozen=True)
class GrillStopDecision:
    """Stop hook decision preventing unpaneled plain-text grilling questions."""

    block: bool
    reason: str
    safety_valve_used: bool = False


def _default_grill_state() -> dict[str, Any]:
    return {
        "active": False,
        "round": 0,
        "asked_user": False,
        "completed_roles": [],
        "required_roles": ["verify"],
        "stop_retry_count": 0,
        "mode": "",
        "topic": "",
        "activated_at": 0.0,
        "updated_at": 0.0,
    }


def _get_grill_dict(st: dict[str, Any]) -> dict[str, Any]:
    g = _default_grill_state()
    raw = st.get("grill")
    if isinstance(raw, dict):
        g.update(raw)
    if not isinstance(g.get("completed_roles"), list):
        g["completed_roles"] = []
    if not isinstance(g.get("required_roles"), list) or not g["required_roles"]:
        g["required_roles"] = ["verify"]
    return g


def strip_non_intent_noise(text: str) -> str:
    """Strip wrappers, compaction summaries, notifications, code blocks, URLs, and JSON blobs."""
    if not text:
        return ""
    cleaned = text
    m_req = _USER_REQUEST_TAG_RX.search(cleaned)
    if m_req:
        cleaned = m_req.group(1)
    cleaned = _NOISE_TAG_RX.sub(" ", cleaned)
    cleaned = _COMPACTION_HEADER_RX.sub(" ", cleaned)
    cleaned = _SUBGOAL_LINE_RX.sub(" ", cleaned)
    cleaned = _FENCED_CODE_RX.sub(" ", cleaned)
    cleaned = _INLINE_CODE_RX.sub(" ", cleaned)
    cleaned = _URL_RX.sub(" ", cleaned)
    for _ in range(3):
        updated = _JSON_BLOB_RX.sub(" ", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    return re.sub(r"\s+", " ", cleaned).strip()


def _has_secret(text: str) -> bool:
    return any(rx.search(text or "") for rx in SECRET_PATTERNS)


def _load_jev_key_local(cfg: ThinOrchConfig) -> str:
    for env_var in ("JEV_API_KEY", "TYPESAFE_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    secrets_path = cfg.jev_secrets_path()
    if secrets_path is None:
        return ""
    try:
        if secrets_path.is_file():
            for line in secrets_path.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.match(r"\s*(?:export\s+)?(?:JEV_API_KEY|TYPESAFE_API_KEY)\s*=\s*(.*?)\s*$", line)
                if m:
                    return m.group(1).strip("'\"")
    except OSError:
        pass
    return ""


def _post_jev_grill(url: str, key: str, body: dict[str, Any], timeout_s: float) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "thin-orch-grill/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", "replace")


def check_prompt(
    prompt: str,
    *,
    cfg: ThinOrchConfig | None = None,
    jev_intent: str | None = None,
    use_jev: bool = False,
    post_fn: Callable[[str, str, dict[str, Any], float], tuple[int, str]] | None = None,
    api_key: str | None = None,
) -> GrillCheckResult:
    """Classify whether `prompt` invokes grill mode via offline Tier 0-3 + optional Jev."""
    cleaned = strip_non_intent_noise(prompt or "")
    if not cleaned:
        return GrillCheckResult(
            is_grill=False,
            tier="none",
            reason="Empty after noise stripping",
            source="offline",
            cleaned_text="",
        )

    # Negation & meta guards apply to BOTH explicit and soft triggers (and override Jev false positives).
    if _NEGATION_RX.search(cleaned):
        return GrillCheckResult(
            is_grill=False,
            tier="none",
            reason="Negation/exit phrase detected",
            source="negated",
            cleaned_text=cleaned,
        )
    if _META_DISCUSSION_RX.search(cleaned):
        return GrillCheckResult(
            is_grill=False,
            tier="none",
            reason="Meta discussion about grill/interview feature",
            source="meta_excluded",
            cleaned_text=cleaned,
        )

    if _TIER0_SLASH_RX.search(cleaned):
        return GrillCheckResult(
            is_grill=True,
            tier="explicit",
            reason="Tier 0 explicit grill slash command",
            source="offline",
            cleaned_text=cleaned,
        )
    if _TIER1_EXPLICIT_RX.search(cleaned):
        return GrillCheckResult(
            is_grill=True,
            tier="explicit",
            reason="Tier 1 explicit grill/interview phrase",
            source="offline",
            cleaned_text=cleaned,
        )
    if _TIER2_SOFT_RX.search(cleaned):
        return GrillCheckResult(
            is_grill=True,
            tier="soft",
            reason="Tier 2 soft scoping/red-team phrase",
            source="offline",
            cleaned_text=cleaned,
        )

    if jev_intent is not None:
        norm_intent = jev_intent.strip().lower()
        if norm_intent == "grill":
            return GrillCheckResult(
                is_grill=True,
                tier="jev",
                reason="Jev grill_intent=grill",
                source="jev",
                cleaned_text=cleaned,
            )
        return GrillCheckResult(
            is_grill=False,
            tier="none",
            reason=f"Jev grill_intent={norm_intent or 'not_grill'}",
            source="jev",
            cleaned_text=cleaned,
        )

    config = cfg or load_config()
    if use_jev and config.jev_mode != "off" and not _has_secret(cleaned):
        key = api_key if api_key is not None else _load_jev_key_local(config)
        if key:
            poster = post_fn or _post_jev_grill
            body = {
                "state": cleaned[:3000],
                "model": config.jev_model,
                "questions": {"grill_intent": JEV_GRILL_QUESTION},
            }
            try:
                status, raw = poster(config.jev_url, key, body, min(float(config.jev_timeout_s), 1.2))
                if status == 200:
                    parsed = json.loads(raw)
                    choice = str(
                        ((parsed.get("answers") or {}).get("grill_intent") or {}).get("choice")
                        or "not_grill"
                    ).strip().lower()
                    if choice == "grill":
                        return GrillCheckResult(
                            is_grill=True,
                            tier="jev",
                            reason="Jev grill_intent=grill",
                            source="jev",
                            cleaned_text=cleaned,
                        )
                    return GrillCheckResult(
                        is_grill=False,
                        tier="none",
                        reason=f"Jev grill_intent={choice}",
                        source="jev",
                        cleaned_text=cleaned,
                    )
            except Exception:
                pass

    return GrillCheckResult(
        is_grill=False,
        tier="none",
        reason="Tier 3 non-grill request",
        source="offline",
        cleaned_text=cleaned,
    )


def format_grill_directive(
    round_num: int,
    *,
    runtime: str = "claude_code",
    cfg: ThinOrchConfig | None = None,
    event: str = "activated",
) -> str:
    """Format a compact directive requiring [grill-questioner: round=N role=verify] on high tier."""
    config = cfg or load_config()
    high_model = config.model_for_tier(runtime, "high")
    tag = f"[grill-questioner: round={round_num} role=verify]"
    if runtime == "antigravity":
        call_hint = f'invoke_subagent(TypeName="verify", Model="{high_model}", Prompt="{tag} ...")'
    elif runtime == "codex":
        call_hint = f'spawn_agent(agent_type="verify", model="{high_model}", prompt="{tag} ...")'
    else:
        call_hint = f'Agent(subagent_type="verify", model="{high_model}", prompt="{tag} ...")'

    verb = "Round advanced" if event == "advanced" else "Active"
    return (
        f"[thin-orch/grill] {verb}: Round {round_num} requires high-tier adversarial questioning "
        f"before asking the user questions.\n"
        f"Dispatch {call_hint} FIRST, then synthesize its findings into your user-question tool."
    )


def handle_user_prompt(
    session_id: str,
    prompt: str,
    *,
    is_subagent: bool = False,
    cfg: ThinOrchConfig | None = None,
    jev_intent: str | None = None,
    runtime: str = "claude_code",
) -> GrillPromptResult:
    """Handle UserPromptSubmit / PreInvocation for grill activation, Round 2+ advance, or exit."""
    config = cfg or load_config()
    if is_subagent:
        empty = GrillCheckResult(
            is_grill=False,
            tier="none",
            reason="Subagent excluded from grill state",
            source="offline",
            cleaned_text="",
        )
        return GrillPromptResult(active=False, round=0, directive="", event="noop", check=empty)

    if not config.grill_enabled:
        empty = GrillCheckResult(
            is_grill=False,
            tier="none",
            reason="Grill disabled in config",
            source="offline",
            cleaned_text="",
        )
        return GrillPromptResult(active=False, round=0, directive="", event="noop", check=empty)

    check = check_prompt(prompt, cfg=config, jev_intent=jev_intent)
    now = round(time.time(), 3)

    def _mutate(st: dict[str, Any]) -> tuple[bool, int, str]:
        g = _get_grill_dict(st)
        was_active = bool(g.get("active"))
        cur_round = int(g.get("round") or 0)
        asked_user = bool(g.get("asked_user"))

        if check.source == "negated" and was_active:
            g["active"] = False
            g["stop_retry_count"] = 0
            g["updated_at"] = now
            st["grill"] = g
            return False, cur_round, "deactivated"

        if check.is_grill:
            if not was_active:
                g["active"] = True
                g["round"] = 1
                g["asked_user"] = False
                g["completed_roles"] = []
                g["required_roles"] = ["verify"]
                g["stop_retry_count"] = 0
                g["mode"] = check.tier
                g["topic"] = check.cleaned_text[:120]
                g["activated_at"] = now
                g["updated_at"] = now
                st["grill"] = g
                return True, 1, "activated"
            if asked_user:
                nxt = max(1, cur_round) + 1
                g["round"] = nxt
                g["asked_user"] = False
                g["completed_roles"] = []
                g["stop_retry_count"] = 0
                g["updated_at"] = now
                st["grill"] = g
                return True, nxt, "advanced"
            g["stop_retry_count"] = 0
            g["updated_at"] = now
            st["grill"] = g
            return True, max(1, cur_round), "reminded"

        if was_active:
            if asked_user:
                nxt = max(1, cur_round) + 1
                g["round"] = nxt
                g["asked_user"] = False
                g["completed_roles"] = []
                g["stop_retry_count"] = 0
                g["updated_at"] = now
                st["grill"] = g
                return True, nxt, "advanced"
            g["stop_retry_count"] = 0
            g["updated_at"] = now
            st["grill"] = g
            return True, max(1, cur_round), "reminded"

        return False, 0, "noop"

    active, round_num, event = update_state(session_id, _mutate)
    directive = ""
    if active and event in ("activated", "advanced", "reminded"):
        directive = format_grill_directive(round_num, runtime=runtime, cfg=config, event=event)
    return GrillPromptResult(
        active=active,
        round=round_num,
        directive=directive,
        event=event,
        check=check,
    )


def _extract_subagent_role_and_prompt(tool_input: Any) -> tuple[str, str]:
    if not isinstance(tool_input, dict):
        return "", ""
    role = str(
        tool_input.get("subagent_type")
        or tool_input.get("TypeName")
        or tool_input.get("agent_type")
        or tool_input.get("Role")
        or tool_input.get("role")
        or ""
    ).strip().lower()
    prompt = str(tool_input.get("prompt") or tool_input.get("Prompt") or "")
    return role, prompt


def handle_pre_tool_use(
    session_id: str,
    tool_name: str,
    tool_input: Any,
    *,
    is_subagent: bool = False,
    routing_allowed: bool = True,
    cfg: ThinOrchConfig | None = None,
    runtime: str = "claude_code",
) -> GrillToolDecision | None:
    """Enforce [grill-questioner: round=N ...] before user-question tools and record seat runs."""
    if is_subagent:
        return None
    config = cfg or load_config()
    if not config.grill_enabled:
        return None

    norm = tool_name.strip().lower()

    # Record valid grill-questioner / verify subagent dispatch for the active round.
    if norm in _SUBAGENT_DISPATCH_TOOLS and routing_allowed:
        role, prompt = _extract_subagent_role_and_prompt(tool_input)
        combined = f"{role}\n{prompt}"
        tag_match = GRILL_QUESTIONER_TAG_RX.search(combined)
        if tag_match or role in ("verify", "verifier", "reviewer"):
            tag_round: int | None = None
            if tag_match:
                rm = _ROUND_KV_RX.search(tag_match.group(1))
                if rm:
                    tag_round = int(rm.group(1))

            def _mark_seat(st: dict[str, Any]) -> None:
                g = _get_grill_dict(st)
                if not g.get("active"):
                    return
                cur_round = int(g.get("round") or 1)
                if tag_round is not None and tag_round != cur_round:
                    return
                completed = list(g.get("completed_roles") or [])
                if "verify" not in completed:
                    completed.append("verify")
                g["completed_roles"] = completed
                g["updated_at"] = round(time.time(), 3)
                st["grill"] = g

            update_state(session_id, _mark_seat)
        return None

    if norm not in USER_QUESTION_TOOLS:
        return None

    st = read_state(session_id)
    g = _get_grill_dict(st)
    if not g.get("active"):
        return None

    cur_round = max(1, int(g.get("round") or 1))
    required = set(g.get("required_roles") or ["verify"])
    completed = set(g.get("completed_roles") or [])
    if required.issubset(completed):
        return None

    high_model = config.model_for_tier(runtime, "high")
    reason = (
        f"[thin-orch/grill] Round {cur_round} requires a high-tier subagent tagged "
        f"`[grill-questioner: round={cur_round} role=verify]` (model `{high_model}`) "
        f"before calling `{tool_name}`."
    )
    if config.mode == "enforce":
        return GrillToolDecision(action="deny", reason_code="grill_missing_questioner", reason=reason)
    if config.mode == "warn":
        return GrillToolDecision(action="warn", reason_code="grill_missing_questioner", reason=reason)
    return GrillToolDecision(action="audit", reason_code="grill_missing_questioner", reason=reason)


def handle_post_tool_use(
    session_id: str,
    tool_name: str,
    tool_input: Any = None,
    *,
    is_subagent: bool = False,
    cfg: ThinOrchConfig | None = None,
) -> None:
    """Mark `asked_user=True` when a user-question tool completes in an active grill round."""
    if is_subagent:
        return
    config = cfg or load_config()
    if not config.grill_enabled:
        return
    if tool_name.strip().lower() not in USER_QUESTION_TOOLS:
        return

    def _mark_asked(st: dict[str, Any]) -> None:
        g = _get_grill_dict(st)
        if not g.get("active"):
            return
        g["asked_user"] = True
        g["updated_at"] = round(time.time(), 3)
        st["grill"] = g

    update_state(session_id, _mark_asked)


def _extract_assistant_text_from_payload(payload: dict[str, Any] | None) -> str:
    if not isinstance(payload, dict):
        return ""
    for key in ("last_assistant_message", "lastAssistantMessage", "assistant_message", "response", "message", "output_text"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val
    tp = str(payload.get("transcript_path") or payload.get("transcriptPath") or "").strip()
    if tp and os.path.isfile(tp):
        try:
            lines = open(tp, "r", encoding="utf-8", errors="replace").read().splitlines()
            for line in reversed(lines[-40:]):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue
                role = str(row.get("role") or row.get("type") or "").lower()
                if role in ("assistant", "model", "agent"):
                    content = row.get("content") or row.get("text") or ""
                    if isinstance(content, str) and content.strip():
                        return content
        except Exception:
            pass
    return ""


def has_plain_text_questions(text: str) -> bool:
    """Return True if assistant prose contains plain-text questions outside code blocks."""
    if not text or not text.strip():
        return False
    stripped = _FENCED_CODE_RX.sub(" ", text)
    stripped = _INLINE_CODE_RX.sub(" ", stripped)
    return bool(_PLAIN_TEXT_QUESTION_RX.search(stripped))


def handle_stop(
    session_id: str,
    payload: dict[str, Any] | None = None,
    *,
    is_subagent: bool = False,
    assistant_text: str = "",
    cfg: ThinOrchConfig | None = None,
    runtime: str = "claude_code",
) -> GrillStopDecision:
    """Block plain-text grilling questions on Stop when active round lacks required seats (1-retry safety valve)."""
    if is_subagent:
        return GrillStopDecision(block=False, reason="", safety_valve_used=False)
    config = cfg or load_config()
    if not config.grill_enabled or config.mode != "enforce":
        return GrillStopDecision(block=False, reason="", safety_valve_used=False)

    st = read_state(session_id)
    g = _get_grill_dict(st)
    if not g.get("active"):
        return GrillStopDecision(block=False, reason="", safety_valve_used=False)

    if bool(g.get("asked_user")):
        return GrillStopDecision(block=False, reason="", safety_valve_used=False)

    required = set(g.get("required_roles") or ["verify"])
    completed = set(g.get("completed_roles") or [])
    if required.issubset(completed):
        return GrillStopDecision(block=False, reason="", safety_valve_used=False)

    text = assistant_text or _extract_assistant_text_from_payload(payload)
    if not has_plain_text_questions(text):
        return GrillStopDecision(block=False, reason="", safety_valve_used=False)

    if int(g.get("stop_retry_count") or 0) >= 1:
        return GrillStopDecision(block=False, reason="1-retry safety valve triggered", safety_valve_used=True)

    cur_round = max(1, int(g.get("round") or 1))
    high_model = config.model_for_tier(runtime, "high")

    def _inc_retry(cur_st: dict[str, Any]) -> None:
        cur_g = _get_grill_dict(cur_st)
        cur_g["stop_retry_count"] = int(cur_g.get("stop_retry_count") or 0) + 1
        cur_g["updated_at"] = round(time.time(), 3)
        cur_st["grill"] = cur_g

    update_state(session_id, _inc_retry)
    reason = (
        f"[thin-orch/grill] Blocked plain-text grilling questions in Round {cur_round}. "
        f"Dispatch a high-tier `[grill-questioner: round={cur_round} role=verify]` subagent (`{high_model}`) "
        f"and use the structured user-question tool instead."
    )
    return GrillStopDecision(block=True, reason=reason, safety_valve_used=False)


def get_status(session_id: str) -> dict[str, Any]:
    """Return the current grill state snapshot for `session_id` without mutating it."""
    st = read_state(session_id)
    g = _get_grill_dict(st)
    g["session_id"] = session_id
    return g


def reset_state(session_id: str) -> dict[str, Any]:
    """Reset grill state for `session_id` back to inactive defaults."""
    def _reset(st: dict[str, Any]) -> dict[str, Any]:
        g = _default_grill_state()
        st["grill"] = g
        return dict(g)

    out = update_state(session_id, _reset)
    out["session_id"] = session_id
    return out

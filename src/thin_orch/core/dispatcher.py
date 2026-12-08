"""Fast multi-stage N-task auto-dispatcher for UserPromptSubmit / turn-entry hooks."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

from thin_orch.core.config import ThinOrchConfig, resolve_delegation_profile
from thin_orch.core.grill import (
    JEV_GRILL_QUESTION,
    check_prompt as check_grill_prompt,
    format_grill_directive,
)
from thin_orch.core.policy import (
    FAST_ROLES,
    HIGH_ROLES,
    MID_ROLES,
    extract_user_requested_model,
)
from thin_orch.core.telemetry import SECRET_PATTERNS

MAX_TASKS = 5
DEFAULT_PORTABLE_ROLES: tuple[str, ...] = ("recon", "builder", "finder", "verify")

_SLASH_CMD_RX = re.compile(r"^\s*/[a-zA-Z][a-zA-Z0-9_-]*(?:\s|$)")
_SHORT_ACK_SET: frozenset[str] = frozenset(
    {
        "yes",
        "y",
        "no",
        "n",
        "ok",
        "okay",
        "sure",
        "yep",
        "nope",
        "thanks",
        "thank you",
        "ty",
        "lgtm",
        "proceed",
        "continue",
        "go ahead",
        "sounds good",
        "got it",
        "cool",
        "great",
        "done",
        "please proceed",
    }
)

_FENCED_CODE_RX = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RX = re.compile(r"`[^`\n]+`")

_ACTION_VERB_PATTERN = (
    r"(?:implement|build|fix|refactor|debug|audit|review|benchmark|migrate|wire|design|spec|"
    r"analyze|analyse|train|test|write|create|update|add|remove|delete|edit|patch|port|replace|"
    r"find|grep|search|count|list|check|inspect|read|confirm|show|locate|scan|trace|verify|"
    r"measure|evaluate|tune|run|open|deploy|publish|draft|ship|sync|clean|simplify|reduce|split)"
)
_ACTION_VERB_RX = re.compile(rf"\b{_ACTION_VERB_PATTERN}\b", re.IGNORECASE)
_HEAVY_ACTION_RX = re.compile(
    r"\b(?:implement|build|fix|refactor|debug|audit|review|benchmark|migrate|wire|design|spec|"
    r"analyze|analyse|train|test|write|create|update|add|remove|delete|edit|patch|port|replace|"
    r"deploy|publish|draft|ship|sync|simplify|pytest|unittest)\b|"
    r"\brun\s+(?:pytest|unittest|vitest|jest|cargo\s+test|go\s+test|npm\s+test|tests?|make|the\s+build)\b",
    re.IGNORECASE,
)
_PURE_LOOKUP_RX = re.compile(
    r"\b(?:count|grep|list|where\s+is|find|locate|scan|check|inspect|show)\b",
    re.IGNORECASE,
)
_LOOKUP_OR_PATH_RX = re.compile(
    r"(?:\b(?:find|grep|search|count|list|check|inspect|read|where\s+is|confirm|show|locate|scan|trace)\b"
    r"|[A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx|rs|go|md|json|toml|yaml|yml|sh|sql)\b"
    r"|[A-Za-z_][A-Za-z0-9_]*\(\))",
    re.IGNORECASE,
)
_WEB_SIGNAL_RX = re.compile(
    r"(?:https?://[^\s]+|\b(?:search\s+online|web\s+search|search\s+the\s+web|latest\s+docs|"
    r"look\s+up\s+online|find\s+online|public\s+web|webfetch|websearch)\b)",
    re.IGNORECASE,
)
_EXPLICIT_ROLE_RX = re.compile(
    r"\b(analysts?|builders?|verify|verifiers?|reviewers?|ml|experimenters?|engineers?|scouts?|recons?|finders?)\b",
    re.IGNORECASE,
)
_ATOMIC_VERB_PAIR_RX = re.compile(r"\b(?:find|search)\s+and\s+replace\b", re.IGNORECASE)
_COUNT_FANOUT_RX = re.compile(
    r"\b([2-5])\s+(?:parallel\s+|independent\s+|blind\s+)?(?:agents?|subagents?|workers?|builders?|verifiers?|reviewers?|recons?|finders?)\b",
    re.IGNORECASE,
)
_BARE_VERB_RX = re.compile(rf"^\s*{_ACTION_VERB_PATTERN}\s*$", re.IGNORECASE)
_VERB_PLUS_OBJ_RX = re.compile(rf"^\s*{_ACTION_VERB_PATTERN}\s+(.+?)\s*$", re.IGNORECASE)

_FB_FINDER_RX = re.compile(r"\b(?:finder|web\s+lookup)\b", re.IGNORECASE)
_FB_EXPERIMENTER_RX = re.compile(
    r"(?:\ba/b\s+test\b|\bexperiments?\b|\bstatistical\s+power\b|\bverdict\b|\bexperimenter\b)",
    re.IGNORECASE,
)
_FB_ML_RX = re.compile(
    r"\b(?:train(?:ing)?|fine-?tun(?:e|ing)|lora|xgboost|classifier|conformal)\b",
    re.IGNORECASE,
)
_FB_ANALYST_RX = re.compile(
    r"\b(?:causal|probability|statistic(?:s|al)?|dataset|loss\s+formula|analyst)\b|"
    r"\bregression\s+(?:model|analysis)\b",
    re.IGNORECASE,
)
_FB_REVIEWER_RX = re.compile(
    r"\b(?:review\s+(?:pr|diff)|pr\s+review|code\s+review|reviewer)\b",
    re.IGNORECASE,
)
_FB_ENGINEER_RX = re.compile(
    r"\b(?:simplify|cut\s+steps|cycle\s+time|engineer)\b",
    re.IGNORECASE,
)
_FB_SCOUT_RX = re.compile(
    r"\b(?:size\s+tickets|write_set|scout)\b",
    re.IGNORECASE,
)
_FB_VERIFY_RX = re.compile(
    r"\b(?:verify|re-?derive|adversarial|cross-?check|regression\s+test|"
    r"review\s+(?:pr|diff|the\s+diff|repo|code)|pr\s+review|code\s+review|reviewer|audit)\b",
    re.IGNORECASE,
)
_FB_BUILDER_HINT_RX = re.compile(
    r"\b(?:ticket|python|rust|typescript|javascript|replace)\b",
    re.IGNORECASE,
)
_FB_TEST_SUBROLE_RX = re.compile(r"\b(?:tests?|pytest|unittest|verify)\b", re.IGNORECASE)
_FB_EDGE_SUBROLE_RX = re.compile(r"\b(?:api|http|cli|parse|parser|boundary|config)\b", re.IGNORECASE)

_NUMBERED_LINE_RX = re.compile(r"^\s*\d+[.)]\s+(.+)$")
_BULLET_LINE_RX = re.compile(r"^\s*[-*]\s+(.+)$")
_ORDINAL_SPLIT_RX = re.compile(
    r"(?:^|\s)(?:Task\s+\d+\s*:|(?:first|second|third|fourth|fifth)\s*[,:])\s+",
    re.IGNORECASE,
)
_COMPOUND_SPLIT_RX = re.compile(
    rf"(?:\s*;\s+|\.\s+Also\s+|\s+and\s+also\s+|\s+plus\s+|,\s+and\s+(?={_ACTION_VERB_PATTERN}\b)|"
    rf"\s+and\s+(?={_ACTION_VERB_PATTERN}\b))",
    re.IGNORECASE,
)

_JEV_QUESTIONS: dict[str, Any] = {
    "role": {
        "type": "choice",
        "instructions": "Pick the primary top-level agent role for this request.",
        "criteria": {
            "analyst": "Data analysis, statistical inference, loss formulas, probability, or causal attribution.",
            "ml": "Training, tuning, evaluating, or diagnosing a predictive ML model.",
            "experimenter": "Designing, sizing, instrumenting, or reading out A/B tests or experiments.",
            "builder": "Implementing features, writing code and tests, fixing bugs, or refactoring.",
            "reviewer": "Reviewing a PR, diff, or repo for defects without editing code.",
            "engineer": "Simplifying, deleting unnecessary steps, or cutting cycle time from a spec or process.",
            "scout": "Read-only ticket sizing or long-document triage before fan-out.",
            "recon": "Fast read-only broad codebase sweep returning grounded counts, paths, and conclusions.",
            "finder": "Public web search or web lookup for external docs, papers, APIs, or current facts.",
            "verify": "Adversarial re-derivation or independent verification of a claim, PR, or measurement.",
            "none": "None of the specialized roles fit; handle directly in the main session.",
        },
    },
    "subrole": {
        "type": "choice",
        "instructions": "Pick the narrowest sub-role if clear, otherwise none.",
        "criteria": {
            "builder-model": "Domain algebra, schemas, ADTs, invariants.",
            "builder-core": "Pure core logic, state transitions, algorithms.",
            "builder-edge": "Public interfaces, parsing, persistence, I/O boundaries.",
            "builder-verify": "Tests, algebraic checks, benchmarks.",
            "analyst-objective": "Score/loss formula and sizing.",
            "analyst-measure": "Estimate a world quantity with intervals.",
            "analyst-fit-check": "Test model/loss fit against data.",
            "none": "Use the top-level role directly.",
        },
    },
    "mode": {
        "type": "choice",
        "instructions": "Pick single, homogeneous, or heterogeneous execution mode.",
        "criteria": {
            "single": "One focused specialist is sufficient.",
            "homogeneous": "N identical blind agents on the same prompt.",
            "heterogeneous": "N different complementary subtypes on orthogonal slices.",
        },
    },
    "n": {
        "type": "choice",
        "instructions": "Pick the number of agents (1-5).",
        "criteria": {
            "1": "Single agent.",
            "2": "Two agents.",
            "3": "Three agents.",
            "4": "Four agents.",
            "5": "Five agents.",
        },
    },
}


@dataclass(frozen=True)
class TaskScore:
    """Deterministic Stage 0 classification for one task slice."""

    text: str
    score: float
    fast_role: str | None = None
    fast_tier: str | None = None
    needs_jev: bool = False


@dataclass(frozen=True)
class RoutedTask:
    """Final routed subagent assignment for one task slice."""

    text: str
    role: str
    subroles: tuple[str, ...]
    mode: str
    n: int
    tier: str
    model: str
    source: str
    score: float


@dataclass(frozen=True)
class DispatchPlan:
    """Complete turn-entry dispatch decision."""

    prompt_hash: str
    tasks: tuple[RoutedTask, ...]
    source: str
    latency_ms: int
    directive: str
    grill_intent: bool = False
    jev_grill_choice: str | None = None


def resolve_allowed_roles(cfg: ThinOrchConfig | None) -> tuple[str, ...]:
    """Return allowed subagent roles (4 portable defaults unless cfg.allowed_roles adds more)."""
    if cfg is not None and cfg.allowed_roles:
        extra = [r.strip().lower() for r in cfg.allowed_roles if r.strip()]
        return tuple(dict.fromkeys([*DEFAULT_PORTABLE_ROLES, *extra]))
    return DEFAULT_PORTABLE_ROLES


def _normalize_role(role: str, text: str, allowed: set[str]) -> str:
    low = (role or "").strip().lower()
    if low in allowed:
        return low
    remap = {
        "scout": "recon",
        "reviewer": "verify",
        "analyst": "verify",
        "experimenter": "verify",
        "ml": "builder",
        "engineer": "builder",
    }
    mapped = remap.get(low)
    if mapped and mapped in allowed:
        return mapped
    if "recon" in allowed and _PURE_LOOKUP_RX.search(text) and not _HEAVY_ACTION_RX.search(text):
        return "recon"
    if "builder" in allowed:
        return "builder"
    return next(iter(sorted(allowed)), "recon")


def compute_prompt_hash(prompt: str) -> str:
    """Stable short hash for per-prompt deduplication."""
    return hashlib.sha256((prompt or "").strip().encode("utf-8", errors="replace")).hexdigest()[:16]


def _has_secret(text: str) -> bool:
    return any(rx.search(text or "") for rx in SECRET_PATTERNS)


def should_skip_prompt(
    prompt: str,
    *,
    is_subagent: bool,
    cfg: ThinOrchConfig,
    last_dispatched_prompt_hash: str = "",
) -> bool:
    """Return True if Stage 0 should fast-exit without dispatching."""
    if is_subagent or not cfg.auto_dispatch or cfg.delegation_level <= 0.0:
        return True
    if cfg.auto_dispatch_threshold > 1.0:
        return True
    stripped = (prompt or "").strip()
    if not stripped:
        return True
    if last_dispatched_prompt_hash and compute_prompt_hash(stripped) == last_dispatched_prompt_hash:
        return True
    if cfg.grill_enabled and check_grill_prompt(stripped, cfg=cfg).is_grill:
        return False
    if _SLASH_CMD_RX.match(stripped):
        return True
    lowered = stripped.lower().rstrip(".!?")
    words = lowered.split()
    if len(words) <= 4:
        if lowered in _SHORT_ACK_SET:
            return True
        if not _ACTION_VERB_RX.search(stripped) and not _LOOKUP_OR_PATH_RX.search(stripped) and not _WEB_SIGNAL_RX.search(stripped):
            return True
    return False


def _mask_code(text: str) -> tuple[str, dict[str, str]]:
    masks: dict[str, str] = {}

    def _sub_block(match: re.Match[str]) -> str:
        key = f"__THIN_ORCH_CODE_{len(masks)}__"
        masks[key] = match.group(0)
        return key

    masked = _FENCED_CODE_RX.sub(_sub_block, text)
    masked = _INLINE_CODE_RX.sub(_sub_block, masked)
    return masked, masks


def _mask_atomic_pairs(text: str, masks: dict[str, str]) -> str:
    def _sub_pair(match: re.Match[str]) -> str:
        key = f"__THIN_ORCH_PAIR_{len(masks)}__"
        masks[key] = match.group(0)
        return key

    return _ATOMIC_VERB_PAIR_RX.sub(_sub_pair, text)


def _unmask_code(text: str, masks: dict[str, str]) -> str:
    out = text
    for key, val in masks.items():
        out = out.replace(key, val)
    return out.strip()


def _propagate_shared_objects(parts: list[str]) -> list[str]:
    """Attach trailing object from the following slice when splitting bare verbs (`audit and fix foo`)."""
    out = list(parts)
    for idx in range(len(out) - 2, -1, -1):
        if _BARE_VERB_RX.match(out[idx]):
            m = _VERB_PLUS_OBJ_RX.match(out[idx + 1])
            if m:
                out[idx] = f"{out[idx].strip()} {m.group(1).strip()}"
    return out


def split_prompt_tasks(prompt: str) -> list[str]:
    """Split a prompt into <= MAX_TASKS (5) actionable task slices while protecting code blocks."""
    stripped = (prompt or "").strip()
    if not stripped:
        return []
    masked, masks = _mask_code(stripped)

    # Pass 1: Explicit list markers across lines (numbered or bulleted)
    lines = masked.splitlines()
    list_items: list[str] = []
    cur: list[str] = []
    for line in lines:
        m_num = _NUMBERED_LINE_RX.match(line)
        m_bul = _BULLET_LINE_RX.match(line)
        if m_num or m_bul:
            if cur:
                list_items.append(" ".join(cur).strip())
                cur = []
            item_txt = (m_num.group(1) if m_num else m_bul.group(1)).strip()  # type: ignore[union-attr]
            if item_txt:
                cur.append(item_txt)
        elif cur and line.strip():
            cur.append(line.strip())
    if cur:
        list_items.append(" ".join(cur).strip())

    slices: list[str] = []
    if len(list_items) >= 2:
        slices = list_items
    else:
        # Check explicit ordinal markers ("Task 1: ... Task 2: ..." / "first, ... second, ...")
        ord_parts = [p.strip() for p in _ORDINAL_SPLIT_RX.split(masked) if p.strip()]
        if len(ord_parts) >= 2:
            slices = ord_parts

    # Pass 2: Compound imperatives when Pass 1 produced a single block
    if len(slices) <= 1:
        masked_pairs = _mask_atomic_pairs(masked, masks)
        candidates = [p.strip() for p in _COMPOUND_SPLIT_RX.split(masked_pairs) if p.strip()]
        if len(candidates) >= 2 and all(
            _ACTION_VERB_RX.search(_unmask_code(c, masks)) for c in candidates
        ):
            slices = _propagate_shared_objects(candidates)
        else:
            slices = [masked]

    restored = [_unmask_code(s, masks) for s in slices if _unmask_code(s, masks)]
    if not restored:
        restored = [stripped]

    if len(restored) > MAX_TASKS:
        head = restored[: MAX_TASKS - 1]
        tail = "; ".join(restored[MAX_TASKS - 1 :])
        restored = head + [tail]
    return restored


def is_unstructured_long_prompt(prompt: str, slices: list[str]) -> bool:
    """True for >1,500-char single-slice prompts lacking list/ordinal structure."""
    return len((prompt or "").strip()) > 1500 and len(slices) <= 1


def score_task(text: str, *, total_tasks: int = 1) -> TaskScore:
    """Compute Stage 0 deterministic actionability score c_i in [0.0, 1.0]."""
    if _WEB_SIGNAL_RX.search(text):
        score = 0.90
        return TaskScore(
            text=text,
            score=max(score, 0.70) if total_tasks >= 2 else score,
            fast_role="finder",
            fast_tier="mid",
            needs_jev=False,
        )

    has_role = bool(_EXPLICIT_ROLE_RX.search(text))
    has_heavy = bool(_HEAVY_ACTION_RX.search(text))
    has_lookup = bool(_LOOKUP_OR_PATH_RX.search(text))

    if has_role:
        score = 0.85
        needs_jev = True
        fast_role = None
        fast_tier = None
    elif has_heavy:
        score = 0.65
        needs_jev = True
        fast_role = None
        fast_tier = None
    elif has_lookup:
        score = 0.30
        if _PURE_LOOKUP_RX.search(text) and not _FB_VERIFY_RX.search(text):
            fast_role = "recon"
            fast_tier = "fast"
            needs_jev = False
        else:
            fast_role = None
            fast_tier = None
            needs_jev = True
    else:
        score = 0.05
        fast_role = None
        fast_tier = None
        needs_jev = False

    if total_tasks >= 2 and score >= 0.30:
        score = max(score, 0.70)

    return TaskScore(
        text=text,
        score=score,
        fast_role=fast_role,
        fast_tier=fast_tier,
        needs_jev=needs_jev,
    )


def load_jev_key(cfg: ThinOrchConfig) -> str:
    """Resolve JEV_API_KEY / TYPESAFE_API_KEY from env or optional explicit secrets file."""
    for env_var in ("JEV_API_KEY", "TYPESAFE_API_KEY"):
        key = os.environ.get(env_var, "").strip()
        if key:
            return key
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


def _post_jev(url: str, key: str, body: dict[str, Any], timeout_s: float) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "thin-orch-dispatcher/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", "replace")


def fallback_route_slice(
    text: str,
    *,
    allowed_roles: tuple[str, ...] | set[str] | None = None,
) -> tuple[str, tuple[str, ...], str, int]:
    """Deterministic <1ms role/subrole/mode/n classifier when Jev is absent or unavailable."""
    allowed = {r.strip().lower() for r in (allowed_roles or DEFAULT_PORTABLE_ROLES) if r.strip()}
    if not allowed:
        allowed = set(DEFAULT_PORTABLE_ROLES)

    if _WEB_SIGNAL_RX.search(text) or _FB_FINDER_RX.search(text):
        role = "finder"
    elif "experimenter" in allowed and _FB_EXPERIMENTER_RX.search(text):
        role = "experimenter"
    elif "ml" in allowed and _FB_ML_RX.search(text):
        role = "ml"
    elif "analyst" in allowed and _FB_ANALYST_RX.search(text):
        role = "analyst"
    elif "reviewer" in allowed and _FB_REVIEWER_RX.search(text):
        role = "reviewer"
    elif "engineer" in allowed and _FB_ENGINEER_RX.search(text):
        role = "engineer"
    elif "scout" in allowed and _FB_SCOUT_RX.search(text):
        role = "scout"
    elif _FB_VERIFY_RX.search(text):
        role = "verify"
    elif _PURE_LOOKUP_RX.search(text) and not _HEAVY_ACTION_RX.search(text):
        role = "recon"
    elif _HEAVY_ACTION_RX.search(text) or _FB_BUILDER_HINT_RX.search(text):
        role = "builder"
    else:
        role = "recon" if _LOOKUP_OR_PATH_RX.search(text) else "builder"

    role = _normalize_role(role, text, allowed)

    subroles: tuple[str, ...] = (role,)
    if role == "builder":
        if _FB_TEST_SUBROLE_RX.search(text):
            subroles = ("builder-core", "builder-verify")
        elif _FB_EDGE_SUBROLE_RX.search(text):
            subroles = ("builder-edge",)
        else:
            subroles = ("builder-core",)

    n = 1
    mode = "single"
    m_cnt = _COUNT_FANOUT_RX.search(text)
    if m_cnt:
        n = max(1, min(5, int(m_cnt.group(1))))
        if n > 1:
            mode = "homogeneous"

    return role, subroles, mode, n


def _tier_for_role(role: str, text: str) -> str:
    low = role.strip().lower()
    if low in HIGH_ROLES:
        return "high"
    if low in MID_ROLES:
        return "mid"
    if low in FAST_ROLES:
        return "fast"
    return "fast" if _PURE_LOOKUP_RX.search(text) and not _HEAVY_ACTION_RX.search(text) else "mid"


def _resolve_model(role: str, text: str, full_prompt: str, runtime: str, cfg: ThinOrchConfig) -> tuple[str, str]:
    user_override = extract_user_requested_model(text) or extract_user_requested_model(full_prompt)
    tier = _tier_for_role(role, text)
    if user_override:
        return tier, user_override
    return tier, cfg.model_for_tier(runtime, tier)


def _build_jev_questions(allowed: set[str], *, include_grill: bool = False) -> dict[str, Any]:
    role_q = dict(_JEV_QUESTIONS["role"])
    base_criteria = dict(role_q["criteria"])
    filtered = {k: v for k, v in base_criteria.items() if k in allowed or k == "none"}
    if not filtered:
        filtered = {k: v for k, v in base_criteria.items() if k in DEFAULT_PORTABLE_ROLES or k == "none"}
    role_q["criteria"] = filtered
    questions: dict[str, Any] = {
        "role": role_q,
        "subrole": _JEV_QUESTIONS["subrole"],
        "mode": _JEV_QUESTIONS["mode"],
        "n": _JEV_QUESTIONS["n"],
    }
    if include_grill:
        questions["grill_intent"] = JEV_GRILL_QUESTION
    return questions


def _route_via_jev(
    text: str,
    *,
    key: str,
    cfg: ThinOrchConfig,
    post_fn: Callable[[str, str, dict[str, Any], float], tuple[int, str]],
    allowed_roles: set[str],
    include_grill: bool = False,
) -> tuple[str, tuple[str, ...], str, int, str, str | None]:
    if _has_secret(text):
        role, subroles, mode, n = fallback_route_slice(text, allowed_roles=allowed_roles)
        return role, subroles, mode, n, "fallback", None
    questions = _build_jev_questions(allowed_roles, include_grill=include_grill)
    body = {"state": text[:3000], "model": cfg.jev_model, "questions": questions}
    try:
        status, raw = post_fn(cfg.jev_url, key, body, cfg.jev_timeout_s)
        if status != 200:
            raise RuntimeError(f"http_{status}")
        parsed = json.loads(raw)
        answers = parsed.get("answers") or {}
        role = str((answers.get("role") or {}).get("choice") or "none").strip().lower()
        subrole = str((answers.get("subrole") or {}).get("choice") or "none").strip().lower()
        mode = str((answers.get("mode") or {}).get("choice") or "single").strip().lower()
        try:
            n = max(1, min(5, int(str((answers.get("n") or {}).get("choice") or "1"))))
        except ValueError:
            n = 1

        grill_choice: str | None = None
        if include_grill and isinstance(answers.get("grill_intent"), dict):
            raw_gc = str(answers["grill_intent"].get("choice") or "").strip().lower()
            if raw_gc in ("grill", "not_grill"):
                grill_choice = raw_gc

        if role == "none":
            role, subroles, mode, n = fallback_route_slice(text, allowed_roles=allowed_roles)
        else:
            role = _normalize_role(role, text, allowed_roles)
            if subrole != "none" and subrole.startswith(f"{role}-"):
                subroles = (subrole,)
            else:
                subroles = (role,)
            if n <= 1:
                mode = "single"
        return role, subroles, mode, n, "jev", grill_choice
    except Exception:
        role, subroles, mode, n = fallback_route_slice(text, allowed_roles=allowed_roles)
        return role, subroles, mode, n, "fallback", None


def format_dispatch_directive(plan: DispatchPlan, runtime: str, cfg: ThinOrchConfig) -> str:
    """Format compact <=800-char turn-entry dispatch directive."""
    profile = resolve_delegation_profile(cfg.delegation_level, chars_per_token=cfg.chars_per_token)
    t_str = f"{cfg.delegation_level:g}"
    header = (
        f"[thin-orch/auto-dispatch t={t_str} | k<={cfg.max_inline_calls}, "
        f"S<={cfg.max_inline_tokens} tok | {len(plan.tasks)} task(s) routed in {plan.latency_ms}ms via {plan.source}]"
    )
    if profile.directive_strength == "imperative":
        lead = "Dispatch these subagents in parallel BEFORE running inline work:"
    elif profile.directive_strength == "standard":
        lead = "Recommended subagent dispatch (run in parallel before inline work):"
    else:
        lead = "Optional subagent delegation:"

    lines = [header, lead]
    if plan.grill_intent:
        lines.append(format_grill_directive(1, runtime=runtime, cfg=cfg, event="activated"))

    show_jev_tag = cfg.jev_mode != "off"
    for idx, task in enumerate(plan.tasks, start=1):
        snippet = re.sub(r"\s+", " ", task.text).strip()
        if len(snippet) > 72:
            snippet = snippet[:69] + "..."
        fanout = f", x{task.n} {task.mode}" if task.n > 1 else ""
        if runtime == "antigravity":
            sub_str = ",".join(task.subroles) if task.subroles else task.role
            if show_jev_tag and task.source == "jev":
                call_str = (
                    f'TypeName="{task.role}", Model="{task.model}", '
                    f'tag="[jev-routed: {task.role} | {sub_str} | {task.mode} n={task.n}]"'
                )
            else:
                call_str = f'invoke_subagent(TypeName="{task.role}", Model="{task.model}"{fanout})'
        elif runtime == "codex":
            call_str = f'spawn_agent(agent_type="{task.role}", model="{task.model}"{fanout})'
        else:
            call_str = f'Agent(subagent_type="{task.role}", model="{task.model}"{fanout})'
        lines.append(f'{idx}. {call_str} — "{snippet}"')

    if cfg.max_inline_calls == 0:
        footer = "Skip inline work (k=0 strict thin orchestrator)."
    else:
        footer = (
            f"Keep Main inline work to <= {cfg.max_inline_calls} tiny check(s) "
            f"(<= {cfg.max_inline_tokens} tok) or skip inline."
        )
    lines.append(footer)
    directive = "\n".join(lines)
    if len(directive) > 800:
        directive = directive[:797] + "..."
    return directive


def dispatch_prompt(
    prompt: str,
    *,
    runtime: str,
    cfg: ThinOrchConfig,
    is_subagent: bool = False,
    last_dispatched_prompt_hash: str = "",
    post_fn: Callable[[str, str, dict[str, Any], float], tuple[int, str]] | None = None,
    api_key: str | None = None,
) -> DispatchPlan | None:
    """Run Stage 0 + Stage 1 auto-dispatch and return a DispatchPlan, or None to stay inline."""
    if should_skip_prompt(
        prompt,
        is_subagent=is_subagent,
        cfg=cfg,
        last_dispatched_prompt_hash=last_dispatched_prompt_hash,
    ):
        return None

    t0 = time.monotonic()
    allowed_tuple = resolve_allowed_roles(cfg)
    allowed_set = set(allowed_tuple)
    offline_grill = (
        check_grill_prompt(prompt, cfg=cfg)
        if cfg.grill_enabled
        else None
    )

    slices = split_prompt_tasks(prompt)
    long_unstructured = is_unstructured_long_prompt(prompt, slices)
    scored = [score_task(s, total_tasks=len(slices)) for s in slices]

    qualified = [s for s in scored if s.score >= cfg.auto_dispatch_threshold]
    if not qualified and not long_unstructured and not (offline_grill and offline_grill.is_grill):
        return None
    if not qualified and (long_unstructured or (offline_grill and offline_grill.is_grill)):
        qualified = [scored[0]] if scored else []

    key = api_key if api_key is not None else ("" if cfg.jev_mode == "off" else load_jev_key(cfg))
    use_jev = cfg.jev_mode != "off" and bool(key)
    poster = post_fn or _post_jev

    jev_indices = [i for i, item in enumerate(qualified) if item.needs_jev and use_jev]
    jev_results: dict[int, tuple[str, tuple[str, ...], str, int, str, str | None]] = {}
    jev_grill_choice: str | None = None
    if jev_indices:
        workers = max(1, min(len(jev_indices), MAX_TASKS))
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = {
                idx: pool.submit(
                    _route_via_jev,
                    qualified[idx].text,
                    key=key,
                    cfg=cfg,
                    post_fn=poster,
                    allowed_roles=allowed_set,
                    include_grill=bool(cfg.grill_enabled and idx == jev_indices[0]),
                )
                for idx in jev_indices
            }
            for idx, fut in futures.items():
                try:
                    res = fut.result(timeout=cfg.jev_timeout_s + 0.2)
                    jev_results[idx] = res
                    if res[5] is not None and jev_grill_choice is None:
                        jev_grill_choice = res[5]
                except Exception:
                    role, subroles, mode, n = fallback_route_slice(
                        qualified[idx].text, allowed_roles=allowed_set
                    )
                    jev_results[idx] = (role, subroles, mode, n, "fallback", None)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    grill_check = (
        check_grill_prompt(prompt, cfg=cfg, jev_intent=jev_grill_choice)
        if cfg.grill_enabled
        else None
    )
    grill_intent = bool(grill_check and grill_check.is_grill)

    routed: list[RoutedTask] = []
    sources: set[str] = set()

    if grill_intent:
        v_tier, v_model = _resolve_model("verify", prompt[:200], prompt, runtime, cfg)
        routed.append(
            RoutedTask(
                text=f"[grill-questioner: round=1 role=verify] Adversarial questioning for: {prompt[:100]}",
                role="verify",
                subroles=("verify",),
                mode="single",
                n=1,
                tier=v_tier,
                model=v_model,
                source="grill" if (grill_check and grill_check.source != "jev") else "jev",
                score=0.95,
            )
        )
        sources.add("jev" if (grill_check and grill_check.source == "jev") else "stage0")

    if long_unstructured:
        triage_role = "scout" if "scout" in allowed_set else "recon"
        triage_tier, triage_model = _resolve_model(triage_role, prompt[:200], prompt, runtime, cfg)
        routed.append(
            RoutedTask(
                text=f"Triage & decompose long prompt ({len(prompt)} chars) into target files/subtasks",
                role=triage_role,
                subroles=(triage_role,),
                mode="single",
                n=1,
                tier=triage_tier,
                model=triage_model,
                source="stage0",
                score=0.90,
            )
        )
        sources.add("stage0")

    for idx, item in enumerate(qualified):
        if len(routed) >= MAX_TASKS:
            break
        if grill_intent and len(qualified) == 1 and item.score < cfg.auto_dispatch_threshold:
            continue
        if item.fast_role and item.fast_role in allowed_set:
            role = item.fast_role
            subroles: tuple[str, ...] = (role,)
            m_cnt = _COUNT_FANOUT_RX.search(item.text)
            n = max(1, min(5, int(m_cnt.group(1)))) if m_cnt else 1
            mode = "homogeneous" if n > 1 else "single"
            src = "stage0"
        elif idx in jev_results:
            role, subroles, mode, n, src, _ = jev_results[idx]
        else:
            role, subroles, mode, n = fallback_route_slice(item.text, allowed_roles=allowed_set)
            src = "fallback"

        role = _normalize_role(role, item.text, allowed_set)
        tier, model = _resolve_model(role, item.text, prompt, runtime, cfg)
        sources.add(src)
        routed.append(
            RoutedTask(
                text=item.text,
                role=role,
                subroles=subroles,
                mode=mode,
                n=n,
                tier=tier,
                model=model,
                source=src,
                score=item.score,
            )
        )

    if not routed:
        return None

    elapsed_ms = int(round((time.monotonic() - t0) * 1000))
    overall_source = "jev" if "jev" in sources else ("fallback" if "fallback" in sources else "stage0")
    p_hash = compute_prompt_hash(prompt)
    plan = DispatchPlan(
        prompt_hash=p_hash,
        tasks=tuple(routed),
        source=overall_source,
        latency_ms=elapsed_ms,
        directive="",
        grill_intent=grill_intent,
        jev_grill_choice=jev_grill_choice,
    )
    directive = format_dispatch_directive(plan, runtime, cfg)
    return DispatchPlan(
        prompt_hash=p_hash,
        tasks=plan.tasks,
        source=overall_source,
        latency_ms=elapsed_ms,
        directive=directive,
        grill_intent=grill_intent,
        jev_grill_choice=jev_grill_choice,
    )

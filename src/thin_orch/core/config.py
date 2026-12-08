"""Configuration management and dynamic path resolution for thin-orch."""
from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def home_dir() -> Path:
    """Resolve the user's home directory dynamically (respects $HOME in tests)."""
    env_home = os.environ.get("HOME")
    if env_home:
        return Path(env_home).expanduser()
    return Path.home()


def data_dir() -> Path:
    """Resolve thin-orch state/telemetry directory ($THIN_ORCH_HOME or ~/.local/share/thin-orch)."""
    env_dir = os.environ.get("THIN_ORCH_HOME")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg_data = os.environ.get("XDG_DATA_HOME")
    if xdg_data:
        return Path(xdg_data).expanduser() / "thin-orch"
    return home_dir() / ".local" / "share" / "thin-orch"


def config_path() -> Path:
    """Resolve thin-orch config file path."""
    env_cfg = os.environ.get("THIN_ORCH_CONFIG")
    if env_cfg:
        return Path(env_cfg).expanduser()
    env_home = os.environ.get("THIN_ORCH_HOME")
    if env_home:
        return Path(env_home).expanduser() / "config.json"
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    if xdg_cfg:
        return Path(xdg_cfg).expanduser() / "thin-orch" / "config.json"
    return home_dir() / ".config" / "thin-orch" / "config.json"


DEFAULT_TIER_MODELS: dict[str, dict[str, str]] = {
    "antigravity": {"fast": "flash_lite", "mid": "flash", "high": "inherit"},
    "claude_code": {"fast": "haiku", "mid": "sonnet", "high": "opus"},
    "codex": {"fast": "gpt-5.4-mini", "mid": "gpt-5.3-codex", "high": "gpt-5.4"},
}

DERIVED_DELEGATION_KEYS: tuple[str, ...] = (
    "max_inline_calls",
    "max_inline_tokens",
    "read_preflight_max_tokens",
    "auto_dispatch_threshold",
)

DEFAULT_CONFIG: dict[str, Any] = {
    "mode": "enforce",  # enforce | warn | audit
    "delegation_level": 0.5,
    "max_inline_calls": 2,
    "max_inline_tokens": 2000,
    "chars_per_token": 2.39,
    "image_flat_tokens": 1590,
    "spill_preview_chars": 1200,
    "read_preflight_max_tokens": 2000,
    "read_preflight_small_limit": 100,
    "auto_dispatch": True,
    "auto_dispatch_threshold": 0.5,
    "jev_mode": "auto",  # auto | on | off
    "jev_timeout_s": 1.2,
    "jev_url": "https://api.typesafe.ai/v1/systemone",
    "jev_model": "jev-1.14.0",
    "jev_env_file": "",
    "web_isolation": True,
    "model_routing": True,
    "model_routing_disabled_runtimes": [],
    "subagent_bypass": True,
    "telemetry_enabled": True,
    "grill_enabled": True,
    "daily_log_enabled": False,
    "daily_log_model": "claude-haiku-5-5",
    "daily_log_append_command": "",
    "daily_log_vault_name": "",
    "daily_log_enabled_runtimes": [],
    "allowed_roles": [],
    "tier_models": copy.deepcopy(DEFAULT_TIER_MODELS),
    "exempt_files": [
        "GOAL.md",
        "BRIEF.md",
        "CASE.md",
        "LEDGER.md",
        "ARCHIVE.md",
        "WORKFLOW.json",
        "grill_state.json",
        "SUBAGENT_CANDIDATES.md",
    ],
}

_KNOTS_INLINE_CALLS: tuple[tuple[float, float], ...] = (
    (0.0, 10.0),
    (0.25, 5.0),
    (0.5, 2.0),
    (0.75, 1.0),
    (0.9, 1.0),
    (1.0, 0.0),
)

_KNOTS_INLINE_TOKENS: tuple[tuple[float, float], ...] = (
    (0.0, 12000.0),
    (0.25, 5000.0),
    (0.5, 2000.0),
    (0.75, 1000.0),
    (0.8, 800.0),
    (0.9, 400.0),
    (1.0, 0.0),
)


def _interp_knots(t: float, knots: tuple[tuple[float, float], ...]) -> float:
    if t <= knots[0][0]:
        return knots[0][1]
    if t >= knots[-1][0]:
        return knots[-1][1]
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if x0 <= t <= x1:
            if x1 == x0:
                return y1
            frac = (t - x0) / (x1 - x0)
            return y0 + frac * (y1 - y0)
    return knots[-1][1]


@dataclass(frozen=True)
class DelegationProfile:
    """Derived bounded-inline and auto-dispatch thresholds for a 0.0-1.0 delegation level."""

    delegation_level: float
    max_inline_calls: int
    max_inline_tokens: int
    read_preflight_max_tokens: int
    auto_dispatch_threshold: float
    directive_strength: str  # "off" | "advisory" | "standard" | "imperative"
    inline_max_output_chars: int


def resolve_delegation_profile(
    level: float, *, chars_per_token: float = 2.39
) -> DelegationProfile:
    """Map delegation_level in [0.0, 1.0] (0=inline -> 1=max delegation) to concrete caps."""
    t = max(0.0, min(1.0, float(level)))
    k = max(0, int(round(_interp_knots(t, _KNOTS_INLINE_CALLS))))
    raw_s = _interp_knots(t, _KNOTS_INLINE_TOKENS)
    s = max(0, int(round(raw_s / 100.0) * 100))
    if t == 0.0:
        theta = 1.01
        strength = "off"
    else:
        theta = max(0.05, round(1.0 - t, 2))
        if t < 0.5:
            strength = "advisory"
        elif t < 0.75:
            strength = "standard"
        else:
            strength = "imperative"
    return DelegationProfile(
        delegation_level=round(t, 4),
        max_inline_calls=k,
        max_inline_tokens=s,
        read_preflight_max_tokens=s,
        auto_dispatch_threshold=theta,
        directive_strength=strength,
        inline_max_output_chars=max(0, int(round(s * max(0.5, float(chars_per_token))))),
    )


@dataclass
class ThinOrchConfig:
    """Typed view over thin-orch configuration."""

    mode: str = "enforce"
    delegation_level: float = 0.5
    max_inline_calls: int = 2
    max_inline_tokens: int = 2000
    chars_per_token: float = 2.39
    image_flat_tokens: int = 1590
    spill_preview_chars: int = 1200
    read_preflight_max_tokens: int = 2000
    read_preflight_small_limit: int = 100
    auto_dispatch: bool = True
    auto_dispatch_threshold: float = 0.5
    jev_mode: str = "auto"
    jev_timeout_s: float = 1.2
    jev_url: str = "https://api.typesafe.ai/v1/systemone"
    jev_model: str = "jev-1.14.0"
    jev_env_file: str = ""
    web_isolation: bool = True
    model_routing: bool = True
    model_routing_disabled_runtimes: tuple[str, ...] = ()
    subagent_bypass: bool = True
    telemetry_enabled: bool = True
    grill_enabled: bool = True
    daily_log_enabled: bool = False
    daily_log_model: str = "claude-haiku-5-5"
    daily_log_append_command: str = ""
    daily_log_vault_name: str = ""
    daily_log_enabled_runtimes: tuple[str, ...] = ()
    allowed_roles: tuple[str, ...] = ()
    tier_models: dict[str, dict[str, str]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_TIER_MODELS)
    )
    exempt_files: tuple[str, ...] = tuple(DEFAULT_CONFIG["exempt_files"])

    def model_for_tier(self, runtime: str, tier: str) -> str:
        rt_map = self.tier_models.get(runtime) or DEFAULT_TIER_MODELS.get(
            runtime, DEFAULT_TIER_MODELS["claude_code"]
        )
        return rt_map.get(tier, tier)

    def jev_secrets_path(self) -> Path | None:
        env_override = os.environ.get("THIN_ORCH_JEV_ENV_FILE", "").strip()
        if env_override:
            return Path(env_override).expanduser()
        if self.jev_env_file.strip():
            return Path(self.jev_env_file.strip()).expanduser()
        return None


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: Path | None = None) -> ThinOrchConfig:
    """Load configuration from disk merged over defaults, failing open on invalid JSON."""
    raw = copy.deepcopy(DEFAULT_CONFIG)
    loaded_keys: set[str] = set()
    cfg_file = path or config_path()
    if cfg_file.is_file():
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                loaded_keys = set(loaded.keys())
                raw = _deep_merge(raw, loaded)
        except Exception:
            pass

    env_mode = os.environ.get("THIN_ORCH_MODE", "").strip().lower()
    if env_mode in ("enforce", "warn", "audit"):
        raw["mode"] = env_mode

    mode = str(raw.get("mode") or "enforce").strip().lower()
    if mode not in ("enforce", "warn", "audit"):
        mode = "enforce"

    try:
        delegation_level = max(0.0, min(1.0, float(raw.get("delegation_level", 0.5))))
    except (TypeError, ValueError):
        delegation_level = 0.5
    chars_per_token = max(0.5, float(raw.get("chars_per_token", 2.39)))
    profile = resolve_delegation_profile(delegation_level, chars_per_token=chars_per_token)

    def _derived_or_explicit_int(key: str, derived: int) -> int:
        if key in loaded_keys:
            return max(0, int(raw.get(key, derived)))
        return derived

    def _derived_or_explicit_float(key: str, derived: float) -> float:
        if key in loaded_keys:
            return max(0.0, float(raw.get(key, derived)))
        return derived

    jev_mode = str(raw.get("jev_mode") or "auto").strip().lower()
    if jev_mode not in ("auto", "on", "off"):
        jev_mode = "auto"

    disabled_raw = raw.get("model_routing_disabled_runtimes") or []
    disabled_runtimes = tuple(
        str(r).strip().lower() for r in disabled_raw if isinstance(r, str) and r.strip()
    )
    allowed_raw = raw.get("allowed_roles") or []
    allowed_roles = tuple(
        str(r).strip().lower() for r in allowed_raw if isinstance(r, str) and r.strip()
    )
    daily_log_runtimes_raw = raw.get("daily_log_enabled_runtimes") or []
    daily_log_enabled_runtimes = tuple(
        str(r).strip().lower() for r in daily_log_runtimes_raw if isinstance(r, str) and r.strip()
    )

    return ThinOrchConfig(
        mode=mode,
        delegation_level=profile.delegation_level,
        max_inline_calls=_derived_or_explicit_int("max_inline_calls", profile.max_inline_calls),
        max_inline_tokens=_derived_or_explicit_int("max_inline_tokens", profile.max_inline_tokens),
        chars_per_token=chars_per_token,
        image_flat_tokens=max(0, int(raw.get("image_flat_tokens", 1590))),
        spill_preview_chars=max(100, int(raw.get("spill_preview_chars", 1200))),
        read_preflight_max_tokens=_derived_or_explicit_int(
            "read_preflight_max_tokens", profile.read_preflight_max_tokens
        ),
        read_preflight_small_limit=max(1, int(raw.get("read_preflight_small_limit", 100))),
        auto_dispatch=bool(raw.get("auto_dispatch", True)),
        auto_dispatch_threshold=_derived_or_explicit_float(
            "auto_dispatch_threshold", profile.auto_dispatch_threshold
        ),
        jev_mode=jev_mode,
        jev_timeout_s=max(0.1, float(raw.get("jev_timeout_s", 1.2))),
        jev_url=str(raw.get("jev_url") or "https://api.typesafe.ai/v1/systemone"),
        jev_model=str(raw.get("jev_model") or "jev-1.14.0"),
        jev_env_file=str(raw.get("jev_env_file") or ""),
        web_isolation=bool(raw.get("web_isolation", True)),
        model_routing=bool(raw.get("model_routing", True)),
        model_routing_disabled_runtimes=disabled_runtimes,
        subagent_bypass=bool(raw.get("subagent_bypass", True)),
        telemetry_enabled=bool(raw.get("telemetry_enabled", True)),
        grill_enabled=bool(raw.get("grill_enabled", True)),
        daily_log_enabled=bool(raw.get("daily_log_enabled", False)),
        daily_log_model=str(raw.get("daily_log_model") or "claude-haiku-5-5"),
        daily_log_append_command=str(raw.get("daily_log_append_command") or ""),
        daily_log_vault_name=str(raw.get("daily_log_vault_name") or ""),
        daily_log_enabled_runtimes=daily_log_enabled_runtimes,
        allowed_roles=allowed_roles,
        tier_models=raw.get("tier_models") or copy.deepcopy(DEFAULT_TIER_MODELS),
        exempt_files=tuple(raw.get("exempt_files") or DEFAULT_CONFIG["exempt_files"]),
    )


def save_default_config(path: Path | None = None, *, overwrite: bool = False) -> Path:
    """Write default config.json if missing (or when overwrite=True) without locking derived keys."""
    cfg_file = path or config_path()
    if cfg_file.exists() and not overwrite:
        return cfg_file
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    to_write = {
        k: v for k, v in copy.deepcopy(DEFAULT_CONFIG).items() if k not in DERIVED_DELEGATION_KEYS
    }
    cfg_file.write_text(json.dumps(to_write, indent=2) + "\n", encoding="utf-8")
    return cfg_file


def save_tuned_config(level: float, path: Path | None = None) -> tuple[Path, DelegationProfile]:
    """Persist delegation_level into config.json without materializing or clobbering derived keys."""
    try:
        lvl = float(level)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"delegation_level must be between 0.0 and 1.0, got {level!r}") from exc
    if math.isnan(lvl) or not (0.0 <= lvl <= 1.0):
        raise ValueError(f"delegation_level must be between 0.0 and 1.0, got {level!r}")

    cfg_file = path or config_path()
    raw: dict[str, Any] = {}
    if cfg_file.is_file():
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = loaded
        except Exception:
            pass

    try:
        chars_per_token = max(0.5, float(raw.get("chars_per_token", DEFAULT_CONFIG["chars_per_token"])))
    except (TypeError, ValueError):
        chars_per_token = float(DEFAULT_CONFIG["chars_per_token"])

    # Drop stale materialized defaults from prior configs while preserving explicit user overrides.
    if any(k in raw for k in DERIVED_DELEGATION_KEYS):
        try:
            prev_level = float(raw.get("delegation_level", DEFAULT_CONFIG["delegation_level"]))
            if math.isnan(prev_level):
                prev_level = float(DEFAULT_CONFIG["delegation_level"])
        except (TypeError, ValueError):
            prev_level = float(DEFAULT_CONFIG["delegation_level"])
        prev_profile = resolve_delegation_profile(prev_level, chars_per_token=chars_per_token)
        for k in DERIVED_DELEGATION_KEYS:
            if k in raw:
                prev_val = getattr(prev_profile, k)
                try:
                    is_stale_default = float(raw[k]) == float(prev_val)
                except (TypeError, ValueError):
                    is_stale_default = False
                if is_stale_default:
                    raw.pop(k, None)

    profile = resolve_delegation_profile(lvl, chars_per_token=chars_per_token)
    raw["delegation_level"] = profile.delegation_level
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, cfg_file)
    return cfg_file, profile

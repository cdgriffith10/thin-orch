"""Configuration management and dynamic path resolution for thin-orch."""
from __future__ import annotations

import copy
import json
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
    "codex": {"fast": "gpt-5.4-mini", "mid": "gpt-5.6-sol", "high": "gpt-5.6-terra"},
}

DEFAULT_CONFIG: dict[str, Any] = {
    "mode": "enforce",  # enforce | warn | audit
    "max_inline_calls": 2,
    "max_inline_tokens": 2000,
    "chars_per_token": 2.39,
    "image_flat_tokens": 1590,
    "spill_preview_chars": 1200,
    "read_preflight_max_tokens": 2000,
    "read_preflight_small_limit": 100,
    "web_isolation": True,
    "model_routing": True,
    "subagent_bypass": True,
    "telemetry_enabled": True,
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


@dataclass
class ThinOrchConfig:
    """Typed view over thin-orch configuration."""

    mode: str = "enforce"
    max_inline_calls: int = 2
    max_inline_tokens: int = 2000
    chars_per_token: float = 2.39
    image_flat_tokens: int = 1590
    spill_preview_chars: int = 1200
    read_preflight_max_tokens: int = 2000
    read_preflight_small_limit: int = 100
    web_isolation: bool = True
    model_routing: bool = True
    subagent_bypass: bool = True
    telemetry_enabled: bool = True
    tier_models: dict[str, dict[str, str]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_TIER_MODELS)
    )
    exempt_files: tuple[str, ...] = tuple(DEFAULT_CONFIG["exempt_files"])

    def model_for_tier(self, runtime: str, tier: str) -> str:
        rt_map = self.tier_models.get(runtime) or DEFAULT_TIER_MODELS.get(
            runtime, DEFAULT_TIER_MODELS["claude_code"]
        )
        return rt_map.get(tier, tier)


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
    cfg_file = path or config_path()
    if cfg_file.is_file():
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = _deep_merge(raw, loaded)
        except Exception:
            pass

    env_mode = os.environ.get("THIN_ORCH_MODE", "").strip().lower()
    if env_mode in ("enforce", "warn", "audit"):
        raw["mode"] = env_mode

    mode = str(raw.get("mode") or "enforce").strip().lower()
    if mode not in ("enforce", "warn", "audit"):
        mode = "enforce"

    return ThinOrchConfig(
        mode=mode,
        max_inline_calls=max(0, int(raw.get("max_inline_calls", 2))),
        max_inline_tokens=max(1, int(raw.get("max_inline_tokens", 2000))),
        chars_per_token=max(0.5, float(raw.get("chars_per_token", 2.39))),
        image_flat_tokens=max(0, int(raw.get("image_flat_tokens", 1590))),
        spill_preview_chars=max(100, int(raw.get("spill_preview_chars", 1200))),
        read_preflight_max_tokens=max(1, int(raw.get("read_preflight_max_tokens", 2000))),
        read_preflight_small_limit=max(1, int(raw.get("read_preflight_small_limit", 100))),
        web_isolation=bool(raw.get("web_isolation", True)),
        model_routing=bool(raw.get("model_routing", True)),
        subagent_bypass=bool(raw.get("subagent_bypass", True)),
        telemetry_enabled=bool(raw.get("telemetry_enabled", True)),
        tier_models=raw.get("tier_models") or copy.deepcopy(DEFAULT_TIER_MODELS),
        exempt_files=tuple(raw.get("exempt_files") or DEFAULT_CONFIG["exempt_files"]),
    )


def save_default_config(path: Path | None = None, *, overwrite: bool = False) -> Path:
    """Write default config.json if missing (or when overwrite=True)."""
    cfg_file = path or config_path()
    if cfg_file.exists() and not overwrite:
        return cfg_file
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(json.dumps(DEFAULT_CONFIG, indent=2) + "\n", encoding="utf-8")
    return cfg_file

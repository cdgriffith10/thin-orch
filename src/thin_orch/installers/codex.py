"""OpenAI Codex installer (~/.codex/hooks.json, AGENTS.md, agents/*.toml)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]

from thin_orch.core.config import home_dir
from thin_orch.installers.common import (
    MANAGED_TOML_MARKER,
    backup_file,
    is_managed_hook_command,
    merge_hook_events,
    remove_sentinel_block,
    resolve_thin_orch_cmd,
    strip_managed_hook_events,
    upsert_sentinel_block,
    write_json_if_changed,
    write_text_if_changed,
)
from thin_orch.templates import read_template

AGENT_NAMES = ("recon", "builder", "finder", "verify")


class CodexInstaller:
    """Installs/uninstalls thin-orch hooks, rules block, and tier agents for OpenAI Codex."""

    runtime = "codex"

    def codex_dir(self) -> Path:
        return home_dir() / ".codex"

    def _desired_hooks(self, cmd: str) -> dict[str, list[dict[str, Any]]]:
        hook_cmd = f"{cmd} hook --runtime codex"
        return {
            "PreToolUse": [
                {
                    "matcher": "*",
                    "hooks": [{"type": "command", "command": hook_cmd}],
                }
            ],
            "PostToolUse": [
                {
                    "matcher": "*",
                    "hooks": [{"type": "command", "command": hook_cmd}],
                }
            ],
            "UserPromptSubmit": [
                {
                    "hooks": [{"type": "command", "command": hook_cmd}],
                }
            ],
            "Stop": [
                {
                    "hooks": [{"type": "command", "command": hook_cmd}],
                }
            ],
        }

    def install(self, *, dry_run: bool = False, force: bool = False) -> dict[str, Any]:
        cdir = self.codex_dir()
        hooks_path = cdir / "hooks.json"
        agents_md_path = cdir / "AGENTS.md"
        agents_dir = cdir / "agents"
        cmd = resolve_thin_orch_cmd()
        changed: list[str] = []

        # 1. Merge hooks into ~/.codex/hooks.json
        hooks_doc: dict[str, Any] = {}
        if hooks_path.is_file():
            try:
                loaded = json.loads(hooks_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    hooks_doc = loaded
            except Exception:
                hooks_doc = {}
        existing_hooks = hooks_doc.get("hooks") if isinstance(hooks_doc.get("hooks"), dict) else {}
        merged_hooks = merge_hook_events(existing_hooks, self._desired_hooks(cmd))
        new_doc = dict(hooks_doc)
        new_doc["hooks"] = merged_hooks
        if dry_run:
            if new_doc != hooks_doc:
                changed.append(str(hooks_path))
        else:
            if write_json_if_changed(hooks_path, new_doc):
                changed.append(str(hooks_path))

        # 2. Upsert sentinel block in ~/.codex/AGENTS.md
        rules_body = read_template("rules_snippet.md")
        if dry_run:
            changed.append(str(agents_md_path))
        else:
            if upsert_sentinel_block(agents_md_path, rules_body):
                changed.append(str(agents_md_path))

        # 3. Install tier agent .toml templates
        for name in AGENT_NAMES:
            ap = agents_dir / f"{name}.toml"
            content = f"{MANAGED_TOML_MARKER}\n" + read_template("codex", f"{name}.toml")
            should_write = (
                force
                or not ap.is_file()
                or MANAGED_TOML_MARKER in ap.read_text(encoding="utf-8", errors="replace")
            )
            if should_write:
                if dry_run:
                    if not ap.is_file() or ap.read_text(encoding="utf-8") != content:
                        changed.append(str(ap))
                else:
                    if write_text_if_changed(ap, content, create_backup=True):
                        changed.append(str(ap))

        return {
            "runtime": self.runtime,
            "installed": True,
            "changed": changed,
            "hooks_path": str(hooks_path),
        }

    def uninstall(self, *, dry_run: bool = False) -> dict[str, Any]:
        cdir = self.codex_dir()
        hooks_path = cdir / "hooks.json"
        agents_md_path = cdir / "AGENTS.md"
        agents_dir = cdir / "agents"
        removed: list[str] = []

        if hooks_path.is_file():
            try:
                hooks_doc = json.loads(hooks_path.read_text(encoding="utf-8"))
            except Exception:
                hooks_doc = {}
            if isinstance(hooks_doc, dict) and isinstance(hooks_doc.get("hooks"), dict):
                stripped, hook_changed = strip_managed_hook_events(hooks_doc["hooks"])
                if hook_changed:
                    new_doc = dict(hooks_doc)
                    new_doc["hooks"] = stripped
                    if not dry_run:
                        write_json_if_changed(hooks_path, new_doc)
                    removed.append(f"{hooks_path}#hooks")

        if agents_md_path.is_file():
            if not dry_run:
                if remove_sentinel_block(agents_md_path):
                    removed.append(f"{agents_md_path}#sentinel")
            else:
                removed.append(f"{agents_md_path}#sentinel")

        for name in AGENT_NAMES:
            ap = agents_dir / f"{name}.toml"
            if ap.is_file():
                txt = ap.read_text(encoding="utf-8", errors="replace")
                if MANAGED_TOML_MARKER in txt:
                    if not dry_run:
                        backup_file(ap)
                        ap.unlink()
                    removed.append(str(ap))

        return {"runtime": self.runtime, "removed": removed}

    def status(self) -> dict[str, Any]:
        cdir = self.codex_dir()
        hooks_path = cdir / "hooks.json"
        config_toml = cdir / "config.toml"
        required_events = ("PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop")
        registered_events: list[str] = []
        hooks_ok = False
        if hooks_path.is_file():
            try:
                doc = json.loads(hooks_path.read_text(encoding="utf-8"))
                hooks_map = doc.get("hooks") if isinstance(doc, dict) else None
                if isinstance(hooks_map, dict):
                    for ev in required_events:
                        groups = hooks_map.get(ev)
                        if not isinstance(groups, list):
                            continue
                        found = False
                        for grp in groups:
                            if not isinstance(grp, dict):
                                continue
                            items = grp.get("hooks")
                            if isinstance(items, list) and any(
                                isinstance(it, dict) and is_managed_hook_command(str(it.get("command") or ""))
                                for it in items
                            ):
                                found = True
                                break
                            if is_managed_hook_command(str(grp.get("command") or "")):
                                found = True
                                break
                        if found:
                            registered_events.append(ev)
                    hooks_ok = len(registered_events) == len(required_events)
            except Exception:
                hooks_ok = False

        codex_hooks = _read_codex_hooks_feature(config_toml)
        return {
            "runtime": self.runtime,
            "installed": hooks_ok,
            "path": str(hooks_path),
            "hooks_registered": hooks_ok,
            "registered_events": registered_events,
            "config_path": str(config_toml),
            "codex_hooks": codex_hooks,
        }


_SECTION_HDR_RX = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")
_CODEX_HOOKS_KV_RX = re.compile(r"^\s*codex_hooks\s*=\s*(true|false)\s*(?:#.*)?$")


def _read_codex_hooks_feature(config_toml: Path) -> bool | None:
    """Check ~/.codex/config.toml [features] for codex_hooks = true.

    Returns True/False when config.toml exists, or None when config.toml is absent.
    """
    if not config_toml.is_file():
        return None
    try:
        txt = config_toml.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    if tomllib is not None:
        try:
            parsed = tomllib.loads(txt)
            if isinstance(parsed, dict):
                features = parsed.get("features")
                if isinstance(features, dict):
                    return features.get("codex_hooks") is True
                return False
        except Exception:
            pass

    in_features = False
    for line in txt.splitlines():
        sec = _SECTION_HDR_RX.match(line)
        if sec:
            in_features = sec.group(1).strip() == "features"
            continue
        if in_features:
            kv = _CODEX_HOOKS_KV_RX.match(line)
            if kv:
                return kv.group(1) == "true"
    return False

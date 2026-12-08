"""Claude Code installer (~/.claude/settings.json, CLAUDE.md, agents/*.md)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from thin_orch.core.config import home_dir
from thin_orch.installers.common import (
    MANAGED_MD_MARKER,
    backup_file,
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


class ClaudeCodeInstaller:
    """Installs/uninstalls thin-orch hooks, rules block, and tier agents for Claude Code."""

    runtime = "claude_code"

    def claude_dir(self) -> Path:
        return home_dir() / ".claude"

    def _desired_hooks(self, cmd: str) -> dict[str, list[dict[str, Any]]]:
        hook_cmd = f"{cmd} hook --runtime claude_code"
        return {
            "PreToolUse": [
                {
                    "matcher": "*",
                    "hooks": [{"type": "command", "command": hook_cmd, "timeout": 10}],
                }
            ],
            "PostToolUse": [
                {
                    "matcher": "*",
                    "hooks": [{"type": "command", "command": hook_cmd, "timeout": 10}],
                }
            ],
            "UserPromptSubmit": [
                {
                    "hooks": [{"type": "command", "command": hook_cmd, "timeout": 10}],
                }
            ],
            "Stop": [
                {
                    "hooks": [{"type": "command", "command": hook_cmd, "timeout": 10}],
                }
            ],
        }

    def install(self, *, dry_run: bool = False, force: bool = False) -> dict[str, Any]:
        cdir = self.claude_dir()
        settings_path = cdir / "settings.json"
        claude_md_path = cdir / "CLAUDE.md"
        agents_dir = cdir / "agents"
        cmd = resolve_thin_orch_cmd()
        changed: list[str] = []

        # 1. Merge hooks into ~/.claude/settings.json
        settings: dict[str, Any] = {}
        if settings_path.is_file():
            try:
                loaded = json.loads(settings_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    settings = loaded
            except Exception:
                settings = {}
        existing_hooks = settings.get("hooks") if isinstance(settings.get("hooks"), dict) else {}
        merged_hooks = merge_hook_events(existing_hooks, self._desired_hooks(cmd))
        new_settings = dict(settings)
        new_settings["hooks"] = merged_hooks
        if dry_run:
            if new_settings != settings:
                changed.append(str(settings_path))
        else:
            if write_json_if_changed(settings_path, new_settings):
                changed.append(str(settings_path))

        # 2. Upsert sentinel block in ~/.claude/CLAUDE.md
        rules_body = read_template("rules_snippet.md")
        if dry_run:
            changed.append(str(claude_md_path))
        else:
            if upsert_sentinel_block(claude_md_path, rules_body):
                changed.append(str(claude_md_path))

        # 3. Install tier agent templates if missing or thin-orch managed (or force)
        for name in AGENT_NAMES:
            ap = agents_dir / f"{name}.md"
            content = read_template("claude_code", f"{name}.md").rstrip() + f"\n\n{MANAGED_MD_MARKER}\n"
            should_write = (
                force
                or not ap.is_file()
                or MANAGED_MD_MARKER in ap.read_text(encoding="utf-8", errors="replace")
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
            "settings_path": str(settings_path),
        }

    def uninstall(self, *, dry_run: bool = False) -> dict[str, Any]:
        cdir = self.claude_dir()
        settings_path = cdir / "settings.json"
        claude_md_path = cdir / "CLAUDE.md"
        agents_dir = cdir / "agents"
        removed: list[str] = []

        if settings_path.is_file():
            try:
                settings = json.loads(settings_path.read_text(encoding="utf-8"))
            except Exception:
                settings = {}
            if isinstance(settings, dict) and isinstance(settings.get("hooks"), dict):
                stripped, hook_changed = strip_managed_hook_events(settings["hooks"])
                if hook_changed:
                    new_settings = dict(settings)
                    if stripped:
                        new_settings["hooks"] = stripped
                    else:
                        new_settings.pop("hooks", None)
                    if not dry_run:
                        write_json_if_changed(settings_path, new_settings)
                    removed.append(f"{settings_path}#hooks")

        if claude_md_path.is_file():
            if not dry_run:
                if remove_sentinel_block(claude_md_path):
                    removed.append(f"{claude_md_path}#sentinel")
            else:
                removed.append(f"{claude_md_path}#sentinel")

        for name in AGENT_NAMES:
            ap = agents_dir / f"{name}.md"
            if ap.is_file():
                txt = ap.read_text(encoding="utf-8", errors="replace")
                if MANAGED_MD_MARKER in txt:
                    if not dry_run:
                        backup_file(ap)
                        ap.unlink()
                    removed.append(str(ap))

        return {"runtime": self.runtime, "removed": removed}

    def status(self) -> dict[str, Any]:
        cdir = self.claude_dir()
        settings_path = cdir / "settings.json"
        hooks_ok = False
        if settings_path.is_file():
            try:
                txt = settings_path.read_text(encoding="utf-8")
                hooks_ok = "thin-orch hook" in txt or "thin_orch.cli hook" in txt
            except Exception:
                hooks_ok = False
        return {"runtime": self.runtime, "installed": hooks_ok, "path": str(settings_path)}

"""Antigravity plugin installer (~/.gemini/config/plugins/thin-orch)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from thin_orch.core.config import home_dir
from thin_orch.installers.antigravity_builtins import builtin_mute_status
from thin_orch.installers.common import (
    is_managed_hook_command,
    resolve_thin_orch_cmd,
    write_text_if_changed,
)
from thin_orch.templates import read_template


class AntigravityInstaller:
    """Installs/uninstalls the thin-orch plugin bundle for Google Antigravity."""

    runtime = "antigravity"

    def plugin_dir(self) -> Path:
        return home_dir() / ".gemini" / "config" / "plugins" / "thin-orch"

    def install(self, *, dry_run: bool = False, force: bool = False) -> dict[str, Any]:
        pdir = self.plugin_dir()
        cmd = resolve_thin_orch_cmd()
        files = {
            pdir / "plugin.json": read_template("antigravity", "plugin.json"),
            pdir / "hooks.json": read_template("antigravity", "hooks.json").replace(
                "__THIN_ORCH_CMD__", cmd
            ),
            pdir / "rules" / "AGENTS.md": read_template("antigravity", "rules", "AGENTS.md"),
        }
        changed: list[str] = []
        for path, content in files.items():
            if dry_run:
                if not path.is_file() or path.read_text(encoding="utf-8") != content:
                    changed.append(str(path))
            else:
                if write_text_if_changed(path, content, create_backup=True):
                    changed.append(str(path))
        return {
            "runtime": self.runtime,
            "installed": True,
            "changed": changed,
            "plugin_dir": str(pdir),
        }

    def uninstall(self, *, dry_run: bool = False) -> dict[str, Any]:
        pdir = self.plugin_dir()
        if not pdir.exists():
            return {"runtime": self.runtime, "removed": [], "plugin_dir": str(pdir)}
        removed = [str(pdir)]
        if not dry_run:
            shutil.rmtree(pdir)
        return {"runtime": self.runtime, "removed": removed, "plugin_dir": str(pdir)}

    def status(self) -> dict[str, Any]:
        pdir = self.plugin_dir()
        hooks_path = pdir / "hooks.json"
        required_events = ("PreInvocation", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop")
        registered_events: list[str] = []
        hooks_ok = False
        if hooks_path.is_file():
            try:
                doc = json.loads(hooks_path.read_text(encoding="utf-8"))
                plugin_hooks = doc.get("thin-orch") if isinstance(doc, dict) else None
                if not isinstance(plugin_hooks, dict) and isinstance(doc, dict):
                    # Fallback if plugin hooks are stored under a different single plugin key
                    for val in doc.values():
                        if isinstance(val, dict):
                            plugin_hooks = val
                            break
                if isinstance(plugin_hooks, dict):
                    for ev in required_events:
                        groups = plugin_hooks.get(ev)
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

        files_ok = (
            (pdir / "plugin.json").is_file()
            and hooks_path.is_file()
            and (pdir / "rules" / "AGENTS.md").is_file()
        )
        ok = files_ok and hooks_ok
        mute_st = builtin_mute_status()
        return {
            "runtime": self.runtime,
            "installed": ok,
            "path": str(pdir),
            "hooks_registered": hooks_ok,
            "registered_events": registered_events,
            "muted_builtins_count": len(mute_st.muted),
            "muted_builtins": list(mute_st.muted),
        }

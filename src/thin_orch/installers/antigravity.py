"""Antigravity plugin installer (~/.gemini/config/plugins/thin-orch)."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from thin_orch.core.config import home_dir
from thin_orch.installers.common import resolve_thin_orch_cmd, write_text_if_changed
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
        ok = (
            (pdir / "plugin.json").is_file()
            and (pdir / "hooks.json").is_file()
            and (pdir / "rules" / "AGENTS.md").is_file()
        )
        return {"runtime": self.runtime, "installed": ok, "path": str(pdir)}

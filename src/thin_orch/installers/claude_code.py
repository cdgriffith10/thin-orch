"""Claude Code installer (~/.claude/settings.json, CLAUDE.md, agents/*.md)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from thin_orch.core.config import home_dir
from thin_orch.installers.common import (
    MANAGED_MD_MARKER,
    SENTINEL_BEGIN,
    SENTINEL_END,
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
_BAK_SUFFIX_RX = re.compile(r"^(\d{8}-\d{6})(?:-(\d+))?$")


def _agent_content(name: str) -> str:
    return read_template("claude_code", f"{name}.md").rstrip() + f"\n\n{MANAGED_MD_MARKER}\n"


def _bak_sort_key(bak: Path, prefix: str) -> tuple[str, int] | None:
    if not bak.is_file() or not bak.name.startswith(prefix):
        return None
    m = _BAK_SUFFIX_RX.match(bak.name[len(prefix) :])
    if not m:
        return None
    return (m.group(1), int(m.group(2) or 0))


def _timestamped_baks(agents_dir: Path, name: str) -> list[Path]:
    prefix = f"{name}.md.bak-"
    matched: list[tuple[tuple[str, int], Path]] = []
    for bak in agents_dir.glob(f"{prefix}*"):
        key = _bak_sort_key(bak, prefix)
        if key is not None:
            matched.append((key, bak))
    matched.sort(key=lambda item: item[0])
    return [bak for _, bak in matched]


def _has_sentinel_block(
    path: Path,
    *,
    begin: str = SENTINEL_BEGIN,
    end: str = SENTINEL_END,
) -> bool:
    if not path.is_file():
        return False
    existing = path.read_text(encoding="utf-8", errors="replace")
    begin_idx = existing.find(begin)
    return begin_idx != -1 and existing.find(end, begin_idx + len(begin)) != -1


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
            if _sentinel_block_needs_update(claude_md_path, rules_body):
                changed.append(str(claude_md_path))
        else:
            if upsert_sentinel_block(claude_md_path, rules_body):
                changed.append(str(claude_md_path))

        # 3. Install tier agent templates if missing or thin-orch managed (or force)
        for name in AGENT_NAMES:
            ap = agents_dir / f"{name}.md"
            content = _agent_content(name)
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
        notes: list[str] = []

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

        if _has_sentinel_block(claude_md_path):
            if dry_run or remove_sentinel_block(claude_md_path):
                removed.append(f"{claude_md_path}#sentinel")

        for name in AGENT_NAMES:
            ap = agents_dir / f"{name}.md"
            baks = _timestamped_baks(agents_dir, name) if agents_dir.is_dir() else []
            managed_baks = [
                b
                for b in baks
                if MANAGED_MD_MARKER in b.read_text(encoding="utf-8", errors="replace")
            ]
            user_baks = [b for b in baks if b not in managed_baks]

            if ap.is_file():
                txt = ap.read_text(encoding="utf-8", errors="replace")
                if MANAGED_MD_MARKER in txt:
                    if txt != _agent_content(name):
                        notes.append(
                            f"Preserved customized {ap} (contains {MANAGED_MD_MARKER} but differs from managed template)"
                        )
                        for bak in managed_baks:
                            if not dry_run:
                                bak.unlink()
                            removed.append(str(bak))
                    else:
                        if user_baks:
                            if not dry_run:
                                ap.write_bytes(user_baks[-1].read_bytes())
                            removed.append(f"{ap}#restored")
                        else:
                            if not dry_run:
                                ap.unlink()
                            removed.append(str(ap))
                        for bak in baks:
                            if not dry_run:
                                bak.unlink()
                            removed.append(str(bak))
                    continue

            for bak in managed_baks:
                if not dry_run:
                    bak.unlink()
                removed.append(str(bak))

        return {"runtime": self.runtime, "removed": removed, "notes": notes}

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


def _sentinel_block_needs_update(
    path: Path,
    body: str,
    *,
    begin: str = SENTINEL_BEGIN,
    end: str = SENTINEL_END,
) -> bool:
    """Return True if upserting the sentinel block into `path` would modify it."""
    block = f"{begin}\n{body.strip()}\n{end}\n"
    if not path.is_file():
        return True
    existing = path.read_text(encoding="utf-8")
    begin_idx = existing.find(begin)
    end_idx = existing.find(end, begin_idx + len(begin)) if begin_idx != -1 else -1
    if begin_idx != -1 and end_idx != -1:
        pre = existing[:begin_idx]
        post = existing[end_idx + len(end) :]
        post_clean = post.lstrip("\r\n")
        new_text = pre + block + (post_clean if post_clean else "")
    else:
        if existing.endswith("\n\n"):
            sep = ""
        elif existing.endswith("\n"):
            sep = "\n"
        elif existing:
            sep = "\n\n"
        else:
            sep = ""
        new_text = existing + sep + block
    return existing != new_text

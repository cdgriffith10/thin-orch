"""Shared safe file-editing, backup, sentinel block, and hook-merging utilities."""
from __future__ import annotations

import copy
import json
import shlex
import shutil
import sys
import time
from pathlib import Path
from typing import Any

SENTINEL_BEGIN = "<!-- thin-orch:begin -->"
SENTINEL_END = "<!-- thin-orch:end -->"
MANAGED_MD_MARKER = "<!-- thin-orch:managed -->"
MANAGED_TOML_MARKER = "# thin-orch:managed"
HOOK_MARKER = "thin-orch hook"
ALT_HOOK_MARKER = "thin_orch.cli hook"


def resolve_thin_orch_cmd() -> str:
    """Resolve the executable command prefix to run thin-orch hooks reliably."""
    repo_bin = Path(__file__).resolve().parents[3] / "bin" / "thin-orch"
    if repo_bin.is_file():
        return shlex.quote(str(repo_bin))
    found = shutil.which("thin-orch")
    if found:
        return shlex.quote(found)
    return f"{shlex.quote(sys.executable)} -m thin_orch.cli"


def backup_file(path: Path) -> Path | None:
    """Create a timestamped .bak-YYYYMMDD-HHMMSS copy if `path` already exists."""
    if not path.exists():
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    bak = path.with_name(f"{path.name}.bak-{stamp}")
    idx = 0
    while bak.exists():
        idx += 1
        bak = path.with_name(f"{path.name}.bak-{stamp}-{idx}")
    shutil.copy2(path, bak)
    return bak


def write_text_if_changed(path: Path, content: str, *, create_backup: bool = True) -> bool:
    """Write `content` to `path` only if content differs. Returns True if modified."""
    if path.is_file():
        try:
            existing = path.read_text(encoding="utf-8")
            if existing == content:
                return False
        except Exception:
            pass
        if create_backup:
            backup_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return True


def upsert_sentinel_block(
    path: Path,
    body: str,
    *,
    begin: str = SENTINEL_BEGIN,
    end: str = SENTINEL_END,
) -> bool:
    """Insert or update a sentinel-delimited block in a markdown file without clobbering user text."""
    block = f"{begin}\n{body.strip()}\n{end}\n"
    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if begin in existing and end in existing:
            pre, rest = existing.split(begin, 1)
            _, post = rest.split(end, 1)
            post_clean = post.lstrip("\r\n")
            new_text = pre + block + (post_clean if post_clean else "")
        else:
            sep = "\n\n" if existing and not existing.endswith("\n\n") else ("\n" if existing and not existing.endswith("\n") else "")
            if existing.endswith("\n\n"):
                sep = ""
            elif existing.endswith("\n"):
                sep = "\n"
            elif existing:
                sep = "\n\n"
            else:
                sep = ""
            new_text = existing + sep + block
    else:
        new_text = block
    return write_text_if_changed(path, new_text)


def remove_sentinel_block(
    path: Path,
    *,
    begin: str = SENTINEL_BEGIN,
    end: str = SENTINEL_END,
) -> bool:
    """Remove only the sentinel-delimited block from `path`, preserving user content."""
    if not path.is_file():
        return False
    existing = path.read_text(encoding="utf-8")
    if begin not in existing or end not in existing:
        return False
    pre, rest = existing.split(begin, 1)
    _, post = rest.split(end, 1)
    new_text = (pre.rstrip() + "\n\n" + post.lstrip()).strip()
    new_text = (new_text + "\n") if new_text else ""
    backup_file(path)
    if new_text:
        path.write_text(new_text, encoding="utf-8")
    else:
        path.write_text("", encoding="utf-8")
    return True


def is_managed_hook_command(cmd: str) -> bool:
    low = (cmd or "").lower()
    return HOOK_MARKER in low or ALT_HOOK_MARKER in low


def _is_managed_hook_item(item: Any) -> bool:
    return isinstance(item, dict) and is_managed_hook_command(str(item.get("command") or ""))


def merge_hook_events(
    hooks_root: dict[str, Any],
    desired: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Idempotently merge thin-orch hook entries into a runtime hooks dictionary."""
    out = copy.deepcopy(hooks_root) if isinstance(hooks_root, dict) else {}
    for event_name, desired_groups in desired.items():
        cur_groups = out.get(event_name)
        if not isinstance(cur_groups, list):
            cur_groups = []
        # Strip any prior thin-orch managed commands while keeping user groups intact.
        cleaned_groups: list[dict[str, Any]] = []
        for grp in cur_groups:
            if not isinstance(grp, dict):
                continue
            grp_hooks = grp.get("hooks")
            if isinstance(grp_hooks, list):
                kept = [h for h in grp_hooks if not _is_managed_hook_item(h)]
                if kept:
                    new_grp = copy.deepcopy(grp)
                    new_grp["hooks"] = kept
                    cleaned_groups.append(new_grp)
            else:
                cleaned_groups.append(copy.deepcopy(grp))
        # Append desired managed groups.
        for dgrp in desired_groups:
            cleaned_groups.append(copy.deepcopy(dgrp))
        out[event_name] = cleaned_groups
    return out


def strip_managed_hook_events(hooks_root: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Remove only thin-orch managed hook entries from `hooks_root`. Returns (updated, changed)."""
    if not isinstance(hooks_root, dict):
        return {}, False
    out: dict[str, Any] = {}
    changed = False
    for event_name, groups in hooks_root.items():
        if not isinstance(groups, list):
            out[event_name] = copy.deepcopy(groups)
            continue
        kept_groups: list[Any] = []
        for grp in groups:
            if not isinstance(grp, dict) or not isinstance(grp.get("hooks"), list):
                kept_groups.append(copy.deepcopy(grp))
                continue
            kept_hooks = [h for h in grp["hooks"] if not _is_managed_hook_item(h)]
            if len(kept_hooks) != len(grp["hooks"]):
                changed = True
            if kept_hooks:
                new_grp = copy.deepcopy(grp)
                new_grp["hooks"] = kept_hooks
                kept_groups.append(new_grp)
        if kept_groups:
            out[event_name] = kept_groups
        elif groups:
            changed = True
    return out, changed


def write_json_if_changed(path: Path, data: dict[str, Any]) -> bool:
    serialized = json.dumps(data, indent=2) + "\n"
    return write_text_if_changed(path, serialized)

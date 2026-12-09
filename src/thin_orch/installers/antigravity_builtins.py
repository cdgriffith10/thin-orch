"""Mute/unmute Antigravity builtin skills via Priority-3 config skill stubs."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from thin_orch.core.config import home_dir
from thin_orch.installers.common import write_text_if_changed

if TYPE_CHECKING:
    from collections.abc import Sequence

MANAGED_STUB_MARKER = "<!-- managed-by: thin-orch mute-builtins -->"

DEFAULT_KEEP: tuple[str, ...] = ("generative_ui",)

DEFAULT_KNOWN_BUILTINS: tuple[str, ...] = (
    "agy-customizations",
    "antigravity-guide",
    "automation",
    "conversations",
    "generative_ui",
    "mcp-app-development",
    "migrate-agent-settings",
    "migrate-workflows",
    "plugin",
    "run-workflow",
    "swarm_monitor",
    "swarm_pane",
    "ui-plugin-navigation",
)

LEGACY_OR_INTERNAL_BUILTINS: frozenset[str] = frozenset(
    {
        "conversations",
        "migrate-workflows",
        "swarm_monitor",
        "swarm_narrator",
        "swarm_pane",
        "ui-plugin-navigation",
    }
)

_FM_KV_RX = re.compile(r"^([A-Za-z0-9_-]+):\s*(.*)$")
_UNSAFE_SLUG_RX = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_ADOPTABLE_LINES = 8


@dataclass(frozen=True, slots=True)
class BuiltinSkillInfo:
    """Metadata for a single Antigravity builtin skill."""

    skill_name: str
    dir_name: str
    stub_dir_name: str
    source_path: Path | None
    already_disabled: bool
    disable_slash_command: bool
    dir_name_mismatch: bool


@dataclass(frozen=True, slots=True)
class NameMismatch:
    """Directory name vs frontmatter name mismatch for a builtin skill."""

    dir_name: str
    skill_name: str
    stub_dir_name: str
    already_disabled: bool

    def to_dict(self) -> dict[str, str | bool]:
        return {
            "dir_name": self.dir_name,
            "skill_name": self.skill_name,
            "stub_dir_name": self.stub_dir_name,
            "already_disabled": self.already_disabled,
        }


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """Result of discovering Antigravity builtin skills."""

    builtin_skills_dir: Path
    fallback_used: bool
    skills: tuple[BuiltinSkillInfo, ...]
    mismatches: tuple[NameMismatch, ...]


@dataclass(frozen=True, slots=True)
class MuteResult:
    """Summary of muting Antigravity builtin skills."""

    config_skills_dir: Path
    builtin_skills_dir: Path
    fallback_used: bool
    dry_run: bool
    keep: tuple[str, ...]
    muted: tuple[str, ...]
    unchanged: tuple[str, ...]
    adopted: tuple[str, ...]
    kept: tuple[str, ...]
    skipped_already_disabled: tuple[str, ...]
    skipped_user_skills: tuple[str, ...]
    mismatches: tuple[NameMismatch, ...]
    changed_paths: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "config_skills_dir": str(self.config_skills_dir),
            "builtin_skills_dir": str(self.builtin_skills_dir),
            "fallback_used": self.fallback_used,
            "dry_run": self.dry_run,
            "keep": list(self.keep),
            "muted": list(self.muted),
            "unchanged": list(self.unchanged),
            "adopted": list(self.adopted),
            "kept": list(self.kept),
            "skipped_already_disabled": list(self.skipped_already_disabled),
            "skipped_user_skills": list(self.skipped_user_skills),
            "mismatches": [m.to_dict() for m in self.mismatches],
            "changed_paths": list(self.changed_paths),
        }


@dataclass(frozen=True, slots=True)
class UnmuteResult:
    """Summary of unmuting thin-orch managed builtin stubs."""

    config_skills_dir: Path
    dry_run: bool
    removed: tuple[str, ...]
    skipped_unmanaged: tuple[str, ...]
    not_found: tuple[str, ...]
    removed_paths: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "config_skills_dir": str(self.config_skills_dir),
            "dry_run": self.dry_run,
            "removed": list(self.removed),
            "skipped_unmanaged": list(self.skipped_unmanaged),
            "not_found": list(self.not_found),
            "removed_paths": list(self.removed_paths),
        }


@dataclass(frozen=True, slots=True)
class BuiltinMuteStatus:
    """Current mute status across Antigravity builtin skills and config skills."""

    config_skills_dir: Path
    builtin_skills_dir: Path
    fallback_used: bool
    total_discovered: int
    muted: tuple[str, ...]
    adoptable: tuple[str, ...]
    unmuted: tuple[str, ...]
    already_disabled_in_builtin: tuple[str, ...]
    user_custom_skills: tuple[str, ...]
    mismatches: tuple[NameMismatch, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "config_skills_dir": str(self.config_skills_dir),
            "builtin_skills_dir": str(self.builtin_skills_dir),
            "fallback_used": self.fallback_used,
            "total_discovered": self.total_discovered,
            "muted": list(self.muted),
            "adoptable": list(self.adoptable),
            "unmuted": list(self.unmuted),
            "already_disabled_in_builtin": list(self.already_disabled_in_builtin),
            "user_custom_skills": list(self.user_custom_skills),
            "mismatches": [m.to_dict() for m in self.mismatches],
        }


def default_builtin_skills_dir() -> Path:
    return home_dir() / ".gemini" / "antigravity" / "builtin" / "skills"


def default_config_skills_dir() -> Path:
    return home_dir() / ".gemini" / "config" / "skills"


def safe_skill_slug(raw: str) -> str:
    """Convert a skill name into a safe single directory component."""
    cleaned = _UNSAFE_SLUG_RX.sub("-", (raw or "").strip()).strip(".-")
    if not cleaned or cleaned in {".", ".."}:
        return "unknown-skill"
    return cleaned


def _unquote(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    return s


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    normalized = text.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        return {}, normalized
    rest = normalized[4:]
    end_idx = rest.find("\n---\n")
    sep_len = 5
    if end_idx == -1:
        if rest.endswith("\n---"):
            end_idx = len(rest) - 4
            sep_len = 4
        elif rest == "---":
            return {}, ""
        else:
            return {}, normalized
    fm_block = rest[:end_idx]
    body = rest[end_idx + sep_len :]
    fields: dict[str, str] = {}
    for line in fm_block.splitlines():
        m = _FM_KV_RX.match(line)
        if m:
            fields[m.group(1).strip().lower()] = _unquote(m.group(2))
    return fields, body


def _parse_bool(val: str | None) -> bool:
    return (val or "").strip().lower() in {"true", "yes", "1"}


def is_managed_stub(content: str) -> bool:
    """Return True if SKILL.md contains the thin-orch managed stub marker."""
    return MANAGED_STUB_MARKER in content


def is_adoptable_empty_stub(content: str) -> bool:
    """Return True if SKILL.md is an existing empty mute stub safe to adopt."""
    if is_managed_stub(content):
        return False
    if len(content.splitlines()) > _MAX_ADOPTABLE_LINES:
        return False
    fields, body = _parse_frontmatter(content)
    if not fields:
        return False
    has_empty_desc = "description" in fields and fields["description"] == ""
    has_disabled = _parse_bool(fields.get("disable-model-invocation"))
    return has_empty_desc and has_disabled and not body.strip()


def render_mute_stub(skill_name: str, *, disable_slash_command: bool = False) -> str:
    """Render minimal Priority-3 SKILL.md stub to mute a builtin skill."""
    lines = [
        "---",
        f"name: {skill_name}",
        'description: ""',
        "disable-model-invocation: true",
    ]
    if disable_slash_command:
        lines.append("disable-slash-command: true")
    lines.extend(["---", "", MANAGED_STUB_MARKER, ""])
    return "\n".join(lines)


def _info_from_name(name: str) -> BuiltinSkillInfo:
    slug = safe_skill_slug(name)
    return BuiltinSkillInfo(
        skill_name=name,
        dir_name=name,
        stub_dir_name=slug,
        source_path=None,
        already_disabled=False,
        disable_slash_command=name in LEGACY_OR_INTERNAL_BUILTINS,
        dir_name_mismatch=(name != slug),
    )


def _info_from_dir(subdir: Path) -> BuiltinSkillInfo | None:
    skill_md = subdir / "SKILL.md"
    if not skill_md.is_file():
        return None
    try:
        text = skill_md.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    fields, _ = _parse_frontmatter(text)
    skill_name = fields.get("name", "").strip() or subdir.name
    slug = safe_skill_slug(skill_name)
    already_disabled = _parse_bool(fields.get("disable-model-invocation"))
    disable_slash = (
        _parse_bool(fields.get("disable-slash-command"))
        or skill_name in LEGACY_OR_INTERNAL_BUILTINS
    )
    return BuiltinSkillInfo(
        skill_name=skill_name,
        dir_name=subdir.name,
        stub_dir_name=slug,
        source_path=skill_md,
        already_disabled=already_disabled,
        disable_slash_command=disable_slash,
        dir_name_mismatch=(subdir.name != skill_name),
    )


def discover_builtins(builtin_skills_dir: Path | None = None) -> DiscoveryResult:
    """Discover Antigravity builtin skills dynamically, or fall back to known list."""
    bdir = builtin_skills_dir or default_builtin_skills_dir()
    if not bdir.is_dir():
        skills = tuple(_info_from_name(name) for name in DEFAULT_KNOWN_BUILTINS)
        return DiscoveryResult(
            builtin_skills_dir=bdir,
            fallback_used=True,
            skills=skills,
            mismatches=(),
        )

    entries = [p for p in sorted(bdir.iterdir(), key=lambda x: x.name) if p.is_dir()]
    skills_list: list[BuiltinSkillInfo] = []
    mismatches: list[NameMismatch] = []
    for subdir in entries:
        info = _info_from_dir(subdir)
        if info is None:
            continue
        skills_list.append(info)
        if info.dir_name_mismatch:
            mismatches.append(
                NameMismatch(
                    dir_name=info.dir_name,
                    skill_name=info.skill_name,
                    stub_dir_name=info.stub_dir_name,
                    already_disabled=info.already_disabled,
                )
            )
    return DiscoveryResult(
        builtin_skills_dir=bdir,
        fallback_used=False,
        skills=tuple(skills_list),
        mismatches=tuple(mismatches),
    )


def _resolve_mute_targets(
    discovered: DiscoveryResult,
    skills: Sequence[str] | None,
) -> tuple[BuiltinSkillInfo, ...]:
    if skills is None:
        seen_slugs: set[str] = set()
        out: list[BuiltinSkillInfo] = []
        for info in discovered.skills:
            if info.stub_dir_name not in seen_slugs:
                seen_slugs.add(info.stub_dir_name)
                out.append(info)
        return tuple(out)

    by_name = {info.skill_name: info for info in discovered.skills}
    by_dir = {info.dir_name: info for info in discovered.skills}
    targets: list[BuiltinSkillInfo] = []
    seen: set[str] = set()
    for raw in skills:
        name = raw.strip()
        if not name:
            continue
        info = by_name.get(name) or by_dir.get(name) or _info_from_name(name)
        if info.stub_dir_name not in seen:
            seen.add(info.stub_dir_name)
            targets.append(info)
    return tuple(targets)


def _write_or_adopt_stub(
    stub_path: Path,
    stub_text: str,
    *,
    dry_run: bool,
) -> str:
    """Return status: 'muted' | 'adopted' | 'unchanged' | 'user_skill'."""
    if not stub_path.is_file():
        if not dry_run:
            write_text_if_changed(stub_path, stub_text, create_backup=False)
        return "muted"

    try:
        existing = stub_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "user_skill"

    if is_managed_stub(existing):
        if existing == stub_text:
            return "unchanged"
        if not dry_run:
            write_text_if_changed(stub_path, stub_text, create_backup=False)
        return "muted"

    if is_adoptable_empty_stub(existing):
        if not dry_run:
            write_text_if_changed(stub_path, stub_text, create_backup=False)
        return "adopted"

    return "user_skill"


def mute_builtins(
    keep: Sequence[str] | None = None,
    skills: Sequence[str] | None = None,
    *,
    config_skills_dir: Path | None = None,
    builtin_skills_dir: Path | None = None,
    dry_run: bool = False,
) -> MuteResult:
    """Write minimal Priority-3 stubs in config_skills_dir to mute builtin skills."""
    cdir = config_skills_dir or default_config_skills_dir()
    if keep is None:
        effective_keep = DEFAULT_KEEP if skills is None else ()
    else:
        effective_keep = tuple(k.strip() for k in keep if k.strip())
    keep_set = set(effective_keep)

    discovery = discover_builtins(builtin_skills_dir)
    targets = _resolve_mute_targets(discovery, skills)

    muted: list[str] = []
    unchanged: list[str] = []
    adopted: list[str] = []
    kept: list[str] = []
    skipped_disabled: list[str] = []
    skipped_user: list[str] = []
    changed_paths: list[str] = []

    for info in targets:
        if info.already_disabled:
            skipped_disabled.append(info.skill_name)
            continue
        if info.skill_name in keep_set or info.dir_name in keep_set:
            kept.append(info.skill_name)
            continue
        stub_path = cdir / info.stub_dir_name / "SKILL.md"
        stub_text = render_mute_stub(
            info.skill_name,
            disable_slash_command=info.disable_slash_command,
        )
        outcome = _write_or_adopt_stub(stub_path, stub_text, dry_run=dry_run)
        if outcome == "muted":
            muted.append(info.skill_name)
            changed_paths.append(str(stub_path))
        elif outcome == "adopted":
            adopted.append(info.skill_name)
            changed_paths.append(str(stub_path))
        elif outcome == "unchanged":
            unchanged.append(info.skill_name)
        else:
            skipped_user.append(info.skill_name)

    return MuteResult(
        config_skills_dir=cdir,
        builtin_skills_dir=discovery.builtin_skills_dir,
        fallback_used=discovery.fallback_used,
        dry_run=dry_run,
        keep=effective_keep,
        muted=tuple(muted),
        unchanged=tuple(unchanged),
        adopted=tuple(adopted),
        kept=tuple(kept),
        skipped_already_disabled=tuple(skipped_disabled),
        skipped_user_skills=tuple(skipped_user),
        mismatches=discovery.mismatches,
        changed_paths=tuple(changed_paths),
    )


def _remove_managed_stub(subdir: Path, *, dry_run: bool) -> str:
    """Remove SKILL.md inside subdir only if managed. Returns 'removed' or 'unmanaged'."""
    skill_md = subdir / "SKILL.md"
    try:
        content = skill_md.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "unmanaged"
    if not is_managed_stub(content):
        return "unmanaged"
    if not dry_run:
        skill_md.unlink()
        if not any(subdir.iterdir()):
            subdir.rmdir()
    return "removed"


def unmute_builtins(
    skills: Sequence[str] | None = None,
    *,
    config_skills_dir: Path | None = None,
    builtin_skills_dir: Path | None = None,
    dry_run: bool = False,
) -> UnmuteResult:
    """Delete ONLY thin-orch managed builtin mute stubs from config_skills_dir."""
    cdir = config_skills_dir or default_config_skills_dir()
    if not cdir.is_dir():
        not_found = tuple(s.strip() for s in skills if s.strip()) if skills else ()
        return UnmuteResult(
            config_skills_dir=cdir,
            dry_run=dry_run,
            removed=(),
            skipped_unmanaged=(),
            not_found=not_found,
            removed_paths=(),
        )

    removed: list[str] = []
    skipped_unmanaged: list[str] = []
    not_found: list[str] = []
    removed_paths: list[str] = []

    if skills is None:
        subdirs = [p for p in sorted(cdir.iterdir(), key=lambda x: x.name) if p.is_dir()]
        for subdir in subdirs:
            skill_md = subdir / "SKILL.md"
            if not skill_md.is_file():
                continue
            outcome = _remove_managed_stub(subdir, dry_run=dry_run)
            if outcome == "removed":
                removed.append(subdir.name)
                removed_paths.append(str(skill_md))
            else:
                skipped_unmanaged.append(subdir.name)
    else:
        discovery = discover_builtins(builtin_skills_dir)
        by_name = {info.skill_name: info for info in discovery.skills}
        by_dir = {info.dir_name: info for info in discovery.skills}
        seen_slugs: set[str] = set()
        for raw in skills:
            name = raw.strip()
            if not name:
                continue
            info = by_name.get(name) or by_dir.get(name)
            slug = info.stub_dir_name if info is not None else safe_skill_slug(name)
            if slug in seen_slugs:
                continue
            seen_slugs.add(slug)
            subdir = cdir / slug
            skill_md = subdir / "SKILL.md"
            if not skill_md.is_file():
                not_found.append(name)
                continue
            outcome = _remove_managed_stub(subdir, dry_run=dry_run)
            if outcome == "removed":
                removed.append(subdir.name)
                removed_paths.append(str(skill_md))
            else:
                skipped_unmanaged.append(subdir.name)

    return UnmuteResult(
        config_skills_dir=cdir,
        dry_run=dry_run,
        removed=tuple(removed),
        skipped_unmanaged=tuple(skipped_unmanaged),
        not_found=tuple(not_found),
        removed_paths=tuple(removed_paths),
    )


def _classify_existing_stub(stub_path: Path) -> str:
    if not stub_path.is_file():
        return "unmuted"
    try:
        content = stub_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "user_custom"
    if is_managed_stub(content):
        return "muted"
    if is_adoptable_empty_stub(content):
        return "adoptable"
    return "user_custom"


def _scan_extra_config_skills(
    cdir: Path,
    known_slugs: frozenset[str],
) -> tuple[list[str], list[str]]:
    extra_muted: list[str] = []
    extra_user: list[str] = []
    if not cdir.is_dir():
        return extra_muted, extra_user
    for subdir in sorted(cdir.iterdir(), key=lambda x: x.name):
        if not subdir.is_dir() or subdir.name in known_slugs:
            continue
        status = _classify_existing_stub(subdir / "SKILL.md")
        if status == "muted":
            extra_muted.append(subdir.name)
        elif status in {"adoptable", "user_custom"}:
            extra_user.append(subdir.name)
    return extra_muted, extra_user


def builtin_mute_status(
    config_skills_dir: Path | None = None,
    builtin_skills_dir: Path | None = None,
) -> BuiltinMuteStatus:
    """Inspect current mute status for Antigravity builtin skills."""
    cdir = config_skills_dir or default_config_skills_dir()
    discovery = discover_builtins(builtin_skills_dir)

    buckets: dict[str, list[str]] = {
        "muted": [],
        "adoptable": [],
        "unmuted": [],
        "user_custom": [],
    }
    already_disabled: list[str] = []
    known_slugs: set[str] = set()
    seen_disabled: set[str] = set()

    for info in discovery.skills:
        if info.already_disabled:
            if info.skill_name not in seen_disabled:
                seen_disabled.add(info.skill_name)
                already_disabled.append(info.skill_name)
            continue
        if info.stub_dir_name in known_slugs:
            continue
        known_slugs.add(info.stub_dir_name)
        status = _classify_existing_stub(cdir / info.stub_dir_name / "SKILL.md")
        buckets[status].append(info.skill_name)

    extra_muted, extra_user = _scan_extra_config_skills(cdir, frozenset(known_slugs))
    buckets["muted"].extend(extra_muted)
    buckets["user_custom"].extend(extra_user)

    return BuiltinMuteStatus(
        config_skills_dir=cdir,
        builtin_skills_dir=discovery.builtin_skills_dir,
        fallback_used=discovery.fallback_used,
        total_discovered=len(discovery.skills),
        muted=tuple(buckets["muted"]),
        adoptable=tuple(buckets["adoptable"]),
        unmuted=tuple(buckets["unmuted"]),
        already_disabled_in_builtin=tuple(already_disabled),
        user_custom_skills=tuple(buckets["user_custom"]),
        mismatches=discovery.mismatches,
    )

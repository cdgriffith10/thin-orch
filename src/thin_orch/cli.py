"""Command-line interface for thin-orch."""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from thin_orch import __version__
from thin_orch.adapters import get_adapter
from thin_orch.audit.parsers import load_sessions
from thin_orch.audit.replay import run_audit
from thin_orch.audit.report import format_json, format_markdown
from thin_orch.core.config import (
    DEFAULT_CONFIG,
    config_path,
    data_dir,
    load_config,
    resolve_delegation_profile,
    save_default_config,
    save_tuned_config,
)
from thin_orch.core.grill import (
    check_prompt as grill_check_prompt,
    get_status as grill_get_status,
    reset_state as grill_reset_state,
)
from thin_orch.core.state import state_dir
from thin_orch.core.telemetry import telemetry_path
from thin_orch.installers import get_installers
from thin_orch.installers.antigravity_builtins import (
    DEFAULT_KEEP,
    builtin_mute_status,
    mute_builtins,
    unmute_builtins,
)

RUNTIME_CHOICES = ["antigravity", "claude_code", "claude", "codex", "all"]
SINGLE_RUNTIME_CHOICES = ["antigravity", "claude_code", "claude", "codex"]
AUDIT_SOURCE_CHOICES = ["auto", "telemetry", "claude", "claude_code", "antigravity", "codex"]
_SINCE_RX = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([dhms]?)\s*$", re.IGNORECASE)
_UNIT_SECONDS = {"": 86400.0, "d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0}


def _parse_since(raw: str | None) -> float | None:
    if not raw:
        return None
    m = _SINCE_RX.match(raw)
    if not m:
        raise argparse.ArgumentTypeError(f"Invalid --since duration: {raw!r} (expected e.g. 14d, 24h, 30m)")
    return float(m.group(1)) * _UNIT_SECONDS[m.group(2).lower()]


def _apply_install_mode(mode: str | None, *, dry_run: bool) -> None:
    if not mode or dry_run:
        return
    cpath = save_default_config(overwrite=False)
    try:
        raw = json.loads(cpath.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raw = dict(DEFAULT_CONFIG)
    except Exception:
        raw = dict(DEFAULT_CONFIG)
    if raw.get("mode") != mode:
        raw["mode"] = mode
        cpath.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")


def _cmd_install(args: argparse.Namespace) -> int:
    if not args.dry_run:
        save_default_config(overwrite=False)
        _apply_install_mode(args.mode, dry_run=args.dry_run)
    installers = get_installers(args.runtime)
    results = [inst.install(dry_run=args.dry_run, force=args.force) for inst in installers]
    mute_res = None
    if getattr(args, "mute_builtins", False) and any(
        inst.runtime == "antigravity" for inst in installers
    ):
        mute_res = mute_builtins(dry_run=args.dry_run)

    if args.json:
        payload: dict[str, Any] = {"results": results}
        if mute_res is not None:
            payload["muted_builtins"] = mute_res.to_dict()
        print(json.dumps(payload, indent=2))
    else:
        for res in results:
            changed = res.get("changed") or []
            label = "would change" if args.dry_run else "updated"
            print(f"[{res['runtime']}] installed ({len(changed)} {label})")
            for p in changed:
                print(f"  - {p}")
        if mute_res is not None:
            _print_mute_result(mute_res)
    return 0


def _cmd_uninstall(args: argparse.Namespace) -> int:
    results = []
    for inst in get_installers(args.runtime):
        results.append(inst.uninstall(dry_run=args.dry_run))
    if args.json:
        print(json.dumps({"results": results}, indent=2))
    else:
        for res in results:
            removed = res.get("removed") or []
            label = "would remove" if args.dry_run else "removed"
            print(f"[{res['runtime']}] uninstalled ({len(removed)} {label})")
            for p in removed:
                print(f"  - {p}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config()
    ddir = data_dir()
    writable = False
    try:
        ddir.mkdir(parents=True, exist_ok=True)
        probe = ddir / ".doctor-probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        writable = True
    except Exception:
        writable = False

    targets = args.runtime or ["all"]
    runtimes = [inst.status() for inst in get_installers(targets)]
    report: dict[str, Any] = {
        "version": __version__,
        "python": sys.version.split()[0],
        "python_ok": sys.version_info >= (3, 10),
        "config_path": str(config_path()),
        "config_exists": config_path().is_file(),
        "data_dir": str(ddir),
        "data_dir_writable": writable,
        "telemetry_path": str(telemetry_path()),
        "mode": cfg.mode,
        "delegation_level": cfg.delegation_level,
        "max_inline_calls": cfg.max_inline_calls,
        "max_inline_tokens": cfg.max_inline_tokens,
        "auto_dispatch": cfg.auto_dispatch,
        "auto_dispatch_threshold": cfg.auto_dispatch_threshold,
        "jev_mode": cfg.jev_mode,
        "model_routing_disabled_runtimes": list(cfg.model_routing_disabled_runtimes),
        "chars_per_token": cfg.chars_per_token,
        "image_flat_tokens": cfg.image_flat_tokens,
        "runtimes": runtimes,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        disabled_str = ", ".join(cfg.model_routing_disabled_runtimes) or "none"
        print(f"thin-orch v{__version__} (Python {report['python']})")
        print(
            f"  mode: {cfg.mode} | delegation_level={cfg.delegation_level:g} | "
            f"k <= {cfg.max_inline_calls} | S <= {cfg.max_inline_tokens} tok"
        )
        print(
            f"  auto_dispatch={cfg.auto_dispatch} | auto_dispatch_threshold={cfg.auto_dispatch_threshold:g} | "
            f"jev_mode={cfg.jev_mode}"
        )
        print(f"  model_routing_disabled_runtimes: {disabled_str}")
        print(f"  estimator: {cfg.chars_per_token} chars/tok | image={cfg.image_flat_tokens} tok")
        print(f"  config: {report['config_path']} (exists={report['config_exists']})")
        print(f"  data_dir: {report['data_dir']} (writable={writable})")
        for rt in runtimes:
            extra = ""
            if "codex_hooks" in rt:
                ch = rt["codex_hooks"]
                ch_label = "enabled" if ch is True else ("missing_config" if ch is None else "disabled")
                extra = f" | codex_hooks={ch_label}"
            print(f"  runtime[{rt['runtime']}]: installed={rt['installed']}{extra} ({rt['path']})")
    runtime_ok = True if not args.runtime else all(bool(rt.get("installed")) for rt in runtimes)
    return 0 if (report["python_ok"] and writable and runtime_ok) else 1


def _cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config()
    tpath = telemetry_path()
    events = 0
    if tpath.is_file():
        try:
            with open(tpath, "r", encoding="utf-8", errors="replace") as fh:
                events = sum(1 for line in fh if line.strip())
        except Exception:
            events = 0
    targets = getattr(args, "runtime", None) or ["all"]
    seen_runtimes: set[str] = set()
    unique_installers = []
    for inst in get_installers(targets):
        if inst.runtime not in seen_runtimes:
            seen_runtimes.add(inst.runtime)
            unique_installers.append(inst)
    runtimes = [inst.status() for inst in unique_installers]
    payload = {
        "mode": cfg.mode,
        "delegation_level": cfg.delegation_level,
        "max_inline_calls": cfg.max_inline_calls,
        "max_inline_tokens": cfg.max_inline_tokens,
        "auto_dispatch": cfg.auto_dispatch,
        "auto_dispatch_threshold": cfg.auto_dispatch_threshold,
        "jev_mode": cfg.jev_mode,
        "model_routing_disabled_runtimes": list(cfg.model_routing_disabled_runtimes),
        "telemetry_events": events,
        "telemetry_path": str(tpath),
        "runtimes": runtimes,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        disabled_str = ", ".join(cfg.model_routing_disabled_runtimes) or "none"
        print(
            f"mode={cfg.mode} delegation_level={cfg.delegation_level:g} "
            f"k<={cfg.max_inline_calls} S<={cfg.max_inline_tokens} "
            f"auto_dispatch_threshold={cfg.auto_dispatch_threshold:g} "
            f"jev_mode={cfg.jev_mode} events={events}"
        )
        print(f"  model_routing_disabled_runtimes={disabled_str}")
        for rt in runtimes:
            extra = ""
            if "codex_hooks" in rt:
                ch = rt["codex_hooks"]
                ch_label = "enabled" if ch is True else ("missing_config" if ch is None else "disabled")
                extra = f" (codex_hooks={ch_label})"
            print(f"  {rt['runtime']}: {'installed' if rt['installed'] else 'not installed'}{extra}")
    return 0


_POLARITY_NOTE = "0.0 = fewer agents / stay inline -> 1.0 = maximum delegation (default 0.5)"


def _cmd_tune(args: argparse.Namespace) -> int:
    cfg = load_config()
    saved = False
    cpath = config_path()
    if args.level is not None and not args.show:
        val = float(args.level)
        if not (math.isfinite(val) and 0.0 <= val <= 1.0):
            print(
                f"thin-orch tune: level must be between 0.0 and 1.0, got {args.level!r}",
                file=sys.stderr,
            )
            return 2
        cpath, profile = save_tuned_config(val)
        cfg = load_config(cpath)
        saved = True
    else:
        if args.level is not None:
            val = float(args.level)
            if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                print(
                    f"thin-orch tune: level must be between 0.0 and 1.0, got {args.level!r}",
                    file=sys.stderr,
                )
                return 2
            profile = resolve_delegation_profile(val, chars_per_token=cfg.chars_per_token)
        else:
            profile = resolve_delegation_profile(
                cfg.delegation_level, chars_per_token=cfg.chars_per_token
            )

    payload = {
        "saved": saved,
        "config_path": str(cpath),
        "delegation_level": profile.delegation_level,
        "k": profile.max_inline_calls,
        "S": profile.max_inline_tokens,
        "max_inline_calls": profile.max_inline_calls,
        "max_inline_tokens": profile.max_inline_tokens,
        "read_preflight_max_tokens": profile.read_preflight_max_tokens,
        "auto_dispatch_threshold": profile.auto_dispatch_threshold,
        "directive_strength": profile.directive_strength,
        "inline_max_output_chars": profile.inline_max_output_chars,
        "polarity": _POLARITY_NOTE,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        prefix = "saved" if saved else "current"
        print(f"thin-orch tune ({prefix}): delegation_level={profile.delegation_level:g}")
        print(
            f"  k={profile.max_inline_calls} | S={profile.max_inline_tokens} tok | "
            f"auto_dispatch_threshold={profile.auto_dispatch_threshold:g} | "
            f"directive_strength={profile.directive_strength}"
        )
        print(
            f"  read_preflight_max_tokens={profile.read_preflight_max_tokens} | "
            f"inline_max_output_chars={profile.inline_max_output_chars}"
        )
        print(f"  polarity: {_POLARITY_NOTE}")
        if saved:
            print(f"  config: {cpath}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_config()
    paths = [Path(p).expanduser() for p in (args.path or [])] or None
    source = args.runtime or args.source or "auto"
    since_seconds = _parse_since(args.since)
    sessions = load_sessions(source=source, paths=paths, since_seconds=since_seconds)
    max_calls = args.max_calls if args.max_calls is not None else cfg.max_inline_calls
    max_tokens = args.max_tokens if args.max_tokens is not None else cfg.max_inline_tokens
    summary = run_audit(sessions, max_inline_calls=max_calls, max_inline_tokens=max_tokens)
    if args.json:
        sys.stdout.write(format_json(summary))
    else:
        sys.stdout.write(format_markdown(summary))
    return 0


def _resolve_grill_session(session_arg: str | None) -> str:
    if session_arg and session_arg.strip():
        return session_arg.strip()
    for env_key in ("CLAUDE_CODE_SESSION_ID", "CODEX_THREAD_ID", "THIN_ORCH_SESSION_ID"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    sdir = state_dir()
    candidates = [p for p in sdir.glob("*.json") if p.is_file() and not p.name.endswith(".tmp")]
    if candidates:
        latest = max(candidates, key=lambda p: p.stat().st_mtime)
        return latest.stem
    return "default"


def _cmd_grill_status(args: argparse.Namespace) -> int:
    sid = _resolve_grill_session(args.session)
    st = grill_get_status(sid)
    if args.json:
        print(json.dumps(st, indent=2))
    else:
        roles = ", ".join(st.get("completed_roles") or []) or "none"
        req = ", ".join(st.get("required_roles") or []) or "none"
        print(
            f"grill status (session={sid}): active={st.get('active')} "
            f"round={st.get('round')} asked_user={st.get('asked_user')} "
            f"completed=[{roles}] required=[{req}]"
        )
        if st.get("topic"):
            print(f"  topic: {st['topic']}")
    return 0


def _cmd_grill_reset(args: argparse.Namespace) -> int:
    sid = _resolve_grill_session(args.session)
    out = grill_reset_state(sid)
    if getattr(args, "json", False):
        print(json.dumps(out, indent=2))
    else:
        print(f"grill reset: session={sid} active={out.get('active')} round={out.get('round')}")
    return 0


def _cmd_grill_check(args: argparse.Namespace) -> int:
    cfg = load_config()
    use_jev = not getattr(args, "offline", False) and cfg.jev_mode != "off"
    res = grill_check_prompt(args.prompt, cfg=cfg, use_jev=use_jev)
    if args.json:
        print(json.dumps(dataclasses.asdict(res), indent=2))
    else:
        print(f"is_grill={res.is_grill} tier={res.tier} source={res.source} reason={res.reason}")
    return 0


def _cmd_hook(args: argparse.Namespace) -> int:
    adapter = get_adapter(args.runtime)
    return adapter.run_stdio()


def _split_csv_items(raw_items: list[str] | None) -> list[str] | None:
    if raw_items is None:
        return None
    out: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned:
                out.append(cleaned)
    return out


def _print_mute_result(res: Any) -> None:
    prefix = "dry-run " if res.dry_run else ""
    muted_cnt = len(res.muted) + len(res.adopted) + len(res.unchanged)
    print(
        f"[antigravity] {prefix}mute-builtins: {muted_cnt} muted "
        f"(new={len(res.muted)}, adopted={len(res.adopted)}, unchanged={len(res.unchanged)}, "
        f"kept={len(res.kept)}, already_disabled={len(res.skipped_already_disabled)}, "
        f"user_skipped={len(res.skipped_user_skills)})"
    )
    if res.muted:
        print(f"  muted: {', '.join(res.muted)}")
    if res.adopted:
        print(f"  adopted: {', '.join(res.adopted)}")
    if res.kept:
        print(f"  kept: {', '.join(res.kept)}")
    if res.skipped_already_disabled:
        print(f"  already_disabled: {', '.join(res.skipped_already_disabled)}")
    if res.skipped_user_skills:
        print(f"  skipped_user_skills: {', '.join(res.skipped_user_skills)}")
    if res.mismatches:
        pairs = [f"{m.dir_name}->{m.skill_name}" for m in res.mismatches]
        print(f"  dir_name_mismatches: {', '.join(pairs)}")


def _cmd_mute_builtins(args: argparse.Namespace) -> int:
    skills = _split_csv_items(args.skills)
    if args.status:
        st = builtin_mute_status()
        if args.json:
            print(json.dumps(st.to_dict(), indent=2))
        else:
            src = "fallback_known_list" if st.fallback_used else str(st.builtin_skills_dir)
            print(f"[antigravity] builtin-mute status (source={src}, discovered={st.total_discovered})")
            print(f"  config_skills_dir: {st.config_skills_dir}")
            print(f"  muted ({len(st.muted)}): {', '.join(st.muted) or 'none'}")
            if st.adoptable:
                print(f"  adoptable ({len(st.adoptable)}): {', '.join(st.adoptable)}")
            print(f"  unmuted ({len(st.unmuted)}): {', '.join(st.unmuted) or 'none'}")
            if st.already_disabled_in_builtin:
                print(
                    f"  already_disabled ({len(st.already_disabled_in_builtin)}): "
                    f"{', '.join(st.already_disabled_in_builtin)}"
                )
            if st.user_custom_skills:
                print(f"  user_custom_skills ({len(st.user_custom_skills)}): {', '.join(st.user_custom_skills)}")
            if st.mismatches:
                pairs = [f"{m.dir_name}->{m.skill_name}" for m in st.mismatches]
                print(f"  dir_name_mismatches: {', '.join(pairs)}")
        return 0

    if args.unmute:
        ures = unmute_builtins(skills=skills, dry_run=args.dry_run)
        if args.json:
            print(json.dumps(ures.to_dict(), indent=2))
        else:
            prefix = "would remove" if ures.dry_run else "removed"
            print(
                f"[antigravity] unmute-builtins: {len(ures.removed)} {prefix}, "
                f"{len(ures.skipped_unmanaged)} unmanaged skipped, "
                f"{len(ures.not_found)} not found"
            )
            if ures.removed:
                print(f"  {prefix}: {', '.join(ures.removed)}")
            if ures.skipped_unmanaged:
                print(f"  skipped_unmanaged: {', '.join(ures.skipped_unmanaged)}")
        return 0

    keep_raw = _split_csv_items(args.keep)
    if keep_raw is not None and keep_raw == ["none"]:
        keep_raw = []
    mres = mute_builtins(keep=keep_raw, skills=skills, dry_run=args.dry_run)
    if args.json:
        print(json.dumps(mres.to_dict(), indent=2))
    else:
        _print_mute_result(mres)
    return 0


def _cmd_wrap(args: argparse.Namespace) -> int:
    cmd = list(args.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("thin-orch wrap: missing command after --", file=sys.stderr)
        return 2
    env = os.environ.copy()
    env["THIN_ORCH_ACTIVE"] = "1"
    env["THIN_ORCH_RUNTIME"] = args.runtime
    proc = subprocess.run(cmd, env=env, check=False)
    return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thin-orch",
        description="Bounded inline orchestration, 3-tier routing, output spilling, and 3-engine audit.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inst = sub.add_parser("install", help="Install hooks, rules, and tier agent templates.")
    p_inst.add_argument(
        "--runtime",
        action="append",
        choices=RUNTIME_CHOICES,
        help="Target runtime(s) (defaults to all).",
    )
    p_inst.add_argument(
        "--mode",
        choices=["enforce", "warn", "audit"],
        default=None,
        help="Set policy mode in config.json (enforce, warn, or audit).",
    )
    p_inst.add_argument(
        "--with-starter-agents",
        action="store_true",
        help="Install starter tier agent templates (enabled by default when missing).",
    )
    p_inst.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompts.",
    )
    p_inst.add_argument("--dry-run", action="store_true", help="Preview changes without writing.")
    p_inst.add_argument("--force", action="store_true", help="Overwrite existing agent templates.")
    p_inst.add_argument(
        "--mute-builtins",
        action="store_true",
        help="Mute noisy Antigravity builtin skills in ~/.gemini/config/skills/ (when targeting antigravity).",
    )
    p_inst.add_argument("--json", action="store_true", help="Output JSON.")
    p_inst.set_defaults(func=_cmd_install)

    p_un = sub.add_parser("uninstall", help="Remove thin-orch hooks, sentinel blocks, and managed templates.")
    p_un.add_argument(
        "--runtime",
        action="append",
        choices=RUNTIME_CHOICES,
        help="Target runtime(s) (defaults to all).",
    )
    p_un.add_argument("--dry-run", action="store_true", help="Preview removals without writing.")
    p_un.add_argument("--json", action="store_true", help="Output JSON.")
    p_un.set_defaults(func=_cmd_uninstall)

    p_doc = sub.add_parser("doctor", help="Verify environment, config, data directory, and runtime hooks.")
    p_doc.add_argument(
        "--runtime",
        action="append",
        choices=RUNTIME_CHOICES,
        help="Check specific runtime(s) (defaults to all).",
    )
    p_doc.add_argument("--json", action="store_true", help="Output JSON.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_st = sub.add_parser("status", help="Show active policy thresholds and runtime installation status.")
    p_st.add_argument(
        "--runtime",
        action="append",
        choices=RUNTIME_CHOICES,
        help="Target runtime(s) (defaults to all).",
    )
    p_st.add_argument("--json", action="store_true", help="Output JSON.")
    p_st.set_defaults(func=_cmd_status)

    p_tune = sub.add_parser(
        "tune",
        help="Tune delegation level in [0.0, 1.0] (0.0=inline -> 1.0=max delegation).",
    )
    p_tune.add_argument(
        "level",
        nargs="?",
        type=float,
        default=None,
        help="Delegation level in [0.0, 1.0] (0.0 = fewer agents / stay inline, 1.0 = maximum delegation).",
    )
    p_tune.add_argument("--show", action="store_true", help="Show resolved profile without saving.")
    p_tune.add_argument("--json", action="store_true", help="Output JSON.")
    p_tune.set_defaults(func=_cmd_tune)

    p_aud = sub.add_parser("audit", help="Run offline 3-engine counterfactual replay over session logs.")
    p_aud.add_argument(
        "--source",
        default=None,
        choices=AUDIT_SOURCE_CHOICES,
        help="Log source to parse (defaults to auto).",
    )
    p_aud.add_argument(
        "--runtime",
        default=None,
        choices=AUDIT_SOURCE_CHOICES,
        help="Alias for --source.",
    )
    p_aud.add_argument(
        "--since",
        default=None,
        help="Only include log files modified within duration (e.g. 14d, 24h).",
    )
    p_aud.add_argument("--path", action="append", help="Explicit log file or directory path(s).")
    p_aud.add_argument("--max-calls", type=int, default=None, help="Counterfactual max inline calls.")
    p_aud.add_argument("--max-tokens", type=int, default=None, help="Counterfactual max inline tokens.")
    fmt_grp = p_aud.add_mutually_exclusive_group()
    fmt_grp.add_argument("--json", action="store_true", help="Emit JSON report.")
    fmt_grp.add_argument("--markdown", action="store_true", help="Emit Markdown report (default).")
    p_aud.set_defaults(func=_cmd_audit)

    p_gr = sub.add_parser("grill", help="Inspect, reset, or test grill-panel protocol state.")
    gr_sub = p_gr.add_subparsers(dest="grill_command", required=True)

    p_gr_st = gr_sub.add_parser("status", help="Show grill state for a session.")
    p_gr_st.add_argument("--session", default=None, help="Session ID (defaults to active/latest session).")
    p_gr_st.add_argument("--json", action="store_true", help="Output JSON.")
    p_gr_st.set_defaults(func=_cmd_grill_status)

    p_gr_rs = gr_sub.add_parser("reset", help="Reset grill state for a session.")
    p_gr_rs.add_argument("--session", default=None, help="Session ID (defaults to active/latest session).")
    p_gr_rs.add_argument("--json", action="store_true", help="Output JSON.")
    p_gr_rs.set_defaults(func=_cmd_grill_reset)

    p_gr_ck = gr_sub.add_parser("check", help="Check whether a prompt triggers grill mode.")
    p_gr_ck.add_argument("prompt", help="Prompt text to classify.")
    p_gr_ck.add_argument(
        "--offline",
        action="store_true",
        help="Run offline classifier only (skip Jev even when configured).",
    )
    p_gr_ck.add_argument("--json", action="store_true", help="Output JSON.")
    p_gr_ck.set_defaults(func=_cmd_grill_check)

    p_hk = sub.add_parser("hook", help="Execute stdin/stdout runtime hook handler (fail-open).")
    p_hk.add_argument(
        "--runtime",
        required=True,
        choices=SINGLE_RUNTIME_CHOICES,
        help="Runtime hook payload format.",
    )
    p_hk.set_defaults(func=_cmd_hook)

    p_wr = sub.add_parser("wrap", help="Run an agent CLI command with THIN_ORCH_ACTIVE=1.")
    p_wr.add_argument(
        "--runtime",
        default="claude_code",
        choices=SINGLE_RUNTIME_CHOICES,
        help="Runtime name.",
    )
    p_wr.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute after --.")
    p_wr.set_defaults(func=_cmd_wrap)

    p_mb = sub.add_parser(
        "mute-builtins",
        help="Mute/unmute Antigravity builtin skills via Priority-3 stubs in ~/.gemini/config/skills/.",
    )
    p_mb.add_argument(
        "--keep",
        action="extend",
        nargs="+",
        default=None,
        help=(
            f"Builtin skill(s) to keep active (repeatable or comma-separated; "
            f"default {', '.join(DEFAULT_KEEP)} when --skills is omitted; pass 'none' to mute all)."
        ),
    )
    p_mb.add_argument(
        "--skills",
        action="extend",
        nargs="+",
        default=None,
        help="Explicit builtin skill name(s) to mute/unmute (repeatable or comma-separated).",
    )
    p_mb.add_argument("--unmute", action="store_true", help="Remove only thin-orch managed mute stubs.")
    p_mb.add_argument("--status", action="store_true", help="Show current builtin mute status.")
    p_mb.add_argument("--dry-run", action="store_true", help="Preview changes without writing or deleting.")
    p_mb.add_argument("--json", action="store_true", help="Output JSON.")
    p_mb.set_defaults(func=_cmd_mute_builtins)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

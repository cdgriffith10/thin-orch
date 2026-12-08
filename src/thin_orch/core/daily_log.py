"""Portable, opt-in detached Haiku transcript-to-Daily-Log worker for Stop hooks."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from thin_orch.core.config import ThinOrchConfig, data_dir, load_config
from thin_orch.core.state import _lock_file, _unlock_file, read_state, safe_id, state_dir, update_state
from thin_orch.core.telemetry import SECRET_PATTERNS

CHILD_ENV_FLAG = "THIN_ORCH_DAILY_LOG_CHILD"
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
EDIT_TOOL_NAMES = frozenset({"write_file", "edit_file", "write", "edit", "multiedit", "apply_patch"})
MAX_DELTA_CHARS = 14000
MAX_READ_BYTES = 2 * 1024 * 1024

_RUNTIME_AGENT_LABELS: dict[str, str] = {
    "codex": "Codex",
    "claude_code": "Claude",
    "claude": "Claude",
    "antigravity": "Antigravity",
}


@dataclass(frozen=True)
class DailyLogSummary:
    """Concise structured summary extracted from a transcript delta."""

    title: str
    did: str
    asked: str
    done: tuple[str, ...]
    open_items: tuple[str, ...]
    changed_files: tuple[str, ...]
    source: str = "deterministic"


def _scrub_secrets(text: str) -> str:
    out = text or ""
    for rx in SECRET_PATTERNS:
        out = rx.sub("[REDACTED]", out)
    return out


def _log_error(message: str) -> None:
    try:
        log_path = data_dir() / "daily_log.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"[{ts}] {message}\n")
    except Exception:
        pass


def _resolve_transcript_path(transcript_path: str | None, payload: dict[str, Any] | None) -> str:
    tp = str(transcript_path or "").strip()
    if not tp and isinstance(payload, dict):
        tp = str(payload.get("transcript_path") or payload.get("transcriptPath") or "").strip()
    return tp


def maybe_spawn_daily_log_worker(
    session_id: str,
    transcript_path: str | None,
    *,
    is_subagent: bool,
    runtime: str,
    cfg: ThinOrchConfig | None = None,
    payload: dict[str, Any] | None = None,
) -> bool:
    """Spawn a detached daily-log worker on Stop when enabled, main-agent, and runtime-allowed."""
    if is_subagent:
        return False
    if os.environ.get(CHILD_ENV_FLAG) == "1":
        return False

    config = cfg or load_config()
    if not config.daily_log_enabled:
        return False

    norm_rt = (runtime or "").strip().lower()
    if config.daily_log_enabled_runtimes and norm_rt not in config.daily_log_enabled_runtimes:
        return False

    if not str(config.daily_log_append_command or "").strip():
        return False

    tp = _resolve_transcript_path(transcript_path, payload)
    if not tp or not os.path.isfile(tp):
        return False

    try:
        src_root = str(Path(__file__).resolve().parents[2])
        env = os.environ.copy()
        env[CHILD_ENV_FLAG] = "1"
        prev_pp = env.get("PYTHONPATH", "").strip()
        env["PYTHONPATH"] = f"{src_root}{os.pathsep}{prev_pp}" if prev_pp else src_root
        cmd = [
            sys.executable,
            "-m",
            "thin_orch.core.daily_log",
            "--session-id",
            session_id,
            "--runtime",
            norm_rt or "codex",
            "--transcript-path",
            tp,
        ]
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
            env=env,
        )
        return True
    except Exception as exc:
        _log_error(f"spawn failed for session={session_id}: {exc}")
        return False


def _extract_text_content(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                itype = str(item.get("type") or "").lower()
                if itype in ("text", "input_text", "output_text", ""):
                    txt = item.get("text") or item.get("content") or ""
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
        return "\n".join(parts).strip()
    if isinstance(val, dict):
        return str(val.get("text") or val.get("content") or "").strip()
    return ""


def _collect_changed_file(tool_name: str, args_obj: Any, out: list[str]) -> None:
    if tool_name.strip().lower() not in EDIT_TOOL_NAMES:
        return
    if isinstance(args_obj, str):
        try:
            args_obj = json.loads(args_obj)
        except Exception:
            return
    if not isinstance(args_obj, dict):
        return
    for key in ("file_path", "path", "Path", "target_file"):
        val = args_obj.get(key)
        if isinstance(val, str) and val.strip() and val.strip() not in out:
            out.append(val.strip())
            return


def _extract_delta_turns(lines: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Parse newly appended JSONL lines across Codex, Claude Code, and Antigravity transcripts."""
    asked: list[str] = []
    replies: list[str] = []
    changed: list[str] = []

    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except Exception:
            continue
        if not isinstance(row, dict):
            continue

        rtype = str(row.get("type") or "").lower()
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}

        # 1. Codex rollout JSONL format
        if rtype == "event_msg" and payload:
            ptype = str(payload.get("type") or "").lower()
            if ptype == "user_message":
                txt = str(payload.get("message") or payload.get("text") or "").strip()
                if txt:
                    asked.append(_scrub_secrets(txt))
            elif ptype == "agent_message":
                txt = str(payload.get("message") or payload.get("text") or "").strip()
                if txt:
                    replies.append(_scrub_secrets(txt))
            continue

        if rtype == "response_item" and payload:
            ptype = str(payload.get("type") or "").lower()
            if ptype == "message":
                role = str(payload.get("role") or "").lower()
                txt = _extract_text_content(payload.get("content"))
                if txt:
                    if role == "user":
                        asked.append(_scrub_secrets(txt))
                    elif role == "assistant":
                        replies.append(_scrub_secrets(txt))
            elif ptype in ("function_call", "custom_tool_call"):
                tname = str(payload.get("name") or "")
                _collect_changed_file(tname, payload.get("arguments") or payload.get("input"), changed)
            continue

        # 2. Claude Code JSONL format
        msg = row.get("message") if isinstance(row.get("message"), dict) else None
        if msg is not None:
            role = str(msg.get("role") or rtype).lower()
            content = msg.get("content")
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and str(blk.get("type") or "").lower() == "tool_use":
                        _collect_changed_file(str(blk.get("name") or ""), blk.get("input"), changed)
            txt = _extract_text_content(content)
            if txt:
                if role == "user":
                    asked.append(_scrub_secrets(txt))
                elif role == "assistant":
                    replies.append(_scrub_secrets(txt))
            continue

        # 3. Antigravity & generic JSONL formats
        src = str(row.get("source") or "").upper()
        role = str(row.get("role") or "").lower()
        if src == "USER_EXPLICIT" or rtype == "user_input" or role == "user":
            txt = _extract_text_content(row.get("content") or row.get("text") or row.get("message"))
            if txt:
                asked.append(_scrub_secrets(txt))
        elif role in ("assistant", "model", "agent") or rtype in ("assistant", "model_response"):
            txt = _extract_text_content(row.get("content") or row.get("text") or row.get("message"))
            if txt:
                replies.append(_scrub_secrets(txt))

    return asked, replies, changed


def _load_anthropic_key(cfg: ThinOrchConfig) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    secrets_path = cfg.jev_secrets_path()
    if secrets_path is not None and secrets_path.is_file():
        try:
            for line in secrets_path.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.match(r"\s*(?:export\s+)?ANTHROPIC_API_KEY\s*=\s*(.*?)\s*$", line)
                if m:
                    return m.group(1).strip("'\"")
        except OSError:
            pass
    return ""


def _one_line(text: str, limit: int) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(1, limit - 3)].rstrip() + "..."


def _single_sentence_did(text: str, limit: int = 140) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return ""
    first = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0].strip()
    if len(first) <= limit:
        return first
    clipped = first[: max(1, limit - 4)].rstrip(" .,:;")
    return f"{clipped}."


def _deterministic_summary(
    asked: list[str],
    replies: list[str],
    changed: list[str],
    *,
    runtime: str,
) -> DailyLogSummary:
    asked_str = _one_line(asked[-1] if asked else "", 240)
    title_src = asked[0] if asked else (replies[0] if replies else f"{runtime} session")
    title = _one_line(title_src, 60) or f"{runtime} session"
    last_reply = replies[-1] if replies else ""
    done_items: list[str] = []
    if last_reply:
        done_items.append(_one_line(last_reply, 140))
    elif changed:
        done_items.append(f"Updated {', '.join(Path(p).name for p in changed[:4])}")
    did = _single_sentence_did(done_items[0] if done_items else f"Completed {runtime} turn", 140)
    return DailyLogSummary(
        title=title,
        did=did,
        asked=asked_str,
        done=tuple(done_items[:3]),
        open_items=(),
        changed_files=tuple(changed[:10]),
        source="deterministic",
    )


def _call_anthropic_haiku(
    asked: list[str],
    replies: list[str],
    changed: list[str],
    *,
    runtime: str,
    cfg: ThinOrchConfig,
) -> DailyLogSummary | None:
    api_key = _load_anthropic_key(cfg)
    if not api_key:
        return None

    context_parts: list[str] = []
    if asked:
        context_parts.append("USER PROMPTS:\n" + "\n---\n".join(asked[-4:]))
    if changed:
        context_parts.append("CHANGED FILES:\n" + "\n".join(changed[:15]))
    if replies:
        context_parts.append("ASSISTANT REPLIES:\n" + "\n---\n".join(replies[-4:]))
    transcript_snippet = "\n\n".join(context_parts)[:MAX_DELTA_CHARS]
    if not transcript_snippet.strip():
        return None

    system_prompt = (
        "Summarize this coding/research session turn delta into strict JSON with keys: "
        '"title" (3-7 words, no punctuation clutter), '
        '"did" (exactly 1 past-tense sentence, <=140 chars, what was accomplished), '
        '"done" (array of 0-3 short bullet strings <=140 chars each), '
        '"open" (array of 0-2 short open/next-step bullet strings <=140 chars each). '
        "Return JSON only."
    )
    body = {
        "model": cfg.daily_log_model or "claude-haiku-5-5",
        "max_tokens": 350,
        "system": system_prompt,
        "messages": [{"role": "user", "content": transcript_snippet}],
    }
    req = urllib.request.Request(
        ANTHROPIC_MESSAGES_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            "user-agent": "thin-orch-daily-log/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            if int(resp.status) != 200:
                return None
            raw = resp.read().decode("utf-8", "replace")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return None

    try:
        parsed = json.loads(raw)
        blocks = parsed.get("content") or []
        text = "\n".join(
            str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
        ).strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
        data = json.loads(text)
        if not isinstance(data, dict):
            return None
        title = _one_line(str(data.get("title") or ""), 60) or _one_line(asked[0] if asked else f"{runtime} session", 60)
        did = _single_sentence_did(str(data.get("did") or ""), 140)
        done = tuple(_one_line(str(x), 140) for x in (data.get("done") or []) if str(x).strip())[:3]
        open_items = tuple(_one_line(str(x), 140) for x in (data.get("open") or []) if str(x).strip())[:2]
        asked_str = _one_line(asked[-1] if asked else "", 240)
        return DailyLogSummary(
            title=title,
            did=did,
            asked=asked_str,
            done=done,
            open_items=open_items,
            changed_files=tuple(changed[:10]),
            source="haiku",
        )
    except Exception:
        return None


def _build_append_invocation(
    summary: DailyLogSummary,
    *,
    session_id: str,
    runtime: str,
    cfg: ThinOrchConfig,
) -> tuple[list[str], str, dict[str, Any]]:
    cmd = shlex.split(cfg.daily_log_append_command)
    agent_label = _RUNTIME_AGENT_LABELS.get(runtime.lower(), runtime.title() or "Agent")
    if cfg.daily_log_vault_name.strip():
        cmd.extend(["--vault", cfg.daily_log_vault_name.strip()])
    cmd.extend(["--agent", agent_label, "--session", session_id])
    if summary.title:
        cmd.extend(["--title", summary.title])
    if summary.asked:
        cmd.extend(["--asked", summary.asked])
    if summary.did:
        cmd.extend(["--did", summary.did])
    for item in summary.done:
        cmd.extend(["--follow-up", f"Done: {item}"])
    for item in summary.open_items:
        cmd.extend(["--follow-up", f"Open: {item}"])
    for fpath in summary.changed_files:
        cmd.extend(["--changed", fpath])

    bullets = [f"- [x] {item}" for item in summary.done]
    bullets.extend(f"- [ ] {item}" for item in summary.open_items)
    if not bullets and summary.did:
        bullets.append(f"- [x] {summary.did}")
    stdin_text = ("\n".join(bullets) + "\n") if bullets else ""

    meta_payload = {
        "session_id": session_id,
        "runtime": runtime,
        "title": summary.title,
        "did": summary.did,
        "asked": summary.asked,
        "done": list(summary.done),
        "open": list(summary.open_items),
        "changed_files": list(summary.changed_files),
        "source": summary.source,
    }
    return cmd, stdin_text, meta_payload


def _read_transcript_delta(path: Path, start_offset: int) -> tuple[list[str], int]:
    size = path.stat().st_size
    offset = 0 if start_offset < 0 or size < start_offset else start_offset
    if size == offset:
        return [], offset
    with open(path, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(MAX_READ_BYTES)
    last_nl = raw.rfind(b"\n")
    if last_nl == -1:
        return [], offset
    consumed = raw[: last_nl + 1]
    new_offset = offset + len(consumed)
    lines = consumed.decode("utf-8", errors="replace").splitlines()
    return lines, new_offset


def run_daily_log_append(
    session_id: str,
    transcript_path: str,
    *,
    runtime: str = "codex",
    cfg: ThinOrchConfig | None = None,
    summarize_fn: Callable[[list[str], list[str], list[str], str, ThinOrchConfig], DailyLogSummary] | None = None,
    runner_fn: Callable[[list[str], str, dict[str, str]], int] | None = None,
) -> bool:
    """Process newly appended transcript delta and invoke daily_log_append_command."""
    config = cfg or load_config()
    if not config.daily_log_enabled:
        return False

    norm_rt = (runtime or "codex").strip().lower()
    if config.daily_log_enabled_runtimes and norm_rt not in config.daily_log_enabled_runtimes:
        return False

    if not str(config.daily_log_append_command or "").strip():
        return False

    tp = Path(transcript_path)
    if not tp.is_file():
        return False

    lock_path = state_dir() / f"daily_log_{safe_id(session_id)}.lock"
    with open(lock_path, "a+", encoding="utf-8") as lf:
        _lock_file(lf)
        try:
            st = read_state(session_id)
            if st.get("is_subagent"):
                return False
            offset = int(st.get("daily_log_offset") or 0)
            lines, new_offset = _read_transcript_delta(tp, offset)
            if not lines:
                return False

            asked, replies, changed = _extract_delta_turns(lines)
            if not asked and not replies and not changed:
                update_state(session_id, lambda s: s.__setitem__("daily_log_offset", new_offset))
                return False

            if summarize_fn is not None:
                summary = summarize_fn(asked, replies, changed, norm_rt, config)
            else:
                summary = _call_anthropic_haiku(
                    asked, replies, changed, runtime=norm_rt, cfg=config
                ) or _deterministic_summary(asked, replies, changed, runtime=norm_rt)

            cmd, stdin_text, meta_payload = _build_append_invocation(
                summary, session_id=session_id, runtime=norm_rt, cfg=config
            )
            env = os.environ.copy()
            env[CHILD_ENV_FLAG] = "1"
            env["THIN_ORCH_DAILY_LOG_JSON"] = json.dumps(meta_payload, ensure_ascii=False)

            if runner_fn is not None:
                rc = runner_fn(cmd, stdin_text, env)
            else:
                proc = subprocess.run(
                    cmd,
                    input=stdin_text,
                    text=True,
                    capture_output=True,
                    timeout=20,
                    check=False,
                    env=env,
                )
                rc = proc.returncode
                if rc != 0:
                    _log_error(
                        f"append command exited {rc} for session={session_id}: {proc.stderr.strip()[:200]}"
                    )

            update_state(session_id, lambda s: s.__setitem__("daily_log_offset", new_offset))
            return rc == 0
        except Exception as exc:
            _log_error(f"worker failed for session={session_id}: {exc}")
            return False
        finally:
            _unlock_file(lf)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detached daily-log append worker for thin-orch Stop.")
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--runtime", default="codex")
    parser.add_argument("--transcript-path", required=True)
    args = parser.parse_args(argv)
    try:
        run_daily_log_append(
            args.session_id,
            args.transcript_path,
            runtime=args.runtime,
        )
    except Exception as exc:
        _log_error(f"cli failed: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

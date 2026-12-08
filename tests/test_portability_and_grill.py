"""Comprehensive portability, security, grill-panel, and detached daily-log test suite."""
from __future__ import annotations

import io
import json
import os
import re
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from thin_orch.adapters.antigravity import AntigravityAdapter
from thin_orch.adapters.claude_code import ClaudeCodeAdapter
from thin_orch.adapters.codex import CodexAdapter
from thin_orch.cli import main
from thin_orch.core import daily_log as daily_log_mod
from thin_orch.core import grill as grill_mod
from thin_orch.core import state as state_mod
from thin_orch.core.config import (
    DEFAULT_TIER_MODELS,
    ThinOrchConfig,
    config_path,
    load_config,
    save_tuned_config,
)
from thin_orch.core.dispatcher import (
    DEFAULT_PORTABLE_ROLES,
    dispatch_prompt,
    fallback_route_slice,
    score_task,
    split_prompt_tasks,
)
from thin_orch.core.models import infer_model_tier, resolve_pricing
from thin_orch.core.policy import (
    check_web_isolation,
    is_control_plane_exempt,
    required_tier_for_subagent,
)
from thin_orch.core.state import read_state, update_state
from thin_orch.installers.codex import CodexInstaller
from thin_orch.templates import read_template

REPO_ROOT = Path(__file__).resolve().parents[1]


class _IsolatedEnvMixin:
    def _setup_env(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_env = {
            k: os.environ.get(k)
            for k in (
                "HOME",
                "THIN_ORCH_HOME",
                "THIN_ORCH_CONFIG",
                "THIN_ORCH_MODE",
                "THIN_ORCH_SCRATCH_DIR",
                "THIN_ORCH_DAILY_LOG_CHILD",
            )
        }
        self.home = Path(self._tmp.name)
        os.environ["HOME"] = str(self.home)
        os.environ["THIN_ORCH_HOME"] = str(self.home / ".thin-orch")
        for k in ("THIN_ORCH_CONFIG", "THIN_ORCH_MODE", "THIN_ORCH_SCRATCH_DIR", "THIN_ORCH_DAILY_LOG_CHILD"):
            os.environ.pop(k, None)

    def _teardown_env(self) -> None:
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()


class TestAntigravityRealSchema(unittest.TestCase, _IsolatedEnvMixin):
    def setUp(self) -> None:
        self._setup_env()
        self.adapter = AntigravityAdapter()

    def tearDown(self) -> None:
        self._teardown_env()

    def test_real_toolcall_toolresult_lastuserinput_and_preinvocation_schema(self) -> None:
        cfg = ThinOrchConfig(delegation_level=0.8, auto_dispatch_threshold=0.2, jev_mode="off")

        # UserPromptSubmit MUST return {} (never injectSteps)
        ups = self.adapter.handle_payload(
            {
                "hook_event_name": "UserPromptSubmit",
                "conversationId": "ag-real-1",
                "lastUserInput": "Implement feature X and write tests",
            },
            cfg=cfg,
        )
        self.assertEqual(ups, {})

        # PreInvocation emits injectSteps
        pre_inv = self.adapter.handle_payload(
            {
                "hook_event_name": "PreInvocation",
                "conversationId": "ag-real-1",
                "lastUserInput": "Implement feature X and write tests",
            },
            cfg=cfg,
        )
        self.assertIn("injectSteps", pre_inv)
        self.assertEqual(len(pre_inv["injectSteps"]), 1)
        self.assertIn("TypeName=", pre_inv["injectSteps"][0]["systemMessage"]["systemMessage"])

        # PreToolUse reads toolCall.name and toolCall.args
        pre_web = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "conversationId": "ag-real-1",
                "toolCall": {"name": "search_web", "args": {"query": "python docs"}},
            },
            cfg=cfg,
        )
        self.assertEqual(pre_web.get("decision"), "deny")
        self.assertIn("web-isolation", pre_web.get("reason", ""))

        # PostToolUse reads toolResult and emits overwriteResult on spill
        big_out = "row_data_line\n" * 600
        post = self.adapter.handle_payload(
            {
                "hook_event_name": "PostToolUse",
                "conversationId": "ag-real-1",
                "toolCall": {"name": "grep_search", "args": {"query": "row"}},
                "toolResult": big_out,
            },
            cfg=cfg,
        )
        self.assertIn("overwriteResult", post)
        self.assertIn("[thin-orch spill]", post["overwriteResult"])

    def test_stop_emits_continue_on_grill_plain_text_questions(self) -> None:
        cfg = ThinOrchConfig(mode="enforce", grill_enabled=True, jev_mode="off")
        self.adapter.handle_payload(
            {
                "hook_event_name": "PreInvocation",
                "conversationId": "ag-grill-stop",
                "lastUserInput": "Interview me before coding the billing service",
            },
            cfg=cfg,
        )
        stop_out = self.adapter.handle_payload(
            {
                "hook_event_name": "Stop",
                "conversationId": "ag-grill-stop",
                "lastAssistantMessage": "1. What currency do you need?\n2. Should refunds be automated?",
            },
            cfg=cfg,
        )
        self.assertEqual(stop_out.get("decision"), "continue")
        self.assertIn("[thin-orch/grill]", stop_out.get("reason", ""))

    def test_antigravity_hooks_template_registers_all_five_events(self) -> None:
        raw = json.loads(read_template("antigravity", "hooks.json"))
        hooks = raw["thin-orch"]
        for ev in ("PreInvocation", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop"):
            self.assertIn(ev, hooks, f"missing {ev} in antigravity hooks.json")


class TestCodexWarnModeAndTemplates(unittest.TestCase, _IsolatedEnvMixin):
    def setUp(self) -> None:
        self._setup_env()
        self.adapter = CodexAdapter()

    def tearDown(self) -> None:
        self._teardown_env()

    def test_codex_post_warn_uses_additional_context_never_block(self) -> None:
        warn_out = self.adapter.format_post_warn("notice text")
        self.assertNotIn("decision", warn_out)
        self.assertEqual(warn_out["hookSpecificOutput"]["hookEventName"], "PostToolUse")
        self.assertEqual(warn_out["hookSpecificOutput"]["additionalContext"], "notice text")

        # End-to-end in mode="warn": oversized spill emits additionalContext, NEVER decision=block
        cfg = ThinOrchConfig(mode="warn", max_inline_tokens=500)
        res = self.adapter.handle_payload(
            {
                "hook_event_name": "PostToolUse",
                "thread_id": "cx-warn-1",
                "tool_name": "shell",
                "tool_input": {"command": "ls -la"},
                "tool_response": "x" * 6000,
            },
            cfg=cfg,
        )
        self.assertNotEqual(res.get("decision"), "block")
        self.assertIn("additionalContext", res.get("hookSpecificOutput", {}))

    def test_codex_installer_registers_stop_and_public_model_templates(self) -> None:
        inst = CodexInstaller()
        inst.install()
        st = inst.status()
        self.assertTrue(st["installed"])
        self.assertIn("Stop", st["registered_events"])

        expected_models = {
            "recon.toml": "gpt-5.4-mini",
            "builder.toml": "gpt-5.3-codex",
            "finder.toml": "gpt-5.3-codex",
            "verify.toml": "gpt-5.4",
        }
        for fname, model in expected_models.items():
            txt = read_template("codex", fname)
            self.assertIn(model, txt, f"{fname} should reference public model {model}")
            self.assertNotIn("gpt-5.6-sol", txt)
            self.assertNotIn("gpt-5.6-terra", txt)
        self.assertEqual(
            DEFAULT_TIER_MODELS["codex"],
            {"fast": "gpt-5.4-mini", "mid": "gpt-5.3-codex", "high": "gpt-5.4"},
        )


class TestDispatcherPortability(unittest.TestCase):
    def test_default_roles_strictly_portable(self) -> None:
        self.assertEqual(DEFAULT_PORTABLE_ROLES, ("recon", "builder", "finder", "verify"))
        cfg = ThinOrchConfig(delegation_level=0.8, auto_dispatch_threshold=0.2, jev_mode="off")
        prompts = [
            "Train a gradient boosted classifier on the dataset",
            "Design an A/B experiment with statistical power calculation",
            "Review the PR diff for concurrency defects",
            "Simplify the onboarding process and cut cycle time",
            "Search online for the latest OpenAI hooks documentation",
            "Count all Python files under src/",
        ]
        for p in prompts:
            plan = dispatch_prompt(p, runtime="claude_code", cfg=cfg)
            self.assertIsNotNone(plan, f"expected dispatch for {p!r}")
            assert plan is not None
            for t in plan.tasks:
                self.assertIn(t.role, DEFAULT_PORTABLE_ROLES, f"unexpected role {t.role} for {p!r}")

    def test_word_boundary_anchored_fallback_regexes(self) -> None:
        all_roles = ("recon", "builder", "finder", "verify", "ml", "experimenter", "analyst", "reviewer")
        # "constraint" must NOT match `train` -> ml
        role_c, _, _, _ = fallback_route_slice("Fix the database constraint violation in schema.sql", allowed_roles=all_roles)
        self.assertNotEqual(role_c, "ml")

        # "src/a/b/handler.py" must NOT match `a/b` -> experimenter
        role_ab, _, _, _ = fallback_route_slice("Edit src/a/b/handler.py to fix null handling", allowed_roles=all_roles)
        self.assertNotEqual(role_ab, "experimenter")

        # Bare "power" (e.g. power outage/button) must NOT match experimenter
        role_pw, _, _, _ = fallback_route_slice("Fix the battery power indicator in settings.py", allowed_roles=all_roles)
        self.assertNotEqual(role_pw, "experimenter")

        # "regression test" must NOT match analyst (`regression model/analysis`)
        role_rg, _, _, _ = fallback_route_slice("Add a regression test for empty JSON payloads", allowed_roles=all_roles)
        self.assertNotEqual(role_rg, "analyst")
        self.assertEqual(role_rg, "verify")

    def test_fanout_n_greater_than_one(self) -> None:
        role, _, mode, n = fallback_route_slice("Dispatch 3 parallel builders to refactor modules")
        self.assertEqual(role, "builder")
        self.assertEqual(n, 3)
        self.assertEqual(mode, "homogeneous")

        cfg = ThinOrchConfig(delegation_level=0.8, auto_dispatch_threshold=0.2, jev_mode="off")
        plan = dispatch_prompt("Run 2 independent verifiers to cross-check the parser", runtime="codex", cfg=cfg)
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.tasks[0].n, 2)
        self.assertIn("x2 homogeneous", plan.directive)

    def test_hung_jev_socket_does_not_block_shutdown(self) -> None:
        cfg = ThinOrchConfig(delegation_level=0.8, auto_dispatch_threshold=0.2, jev_mode="on", jev_timeout_s=0.05)
        release = threading.Event()

        def hung_post(url: str, key: str, body: dict, timeout_s: float) -> tuple[int, str]:
            release.wait(timeout=3.0)
            return 200, "{}"

        t0 = time.monotonic()
        try:
            plan = dispatch_prompt(
                "Implement the retry queue",
                runtime="claude_code",
                cfg=cfg,
                post_fn=hung_post,
                api_key="dummy-key",
            )
            elapsed = time.monotonic() - t0
        finally:
            release.set()

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.source, "fallback")
        # Must return near jev_timeout_s + 0.2s, NOT wait 3.0s for the hung worker thread
        self.assertLess(elapsed, 1.0)

    def test_splitter_fixes(self) -> None:
        # "run pytest" scores as heavy action
        self.assertGreaterEqual(score_task("run pytest").score, 0.65)
        # "audit and fix auth.py" propagates shared object to first bare verb
        parts_af = split_prompt_tasks("audit and fix auth.py")
        self.assertEqual(len(parts_af), 2)
        self.assertIn("auth.py", parts_af[0])
        self.assertIn("auth.py", parts_af[1])
        # "find and replace" stays atomic (not split)
        parts_fr = split_prompt_tasks("find and replace foo with bar in config.py")
        self.assertEqual(len(parts_fr), 1)
        # "check bar.py" does not crash and scores as lookup
        self.assertEqual(split_prompt_tasks("check bar.py"), ["check bar.py"])
        sc_bar = score_task("check bar.py")
        self.assertEqual(sc_bar.fast_role, "recon")
        self.assertAlmostEqual(sc_bar.score, 0.30)

    def test_jev_routed_tag_suppressed_when_jev_mode_off(self) -> None:
        cfg_off = ThinOrchConfig(delegation_level=0.8, auto_dispatch_threshold=0.2, jev_mode="off")
        plan_off = dispatch_prompt("Implement the webhook parser", runtime="antigravity", cfg=cfg_off)
        self.assertIsNotNone(plan_off)
        assert plan_off is not None
        self.assertNotIn("[jev-routed:", plan_off.directive)

        cfg_on = ThinOrchConfig(delegation_level=0.8, auto_dispatch_threshold=0.2, jev_mode="on")

        def ok_post(url: str, key: str, body: dict, timeout_s: float) -> tuple[int, str]:
            return 200, json.dumps(
                {
                    "answers": {
                        "role": {"choice": "builder"},
                        "subrole": {"choice": "builder-edge"},
                        "mode": {"choice": "single"},
                        "n": {"choice": "1"},
                    }
                }
            )

        plan_on = dispatch_prompt(
            "Implement the webhook parser",
            runtime="antigravity",
            cfg=cfg_on,
            post_fn=ok_post,
            api_key="test-key",
        )
        self.assertIsNotNone(plan_on)
        assert plan_on is not None
        self.assertIn("[jev-routed:", plan_on.directive)

    def test_zero_personal_or_drake_leaks_in_src(self) -> None:
        forbidden = ("roles-core", "microlab", "drake-os")
        user_home_rx = re.compile(r"/Users/[A-Za-z0-9._-]+/")
        private_model_rx = re.compile(r"gpt-5\.6-(?:sol|terra)", re.IGNORECASE)
        src_root = REPO_ROOT / "src"
        scan_paths = [
            p for p in src_root.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        ]
        readme = REPO_ROOT / "README.md"
        if readme.is_file():
            scan_paths.append(readme)
        for path in scan_paths:
            txt = path.read_text(encoding="utf-8", errors="replace")
            low = txt.lower()
            self.assertIsNone(private_model_rx.search(txt), f"Found private gpt-5.6 model reference in {path}")
            self.assertNotIn("gpt-5.6-sol", low, f"Found private gpt-5.6-sol in {path}")
            self.assertNotIn("gpt-5.6-terra", low, f"Found private gpt-5.6-terra in {path}")
            if path != readme:
                self.assertIsNone(user_home_rx.search(txt), f"Found personal /Users/ path in {path}")
                for needle in forbidden:
                    self.assertNotIn(needle.lower(), low, f"Found {needle!r} in {path}")


class TestModelsAndGuards(unittest.TestCase, _IsolatedEnvMixin):
    def setUp(self) -> None:
        self._setup_env()

    def tearDown(self) -> None:
        self._teardown_env()

    def test_model_tier_inference_boundaries_and_public_models(self) -> None:
        # gemini-2.5-pro contains "mini" substring inside "ge-mini" -> MUST NOT be "fast"
        self.assertEqual(infer_model_tier("gemini-2.5-pro"), "high")
        self.assertEqual(infer_model_tier("gemini-2.5-flash"), "mid")
        self.assertEqual(infer_model_tier("gemini-2.5-flash-lite"), "fast")
        # Public OpenAI & Anthropic models
        self.assertEqual(infer_model_tier("gpt-5.3-codex"), "mid")
        self.assertEqual(infer_model_tier("gpt-5.4"), "high")
        self.assertEqual(infer_model_tier("gpt-5.4-mini"), "fast")
        self.assertEqual(infer_model_tier("o4-mini"), "fast")
        self.assertEqual(infer_model_tier("o3"), "high")
        self.assertEqual(infer_model_tier("claude-opus-4-6"), "high")
        self.assertEqual(infer_model_tier("claude-sonnet-4-6"), "mid")
        self.assertEqual(infer_model_tier("claude-haiku-4-5"), "fast")
        self.assertEqual(resolve_pricing("gemini-2.5-pro").tier, "high")

    def test_builder_verify_subrole_stays_mid(self) -> None:
        tier, locked = required_tier_for_subagent("builder-verify", "run unit tests")
        self.assertEqual(tier, "mid")
        self.assertFalse(locked)

    def test_read_preflight_parity_and_png_1590_across_all_three_runtimes(self) -> None:
        big_txt = self.home / "big.txt"
        big_txt.write_text("line_of_code = 1234567890\n" * 400, encoding="utf-8")
        png = self.home / "diagram.png"
        png.write_bytes(b"\x89PNG" + b"0" * 5000)

        cfg_tight = ThinOrchConfig(read_preflight_max_tokens=800, max_inline_tokens=800, max_inline_calls=2)
        cfg_default = ThinOrchConfig(read_preflight_max_tokens=2000, max_inline_tokens=2000, max_inline_calls=2)

        cases = [
            (
                AntigravityAdapter(),
                lambda sid, p: {
                    "hook_event_name": "PreToolUse",
                    "conversationId": sid,
                    "toolCall": {"name": "read_file", "args": {"Path": str(p)}},
                },
                lambda out: out.get("decision") == "deny",
                lambda out: out.get("decision") == "allow",
            ),
            (
                ClaudeCodeAdapter(),
                lambda sid, p: {
                    "hook_event_name": "PreToolUse",
                    "session_id": sid,
                    "tool_name": "Read",
                    "tool_input": {"file_path": str(p)},
                },
                lambda out: out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny",
                lambda out: out == {},
            ),
            (
                CodexAdapter(),
                lambda sid, p: {
                    "hook_event_name": "PreToolUse",
                    "thread_id": sid,
                    "tool_name": "read_file",
                    "tool_input": {"path": str(p)},
                },
                lambda out: out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny",
                lambda out: out == {},
            ),
        ]

        for adapter, make_payload, is_denied, is_allowed in cases:
            rt = adapter.runtime
            # Large text file denied on all 3 runtimes
            out_big = adapter.handle_payload(make_payload(f"pf-big-{rt}", big_txt), cfg=cfg_default)
            self.assertTrue(is_denied(out_big), f"{rt} should deny large text file: {out_big}")
            # PNG (1,590 vision tokens) denied when budget=800, allowed when budget=2000
            out_png_tight = adapter.handle_payload(make_payload(f"pf-png-tight-{rt}", png), cfg=cfg_tight)
            self.assertTrue(is_denied(out_png_tight), f"{rt} should deny 1590-tok PNG at 800 cap: {out_png_tight}")
            out_png_ok = adapter.handle_payload(make_payload(f"pf-png-ok-{rt}", png), cfg=cfg_default)
            self.assertTrue(is_allowed(out_png_ok), f"{rt} should allow 1590-tok PNG at 2000 cap: {out_png_ok}")

    def test_urlparse_web_gate_blocks_bypass_tricks_and_allows_localhost(self) -> None:
        cfg = ThinOrchConfig(mode="enforce", web_isolation=True)
        blocked_cmds = [
            "curl http://localhost@evil.com/steal",
            'curl -H "Host: localhost" http://evil.com/api',
            'curl -H "Host: localhost" evil.com/api',
            'python3 -c "import urllib.request; urllib.request.urlopen(\'https://example.com\')"',
        ]
        for cmd in blocked_cmds:
            dec = check_web_isolation(
                "Bash",
                {"command": cmd},
                is_subagent=False,
                agent_role="",
                runtime="claude_code",
                cfg=cfg,
            )
            self.assertIsNotNone(dec, f"Expected web_isolation block for: {cmd}")
            assert dec is not None
            self.assertEqual(dec.action, "deny")

        allowed_cmds = [
            "curl http://localhost:8791/health",
            'python3 -c "import urllib.request; urllib.request.urlopen(\'http://localhost:8791/\')"',
            "curl http://127.0.0.1:8080/ping",
        ]
        for cmd in allowed_cmds:
            dec = check_web_isolation(
                "Bash",
                {"command": cmd},
                is_subagent=False,
                agent_role="",
                runtime="claude_code",
                cfg=cfg,
            )
            self.assertIsNone(dec, f"Expected localhost allow for: {cmd}")

    def test_scratch_scoped_control_plane_exemption(self) -> None:
        cfg = ThinOrchConfig()
        scratch = self.home / "my-scratch"
        scratch.mkdir()
        outside = self.home / "repo" / "GOAL.md"
        inside = scratch / "GOAL.md"

        self.assertFalse(is_control_plane_exempt("Read", {"file_path": str(outside)}, cfg))
        self.assertFalse(is_control_plane_exempt("Read", {"file_path": str(inside)}, cfg))
        self.assertTrue(
            is_control_plane_exempt("Read", {"file_path": str(inside)}, cfg, control_dirs=[scratch])
        )
        os.environ["THIN_ORCH_SCRATCH_DIR"] = str(scratch)
        self.assertTrue(is_control_plane_exempt("Read", {"file_path": str(inside)}, cfg))
        self.assertFalse(is_control_plane_exempt("Read", {"file_path": str(outside)}, cfg))

    def test_atomic_pretooluse_k_reservation_without_posttooluse_double_count(self) -> None:
        adapter = ClaudeCodeAdapter()
        cfg = ThinOrchConfig(max_inline_calls=2, max_inline_tokens=2000)

        # 1st PreToolUse reserves k=1
        out1 = adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "atomic-k",
                "tool_name": "Grep",
                "tool_input": {"pattern": "alpha"},
            },
            cfg=cfg,
        )
        self.assertEqual(out1, {})
        self.assertEqual(read_state("atomic-k")["inline_calls"], 1)

        # PostToolUse accumulates tokens only; inline_calls MUST remain 1 (no double count)
        adapter.handle_payload(
            {
                "hook_event_name": "PostToolUse",
                "session_id": "atomic-k",
                "tool_name": "Grep",
                "tool_input": {"pattern": "alpha"},
                "tool_response": "match1\nmatch2\n",
            },
            cfg=cfg,
        )
        st1 = read_state("atomic-k")
        self.assertEqual(st1["inline_calls"], 1)
        self.assertGreater(st1["inline_tokens"], 0)

        # 2nd PreToolUse reserves k=2; 3rd PreToolUse is denied immediately before PostToolUse
        self.assertEqual(
            adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": "atomic-k",
                    "tool_name": "Grep",
                    "tool_input": {"pattern": "beta"},
                },
                cfg=cfg,
            ),
            {},
        )
        self.assertEqual(read_state("atomic-k")["inline_calls"], 2)

        out3 = adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "atomic-k",
                "tool_name": "Grep",
                "tool_input": {"pattern": "gamma"},
            },
            cfg=cfg,
        )
        self.assertEqual(out3["hookSpecificOutput"]["permissionDecision"], "deny")
        # Denied call must NOT increment inline_calls
        self.assertEqual(read_state("atomic-k")["inline_calls"], 2)

    def test_save_tuned_config_preserves_explicit_overrides_without_locking_derived(self) -> None:
        cpath = config_path()
        cpath.parent.mkdir(parents=True, exist_ok=True)
        # User explicitly overrode max_inline_calls=4 (not matching 0.5 default of 2),
        # while max_inline_tokens=2000 was a stale default from 0.5.
        cpath.write_text(
            json.dumps(
                {
                    "delegation_level": 0.5,
                    "max_inline_calls": 4,
                    "max_inline_tokens": 2000,
                    "mode": "enforce",
                }
            ),
            encoding="utf-8",
        )
        save_tuned_config(0.8, path=cpath)
        persisted = json.loads(cpath.read_text(encoding="utf-8"))
        self.assertEqual(persisted["delegation_level"], 0.8)
        # Explicit override preserved; stale default removed and NOT re-materialized
        self.assertEqual(persisted["max_inline_calls"], 4)
        self.assertNotIn("max_inline_tokens", persisted)
        self.assertNotIn("auto_dispatch_threshold", persisted)

        loaded = load_config(cpath)
        self.assertEqual(loaded.max_inline_calls, 4)
        self.assertEqual(loaded.max_inline_tokens, 800)
        self.assertAlmostEqual(loaded.auto_dispatch_threshold, 0.2)

    def test_windows_safe_locking_fallback(self) -> None:
        calls: list[tuple[int, int]] = []

        class _FakeMsvcrt:
            LK_LOCK = 1
            LK_UNLCK = 0

            def locking(self, fd: int, mode: int, nbytes: int) -> None:
                calls.append((mode, nbytes))

        with mock.patch.object(state_mod, "fcntl", None), mock.patch.object(
            state_mod, "msvcrt", _FakeMsvcrt()
        ):
            update_state("win-lock-1", lambda s: s.__setitem__("inline_calls", 3))
        self.assertEqual(read_state("win-lock-1")["inline_calls"], 3)
        self.assertEqual(calls, [(1, 1), (0, 1)])

        # Also safe if neither fcntl nor msvcrt exists
        with mock.patch.object(state_mod, "fcntl", None), mock.patch.object(state_mod, "msvcrt", None):
            update_state("win-lock-2", lambda s: s.__setitem__("inline_calls", 5))
        self.assertEqual(read_state("win-lock-2")["inline_calls"], 5)


class TestPortableGrillPanel(unittest.TestCase, _IsolatedEnvMixin):
    def setUp(self) -> None:
        self._setup_env()

    def tearDown(self) -> None:
        self._teardown_env()

    def test_offline_tiers_true_positives_false_positives_and_jev_intent(self) -> None:
        tps = [
            "/grill-me on this auth redesign",
            "interview me before we start",
            "ask me clarifying questions before coding",
            "poke holes in this spec",
            "poke holes in this architecture spec",
            "stress-test my plan for migrating Postgres",
            "stress-test our new migration architecture",
            "pressure-test the billing design",
            "play devil's advocate on this API contract",
        ]
        for p in tps:
            res = grill_mod.check_prompt(p, use_jev=False)
            self.assertTrue(res.is_grill, f"Expected TP for {p!r}, got {res}")

        fps = [
            "This session is being continued from a previous conversation. Analysis: user asked to grill me earlier.\n\nNow run pytest.",
            "<task-notification>Completed task: interview me</task-notification> Run git status",
            "SUB-GOAL: grill me on the database schema\nImplement the migration",
            "Check https://example.com/grilled-chicken-recipe and parse ingredients",
            "fix the grill hook",
            "fix the grill hook so it handles edge cases",
            "don't ask clarifying questions, just build the login endpoint",
        ]
        for p in fps:
            res = grill_mod.check_prompt(p, use_jev=False)
            self.assertFalse(res.is_grill, f"Expected FP exclusion for {p!r}, got {res}")

        # Jev grill_intent activates grill for neutral phrasing, unless negated/meta
        res_jev = grill_mod.check_prompt("Let's walk through every tradeoff of this migration", jev_intent="grill")
        self.assertTrue(res_jev.is_grill)
        self.assertEqual(res_jev.source, "jev")

        res_jev_neg = grill_mod.check_prompt("don't ask clarifying questions, just build", jev_intent="grill")
        self.assertFalse(res_jev_neg.is_grill)

    def test_multi_round_seat_gate_auto_advance_and_stop_valve_across_all_three_runtimes(self) -> None:
        cfg = ThinOrchConfig(mode="enforce", grill_enabled=True, jev_mode="off")

        runtime_specs = [
            (
                AntigravityAdapter(),
                "PreInvocation",
                "conversationId",
                "lastUserInput",
                "ask_question",
                "invoke_subagent",
                lambda r: {"TypeName": "verify", "Model": "inherit", "Prompt": f"[grill-questioner: round={r} role=verify] probe"},
                lambda out: out.get("decision") == "deny",
                lambda out: out.get("decision") == "allow",
                "continue",
            ),
            (
                ClaudeCodeAdapter(),
                "UserPromptSubmit",
                "session_id",
                "prompt",
                "AskUserQuestion",
                "Agent",
                lambda r: {"subagent_type": "verify", "model": "opus", "prompt": f"[grill-questioner: round={r} role=verify] probe"},
                lambda out: out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny",
                lambda out: out == {},
                "block",
            ),
            (
                CodexAdapter(),
                "UserPromptSubmit",
                "thread_id",
                "prompt",
                "request_user_input",
                "spawn_agent",
                lambda r: {"agent_type": "verify", "model": "gpt-5.4", "prompt": f"[grill-questioner: round={r} role=verify] probe"},
                lambda out: out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny",
                lambda out: out == {},
                "block",
            ),
        ]

        for (
            adapter,
            prompt_event,
            id_key,
            prompt_key,
            q_tool,
            sub_tool,
            make_sub_input,
            is_denied,
            is_allowed,
            stop_decision,
        ) in runtime_specs:
            sid = f"grill-e2e-{adapter.runtime}"

            # Turn 1: activate grill (Round 1)
            t1 = adapter.handle_payload(
                {
                    "hook_event_name": prompt_event,
                    id_key: sid,
                    prompt_key: "Poke holes in this spec before coding",
                },
                cfg=cfg,
            )
            self.assertTrue(t1, f"{adapter.runtime} should emit grill directive")
            self.assertEqual(grill_mod.get_status(sid)["round"], 1)

            # Calling user-question tool BEFORE [grill-questioner: round=1 role=verify] -> DENIED
            pre_q1_blocked = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {"questions": []},
                },
                cfg=cfg,
            )
            self.assertTrue(is_denied(pre_q1_blocked), f"{adapter.runtime} must block {q_tool} before seat")

            # Stop with plain-text questions -> BLOCKED once, then 2nd Stop hits 1-retry safety valve
            stop1 = adapter.handle_payload(
                {
                    "hook_event_name": "Stop",
                    id_key: sid,
                    "last_assistant_message": "What SLA do you need for this queue?",
                },
                cfg=cfg,
            )
            self.assertEqual(stop1.get("decision"), stop_decision)
            stop2 = adapter.handle_payload(
                {
                    "hook_event_name": "Stop",
                    id_key: sid,
                    "last_assistant_message": "What SLA do you need for this queue?",
                },
                cfg=cfg,
            )
            self.assertEqual(stop2, {})

            # Dispatch [grill-questioner: round=1 role=verify] -> unlocks Round 1 user-question tool
            adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": sub_tool,
                    "tool_input": make_sub_input(1),
                },
                cfg=cfg,
            )
            pre_q1_ok = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {"questions": []},
                },
                cfg=cfg,
            )
            self.assertTrue(is_allowed(pre_q1_ok), f"{adapter.runtime} should allow {q_tool} after seat")

            # PostToolUse marks asked_user=True
            adapter.handle_payload(
                {
                    "hook_event_name": "PostToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {"questions": []},
                    "tool_response": "User answered: 99.9% SLA",
                },
                cfg=cfg,
            )
            self.assertTrue(grill_mod.get_status(sid)["asked_user"])

            # Turn 2: user replies -> auto-advances to Round 2 and resets completed_roles
            adapter.handle_payload(
                {
                    "hook_event_name": prompt_event,
                    id_key: sid,
                    prompt_key: "We need 99.9% uptime and idempotent webhooks.",
                },
                cfg=cfg,
            )
            st_r2 = grill_mod.get_status(sid)
            self.assertEqual(st_r2["round"], 2)
            self.assertFalse(st_r2["asked_user"])
            self.assertEqual(st_r2["completed_roles"], [])

            # Round 2 question tool is blocked again until round=2 seat runs
            pre_q2_blocked = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {"questions": []},
                },
                cfg=cfg,
            )
            self.assertTrue(is_denied(pre_q2_blocked), f"{adapter.runtime} must block Round 2 {q_tool}")

            # Wrong round tag (round=1) does NOT unlock Round 2
            adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": sub_tool,
                    "tool_input": make_sub_input(1),
                },
                cfg=cfg,
            )
            self.assertEqual(grill_mod.get_status(sid)["completed_roles"], [])

            # Correct round=2 seat unlocks Round 2
            adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": sub_tool,
                    "tool_input": make_sub_input(2),
                },
                cfg=cfg,
            )
            pre_q2_ok = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {"questions": []},
                },
                cfg=cfg,
            )
            self.assertTrue(is_allowed(pre_q2_ok))

    def test_subagent_never_creates_grill_state(self) -> None:
        cfg = ThinOrchConfig(mode="enforce", grill_enabled=True, jev_mode="off")
        cc = ClaudeCodeAdapter()
        cc.handle_payload(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "sub-parent",
                "agent_id": "child-1",
                "prompt": "Interview me before coding",
            },
            cfg=cfg,
        )
        self.assertFalse(grill_mod.get_status("sub-parent__agent_child-1")["active"])

        cx = CodexAdapter()
        cx.handle_payload(
            {
                "hook_event_name": "UserPromptSubmit",
                "thread_id": "cx-sub",
                "parent_thread_id": "cx-main",
                "prompt": "Interview me before coding",
            },
            cfg=cfg,
        )
        self.assertFalse(grill_mod.get_status("cx-sub")["active"])

        ag = AntigravityAdapter()
        ag.handle_payload(
            {
                "hook_event_name": "PreInvocation",
                "conversationId": "ag-sub",
                "is_subagent": True,
                "lastUserInput": "Interview me before coding",
            },
            cfg=cfg,
        )
        self.assertFalse(grill_mod.get_status("ag-sub")["active"])

    def test_cli_grill_status_reset_check(self) -> None:
        # check TP (including multi-word modifier phrase and --offline flag)
        for argv, expected in (
            (["grill", "check", "--json", "stress-test my plan"], True),
            (["grill", "check", "--offline", "--json", "poke holes in this architecture spec"], True),
            (["grill", "check", "--offline", "--json", "fix the grill hook"], False),
        ):
            out_ck = io.StringIO()
            with redirect_stdout(out_ck):
                rc = main(argv)
            self.assertEqual(rc, 0)
            ck_data = json.loads(out_ck.getvalue())
            self.assertEqual(ck_data["is_grill"], expected, f"Unexpected result for {argv}: {ck_data}")

        # Activate a session then inspect via status and clear via reset
        grill_mod.handle_user_prompt("cli-grill-1", "poke holes in this spec")
        out_st = io.StringIO()
        with redirect_stdout(out_st):
            rc_st = main(["grill", "status", "--session", "cli-grill-1", "--json"])
        self.assertEqual(rc_st, 0)
        st_data = json.loads(out_st.getvalue())
        self.assertTrue(st_data["active"])
        self.assertEqual(st_data["round"], 1)

        out_rs = io.StringIO()
        with redirect_stdout(out_rs):
            rc_rs = main(["grill", "reset", "--session", "cli-grill-1", "--json"])
        self.assertEqual(rc_rs, 0)
        rs_data = json.loads(out_rs.getvalue())
        self.assertFalse(rs_data["active"])
        self.assertEqual(rs_data["round"], 0)


class TestDetachedDailyLogStopHook(unittest.TestCase, _IsolatedEnvMixin):
    def setUp(self) -> None:
        self._setup_env()
        self.transcript = self.home / "rollout.jsonl"
        self.transcript.write_text(
            json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": "Fix parser bug"}})
            + "\n"
            + json.dumps({"type": "event_msg", "payload": {"type": "agent_message", "message": "Fixed parser bug and verified tests."}})
            + "\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._teardown_env()

    def test_daily_log_skips_subagents_disabled_and_unlisted_runtimes(self) -> None:
        cfg_on = ThinOrchConfig(
            daily_log_enabled=True,
            daily_log_append_command="echo ok",
            daily_log_enabled_runtimes=("codex",),
        )
        cfg_off = ThinOrchConfig(
            daily_log_enabled=False,
            daily_log_append_command="echo ok",
            daily_log_enabled_runtimes=("codex",),
        )

        with mock.patch.object(daily_log_mod.subprocess, "Popen") as popen_mock:
            # Subagent strictly skipped
            self.assertFalse(
                daily_log_mod.maybe_spawn_daily_log_worker(
                    "dl-sub", str(self.transcript), is_subagent=True, runtime="codex", cfg=cfg_on
                )
            )
            # Disabled in config
            self.assertFalse(
                daily_log_mod.maybe_spawn_daily_log_worker(
                    "dl-off", str(self.transcript), is_subagent=False, runtime="codex", cfg=cfg_off
                )
            )
            # Runtime not in daily_log_enabled_runtimes
            self.assertFalse(
                daily_log_mod.maybe_spawn_daily_log_worker(
                    "dl-rt", str(self.transcript), is_subagent=False, runtime="claude_code", cfg=cfg_on
                )
            )
            popen_mock.assert_not_called()

    def test_daily_log_spawns_detached_worker_and_advances_offset_across_deltas(self) -> None:
        cfg = ThinOrchConfig(
            daily_log_enabled=True,
            daily_log_append_command="daily-log-append",
            daily_log_vault_name="Notes",
            daily_log_enabled_runtimes=("codex",),
        )
        # Main session Stop triggers detached Popen
        with mock.patch.object(daily_log_mod.subprocess, "Popen") as popen_mock:
            cx = CodexAdapter()
            cx.handle_payload(
                {
                    "hook_event_name": "Stop",
                    "thread_id": "dl-main-1",
                    "transcript_path": str(self.transcript),
                },
                cfg=cfg,
            )
            self.assertEqual(popen_mock.call_count, 1)
            _, kwargs = popen_mock.call_args
            self.assertTrue(kwargs.get("start_new_session"))
            self.assertEqual(kwargs.get("env", {}).get(daily_log_mod.CHILD_ENV_FLAG), "1")

        # Worker processes Delta 1 and advances daily_log_offset
        invocations: list[tuple[list[str], str]] = []

        def fake_runner(cmd: list[str], stdin_text: str, env: dict[str, str]) -> int:
            invocations.append((cmd, stdin_text))
            return 0

        ok1 = daily_log_mod.run_daily_log_append(
            "dl-main-1",
            str(self.transcript),
            runtime="codex",
            cfg=cfg,
            summarize_fn=lambda a, r, c, rt, _cfg: daily_log_mod._deterministic_summary(a, r, c, runtime=rt),
            runner_fn=fake_runner,
        )
        self.assertTrue(ok1)
        off1 = read_state("dl-main-1")["daily_log_offset"]
        self.assertEqual(off1, self.transcript.stat().st_size)
        self.assertEqual(len(invocations), 1)
        self.assertIn("--vault", invocations[0][0])

        # Re-running with no new lines is a no-op
        ok_noop = daily_log_mod.run_daily_log_append(
            "dl-main-1",
            str(self.transcript),
            runtime="codex",
            cfg=cfg,
            summarize_fn=lambda a, r, c, rt, _cfg: daily_log_mod._deterministic_summary(a, r, c, runtime=rt),
            runner_fn=fake_runner,
        )
        self.assertFalse(ok_noop)
        self.assertEqual(len(invocations), 1)

        # Appending Delta 2 processes only the new lines and advances offset again
        with open(self.transcript, "a", encoding="utf-8") as fh:
            fh.write(
                json.dumps({"type": "event_msg", "payload": {"type": "user_message", "message": "Add README docs"}})
                + "\n"
                + json.dumps({"type": "event_msg", "payload": {"type": "agent_message", "message": "Updated README.md cleanly."}})
                + "\n"
            )
        ok2 = daily_log_mod.run_daily_log_append(
            "dl-main-1",
            str(self.transcript),
            runtime="codex",
            cfg=cfg,
            summarize_fn=lambda a, r, c, rt, _cfg: daily_log_mod._deterministic_summary(a, r, c, runtime=rt),
            runner_fn=fake_runner,
        )
        self.assertTrue(ok2)
        off2 = read_state("dl-main-1")["daily_log_offset"]
        self.assertGreater(off2, off1)
        self.assertEqual(off2, self.transcript.stat().st_size)
        self.assertEqual(len(invocations), 2)
        self.assertIn("Add README docs", " ".join(invocations[1][0]))


if __name__ == "__main__":
    unittest.main()

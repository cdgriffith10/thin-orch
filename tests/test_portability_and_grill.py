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
        # Updated from legacy N=1 single-questioner-only gate: active grill rounds now
        # require >=1 high-tier [grill-questioner:] AND >=2 distinct high-tier [grill-blind:] seats.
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
                lambda r, role: {"TypeName": role, "Model": "inherit", "Prompt": f"[grill-blind: round={r} role={role}] Analyze tradeoffs independently."},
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
                lambda r, role: {"subagent_type": role, "model": "opus", "prompt": f"[grill-blind: round={r} role={role}] Analyze tradeoffs independently."},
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
                lambda r, role: {"agent_type": role, "model": "gpt-5.4", "prompt": f"[grill-blind: round={r} role={role}] Analyze tradeoffs independently."},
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
            make_blind_input,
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

            # Calling user-question tool BEFORE seats -> DENIED
            pre_q1_blocked = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {"questions": []},
                },
                cfg=cfg,
            )
            self.assertTrue(is_denied(pre_q1_blocked), f"{adapter.runtime} must block {q_tool} before seats")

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

            # Dispatch ONLY [grill-questioner: round=1 role=verify] -> still DENIED (needs >=2 blind seats)
            adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": sub_tool,
                    "tool_input": make_sub_input(1),
                },
                cfg=cfg,
            )
            pre_q1_only_q = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {"questions": []},
                },
                cfg=cfg,
            )
            self.assertTrue(is_denied(pre_q1_only_q), f"{adapter.runtime} must require >=2 blind seats")

            # Dispatch 1st blind seat -> still DENIED (1/2)
            adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": sub_tool,
                    "tool_input": make_blind_input(1, "analyst"),
                },
                cfg=cfg,
            )
            pre_q1_one_blind = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {"questions": []},
                },
                cfg=cfg,
            )
            self.assertTrue(is_denied(pre_q1_one_blind), f"{adapter.runtime} must require 2nd distinct blind seat")

            # Dispatch 2nd distinct blind seat -> unlocks Round 1 user-question tool
            adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": sub_tool,
                    "tool_input": make_blind_input(1, "reviewer"),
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
            self.assertTrue(is_allowed(pre_q1_ok), f"{adapter.runtime} should allow {q_tool} after questioner + 2 blind seats")

            # PostToolUse marks asked_user=True and emits side-by-side reveal reminder
            post_q1 = adapter.handle_payload(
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
            self.assertTrue(post_q1, f"{adapter.runtime} PostToolUse should emit blind reveal reminder")

            # Turn 2: user replies -> auto-advances to Round 2 and resets completed_roles & completed_blind_seats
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
            self.assertEqual(st_r2["completed_blind_seats"], [])

            # Round 2 question tool is blocked again until round=2 seats run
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
            adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": sub_tool,
                    "tool_input": make_blind_input(1, "analyst"),
                },
                cfg=cfg,
            )
            self.assertEqual(grill_mod.get_status(sid)["completed_roles"], [])
            self.assertEqual(grill_mod.get_status(sid)["completed_blind_seats"], [])

            # Correct round=2 questioner + 2 distinct blind seats unlock Round 2
            adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": sub_tool,
                    "tool_input": make_sub_input(2),
                },
                cfg=cfg,
            )
            adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": sub_tool,
                    "tool_input": make_blind_input(2, "engineer"),
                },
                cfg=cfg,
            )
            adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": sub_tool,
                    "tool_input": make_blind_input(2, "architect"),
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

    def test_blind_sanitizer_and_leak_detection(self) -> None:
        dirty = (
            "Should we migrate auth to OAuth2 or keep session cookies?\n"
            "Options:\n"
            "- Option A: OAuth2 (Recommended) ➡️\n"
            "- Choice 1: Session cookies\n"
            "Alternatives:\n"
            "- Magic links\n"
            "Recommendation: I recommend OAuth2 for multi-tenant SSO.\n"
            "Main-agent pick: OAuth2\n"
            "User answered: We support enterprise SSO.\n"
            "User chose OAuth2."
        )
        cleaned = grill_mod.sanitize_question_blind(dirty)
        self.assertIn("Should we migrate auth to OAuth2 or keep session cookies?", cleaned)
        for leaked_frag in (
            "(Recommended)",
            "➡️",
            "Options:",
            "Option A",
            "Choice 1",
            "Alternatives:",
            "Recommendation:",
            "Main-agent pick:",
            "I recommend",
            "User answered:",
            "User chose",
        ):
            self.assertNotIn(leaked_frag, cleaned)
        self.assertEqual(grill_mod.detect_blind_leak(cleaned), [])

        # detect_blind_leak catches all leak classes individually
        self.assertTrue(grill_mod.detect_blind_leak("Pick (Recommended) path"))
        self.assertTrue(grill_mod.detect_blind_leak("Go ➡️ this way"))
        self.assertTrue(grill_mod.detect_blind_leak("Choices:\n- A\n- B"))
        self.assertTrue(grill_mod.detect_blind_leak("Option A: Foo"))
        self.assertTrue(grill_mod.detect_blind_leak("My recommendation is Postgres."))
        self.assertTrue(grill_mod.detect_blind_leak("The user answered: low latency."))

        # detect_panel_leak_to_user catches all roles + generic panel/seat attributions
        leaks = [
            "Experimenter recommends running an A/B test first.",
            "Analyst: use Postgres.",
            "Per the reviewer, avoid global state.",
            "Verify's position is to keep the monolith.",
            "Verifier favored Redis.",
            "Engineer seat says microservices add latency.",
            "ML: use a linear baseline.",
            "Architect's pick is event sourcing.",
            "The blind panel split 2-1 on this.",
            "Blind seat 1 chose SQLite.",
            "Panelist 2 flagged migration risk.",
        ]
        for sample in leaks:
            self.assertTrue(
                grill_mod.detect_panel_leak_to_user(sample),
                f"Expected panel leak detection for {sample!r}",
            )

        # Normal technical questions do NOT false-trigger panel leak detection
        clean_qs = [
            "Should we verify the TLS certificate chain in CI?",
            "Which ML framework does your team maintain?",
            "Are you targeting an engineer or end-user workflow?",
        ]
        for q in clean_qs:
            self.assertEqual(
                grill_mod.detect_panel_leak_to_user(q),
                [],
                f"Unexpected panel leak for {q!r}",
            )

    def test_grill_blind_leak_tier_and_panel_leak_guards(self) -> None:
        cfg = ThinOrchConfig(mode="enforce", grill_enabled=True, jev_mode="off")
        cc = ClaudeCodeAdapter()
        sid = "grill-guard-1"
        cc.handle_payload(
            {"hook_event_name": "UserPromptSubmit", "session_id": sid, "prompt": "/grill-me on auth"},
            cfg=cfg,
        )

        # Leaked [grill-blind:] dispatch -> DENIED and NOT recorded
        leaked_sub = cc.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid,
                "tool_name": "Agent",
                "tool_input": {
                    "subagent_type": "analyst",
                    "model": "opus",
                    "prompt": "[grill-blind: round=1 role=analyst] Options:\n- OAuth2 (Recommended)\n- Cookies",
                },
            },
            cfg=cfg,
        )
        self.assertEqual(leaked_sub["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(grill_mod.get_status(sid)["completed_blind_seats"], [])

        # Downgraded [grill-blind:] dispatch -> DENIED and NOT recorded
        for bad_model in ("flash", "sonnet", "flash_lite", "haiku"):
            bad_sub = cc.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": sid,
                    "tool_name": "Agent",
                    "tool_input": {
                        "subagent_type": "analyst",
                        "model": bad_model,
                        "prompt": "[grill-blind: round=1 role=analyst] Analyze auth independently.",
                    },
                },
                cfg=cfg,
            )
            self.assertEqual(bad_sub["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(grill_mod.get_status(sid)["completed_blind_seats"], [])

        # Dispatch valid questioner + 2 clean flexible high-tier blind seats (ml + experimenter)
        for sub_in in (
            {"subagent_type": "analyst", "model": "opus", "prompt": "[grill-questioner: round=1 role=analyst] Ask hard questions."},
            {"subagent_type": "ml", "model": "opus", "prompt": "[grill-blind: round=1 role=ml] Assess fraud signals."},
            {"subagent_type": "experimenter", "model": "opus", "prompt": "[grill-blind: round=1 role=experimenter] Assess rollout risk."},
        ):
            out = cc.handle_payload(
                {"hook_event_name": "PreToolUse", "session_id": sid, "tool_name": "Agent", "tool_input": sub_in},
                cfg=cfg,
            )
            self.assertEqual(out, {})

        # Panel leak in AskUserQuestion -> DENIED even when seats are complete
        leaked_ask = cc.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid,
                "tool_name": "AskUserQuestion",
                "tool_input": {
                    "questions": [{"question": "ML says use neural nets; what do you prefer?"}]
                },
            },
            cfg=cfg,
        )
        self.assertEqual(leaked_ask["hookSpecificOutput"]["permissionDecision"], "deny")

        # Clean AskUserQuestion -> ALLOWED
        clean_ask = cc.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid,
                "tool_name": "AskUserQuestion",
                "tool_input": {
                    "questions": [{"question": "What latency SLA does login require?"}]
                },
            },
            cfg=cfg,
        )
        self.assertEqual(clean_ask, {})

    def test_non_grill_decision_gate_across_runtimes(self) -> None:
        cfg = ThinOrchConfig(mode="enforce", grill_enabled=True, jev_mode="off")
        runtimes = [
            (
                AntigravityAdapter(),
                "conversationId",
                "ask_question",
                "invoke_subagent",
                lambda role, model, prompt: {"TypeName": role, "Model": model, "Prompt": prompt},
                lambda out: out.get("decision") == "deny",
                lambda out: out.get("decision") == "allow",
                lambda post: bool(post.get("systemMessage")),
            ),
            (
                ClaudeCodeAdapter(),
                "session_id",
                "AskUserQuestion",
                "Agent",
                lambda role, model, prompt: {"subagent_type": role, "model": model, "prompt": prompt},
                lambda out: out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny",
                lambda out: out == {},
                lambda post: bool(post.get("hookSpecificOutput", {}).get("additionalContext")),
            ),
            (
                CodexAdapter(),
                "thread_id",
                "request_user_input",
                "spawn_agent",
                lambda role, model, prompt: {"agent_type": role, "model": model, "prompt": prompt},
                lambda out: out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny",
                lambda out: out == {},
                lambda post: bool(post.get("hookSpecificOutput", {}).get("additionalContext")),
            ),
        ]

        for adapter, id_key, q_tool, sub_tool, make_sub, is_denied, is_allowed, has_post_ctx in runtimes:
            sid = f"dec-gate-{adapter.runtime}"
            high_model = cfg.model_for_tier(adapter.runtime, "high")

            # 1. Trivial binary confirmations WITHOUT recommendation markers -> ALLOWED
            for pair in (("Yes", "No"), ("Approve", "Cancel"), ("Continue", "Stop"), ("Allow", "Deny"), ("Proceed", "Abort")):
                ok_bin = adapter.handle_payload(
                    {
                        "hook_event_name": "PreToolUse",
                        id_key: sid,
                        "tool_name": q_tool,
                        "tool_input": {
                            "questions": [
                                {
                                    "question": "Ready to proceed?",
                                    "options": [{"label": pair[0]}, {"label": pair[1]}],
                                }
                            ]
                        },
                    },
                    cfg=cfg,
                )
                self.assertTrue(is_allowed(ok_bin), f"{adapter.runtime} should allow trivial {pair}")

            # 2. Trivial Yes/No WITH (Recommended) or ➡️ -> DENIED (<2 blind seats)
            rec_bin = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {
                        "questions": [
                            {
                                "question": "Proceed?",
                                "options": [{"label": "Yes (Recommended)"}, {"label": "No"}],
                            }
                        ]
                    },
                },
                cfg=cfg,
            )
            self.assertTrue(is_denied(rec_bin), f"{adapter.runtime} must block (Recommended) without blind seats")

            # 3. Substantive 2+ options or inline Option A/B -> DENIED (<2 blind seats)
            opts_blocked = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {
                        "questions": [
                            {
                                "question": "Which queue backend?",
                                "options": [{"label": "Redis Streams"}, {"label": "SQS"}],
                            }
                        ]
                    },
                },
                cfg=cfg,
            )
            self.assertTrue(is_denied(opts_blocked))

            inline_blocked = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {"question": "Pick Option A: Redis or Option B: SQS?"},
                },
                cfg=cfg,
            )
            self.assertTrue(is_denied(inline_blocked))

            # 4. Leaked [decision-blind:] prompt -> DENIED and not recorded
            leaked_dec = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": sub_tool,
                    "tool_input": make_sub("analyst", high_model, "[decision-blind: role=analyst] ➡️ I recommend Redis."),
                },
                cfg=cfg,
            )
            self.assertTrue(is_denied(leaked_dec))
            self.assertEqual(grill_mod.get_status(sid)["decision_blind_seats"], [])

            # 5. Downgraded [decision-blind:] -> DENIED and not recorded
            for bad_model in ("flash", "sonnet", "flash_lite", "haiku"):
                bad_dec = adapter.handle_payload(
                    {
                        "hook_event_name": "PreToolUse",
                        id_key: sid,
                        "tool_name": sub_tool,
                        "tool_input": make_sub("analyst", bad_model, "[decision-blind: role=analyst] Compare queue backends."),
                    },
                    cfg=cfg,
                )
                self.assertTrue(is_denied(bad_dec))
            self.assertEqual(grill_mod.get_status(sid)["decision_blind_seats"], [])

            # 6. Dispatch 2 clean high-tier [decision-blind:] seats (analyst + engineer)
            for role in ("analyst", "engineer"):
                sub_ok = adapter.handle_payload(
                    {
                        "hook_event_name": "PreToolUse",
                        id_key: sid,
                        "tool_name": sub_tool,
                        "tool_input": make_sub(role, high_model, f"[decision-blind: role={role}] Evaluate queue backends for webhook retries."),
                    },
                    cfg=cfg,
                )
                self.assertTrue(is_allowed(sub_ok))
            self.assertEqual(grill_mod.get_status(sid)["decision_blind_seats"], ["analyst", "engineer"])

            # 7. Even with 2 blind seats, leaking their positions to user -> DENIED
            leak_to_user = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {
                        "questions": [
                            {
                                "question": "Analyst recommends Redis; which do you want?",
                                "options": [{"label": "Redis"}, {"label": "SQS"}],
                            }
                        ]
                    },
                },
                cfg=cfg,
            )
            self.assertTrue(is_denied(leak_to_user))

            # 8. Clean decision question -> ALLOWED
            clean_dec_q = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {
                        "questions": [
                            {
                                "question": "Which queue backend should we use? (Recommended)",
                                "options": [{"label": "Redis Streams (Recommended)"}, {"label": "SQS"}],
                            }
                        ]
                    },
                },
                cfg=cfg,
            )
            self.assertTrue(is_allowed(clean_dec_q))

            # 9. PostToolUse clears decision_blind_seats and emits reveal reminder
            post_dec = adapter.handle_payload(
                {
                    "hook_event_name": "PostToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {"questions": []},
                    "tool_response": "SQS",
                },
                cfg=cfg,
            )
            self.assertTrue(has_post_ctx(post_dec), f"{adapter.runtime} should emit PostToolUse reveal reminder")
            self.assertEqual(grill_mod.get_status(sid)["decision_blind_seats"], [])

            # 10. Next decision question is blocked again until 2 fresh blind seats run
            next_blocked = adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    id_key: sid,
                    "tool_name": q_tool,
                    "tool_input": {
                        "questions": [
                            {
                                "question": "Which DB?",
                                "options": [{"label": "Postgres"}, {"label": "SQLite"}],
                            }
                        ]
                    },
                },
                cfg=cfg,
            )
            self.assertTrue(is_denied(next_blocked))

    def test_same_turn_round2_denial_and_no_double_advance_across_runtimes(self) -> None:
        cfg = ThinOrchConfig(mode="enforce", grill_enabled=True, jev_mode="off")
        runtimes = [
            (
                ClaudeCodeAdapter(),
                "UserPromptSubmit",
                "session_id",
                "prompt",
                "AskUserQuestion",
                "Agent",
                lambda r: {"subagent_type": "verify", "model": "opus", "prompt": f"[grill-questioner: round={r} role=verify] probe"},
                lambda r, role: {"subagent_type": role, "model": "opus", "prompt": f"[grill-blind: round={r} role={role}] Evaluate independently."},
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
                lambda r, role: {"agent_type": role, "model": "gpt-5.4", "prompt": f"[grill-blind: round={r} role={role}] Evaluate independently."},
                lambda out: out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny",
                lambda out: out == {},
                "block",
            ),
            (
                AntigravityAdapter(),
                "PreInvocation",
                "conversationId",
                "lastUserInput",
                "ask_question",
                "invoke_subagent",
                lambda r: {"TypeName": "verify", "Model": "inherit", "Prompt": f"[grill-questioner: round={r} role=verify] probe"},
                lambda r, role: {"TypeName": role, "Model": "inherit", "Prompt": f"[grill-blind: round={r} role={role}] Evaluate independently."},
                lambda out: out.get("decision") == "deny",
                lambda out: out.get("decision") == "allow",
                "continue",
            ),
        ]

        for adapter, prompt_event, id_key, prompt_key, q_tool, sub_tool, make_q, make_b, is_denied, is_allowed, stop_decision in runtimes:
            sid = f"same-turn-r2-{adapter.runtime}"
            adapter.handle_payload(
                {"hook_event_name": prompt_event, id_key: sid, prompt_key: "/grill-me on queue design"},
                cfg=cfg,
            )

            # Complete Round 1 seats and Round 1 user question
            adapter.handle_payload({"hook_event_name": "PreToolUse", id_key: sid, "tool_name": sub_tool, "tool_input": make_q(1)}, cfg=cfg)
            adapter.handle_payload({"hook_event_name": "PreToolUse", id_key: sid, "tool_name": sub_tool, "tool_input": make_b(1, "analyst")}, cfg=cfg)
            adapter.handle_payload({"hook_event_name": "PreToolUse", id_key: sid, "tool_name": sub_tool, "tool_input": make_b(1, "engineer")}, cfg=cfg)
            self.assertTrue(is_allowed(adapter.handle_payload({"hook_event_name": "PreToolUse", id_key: sid, "tool_name": q_tool, "tool_input": {"questions": []}}, cfg=cfg)))

            # PostToolUse advances round to 2 and clears Round 1 seats immediately
            adapter.handle_payload(
                {"hook_event_name": "PostToolUse", id_key: sid, "tool_name": q_tool, "tool_input": {"questions": []}, "tool_response": "99.9% SLA"},
                cfg=cfg,
            )
            st_post = grill_mod.get_status(sid)
            self.assertEqual(st_post["round"], 2)
            self.assertEqual(st_post["completed_roles"], [])
            self.assertEqual(st_post["completed_blind_seats"], [])

            # Same-turn second question call MUST be DENIED until fresh Round 2 seats run
            same_turn_q2 = adapter.handle_payload(
                {"hook_event_name": "PreToolUse", id_key: sid, "tool_name": q_tool, "tool_input": {"questions": []}},
                cfg=cfg,
            )
            self.assertTrue(is_denied(same_turn_q2), f"{adapter.runtime} must deny same-turn Round 2 {q_tool}")

            # Next turn UserPromptSubmit / PreInvocation must NOT double-advance round (stays on Round 2)
            turn2 = adapter.handle_payload(
                {"hook_event_name": prompt_event, id_key: sid, prompt_key: "Continue with Round 2"},
                cfg=cfg,
            )
            self.assertTrue(turn2)
            st_turn2 = grill_mod.get_status(sid)
            self.assertEqual(st_turn2["round"], 2)
            self.assertFalse(st_turn2["asked_user"])

            # Stop valve still blocks plain-text questions on Round 2 once, then safety valve fires
            stop1 = adapter.handle_payload(
                {"hook_event_name": "Stop", id_key: sid, "last_assistant_message": "What retention window do you want?"},
                cfg=cfg,
            )
            self.assertEqual(stop1.get("decision"), stop_decision)
            stop2 = adapter.handle_payload(
                {"hook_event_name": "Stop", id_key: sid, "last_assistant_message": "What retention window do you want?"},
                cfg=cfg,
            )
            self.assertEqual(stop2, {})

    def test_blind_leak_markdown_bold_recommended_clause_internal_and_panel_leaks(self) -> None:
        # All 9+ markdown-bold, Recommended:, mid-sentence rec, and clause-internal user-answer cases
        leak_cases = [
            "Which backend fits best?\n**Options**:\n- Redis\n- SQS",
            "Which backend fits best?\n**Choices**:\n- Postgres\n- SQLite",
            "Which auth method fits best?\n**Alternatives**:\n- Magic links\n- Passkeys",
            "Which backend fits best?\n**Recommendation**: Use Redis Streams.",
            "Which backend fits best?\n**Recommended**: Redis Streams.",
            "Which backend fits best?\nRecommended: Redis Streams.",
            "Which backend fits best?\n**Main-agent pick**: Redis Streams.",
            "Which backend fits best?\n**User answered**: 99.9% SLA.",
            "Context: the user said they want low latency. Which backend fits best?",
            "Since the user chose Postgres. Which indexing strategy fits best?",
            "Given that user answered 99.9% SLA, what failover design fits?",
            "For this workload, I recommend Redis. What tradeoffs exist?",
            "Which backend fits best?\n__Options__:\n- Redis\n- SQS",
            "Which backend fits best?\n__Recommended__: Redis Streams.",
        ]
        for raw in leak_cases:
            leaks = grill_mod.detect_blind_leak(raw)
            self.assertTrue(leaks, f"Expected detect_blind_leak to catch {raw!r}")
            cleaned = grill_mod.sanitize_question_blind(raw)
            self.assertEqual(
                grill_mod.detect_blind_leak(cleaned),
                [],
                f"Expected clean sanitized output for {raw!r}, got {cleaned!r}",
            )

        # Decision gate must trigger on Recommended: and markdown-bold recommendation/options headers
        for q_text in (
            "**Recommendation**: Use Redis.",
            "**Recommended**: Use Redis.",
            "Recommended: Use Redis.",
            "**Main-agent pick**: Redis",
            "**Options**:\n- Redis\n- SQS",
            "**Choices**:\n- A\n- B",
            "**Alternatives**:\n- A\n- B",
        ):
            trig, _ = grill_mod.should_trigger_decision_gate({"question": q_text})
            self.assertTrue(trig, f"Expected decision gate to trigger for {q_text!r}")

        # Panel leak detection: curly apostrophes, numbered roles/seats, optional adverbs
        panel_leaks = [
            "Verify\u2019s position is to keep the monolith.",
            "The panel\u2019s verdict is SQLite.",
            "Seat 1\u2019s pick is Redis.",
            "Analyst 1 recommends Postgres.",
            "Seat 1 recommends Redis.",
            "Analyst strongly recommends Postgres.",
            "Analyst 1 strongly recommends Postgres.",
            "Seat 1 strongly recommends Redis.",
            "The panel strongly recommends Redis.",
            "Seat 2: use SQS.",
            "Analyst 2: use Postgres.",
        ]
        for sample in panel_leaks:
            self.assertTrue(
                grill_mod.detect_panel_leak_to_user(sample),
                f"Expected detect_panel_leak_to_user to catch {sample!r}",
            )
        self.assertEqual(
            grill_mod.detect_panel_leak_to_user("Can a passenger change seat 1 to seat 2?"),
            [],
        )

    def test_non_high_subagent_type_cannot_bypass_via_grill_tag_role(self) -> None:
        cfg = ThinOrchConfig(mode="enforce", grill_enabled=True, jev_mode="off")
        cc = ClaudeCodeAdapter()
        sid = "non-high-override-cc"
        cc.handle_payload(
            {"hook_event_name": "UserPromptSubmit", "session_id": sid, "prompt": "/grill-me on storage"},
            cfg=cfg,
        )

        for non_high in ("builder", "finder", "recon", "scout", "browser", "image-generator"):
            out = cc.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": sid,
                    "tool_name": "Agent",
                    "tool_input": {
                        "subagent_type": non_high,
                        "model": "opus",
                        "prompt": "[grill-blind: round=1 role=analyst] Evaluate storage independently.",
                    },
                },
                cfg=cfg,
            )
            self.assertEqual(
                out.get("hookSpecificOutput", {}).get("permissionDecision"),
                "deny",
                f"Expected non-high subagent_type={non_high!r} to be denied",
            )

        st = grill_mod.get_status(sid)
        self.assertEqual(st["completed_roles"], [])
        self.assertEqual(st["completed_blind_seats"], [])
        self.assertEqual(st["decision_blind_seats"], [])

        # Also verify non-grill decision gate rejects non-high TypeName/agent_type override
        cx = CodexAdapter()
        cx_sid = "non-high-override-cx"
        out_cx = cx.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "thread_id": cx_sid,
                "tool_name": "spawn_agent",
                "tool_input": {
                    "agent_type": "scout",
                    "model": "gpt-5.4",
                    "prompt": "[decision-blind: role=analyst] Evaluate queue backends.",
                },
            },
            cfg=cfg,
        )
        self.assertEqual(out_cx.get("hookSpecificOutput", {}).get("permissionDecision"), "deny")
        self.assertEqual(grill_mod.get_status(cx_sid)["decision_blind_seats"], [])

    def test_warn_mode_grill_subagent_resets_inline_counters(self) -> None:
        cfg = ThinOrchConfig(mode="warn", grill_enabled=True, jev_mode="off", max_inline_calls=2)
        cc = ClaudeCodeAdapter()
        sid = "warn-reset-cc"
        cc.handle_payload(
            {"hook_event_name": "UserPromptSubmit", "session_id": sid, "prompt": "/grill-me on auth"},
            cfg=cfg,
        )
        # Perform 2 inline calls so inline_calls == 2
        for idx in range(2):
            cc.handle_payload(
                {"hook_event_name": "PreToolUse", "session_id": sid, "tool_name": "Bash", "tool_input": {"command": f"echo {idx}"}},
                cfg=cfg,
            )
            cc.handle_payload(
                {"hook_event_name": "PostToolUse", "session_id": sid, "tool_name": "Bash", "tool_input": {"command": f"echo {idx}"}, "tool_response": "ok"},
                cfg=cfg,
            )
        self.assertEqual(read_state(sid)["inline_calls"], 2)

        # Dispatch subagent that triggers grill warn (blind leak in warn mode)
        warn_out = cc.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid,
                "tool_name": "Agent",
                "tool_input": {
                    "subagent_type": "analyst",
                    "model": "opus",
                    "prompt": "[grill-blind: round=1 role=analyst] Options:\n- OAuth2\n- Cookies",
                },
            },
            cfg=cfg,
        )
        self.assertNotIn("permissionDecision", warn_out.get("hookSpecificOutput", {}))
        self.assertIn("blind-seat leak", warn_out.get("hookSpecificOutput", {}).get("additionalContext", ""))
        st_after = read_state(sid)
        self.assertEqual(st_after["inline_calls"], 0)
        self.assertEqual(st_after["inline_tokens"], 0)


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

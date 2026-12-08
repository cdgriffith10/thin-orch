from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thin_orch.adapters.antigravity import AntigravityAdapter
from thin_orch.adapters.claude_code import ClaudeCodeAdapter
from thin_orch.adapters.codex import CodexAdapter
from thin_orch.cli import main
from thin_orch.core.config import (
    ThinOrchConfig,
    config_path,
    load_config,
    resolve_delegation_profile,
    save_tuned_config,
)
from thin_orch.core.dispatcher import (
    MAX_TASKS,
    dispatch_prompt,
    is_unstructured_long_prompt,
    score_task,
    should_skip_prompt,
    split_prompt_tasks,
)
from thin_orch.core.policy import evaluate_subagent_routing
from thin_orch.installers import codex as codex_installer_mod


class TestTunerAndConfig(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_env = {
            k: os.environ.get(k)
            for k in ("HOME", "THIN_ORCH_HOME", "THIN_ORCH_CONFIG", "TYPESAFE_API_KEY")
        }
        self.home = Path(self._tmp.name)
        os.environ["HOME"] = str(self.home)
        os.environ["THIN_ORCH_HOME"] = str(self.home / ".local" / "share" / "thin-orch")
        os.environ.pop("THIN_ORCH_CONFIG", None)
        os.environ.pop("TYPESAFE_API_KEY", None)

    def tearDown(self) -> None:
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_tuner_curve_knots_and_strict_zero_at_one(self) -> None:
        expected = [
            (0.0, 10, 12000, 1.01, "off"),
            (0.25, 5, 5000, 0.75, "advisory"),
            (0.5, 2, 2000, 0.5, "standard"),
            (0.75, 1, 1000, 0.25, "imperative"),
            (0.8, 1, 800, 0.2, "imperative"),
            (1.0, 0, 0, 0.05, "imperative"),
        ]
        for level, exp_k, exp_s, exp_theta, exp_strength in expected:
            prof = resolve_delegation_profile(level)
            self.assertEqual(prof.max_inline_calls, exp_k, f"level={level}")
            self.assertEqual(prof.max_inline_tokens, exp_s, f"level={level}")
            self.assertEqual(prof.read_preflight_max_tokens, exp_s, f"level={level}")
            self.assertAlmostEqual(prof.auto_dispatch_threshold, exp_theta, places=4)
            self.assertEqual(prof.directive_strength, exp_strength)

        # At 1.0 (strict thin orchestrator): k=0 and S=0 are enforced even through load_config + PreToolUse
        cpath, _ = save_tuned_config(1.0)
        cfg = load_config(cpath)
        self.assertEqual(cfg.max_inline_calls, 0)
        self.assertEqual(cfg.max_inline_tokens, 0)

        adapter = ClaudeCodeAdapter()
        res = adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "strict-1",
                "tool_name": "Grep",
                "tool_input": {"pattern": "foo"},
            },
            cfg=cfg,
        )
        self.assertEqual(res["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_save_tuned_config_preserves_existing_keys(self) -> None:
        cpath = config_path()
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(
            json.dumps(
                {
                    "mode": "warn",
                    "model_routing_disabled_runtimes": ["claude_code"],
                    "custom_user_key": {"nested": True},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        save_tuned_config(0.8)
        persisted = json.loads(cpath.read_text(encoding="utf-8"))
        self.assertEqual(persisted["mode"], "warn")
        self.assertEqual(persisted["model_routing_disabled_runtimes"], ["claude_code"])
        self.assertEqual(persisted["custom_user_key"], {"nested": True})
        self.assertEqual(persisted["delegation_level"], 0.8)
        # Derived keys are NOT materialized so subsequent tune calls stay dynamic
        for derived_key in ("max_inline_calls", "max_inline_tokens", "read_preflight_max_tokens", "auto_dispatch_threshold"):
            self.assertNotIn(derived_key, persisted)
        loaded = load_config(cpath)
        self.assertEqual(loaded.max_inline_calls, 1)
        self.assertEqual(loaded.max_inline_tokens, 800)
        self.assertAlmostEqual(loaded.auto_dispatch_threshold, 0.2)

    def test_cli_tune_show_and_invalid_bounds(self) -> None:
        # tune 0.8 persists config and prints derived thresholds + polarity
        out = io.StringIO()
        with redirect_stdout(out):
            rc = main(["tune", "0.8"])
        self.assertEqual(rc, 0)
        txt = out.getvalue()
        self.assertIn("delegation_level=0.8", txt)
        self.assertIn("k=1", txt)
        self.assertIn("S=800", txt)
        self.assertIn("auto_dispatch_threshold=0.2", txt)
        self.assertIn("0.0 = fewer agents", txt)

        # tune --show --json reads active config without mutating
        out_json = io.StringIO()
        with redirect_stdout(out_json):
            rc_show = main(["tune", "--show", "--json"])
        self.assertEqual(rc_show, 0)
        payload = json.loads(out_json.getvalue())
        self.assertFalse(payload["saved"])
        self.assertEqual(payload["delegation_level"], 0.8)
        self.assertEqual(payload["k"], 1)
        self.assertEqual(payload["S"], 800)
        self.assertAlmostEqual(payload["auto_dispatch_threshold"], 0.2)

        # Invalid bounds return exit code 2 without modifying config
        for bad in ("-0.1", "1.5", "nan"):
            err = io.StringIO()
            with redirect_stderr(err):
                rc_bad = main(["tune", bad])
            self.assertEqual(rc_bad, 2, f"expected exit 2 for {bad}")
            self.assertIn("between 0.0 and 1.0", err.getvalue())

        self.assertEqual(load_config().delegation_level, 0.8)


class TestCodexStatusAndDoctor(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_env = {k: os.environ.get(k) for k in ("HOME", "THIN_ORCH_HOME", "THIN_ORCH_CONFIG")}
        self.home = Path(self._tmp.name)
        os.environ["HOME"] = str(self.home)
        os.environ["THIN_ORCH_HOME"] = str(self.home / ".local" / "share" / "thin-orch")
        os.environ.pop("THIN_ORCH_CONFIG", None)

    def tearDown(self) -> None:
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_codex_status_checks_hooks_and_config_toml_with_fallback(self) -> None:
        self.assertEqual(main(["install", "--runtime", "codex"]), 0)
        inst = codex_installer_mod.CodexInstaller()

        # Missing config.toml -> codex_hooks is None, hooks_registered is True
        st_missing = inst.status()
        self.assertTrue(st_missing["installed"])
        self.assertTrue(st_missing["hooks_registered"])
        self.assertEqual(
            st_missing["registered_events"],
            ["PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop"],
        )
        self.assertIsNone(st_missing["codex_hooks"])

        # [features] codex_hooks = true detected via tomllib and regex fallback
        cfg_toml = self.home / ".codex" / "config.toml"
        cfg_toml.write_text("[features]\nmulti_agent = true\ncodex_hooks = true\n", encoding="utf-8")
        self.assertTrue(inst.status()["codex_hooks"])

        with mock.patch.object(codex_installer_mod, "tomllib", None):
            self.assertTrue(inst.status()["codex_hooks"])
            cfg_toml.write_text("[other]\ncodex_hooks = true\n[features]\ncodex_hooks = false\n", encoding="utf-8")
            self.assertFalse(inst.status()["codex_hooks"])

        # Partial hooks.json registration (missing UserPromptSubmit) reports installed=False
        hooks_path = self.home / ".codex" / "hooks.json"
        doc = json.loads(hooks_path.read_text(encoding="utf-8"))
        doc["hooks"].pop("UserPromptSubmit", None)
        hooks_path.write_text(json.dumps(doc), encoding="utf-8")
        st_partial = inst.status()
        self.assertFalse(st_partial["installed"])
        self.assertFalse(st_partial["hooks_registered"])

    def test_doctor_and_status_report_tuner_and_codex_hooks(self) -> None:
        self.assertEqual(main(["install", "--runtime", "codex"]), 0)
        (self.home / ".codex" / "config.toml").write_text("[features]\ncodex_hooks = true\n", encoding="utf-8")
        cpath, _ = save_tuned_config(0.8)
        raw = json.loads(cpath.read_text(encoding="utf-8"))
        raw["model_routing_disabled_runtimes"] = ["claude_code"]
        cpath.write_text(json.dumps(raw, indent=2), encoding="utf-8")

        doc_out = io.StringIO()
        with redirect_stdout(doc_out):
            rc_doc = main(["doctor", "--runtime", "codex"])
        self.assertEqual(rc_doc, 0)
        doc_txt = doc_out.getvalue()
        self.assertIn("delegation_level=0.8", doc_txt)
        self.assertIn("auto_dispatch_threshold=0.2", doc_txt)
        self.assertIn("jev_mode=auto", doc_txt)
        self.assertIn("model_routing_disabled_runtimes: claude_code", doc_txt)
        self.assertIn("codex_hooks=enabled", doc_txt)

        st_out = io.StringIO()
        with redirect_stdout(st_out):
            rc_st = main(["status"])
        self.assertEqual(rc_st, 0)
        st_txt = st_out.getvalue()
        self.assertIn("delegation_level=0.8", st_txt)
        self.assertIn("auto_dispatch_threshold=0.2", st_txt)
        self.assertIn("jev_mode=auto", st_txt)
        self.assertIn("model_routing_disabled_runtimes=claude_code", st_txt)
        self.assertIn("codex_hooks=enabled", st_txt)


class TestRoutingDisableAndPreRewrite(unittest.TestCase):
    def test_model_routing_disabled_runtimes_allows_claude_without_rewrite(self) -> None:
        cfg = ThinOrchConfig(model_routing=True, model_routing_disabled_runtimes=("claude_code",))
        adapter = ClaudeCodeAdapter()
        # Recon without model on claude_code is NOT rewritten or denied when disabled
        res = adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-disabled",
                "tool_name": "Agent",
                "tool_input": {"subagent_type": "recon", "prompt": "find callers", "effort": "high"},
            },
            cfg=cfg,
        )
        self.assertEqual(res, {})

        # Alias "claude" also respects "claude_code" in disabled runtimes
        dec, _ = evaluate_subagent_routing(
            role_or_type="builder",
            prompt="edit file",
            requested_model="haiku",
            last_user_prompt="",
            runtime="claude",
            cfg=cfg,
            tool_name="Agent",
            tool_input={"subagent_type": "builder", "model": "haiku"},
            denied_hashes=[],
        )
        self.assertEqual(dec.action, "allow")

        # Other runtimes still enforce routing
        dec_ag, _ = evaluate_subagent_routing(
            role_or_type="builder",
            prompt="edit file",
            requested_model="flash_lite",
            last_user_prompt="",
            runtime="antigravity",
            cfg=cfg,
            tool_name="invoke_subagent",
            tool_input={"TypeName": "builder", "Model": "flash_lite"},
            denied_hashes=[],
        )
        self.assertEqual(dec_ag.action, "deny")

    def test_claude_format_pre_rewrite_preserves_effort_and_extra_keys(self) -> None:
        adapter = ClaudeCodeAdapter()
        tool_input = {
            "subagent_type": "recon",
            "prompt": "scan repo",
            "description": "Scan repo",
            "effort": "medium",
            "isolation": "worktree",
            "run_in_background": True,
        }
        res = adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-preserve",
                "tool_name": "Agent",
                "tool_input": tool_input,
            },
            cfg=ThinOrchConfig(model_routing=True, model_routing_disabled_runtimes=()),
        )
        updated = res["hookSpecificOutput"]["updatedInput"]
        self.assertEqual(updated["model"], "haiku")
        self.assertEqual(updated["effort"], "medium")
        self.assertEqual(updated["description"], "Scan repo")
        self.assertEqual(updated["isolation"], "worktree")
        self.assertIs(updated["run_in_background"], True)


class TestDispatcherAndAdapters(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_env = {k: os.environ.get(k) for k in ("HOME", "THIN_ORCH_HOME", "TYPESAFE_API_KEY")}
        os.environ["HOME"] = self._tmp.name
        os.environ["THIN_ORCH_HOME"] = str(Path(self._tmp.name) / "thin-orch-data")
        os.environ.pop("TYPESAFE_API_KEY", None)

    def tearDown(self) -> None:
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_stage0_skip_split_and_score(self) -> None:
        cfg_default = ThinOrchConfig()
        self.assertTrue(should_skip_prompt("", is_subagent=False, cfg=cfg_default))
        self.assertTrue(should_skip_prompt("implement auth", is_subagent=True, cfg=cfg_default))
        self.assertTrue(should_skip_prompt("/compact", is_subagent=False, cfg=cfg_default))
        self.assertTrue(should_skip_prompt("sounds good!", is_subagent=False, cfg=cfg_default))
        self.assertTrue(should_skip_prompt("implement auth", is_subagent=False, cfg=ThinOrchConfig(delegation_level=0.0)))
        self.assertFalse(should_skip_prompt("implement auth", is_subagent=False, cfg=cfg_default))

        # Split numbered list while preserving fenced code blocks and capping at MAX_TASKS
        prompt = (
            "1. Implement `foo` with ```python\n1. not a task\n```\n"
            "2. Fix parser edge cases\n"
            "3. Update CLI flags\n"
            "4. Add unit tests\n"
            "5. Audit telemetry\n"
            "6. Clean docs"
        )
        slices = split_prompt_tasks(prompt)
        self.assertEqual(len(slices), MAX_TASKS)
        self.assertIn("```python\n1. not a task\n```", slices[0])
        self.assertIn("Clean docs", slices[-1])

        # Compound imperative splits on orchestration verbs (publish, deploy, wire, etc.)
        compound = split_prompt_tasks("audit thin-orch hooks and publish blog post to drake-site")
        self.assertEqual(compound, ["audit thin-orch hooks", "publish blog post to drake-site"])

        # Stage 0 scoring
        web = score_task("Search online for latest Python 3.14 release notes")
        self.assertEqual(web.fast_role, "finder")
        self.assertGreaterEqual(web.score, 0.90)
        self.assertFalse(web.needs_jev)

        lookup = score_task("count all occurrences of thin_orch")
        self.assertEqual(lookup.fast_role, "recon")
        self.assertEqual(lookup.fast_tier, "fast")
        self.assertAlmostEqual(lookup.score, 0.30)

        heavy = score_task("implement the config parser")
        self.assertGreaterEqual(heavy.score, 0.65)
        self.assertTrue(heavy.needs_jev)

    def test_long_unstructured_prompt_triggers_scout_triage(self) -> None:
        long_prompt = ("please inspect this narrative specification carefully " * 40).strip()
        self.assertGreater(len(long_prompt), 1500)
        slices = split_prompt_tasks(long_prompt)
        self.assertTrue(is_unstructured_long_prompt(long_prompt, slices))

        plan = dispatch_prompt(
            long_prompt,
            runtime="claude_code",
            cfg=ThinOrchConfig(delegation_level=0.8, auto_dispatch_threshold=0.2, jev_mode="off"),
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.tasks[0].role, "recon")
        self.assertEqual(plan.tasks[0].model, "haiku")
        self.assertEqual(plan.tasks[0].source, "stage0")

        # When scout is explicitly enabled in allowed_roles, triage uses scout
        plan_scout = dispatch_prompt(
            long_prompt,
            runtime="claude_code",
            cfg=ThinOrchConfig(
                delegation_level=0.8,
                auto_dispatch_threshold=0.2,
                jev_mode="off",
                allowed_roles=("scout",),
            ),
        )
        assert plan_scout is not None
        self.assertEqual(plan_scout.tasks[0].role, "scout")

    def test_parallel_jev_mock_and_timeout_fail_open_fallback(self) -> None:
        cfg = ThinOrchConfig(
            delegation_level=0.8,
            auto_dispatch_threshold=0.2,
            jev_mode="on",
            jev_timeout_s=0.15,
        )
        prompt = "1. Implement the HTTP router\n2. Verify the statistical loss formula"
        active_threads: list[int] = []
        lock = threading.Lock()
        barrier = threading.Barrier(2, timeout=1.0)

        def fake_post(url: str, key: str, body: dict, timeout_s: float) -> tuple[int, str]:
            with lock:
                active_threads.append(threading.get_ident())
            barrier.wait()  # Proves both tasks run concurrently in ThreadPoolExecutor
            state = body["state"]
            if "HTTP router" in state:
                ans = {"role": {"choice": "builder"}, "subrole": {"choice": "builder-edge"}, "mode": {"choice": "single"}, "n": {"choice": "1"}}
            else:
                ans = {"role": {"choice": "verify"}, "subrole": {"choice": "none"}, "mode": {"choice": "single"}, "n": {"choice": "1"}}
            return 200, json.dumps({"answers": ans})

        plan = dispatch_prompt(
            prompt,
            runtime="claude_code",
            cfg=cfg,
            post_fn=fake_post,
            api_key="test-key-123",
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(len(set(active_threads)), 2)
        self.assertEqual(plan.source, "jev")
        self.assertEqual([t.role for t in plan.tasks], ["builder", "verify"])
        self.assertEqual(plan.tasks[0].subroles, ("builder-edge",))
        self.assertEqual([t.model for t in plan.tasks], ["sonnet", "opus"])

        # Timeout fail-open fallback returns deterministic heuristic plan cleanly
        def timeout_post(url: str, key: str, body: dict, timeout_s: float) -> tuple[int, str]:
            raise TimeoutError("simulated socket timeout")

        plan_fb = dispatch_prompt(
            prompt,
            runtime="codex",
            cfg=cfg,
            post_fn=timeout_post,
            api_key="test-key-123",
        )
        self.assertIsNotNone(plan_fb)
        assert plan_fb is not None
        self.assertEqual(plan_fb.source, "fallback")
        self.assertEqual(len(plan_fb.tasks), 2)
        self.assertIn('spawn_agent(agent_type="', plan_fb.directive)

        # Future-level timeout when post_fn stalls past jev_timeout_s + 0.2
        cfg_fast_to = ThinOrchConfig(
            delegation_level=0.8,
            auto_dispatch_threshold=0.2,
            jev_mode="on",
            jev_timeout_s=0.05,
        )

        def stall_post(url: str, key: str, body: dict, timeout_s: float) -> tuple[int, str]:
            time.sleep(0.8)
            return 200, "{}"

        plan_stall = dispatch_prompt(
            "Implement the HTTP router",
            runtime="codex",
            cfg=cfg_fast_to,
            post_fn=stall_post,
            api_key="test-key-123",
        )
        self.assertIsNotNone(plan_stall)
        assert plan_stall is not None
        self.assertEqual(plan_stall.source, "fallback")

    def test_user_prompt_submit_adapter_schemas_and_dedupe(self) -> None:
        cfg = ThinOrchConfig(delegation_level=0.8, auto_dispatch_threshold=0.2, jev_mode="off")
        prompt = "Implement feature X and write unit tests for edge cases"

        # Claude Code schema + dedupe
        cc = ClaudeCodeAdapter()
        out_cc = cc.handle_payload(
            {"hook_event_name": "UserPromptSubmit", "session_id": "ups-cc", "prompt": prompt},
            cfg=cfg,
        )
        self.assertEqual(out_cc["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit")
        self.assertIn("[thin-orch/auto-dispatch", out_cc["hookSpecificOutput"]["additionalContext"])
        self.assertIn("Agent(subagent_type=", out_cc["hookSpecificOutput"]["additionalContext"])

        # Duplicate identical prompt is deduped cleanly
        out_cc_dup = cc.handle_payload(
            {"hook_event_name": "UserPromptSubmit", "session_id": "ups-cc", "prompt": prompt},
            cfg=cfg,
        )
        self.assertEqual(out_cc_dup, {})

        # Codex schema
        cx = CodexAdapter()
        out_cx = cx.handle_payload(
            {"hook_event_name": "UserPromptSubmit", "thread_id": "ups-cx", "prompt": prompt},
            cfg=cfg,
        )
        self.assertEqual(out_cx["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit")
        self.assertIn("spawn_agent(", out_cx["hookSpecificOutput"]["additionalContext"])

        # Antigravity schema: UserPromptSubmit returns {} (no injectSteps); PreInvocation emits injectSteps
        ag = AntigravityAdapter()
        out_ag_ups = ag.handle_payload(
            {"hook_event_name": "UserPromptSubmit", "conversationId": "ups-ag", "prompt": prompt},
            cfg=cfg,
        )
        self.assertEqual(out_ag_ups, {})

        out_ag = ag.handle_payload(
            {"hook_event_name": "PreInvocation", "conversationId": "ups-ag", "lastUserInput": prompt},
            cfg=cfg,
        )
        steps = out_ag["injectSteps"]
        self.assertEqual(len(steps), 1)
        msg = steps[0]["systemMessage"]["systemMessage"]
        self.assertIn('TypeName="', msg)
        self.assertNotIn("[jev-routed:", msg)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thin_orch.core.config import ThinOrchConfig
from thin_orch.core.policy import (
    check_web_isolation,
    evaluate_inline_gate,
    evaluate_subagent_routing,
    is_control_plane_exempt,
)


class TestPolicyEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = ThinOrchConfig()

    def test_inline_call_boundaries_k_1_2_3(self) -> None:
        # k=0 (1st call) -> allow
        d0, h0 = evaluate_inline_gate(
            tool_name="read_file",
            tool_input={"path": "a.py"},
            inline_calls=0,
            inline_tokens=0,
            denied_hashes=[],
            is_subagent=False,
            runtime="antigravity",
            cfg=self.cfg,
        )
        self.assertEqual(d0.action, "allow")
        self.assertIsNone(h0)

        # k=1 (2nd call) -> allow
        d1, h1 = evaluate_inline_gate(
            tool_name="read_file",
            tool_input={"path": "b.py"},
            inline_calls=1,
            inline_tokens=500,
            denied_hashes=[],
            is_subagent=False,
            runtime="antigravity",
            cfg=self.cfg,
        )
        self.assertEqual(d1.action, "allow")
        self.assertIsNone(h1)

        # k=2 (3rd call) -> deny-once
        d2, h2 = evaluate_inline_gate(
            tool_name="read_file",
            tool_input={"path": "c.py"},
            inline_calls=2,
            inline_tokens=500,
            denied_hashes=[],
            is_subagent=False,
            runtime="antigravity",
            cfg=self.cfg,
        )
        self.assertEqual(d2.action, "deny")
        self.assertIsNotNone(h2)

        # Retry circuit breaker: exact same call passes once h2 is recorded
        d2_retry, h2_retry = evaluate_inline_gate(
            tool_name="read_file",
            tool_input={"path": "c.py"},
            inline_calls=2,
            inline_tokens=500,
            denied_hashes=[h2],
            is_subagent=False,
            runtime="antigravity",
            cfg=self.cfg,
        )
        self.assertEqual(d2_retry.action, "allow")
        self.assertEqual(d2_retry.reason_code, "retry_circuit_breaker")
        self.assertIsNone(h2_retry)

    def test_inline_token_boundaries_1999_2000_2001(self) -> None:
        for toks, expected in ((1999, "allow"), (2000, "allow"), (2001, "deny")):
            dec, _ = evaluate_inline_gate(
                tool_name="grep_search",
                tool_input={"query": "foo"},
                inline_calls=1,
                inline_tokens=toks,
                denied_hashes=[],
                is_subagent=False,
                runtime="antigravity",
                cfg=self.cfg,
            )
            self.assertEqual(dec.action, expected, f"tokens={toks}")

    def test_warn_and_audit_modes_never_deny(self) -> None:
        for mode in ("warn", "audit"):
            cfg = ThinOrchConfig(mode=mode)
            dec, h = evaluate_inline_gate(
                tool_name="Read",
                tool_input={"file_path": "foo.py"},
                inline_calls=5,
                inline_tokens=9000,
                denied_hashes=[],
                is_subagent=False,
                runtime="claude_code",
                cfg=cfg,
            )
            self.assertEqual(dec.action, mode)
            self.assertIsNone(h)

    def test_control_plane_exemptions(self) -> None:
        self.assertTrue(
            is_control_plane_exempt(
                "read_file",
                {"path": "/tmp/scratch/GOAL.md"},
                self.cfg,
                control_dirs=["/tmp/scratch"],
            )
        )
        self.assertFalse(is_control_plane_exempt("read_file", {"path": "/tmp/scratch/GOAL.md"}, self.cfg))
        self.assertFalse(is_control_plane_exempt("Edit", {"file_path": "/x/CASE.md"}, self.cfg))
        self.assertTrue(
            is_control_plane_exempt(
                "Edit",
                {"file_path": "/x/CASE.md"},
                self.cfg,
                control_dirs=["/x"],
            )
        )
        self.assertTrue(is_control_plane_exempt("ask_question", {}, self.cfg))
        self.assertTrue(is_control_plane_exempt("Bash", {"command": "git status -sb"}, self.cfg))
        self.assertTrue(is_control_plane_exempt("Bash", {"command": "thin-orch status"}, self.cfg))
        # Non-portable or chained shell commands are NOT exempt
        self.assertFalse(is_control_plane_exempt("run_command", {"CommandLine": "jev-route fix bug"}, self.cfg))
        self.assertFalse(is_control_plane_exempt("Bash", {"command": "lab next my-study --json"}, self.cfg))
        self.assertFalse(is_control_plane_exempt("Bash", {"command": "git status && cat big.log"}, self.cfg))
        self.assertFalse(is_control_plane_exempt("Read", {"file_path": "src/app.py"}, self.cfg))

    def test_three_tier_model_routing_and_grill_protection(self) -> None:
        # Block downgrading builder or finder to fast tier
        for role in ("builder", "finder"):
            dec, _ = evaluate_subagent_routing(
                role_or_type=role,
                prompt="do work",
                requested_model="haiku",
                last_user_prompt="",
                runtime="claude_code",
                cfg=self.cfg,
                tool_name="Agent",
                tool_input={"subagent_type": role, "model": "haiku"},
                denied_hashes=[],
            )
            self.assertEqual(dec.action, "deny")
            self.assertEqual(dec.reason_code, "model_downgrade_blocked")

        # Grill tags MUST NEVER be downgraded even if prompt mentions haiku/sonnet
        for tag in ("[grill-questioner: scope]", "[grill-blind: check]"):
            for bad_model in ("haiku", "sonnet", "flash_lite", "flash"):
                dec, _ = evaluate_subagent_routing(
                    role_or_type="general",
                    prompt=f"{tag} inspect design",
                    requested_model=bad_model,
                    last_user_prompt="use haiku please",
                    runtime="claude_code",
                    cfg=self.cfg,
                    tool_name="Agent",
                    tool_input={"prompt": tag, "model": bad_model},
                    denied_hashes=[],
                )
                self.assertEqual(dec.action, "deny")
                self.assertEqual(dec.reason_code, "model_downgrade_blocked")

        # Explicit user model request honored for non-grill roles
        dec_usr, _ = evaluate_subagent_routing(
            role_or_type="recon",
            prompt="check repo",
            requested_model="opus",
            last_user_prompt="Please use opus for this recon sweep",
            runtime="claude_code",
            cfg=self.cfg,
            tool_name="Agent",
            tool_input={"subagent_type": "recon", "model": "opus"},
            denied_hashes=[],
        )
        self.assertEqual(dec_usr.action, "allow")
        self.assertEqual(dec_usr.reason_code, "user_override")

    def test_web_isolation(self) -> None:
        # Main blocked on web tools & external curl
        self.assertEqual(
            check_web_isolation(
                "WebSearch", {"query": "python"}, is_subagent=False, agent_role="", runtime="claude_code", cfg=self.cfg
            ).action,
            "deny",
        )
        self.assertEqual(
            check_web_isolation(
                "Bash", {"command": "curl -s https://example.com"}, is_subagent=False, agent_role="", runtime="claude_code", cfg=self.cfg
            ).action,
            "deny",
        )
        # Localhost curl allowed
        self.assertIsNone(
            check_web_isolation(
                "Bash", {"command": "curl -s http://127.0.0.1:8080/health"}, is_subagent=False, agent_role="", runtime="claude_code", cfg=self.cfg
            )
        )
        self.assertIsNone(
            check_web_isolation(
                "Bash", {"command": "curl -s http://localhost:3000/api"}, is_subagent=False, agent_role="", runtime="claude_code", cfg=self.cfg
            )
        )
        self.assertIsNone(
            check_web_isolation(
                "Bash", {"command": "curl -s http://[::1]:8000/"}, is_subagent=False, agent_role="", runtime="claude_code", cfg=self.cfg
            )
        )
        # Non-finder subagent blocked; finder subagent allowed
        self.assertEqual(
            check_web_isolation(
                "search_web", {"query": "x"}, is_subagent=True, agent_role="recon", runtime="antigravity", cfg=self.cfg
            ).action,
            "deny",
        )
        self.assertIsNone(
            check_web_isolation(
                "search_web", {"query": "x"}, is_subagent=True, agent_role="finder", runtime="antigravity", cfg=self.cfg
            )
        )


if __name__ == "__main__":
    unittest.main()

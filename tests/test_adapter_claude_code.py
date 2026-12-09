from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thin_orch.adapters.claude_code import ClaudeCodeAdapter


class TestClaudeCodeAdapter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_env = {k: os.environ.get(k) for k in ("HOME", "THIN_ORCH_HOME")}
        os.environ["HOME"] = self._tmp.name
        os.environ["THIN_ORCH_HOME"] = str(Path(self._tmp.name) / "thin-orch-data")
        self.adapter = ClaudeCodeAdapter()

    def tearDown(self) -> None:
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_read_preflight_guard(self) -> None:
        big_file = Path(self._tmp.name) / "large.py"
        big_file.write_text("\n".join(f"line_{i} = 'x' * 50" for i in range(400)), encoding="utf-8")

        # Full Read denied once
        res = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-1",
                "tool_name": "Read",
                "tool_input": {"file_path": str(big_file)},
            }
        )
        self.assertEqual(res["hookSpecificOutput"]["permissionDecision"], "deny")

        # Small limit slice allowed immediately
        res_slice = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-1",
                "tool_name": "Read",
                "tool_input": {"file_path": str(big_file), "offset": 1, "limit": 25},
            }
        )
        self.assertEqual(res_slice, {})

        # Exact retry of full Read allowed via circuit breaker
        res_retry = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-1",
                "tool_name": "Read",
                "tool_input": {"file_path": str(big_file)},
            }
        )
        self.assertEqual(res_retry, {})

        # Large image file allowed on fresh session (vision tokens = 1590 <= 2000)
        png = Path(self._tmp.name) / "shot.png"
        png.write_bytes(b"\x89PNG" + b"0" * 50_000)
        res_img = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-1-img",
                "tool_name": "Read",
                "tool_input": {"file_path": str(png)},
            }
        )
        self.assertEqual(res_img, {})

    def test_updated_input_model_routing_and_downgrade_block(self) -> None:
        # Recon without model or on opus -> updatedInput rewrites to haiku
        res = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-2",
                "tool_name": "Agent",
                "tool_input": {"subagent_type": "recon", "prompt": "find callers"},
            }
        )
        hso = res["hookSpecificOutput"]
        self.assertNotIn("permissionDecision", hso)
        self.assertEqual(hso["updatedInput"]["model"], "haiku")

        # Builder downgraded to haiku -> denied
        res_bad = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-2",
                "tool_name": "Agent",
                "tool_input": {"subagent_type": "builder", "model": "haiku", "prompt": "edit"},
            }
        )
        self.assertEqual(res_bad["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_agent_id_subagent_isolation_and_mcp_spill(self) -> None:
        # Subagent with agent_id runs 4 calls without tripping Main's k<=2 gate
        for i in range(4):
            pre = self.adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": "cc-3",
                    "agent_id": "sub-99",
                    "agent_type": "recon",
                    "tool_name": "Grep",
                    "tool_input": {"pattern": f"foo_{i}"},
                }
            )
            self.assertEqual(pre, {})

        # MCP PostToolUse spill sets updatedMCPToolOutput & additionalContext
        post = self.adapter.handle_payload(
            {
                "hook_event_name": "PostToolUse",
                "session_id": "cc-3",
                "tool_name": "mcp__docs__fetch",
                "tool_response": "M" * 6000,
            }
        )
        hso = post["hookSpecificOutput"]
        self.assertIn("additionalContext", hso)
        self.assertIn("updatedMCPToolOutput", hso)

    def test_fail_open_on_malformed_json(self) -> None:
        orig_stdin = sys.stdin
        out = io.StringIO()
        try:
            sys.stdin = io.StringIO("{{{")
            with redirect_stdout(out):
                rc = self.adapter.run_stdio()
        finally:
            sys.stdin = orig_stdin
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue()), {})

    def test_stop_resets_inline_counters(self) -> None:
        self.adapter.handle_payload(
            {
                "hook_event_name": "PostToolUse",
                "session_id": "cc-stop",
                "tool_name": "Read",
                "tool_response": "ok",
            }
        )
        res = self.adapter.handle_payload(
            {
                "hook_event_name": "Stop",
                "session_id": "cc-stop",
            }
        )
        self.assertEqual(res, {})
        from thin_orch.core.state import read_state

        st = read_state("cc-stop")
        self.assertEqual(st.get("inline_calls"), 0)
        self.assertEqual(st.get("inline_tokens"), 0)

    def test_detect_subagent_via_agent_transcript_path(self) -> None:
        from thin_orch.core.config import ThinOrchConfig
        from thin_orch.core.state import read_state

        cfg = ThinOrchConfig(mode="enforce", max_inline_calls=2, subagent_bypass=True)
        # Non-empty agent_transcript_path detects subagent and bypasses Main's k<=2 gate
        for i in range(4):
            pre = self.adapter.handle_payload(
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": "cc-transcript",
                    "agent_transcript_path": "/tmp/subagents/agent-abc.jsonl",
                    "tool_name": "Grep",
                    "tool_input": {"pattern": f"sym_{i}"},
                },
                cfg=cfg,
            )
            self.assertEqual(pre, {})
        self.assertEqual(read_state("cc-transcript").get("inline_calls", 0), 0)

        # Empty/whitespace agent_transcript_path is NOT treated as a subagent
        is_sub, _ = self.adapter.detect_subagent(
            {"session_id": "cc-transcript", "agent_transcript_path": "   "},
            {},
        )
        self.assertFalse(is_sub)

    def test_pre_warn_and_rewrite_omit_permission_decision_while_deny_keeps_it(self) -> None:
        from thin_orch.core.config import ThinOrchConfig

        warn_out = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-warn-perm",
                "tool_name": "WebFetch",
                "tool_input": {"url": "https://example.com"},
            },
            cfg=ThinOrchConfig(mode="warn", web_isolation=True),
        )
        warn_hso = warn_out["hookSpecificOutput"]
        self.assertEqual(warn_hso["hookEventName"], "PreToolUse")
        self.assertNotIn("permissionDecision", warn_hso)
        self.assertIn("additionalContext", warn_hso)

        rewrite_out = self.adapter.format_pre_rewrite(
            {"subagent_type": "recon", "prompt": "scan"},
            "haiku",
            "Routed to haiku",
        )
        rw_hso = rewrite_out["hookSpecificOutput"]
        self.assertEqual(rw_hso["hookEventName"], "PreToolUse")
        self.assertNotIn("permissionDecision", rw_hso)
        self.assertEqual(rw_hso["updatedInput"]["model"], "haiku")
        self.assertEqual(rw_hso["additionalContext"], "[thin-orch] Routed to haiku")

        deny_out = self.adapter.format_pre_deny("blocked")
        deny_hso = deny_out["hookSpecificOutput"]
        self.assertEqual(deny_hso["hookEventName"], "PreToolUse")
        self.assertEqual(deny_hso["permissionDecision"], "deny")
        self.assertEqual(deny_hso["permissionDecisionReason"], "blocked")

    def test_warn_nudged_this_turn_across_web_read_and_subagent_routing(self) -> None:
        from thin_orch.core.config import ThinOrchConfig
        from thin_orch.core.state import read_state, update_state

        warn_cfg = ThinOrchConfig(
            mode="warn",
            web_isolation=True,
            read_preflight_max_tokens=100,
            max_inline_calls=10,
            auto_dispatch=False,
            grill_enabled=False,
        )

        # 1. web_isolation warn emits once per user turn, suppresses repeat, resets on new prompt
        sid_web = "cc-nudge-web"
        self.adapter.handle_payload(
            {"hook_event_name": "UserPromptSubmit", "session_id": sid_web, "prompt": "turn 1"},
            cfg=warn_cfg,
        )
        w1 = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid_web,
                "tool_name": "WebFetch",
                "tool_input": {"url": "https://example.com/a"},
            },
            cfg=warn_cfg,
        )
        self.assertIn("additionalContext", w1.get("hookSpecificOutput", {}))
        self.assertTrue(read_state(sid_web)["warn_nudged_this_turn"])
        w2 = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid_web,
                "tool_name": "WebFetch",
                "tool_input": {"url": "https://example.com/b"},
            },
            cfg=warn_cfg,
        )
        self.assertEqual(w2, {})
        self.adapter.handle_payload(
            {"hook_event_name": "UserPromptSubmit", "session_id": sid_web, "prompt": "turn 2"},
            cfg=warn_cfg,
        )
        w3 = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid_web,
                "tool_name": "WebFetch",
                "tool_input": {"url": "https://example.com/c"},
            },
            cfg=warn_cfg,
        )
        self.assertIn("additionalContext", w3.get("hookSpecificOutput", {}))

        # 2. read_preflight warn emits once per turn and is suppressed on repeat
        big_file = Path(self._tmp.name) / "huge.txt"
        big_file.write_text("x" * 2000, encoding="utf-8")
        sid_pf = "cc-nudge-pf"
        self.adapter.handle_payload(
            {"hook_event_name": "UserPromptSubmit", "session_id": sid_pf, "prompt": "read"},
            cfg=warn_cfg,
        )
        pf1 = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid_pf,
                "tool_name": "Read",
                "tool_input": {"file_path": str(big_file)},
            },
            cfg=warn_cfg,
        )
        self.assertIn("additionalContext", pf1.get("hookSpecificOutput", {}))
        self.assertTrue(read_state(sid_pf)["warn_nudged_this_turn"])
        pf2 = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid_pf,
                "tool_name": "Read",
                "tool_input": {"file_path": str(big_file)},
            },
            cfg=warn_cfg,
        )
        self.assertEqual(pf2, {})

        # 3. subagent_routing warn emits once per turn and is suppressed on repeat
        sid_sr = "cc-nudge-sr"
        self.adapter.handle_payload(
            {"hook_event_name": "UserPromptSubmit", "session_id": sid_sr, "prompt": "delegate"},
            cfg=warn_cfg,
        )
        sr1 = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid_sr,
                "tool_name": "Agent",
                "tool_input": {"subagent_type": "recon", "model": "opus", "prompt": "scan 1"},
            },
            cfg=warn_cfg,
        )
        self.assertIn("additionalContext", sr1.get("hookSpecificOutput", {}))
        self.assertTrue(read_state(sid_sr)["warn_nudged_this_turn"])
        sr2 = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid_sr,
                "tool_name": "Agent",
                "tool_input": {"subagent_type": "recon", "model": "opus", "prompt": "scan 2"},
            },
            cfg=warn_cfg,
        )
        self.assertEqual(sr2, {})

        # 4. Hard deny in enforce mode is NEVER suppressed when warn_nudged_this_turn is True
        enf_cfg = ThinOrchConfig(
            mode="enforce",
            web_isolation=True,
            read_preflight_max_tokens=100,
            grill_enabled=False,
        )
        update_state("cc-deny-never-suppressed", lambda s: s.__setitem__("warn_nudged_this_turn", True))
        deny_web = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-deny-never-suppressed",
                "tool_name": "WebFetch",
                "tool_input": {"url": "https://example.com"},
            },
            cfg=enf_cfg,
        )
        self.assertEqual(deny_web["hookSpecificOutput"]["permissionDecision"], "deny")
        deny_pf = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-deny-never-suppressed",
                "tool_name": "Read",
                "tool_input": {"file_path": str(big_file)},
            },
            cfg=enf_cfg,
        )
        self.assertEqual(deny_pf["hookSpecificOutput"]["permissionDecision"], "deny")
        deny_sr = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-deny-never-suppressed",
                "tool_name": "Agent",
                "tool_input": {"subagent_type": "builder", "model": "haiku", "prompt": "edit"},
            },
            cfg=enf_cfg,
        )
        self.assertEqual(deny_sr["hookSpecificOutput"]["permissionDecision"], "deny")

        # 5. rewrite_model still fires when warn_nudged_this_turn=True
        update_state("cc-rewrite-when-nudged", lambda s: s.__setitem__("warn_nudged_this_turn", True))
        rw_out = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "cc-rewrite-when-nudged",
                "tool_name": "Agent",
                "tool_input": {"subagent_type": "recon", "prompt": "scan"},
            },
            cfg=enf_cfg,
        )
        self.assertEqual(rw_out["hookSpecificOutput"]["updatedInput"]["model"], "haiku")

        # 6. Suppressed repeat warns log decision="allow", reason_code="warn_already_nudged" in telemetry
        from thin_orch.core.telemetry import telemetry_path

        records = [
            json.loads(line)
            for line in telemetry_path().read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        suppressed_by_session = {
            r["session_id"]: r
            for r in records
            if r.get("decision") == "allow" and r.get("reason_code") == "warn_already_nudged"
        }
        self.assertIn(sid_web, suppressed_by_session)
        self.assertIn(sid_pf, suppressed_by_session)
        self.assertIn(sid_sr, suppressed_by_session)

    def test_detect_subagent_rejects_non_strings_and_same_transcript_path(self) -> None:
        bad_values: list[object] = [None, "", "   ", {"path": "/tmp/a.jsonl"}, ["/tmp/a.jsonl"], True, 1]
        for val in bad_values:
            is_sub, _ = self.adapter.detect_subagent(
                {
                    "session_id": "cc-bad-types",
                    "agent_id": val,
                    "agent_transcript_path": val,
                    "transcript_path": val,
                    "agent_type": val,
                },
                {},
            )
            self.assertFalse(is_sub, f"Expected False for {val!r}")

        # transcript_path alone does not mark subagent
        is_sub_tp, _ = self.adapter.detect_subagent(
            {"session_id": "cc-tp", "transcript_path": "/tmp/main.jsonl"},
            {},
        )
        self.assertFalse(is_sub_tp)

        # agent_transcript_path == transcript_path does not mark subagent
        is_sub_eq, _ = self.adapter.detect_subagent(
            {
                "session_id": "cc-eq",
                "transcript_path": "/tmp/main.jsonl",
                "agent_transcript_path": "/tmp/main.jsonl",
            },
            {},
        )
        self.assertFalse(is_sub_eq)

    def test_agent_transcript_path_state_key_isolates_subagent_from_main_warn_nudge(self) -> None:
        from thin_orch.core.config import ThinOrchConfig
        from thin_orch.core.state import read_state

        warn_cfg = ThinOrchConfig(
            mode="warn",
            web_isolation=True,
            auto_dispatch=False,
            grill_enabled=False,
        )
        sid = "cc-atp-isolation"
        self.adapter.handle_payload(
            {"hook_event_name": "UserPromptSubmit", "session_id": sid, "prompt": "turn 1"},
            cfg=warn_cfg,
        )

        # Subagent identified ONLY via distinct agent_transcript_path triggers a warn
        sub_warn = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid,
                "transcript_path": "/tmp/main.jsonl",
                "agent_transcript_path": "/tmp/subagents/agent-only.jsonl",
                "tool_name": "WebFetch",
                "tool_input": {"url": "https://example.com/sub"},
            },
            cfg=warn_cfg,
        )
        self.assertIn("additionalContext", sub_warn.get("hookSpecificOutput", {}))
        self.assertFalse(read_state(sid).get("warn_nudged_this_turn", False))

        # Main's own warn nudge for this turn is NOT suppressed
        main_warn = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid,
                "transcript_path": "/tmp/main.jsonl",
                "tool_name": "WebFetch",
                "tool_input": {"url": "https://example.com/main"},
            },
            cfg=warn_cfg,
        )
        self.assertIn("additionalContext", main_warn.get("hookSpecificOutput", {}))
        self.assertTrue(read_state(sid)["warn_nudged_this_turn"])


if __name__ == "__main__":
    unittest.main()

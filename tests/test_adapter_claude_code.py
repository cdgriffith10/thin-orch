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
        self.assertEqual(hso["permissionDecision"], "allow")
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


if __name__ == "__main__":
    unittest.main()

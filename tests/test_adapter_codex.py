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

from thin_orch.adapters.codex import CodexAdapter


class TestCodexAdapter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_env = {k: os.environ.get(k) for k in ("HOME", "THIN_ORCH_HOME")}
        os.environ["HOME"] = self._tmp.name
        os.environ["THIN_ORCH_HOME"] = str(Path(self._tmp.name) / "thin-orch-data")
        self.adapter = CodexAdapter()

    def tearDown(self) -> None:
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_spill_uses_decision_block_and_gate_denies(self) -> None:
        sid = "codex-1"
        post = self.adapter.handle_payload(
            {
                "hook_event_name": "PostToolUse",
                "session_id": sid,
                "tool_name": "shell",
                "tool_output": "C" * 5500,
            }
        )
        self.assertEqual(post["decision"], "block")
        self.assertIn("spill", post["reason"])

        pre = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid,
                "tool_name": "read_file",
                "tool_input": {"path": "x.py"},
            }
        )
        self.assertEqual(pre["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_spawn_agent_routing_and_parent_thread_isolation(self) -> None:
        # Downgrading builder to gpt-5.4-mini denied
        bad = self.adapter.handle_payload(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "codex-2",
                "tool_name": "spawn_agent",
                "tool_input": {"agent_type": "builder", "model": "gpt-5.4-mini", "prompt": "build"},
            }
        )
        self.assertEqual(bad["hookSpecificOutput"]["permissionDecision"], "deny")

        # Subagent with parent_thread_id bypasses Main inline gate
        for i in range(4):
            self.assertEqual(
                self.adapter.handle_payload(
                    {
                        "hook_event_name": "PreToolUse",
                        "session_id": "codex-sub",
                        "parent_thread_id": "codex-2",
                        "tool_name": "read_file",
                        "tool_input": {"path": f"f{i}.py"},
                    }
                ),
                {},
            )

    def test_fail_open_on_malformed_json(self) -> None:
        orig_stdin = sys.stdin
        out = io.StringIO()
        try:
            sys.stdin = io.StringIO("bad json")
            with redirect_stdout(out):
                rc = self.adapter.run_stdio()
        finally:
            sys.stdin = orig_stdin
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue()), {})


if __name__ == "__main__":
    unittest.main()
